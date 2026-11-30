"""Measure concurrent HTML uploads; stop at the first failed or too-slow wave."""

import argparse
import asyncio
import json
import math
import mimetypes
import re
from io import BytesIO
from itertools import cycle
from pathlib import Path
from time import perf_counter

import httpx

LOCAL = "http://127.0.0.1:8000"
PUBLIC = "https://lel.cotedor.fr"
QWEN_PAGE_PIXELS = 2000 * 32 * 32
PREPROCESS_TIMING = re.compile(r"(?:^|,)\s*htr_preprocess;dur=([0-9]+(?:\.[0-9]+)?)\s*(?:,|$)")
DIAGNOSTIC_HEADERS = {"X-HTR-Benchmark": "1"}


def prepare_image(path, resize):
    source = path.read_bytes()
    info = {"name": path.name, "original_bytes": len(source)}
    if resize:
        from PIL import Image

        with Image.open(BytesIO(source)) as image:
            width, height = image.size
            # A landscape crop includes ~3% overlap; keep each half near the Qwen budget.
            limit = QWEN_PAGE_PIXELS * (2 / 1.03 if width > height else 1)
            scale = min(1, math.sqrt(limit / (width * height)))
            size = max(1, int(width * scale)), max(1, int(height * scale))
            if scale < 1:
                payload = BytesIO()
                image.convert("RGB").resize(size, Image.Resampling.LANCZOS).save(
                    payload, "JPEG", quality=90, optimize=True,
                )
                info.update(original_size=[width, height], upload_size=list(size))
                result = payload.getvalue()
                info["bytes_per_upload"] = len(result)
                return (result, path.stem + ".jpg", "image/jpeg"), info
    info["bytes_per_upload"] = len(source)
    mime = mimetypes.guess_type(path)[0] or "application/octet-stream"
    return (source, path.name, mime), info


async def measure(client, image, filename, mime, max_ttft, max_duration, *, diagnostics=False):
    started = perf_counter()
    first = None
    body_sent = None
    metadata_at = None
    preprocess_seconds = None
    pages = None
    finished = {}
    first_by_page = {}
    server_by_page = {}

    async def trace(event, info):
        nonlocal body_sent
        if event.endswith(".send_request_body.complete"):
            body_sent = perf_counter() - started

    try:
        async with asyncio.timeout(max_duration):
            async with asyncio.timeout(max_ttft) as first_token_deadline:
                async with client.stream(
                    "POST", "/transcribe/html/stream",
                    files={"image": (filename, image, mime)},
                    extensions={"trace": trace},
                    headers=DIAGNOSTIC_HEADERS if diagnostics else None,
                ) as response:
                    response.raise_for_status()
                    if not response.headers.get("content-type", "").startswith("application/x-ndjson"):
                        raise RuntimeError("unexpected response (maintenance or proxy error)")
                    timing = PREPROCESS_TIMING.search(response.headers.get("server-timing", ""))
                    if timing is not None:
                        preprocess_seconds = float(timing[1]) / 1000
                    fragment_ids = [
                        value.strip() for value in response.headers.get("x-htr-fragment-ids", "").split(",")
                        if value.strip()
                    ]
                    async for line in response.aiter_lines():
                        if not line:
                            continue
                        event = json.loads(line)
                        kind = event["type"]
                        if kind == "metadata":
                            metadata_at = perf_counter() - started
                            pages = {page["pageIndex"] for page in event["pages"]}
                        elif kind == "delta" and event.get("html"):
                            if metadata_at is None:
                                raise RuntimeError("first HTML event arrived before metadata")
                            page_index = event["pageIndex"]
                            if page_index not in first_by_page:
                                first_by_page[page_index] = perf_counter() - started
                            if first is None:
                                first = first_by_page[page_index]
                                first_token_deadline.reschedule(None)
                        elif kind == "error":
                            raise RuntimeError(f"generation failed on fragment {event.get('pageIndex')}")
                        elif kind == "done":
                            page_index = event["pageIndex"]
                            finished[page_index] = (event["finishReason"], perf_counter() - started)
                            if diagnostics:
                                if not isinstance(event.get("timing"), dict):
                                    raise RuntimeError("server did not return fragment diagnostics")
                                server_by_page[page_index] = {"server_timing": event["timing"]}
                                if "speculative_decoding" in event:
                                    server_by_page[page_index]["speculative_decoding"] = event["speculative_decoding"]
                        elif kind == "complete":
                            if first is None or not pages or finished.keys() != pages:
                                raise RuntimeError("incomplete or empty transcription")
                            return {
                                "ttft_seconds": first, "duration_seconds": perf_counter() - started,
                                "body_sent_seconds": body_sent,
                                "post_upload_seconds": first - body_sent if body_sent is not None else None,
                                "metadata_seconds": metadata_at,
                                "preprocess_seconds": preprocess_seconds,
                                "metadata_to_first_html_seconds": first - metadata_at,
                                "fragments": len(pages),
                                "truncated": sum(reason == "length" for reason, _ in finished.values()),
                                "fragment_timings": [
                                    {
                                        "page_index": page_index,
                                        "request_id": fragment_ids[page_index]
                                        if 0 <= page_index < len(fragment_ids) else None,
                                        "ttft_seconds": first_by_page.get(page_index),
                                        "duration_seconds": finished[page_index][1],
                                        "finish_reason": finished[page_index][0],
                                        **server_by_page.get(page_index, {}),
                                    }
                                    for page_index in sorted(pages)
                                ],
                            }
    except TimeoutError as exc:
        phase = "first delta" if first is None else "complete response"
        detail = f"; request body sent at {body_sent:.2f}s" if body_sent is not None else "; upload not completed"
        raise RuntimeError(f"deadline exceeded waiting for {phase}{detail}") from exc
    raise RuntimeError("connection closed before complete event")


def percentile(values, fraction):
    return sorted(values)[max(0, math.ceil(len(values) * fraction) - 1)] if values else None


async def wave(run_request, size, *, concurrency=None, include_details=False):
    concurrency = size if concurrency is None else concurrency
    slots = asyncio.Semaphore(concurrency)
    failed = False
    started = perf_counter()

    async def upload():
        nonlocal failed
        async with slots:
            if failed:
                raise asyncio.CancelledError
            client_wait = perf_counter() - started
            try:
                row = await run_request()
            except Exception:
                failed = True
                raise
            return {
                **row,
                "client_wait_seconds": client_wait,
                "lot_ttft_seconds": client_wait + row["ttft_seconds"],
                "lot_duration_seconds": client_wait + row["duration_seconds"],
            }

    tasks = [asyncio.create_task(upload()) for _ in range(size)]
    try:
        _, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_EXCEPTION)
        for task in pending:
            task.cancel()
        outcomes = await asyncio.gather(*tasks, return_exceptions=True)
    finally:
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
    rows = [row for row in outcomes if isinstance(row, dict)]
    failures = [f"{type(exc).__name__}: {exc}" for exc in outcomes if isinstance(exc, Exception)]
    elapsed = perf_counter() - started
    report = {
        "concurrent_images": concurrency, "planned_images": size, "completed": len(rows),
        "cancelled": sum(isinstance(row, asyncio.CancelledError) for row in outcomes),
        "errors": failures, "wall_seconds": elapsed, "images_per_second": len(rows) / elapsed,
        "completed_fragments": sum(row["fragments"] for row in rows),
        "truncated_fragments": sum(row["truncated"] for row in rows),
        "ttft_p50_seconds": percentile([row["ttft_seconds"] for row in rows], 0.5),
        "ttft_p95_seconds": percentile([row["ttft_seconds"] for row in rows], 0.95),
        "client_wait_p95_seconds": percentile([row["client_wait_seconds"] for row in rows], 0.95),
        "lot_ttft_p95_seconds": percentile([row["lot_ttft_seconds"] for row in rows], 0.95),
        "body_sent_p95_seconds": percentile([row["body_sent_seconds"] for row in rows if row.get("body_sent_seconds") is not None], 0.95),
        "post_upload_p95_seconds": percentile([row["post_upload_seconds"] for row in rows if row.get("post_upload_seconds") is not None], 0.95),
        "metadata_p95_seconds": percentile([row["metadata_seconds"] for row in rows], 0.95),
        "preprocess_p95_seconds": percentile(
            [row["preprocess_seconds"] for row in rows if row["preprocess_seconds"] is not None], 0.95,
        ),
        "metadata_to_first_html_p95_seconds": percentile(
            [row["metadata_to_first_html_seconds"] for row in rows], 0.95,
        ),
        "duration_p95_seconds": percentile([row["duration_seconds"] for row in rows], 0.95),
    }
    if include_details:
        report["image_timings"] = rows
    return report


async def healthy(client):
    try:
        response = await client.get("/health", timeout=5)
        payload = response.json()
        return response.is_success and isinstance(payload, dict) and payload.get("status") == "ok"
    except (httpx.HTTPError, ValueError):
        return False


async def diagnostic_snapshot(client):
    try:
        response = await client.post("/benchmark/diagnostics", headers=DIAGNOSTIC_HEADERS, timeout=15)
        response.raise_for_status()
        data = response.json()
        if not isinstance(data, dict) or not {"settings", "vision_graph", "encoder_timings"} <= data.keys():
            raise ValueError("invalid snapshot")
        return data
    except (httpx.HTTPError, ValueError) as exc:
        raise RuntimeError(
            "benchmark diagnostics unavailable; enable benchmark_diagnostics and use the local Ray URL"
        ) from exc


def summarize_diagnostics(rows, before, after):
    if before["settings"] != after["settings"]:
        raise RuntimeError("server settings changed during the benchmark")
    graph_start, graph_end = before["vision_graph"], after["vision_graph"]
    graph = None
    if graph_start is not None and graph_end is not None:
        hits = graph_end["graph_hits"] - graph_start["graph_hits"]
        misses = graph_end["graph_misses"] - graph_start["graph_misses"]
        if min(hits, misses) < 0:
            raise RuntimeError("encoder graph counters reset during the benchmark")
        graph = {
            "hits": hits, "misses": misses,
            "hit_rate": hits / (hits + misses) if hits + misses else None,
            "token_budgets": graph_end["token_budgets"],
        }

    fragments = [fragment for row in rows for fragment in row["fragment_timings"]]
    by_id = {fragment["request_id"]: fragment for fragment in fragments if fragment["request_id"]}
    for worker_id, timing in (after["encoder_timings"] or {}).items():
        # The pinned vLLM gives EngineCore requests an optional random suffix.
        external_id = worker_id if worker_id in by_id else worker_id.rpartition("-")[0]
        if external_id in by_id:
            by_id[external_id]["encoder_profile"] = timing

    def distribution(values):
        values = [value for value in values if value is not None]
        return {"samples": len(values), "p50": percentile(values, 0.5), "p95": percentile(values, 0.95)}

    speculative = [fragment["speculative_decoding"] for fragment in fragments if "speculative_decoding" in fragment]
    drafted = sum(stats.get("num_draft_tokens", 0) for stats in speculative)
    accepted = sum(stats.get("num_accepted_draft_tokens", 0) for stats in speculative)
    return {
        "settings": after["settings"],
        "vision_graph": graph,
        "mtp": {
            "draft_tokens": drafted, "accepted_tokens": accepted,
            "acceptance_rate": accepted / drafted if drafted else None,
        } if speculative else None,
        "vllm_fragments": {
            key: distribution([fragment["server_timing"].get(key) for fragment in fragments])
            for key in ("queue_s", "prefill_s", "decode_s", "engine_ttft_s", "prompt_tokens",
                        "generated_tokens", "preemptions")
        },
        "encoder_forward_secs_per_request_share": distribution([
            fragment.get("encoder_profile", {}).get("encoder_forward_secs") for fragment in fragments
        ]),
    }


async def run(args):
    images, descriptions = zip(*(prepare_image(path, args.resize) for path in args.image))
    address = PUBLIC if args.public else LOCAL
    report = {
        "base_url": address, "images": descriptions, "resized_for_upload": args.resize,
        "fixed_lot": args.fixed_lot,
        "warmup_per_level": args.warmup,
        "http2_enabled": args.public and not args.http1,
        "max_ttft_seconds": args.max_ttft, "max_duration_seconds": args.max_duration, "waves": [],
    }

    def save():
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    async with httpx.AsyncClient(
        base_url=address, http2=args.public and not args.http1, timeout=None,
        limits=httpx.Limits(max_connections=max(args.levels), max_keepalive_connections=max(args.levels)),
    ) as client:
        for index, concurrency in enumerate(args.levels):
            if not await healthy(client):
                report["stopped"] = "health check failed before wave"
                break
            size = len(images) if args.fixed_lot else concurrency
            if args.fixed_lot:
                print(f"Starting {size} uploads with at most {concurrency} active", flush=True)
            else:
                print(f"Starting {size} concurrent uploads", flush=True)
            workload = iter(images) if args.fixed_lot else cycle(images)

            async def request():
                image = next(workload)
                try:
                    row = await measure(client, *image, args.max_ttft, args.max_duration,
                                        diagnostics=args.diagnostics)
                except (RuntimeError, httpx.HTTPError) as exc:
                    raise RuntimeError(f"{image[1]}: {exc}") from exc
                return {"filename": image[1], **row}

            if args.warmup:
                print("  Warmup (excluded from results)", flush=True)
                warmup = await wave(request, min(size, concurrency), concurrency=concurrency)
                if warmup["errors"] or warmup["completed"] != min(size, concurrency):
                    report["warmup_failure"] = warmup
                    report["stopped"] = "warmup failed"
                    break
                workload = iter(images) if args.fixed_lot else cycle(images)
            try:
                before = await diagnostic_snapshot(client) if args.diagnostics else None
            except RuntimeError as exc:
                report["stopped"] = str(exc)
                print(str(exc), flush=True)
                break
            result = await wave(request, size, concurrency=concurrency,
                                include_details=args.fixed_lot or args.diagnostics)
            if before is not None:
                try:
                    after = await diagnostic_snapshot(client)
                    result["diagnostics"] = summarize_diagnostics(result["image_timings"], before, after)
                except RuntimeError as exc:
                    result["errors"].append(str(exc))
            result["healthy_after"] = await healthy(client)
            report["waves"].append(result)
            save()
            print(f"{result['completed']}/{size} complete; TTFT p95={result['ttft_p95_seconds']}s; "
                  f"errors={len(result['errors'])}", flush=True)
            if result["completed"]:
                def seconds(key):
                    value = result[key]
                    return f"{value:.2f}s" if value is not None else "n/a"

                print(
                    f"  p95: metadata={seconds('metadata_p95_seconds')}, "
                    f"server preprocess={seconds('preprocess_p95_seconds')}, "
                    f"metadata -> first HTML={seconds('metadata_to_first_html_p95_seconds')}",
                    flush=True,
                )
                if "diagnostics" in result:
                    diagnostics = result["diagnostics"]

                    def p95(stat):
                        value = stat["p95"]
                        return f"{value:.3f}s" if value is not None else "n/a"

                    stages = diagnostics["vllm_fragments"]
                    graph = diagnostics["vision_graph"]
                    replay = (f"{graph['hits']} hits / {graph['misses']} misses"
                              if graph is not None else "off")
                    encoder = diagnostics["encoder_forward_secs_per_request_share"]
                    print(
                        f"  vLLM p95: queue={p95(stages['queue_s'])}, prefill={p95(stages['prefill_s'])}, "
                        f"decode={p95(stages['decode_s'])}; vision replay={replay}; "
                        f"encoder share p95={p95(encoder)} ({encoder['samples']} samples)",
                        flush=True,
                    )
                if args.fixed_lot:
                    print(
                        f"  p95 from lot start: first HTML={seconds('lot_ttft_p95_seconds')}; "
                        f"client wait p95={seconds('client_wait_p95_seconds')}; "
                        f"whole lot={seconds('wall_seconds')}; "
                        f"throughput={result['images_per_second']:.2f} images/s",
                        flush=True,
                    )
                    slowest = sorted(result["image_timings"], key=lambda row: row["lot_duration_seconds"], reverse=True)
                    for row in slowest[:3]:
                        ids = ", ".join(fragment["request_id"] or "n/a" for fragment in row["fragment_timings"])
                        print(
                            f"  {row['filename']}: first HTML from lot start={row['lot_ttft_seconds']:.2f}s; "
                            f"finished at={row['lot_duration_seconds']:.2f}s; "
                            f"request duration={row['duration_seconds']:.2f}s; fragment IDs={ids}",
                            flush=True,
                        )
            if result["errors"] or result["completed"] != size or not result["healthy_after"]:
                report["stopped"] = "wave failed or exceeded the latency budget"
                break
            if index + 1 < len(args.levels):
                await asyncio.sleep(args.cooldown)
    save()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--levels", type=int, nargs="+",
                        help="Concurrent uploads, or active-upload caps with --fixed-lot")
    parser.add_argument("--fixed-lot", action="store_true",
                        help="Replay every supplied image once per level, filling slots as requests finish")
    parser.add_argument("--warmup", action="store_true",
                        help="Run one unmeasured wave at each level before measuring")
    parser.add_argument("--diagnostics", action="store_true",
                        help="Collect per-fragment vLLM timings and vision graph counters (local only)")
    parser.add_argument("--max-ttft", type=float, default=60.0)
    parser.add_argument("--max-duration", type=float, default=600.0)
    parser.add_argument("--cooldown", type=float, default=10.0)
    parser.add_argument("--public", action="store_true", help="Use lel.cotedor.fr; only during an agreed test window")
    parser.add_argument("--http1", action="store_true", help="Disable HTTP/2 negotiation on the public route")
    parser.add_argument("--resize", action="store_true", help="Resize uploads to the Qwen image budget (requires Pillow)")
    args = parser.parse_args()
    if args.diagnostics and args.public:
        parser.error("--diagnostics is only supported with the local Ray endpoint")
    if args.levels is None:
        args.levels = [1, 4, 8, 16, 32, 48, 64, 96, 128]
        if args.fixed_lot:
            limit = min(len(args.image), 128)
            args.levels = sorted({n for n in args.levels if n <= limit} | {limit})
    if args.levels != sorted(set(args.levels)) or not all(1 <= n <= 128 for n in args.levels):
        parser.error("levels must be increasing, distinct and between 1 and 128")
    if args.fixed_lot and max(args.levels) > len(args.image):
        parser.error("with --fixed-lot, no level may exceed the number of supplied images")
    if not all(math.isfinite(t) for t in (args.max_ttft, args.max_duration, args.cooldown)) or not (
        0 < args.max_ttft <= args.max_duration and args.cooldown >= 0
    ):
        parser.error("invalid timeout or cooldown")
    asyncio.run(run(args))
