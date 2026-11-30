import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from PIL import Image


@pytest.fixture
def benchmark(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import benchmark_html_http

    return benchmark_html_http


@pytest.mark.parametrize("timing", [None, "upstream;dur=7, htr_preprocess;dur=125.500"])
def test_http_benchmark_counts_crops_not_uploads(benchmark, timing):
    events = [
        {"type": "metadata", "pages": [{"pageIndex": 0}, {"pageIndex": 1}]},
        {"type": "delta", "pageIndex": 1, "html": "<p>Texte</p>"},
        {"type": "done", "pageIndex": 1, "finishReason": "stop"},
        {"type": "done", "pageIndex": 0, "finishReason": "length"},
        {"type": "complete"},
    ]

    def endpoint(request):
        assert request.url.path == "/transcribe/html/stream"
        headers = {"Content-Type": "application/x-ndjson"}
        if timing is not None:
            headers["Server-Timing"] = timing
            headers["X-HTR-Fragment-Ids"] = "left-id, right-id"
        return httpx.Response(200, headers=headers, text="\n".join(json.dumps(event) for event in events))

    async def run():
        async with httpx.AsyncClient(base_url=benchmark.LOCAL, transport=httpx.MockTransport(endpoint)) as client:
            return await benchmark.wave(
                lambda: benchmark.measure(client, b"image", "page.jpg", "image/jpeg", 5, 10),
                3, include_details=True,
            )

    result = asyncio.run(run())
    assert result["completed"] == 3
    assert result["completed_fragments"] == 6 and result["truncated_fragments"] == 3
    assert result["ttft_p95_seconds"] >= result["ttft_p50_seconds"]
    assert 0 <= result["metadata_p95_seconds"] <= result["ttft_p95_seconds"]
    assert 0 <= result["metadata_to_first_html_p95_seconds"] <= result["ttft_p95_seconds"]
    assert result["preprocess_p95_seconds"] == (0.1255 if timing is not None else None)
    left, right = result["image_timings"][0]["fragment_timings"]
    assert left["request_id"] == ("left-id" if timing is not None else None)
    assert right["request_id"] == ("right-id" if timing is not None else None)
    assert left["page_index"] == 0 and left["ttft_seconds"] is None and left["finish_reason"] == "length"
    assert right["page_index"] == 1 and 0 < right["ttft_seconds"] <= right["duration_seconds"]


def test_http_benchmark_cancels_remaining_requests_on_first_failure(benchmark):
    called = 0

    async def request():
        nonlocal called
        called += 1
        if called == 1:
            raise RuntimeError("deadline exceeded")
        await asyncio.Future()

    result = asyncio.run(asyncio.wait_for(benchmark.wave(request, 4), timeout=1))
    assert result["cancelled"] == 3 and result["completed"] == 0
    assert result["errors"] == ["RuntimeError: deadline exceeded"]


def test_fixed_lot_does_not_send_queued_uploads_after_error(benchmark):
    calls = 0

    async def request():
        nonlocal calls
        calls += 1
        raise RuntimeError("deadline exceeded")

    result = asyncio.run(benchmark.wave(request, 4, concurrency=1))
    assert calls == 1
    assert result["cancelled"] == 3
    assert result["errors"] == ["RuntimeError: deadline exceeded"]


def test_fixed_lot_refills_a_slot_before_other_requests_finish(benchmark):
    async def run():
        active = set()
        started = asyncio.Queue()
        release = [asyncio.Event() for _ in range(4)]
        indices = iter(range(4))

        async def request():
            index = next(indices)
            active.add(index)
            started.put_nowait(index)
            assert len(active) <= 2
            await release[index].wait()
            active.remove(index)
            return {
                "ttft_seconds": 0.5, "duration_seconds": 1, "fragments": 1, "truncated": 0,
                "metadata_seconds": 0.2, "preprocess_seconds": None,
                "metadata_to_first_html_seconds": 0.3,
            }

        task = asyncio.create_task(benchmark.wave(request, 4, concurrency=2))
        assert [await started.get(), await started.get()] == [0, 1]
        release[1].set()
        assert await started.get() == 2
        assert active == {0, 2}
        for event in release:
            event.set()
        return await task

    result = asyncio.run(asyncio.wait_for(run(), 2))
    assert result["completed"] == result["planned_images"] == 4
    assert result["concurrent_images"] == 2
    assert result["lot_ttft_p95_seconds"] > result["ttft_p95_seconds"] == 0.5


def test_fixed_lot_replays_each_input_once_per_level(benchmark, monkeypatch, tmp_path):
    paths = [tmp_path / f"{index}.jpg" for index in range(3)]
    for path in paths:
        path.write_bytes(b"image")
    seen = []

    async def healthy(client):
        return True

    async def measure(client, image, filename, mime, max_ttft, max_duration):
        seen.append(filename)
        return {
            "ttft_seconds": 0.5, "duration_seconds": 1, "fragments": 1, "truncated": 0,
            "metadata_seconds": 0.2, "preprocess_seconds": None,
            "metadata_to_first_html_seconds": 0.3,
            "fragment_timings": [{"request_id": "test-id"}],
        }

    monkeypatch.setattr(benchmark, "healthy", healthy)
    monkeypatch.setattr(benchmark, "measure", measure)
    async_client = httpx.AsyncClient
    monkeypatch.setattr(benchmark.httpx, "AsyncClient", lambda **kwargs: async_client(
        transport=httpx.MockTransport(lambda _: pytest.fail("unexpected network request")), **kwargs,
    ))
    output = tmp_path / "report.json"
    asyncio.run(benchmark.run(SimpleNamespace(
        image=paths, resize=False, public=False, http1=False, fixed_lot=True,
        max_ttft=5, max_duration=10, levels=[1, 2, 3], cooldown=0, output=output,
    )))
    assert seen == [path.name for path in paths] * 3
    results = json.loads(output.read_text())["waves"]
    assert [result["concurrent_images"] for result in results] == [1, 2, 3]
    assert [result["completed"] for result in results] == [3, 3, 3]
    assert [row["filename"] for row in results[-1]["image_timings"]] == [path.name for path in paths]


def test_resize_respects_qwen_budget_including_double_page_overlap(benchmark, tmp_path):
    path = tmp_path / "double.png"
    Image.new("RGB", (3000, 2000), "white").save(path)
    (data, filename, mime), report = benchmark.prepare_image(path, resize=True)
    width, height = report["upload_size"]
    assert width > height and width * height * 1.03 / 2 <= benchmark.QWEN_PAGE_PIXELS
    assert filename == "double.jpg" and mime == "image/jpeg" and data.startswith(b"\xff\xd8\xff")
    assert report["original_size"] == [3000, 2000]
