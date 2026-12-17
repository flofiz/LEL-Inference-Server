"""HTML output stays a fragment; do not parse, rewrite or render model HTML."""

import asyncio
from contextlib import aclosing
import json
import logging
import re
from time import perf_counter

from processing.table_postcorrect import collapse_rowspan_continuations, postcorrect_html_fragment

HTML_MAX_TOKENS = 16_384
HTML_CONTEXT_LENGTH = 24_576

_OPEN_FENCE = re.compile(r"\A\s*```html[ \t]*\r?\n", re.IGNORECASE)
_CLOSE_FENCE = re.compile(r"(?:\A|\r?\n)[ \t]*```[ \t]*(?:\r?\n)*\Z")
logger = logging.getLogger("ray.serve")


def unwrap_html_fragment(text):
    opening = _OPEN_FENCE.match(text)
    if opening is None:
        return text
    return _CLOSE_FENCE.sub("", text[opening.end():])


def _fragment_timing(result, first_html_s, total_s):
    stats = getattr(result, "metrics", None)
    prompt_tokens = getattr(result, "prompt_token_ids", None)

    def duration(start, end):
        begin, finish = getattr(stats, start, 0), getattr(stats, end, 0)
        return finish - begin if 0 < begin <= finish else None

    return {
        "prompt_tokens": len(prompt_tokens) if prompt_tokens is not None else None,
        "generated_tokens": getattr(stats, "num_generation_tokens", None),
        "preemptions": getattr(stats, "num_preemptions", None),
        "queue_s": duration("queued_ts", "scheduled_ts"),
        "prefill_s": duration("scheduled_ts", "first_token_ts"),
        "decode_s": duration("first_token_ts", "last_token_ts"),
        "engine_ttft_s": getattr(stats, "first_token_latency", 0) or None,
        "first_html_s": first_html_s,
        "total_s": total_s,
    }


def _log_fragment_timing(page_index, result, finish_reason, timing):
    fields = " ".join(f"{key}=" + (
        "n/a" if value is None else f"{value:.3f}" if isinstance(value, float) else str(value)
    ) for key, value in timing.items())
    logger.info(
        "HTR_HTML_TIMING request_id=%s fragment=%d finish=%s %s",
        getattr(result, "request_id", "n/a"), page_index, finish_reason, fields,
    )


async def stream_html_fragments(
    metadata,
    pages,
    outputs,
    *,
    diagnostics=False,
    include_timing=False,
    postcorrect=False,
    crop_images=None,
):
    """Multiplex one delta iterator per crop as independently ordered NDJSON."""
    def encode(event):
        return (json.dumps(event, ensure_ascii=False) + "\n").encode("utf-8")

    queue = asyncio.Queue(maxsize=64)

    async def forward(page_index, iterator):
        try:
            started = perf_counter()
            first_html_s = None
            finish_reason = None
            raw_chunks = []
            async with aclosing(iterator) as stream:
                async for result in stream:
                    output, = result.outputs
                    if output.text:
                        if first_html_s is None:
                            first_html_s = perf_counter() - started
                        raw_chunks.append(output.text)
                        await queue.put({"type": "delta", "pageIndex": page_index, "html": output.text})
                    if output.finish_reason is not None:
                        finish_reason = output.finish_reason
            if finish_reason is None:
                raise RuntimeError("vLLM returned no final HTML status")
            raw_full = "".join(raw_chunks)
            if postcorrect:
                if "<table" in raw_full:
                    crop_img = crop_images[page_index] if crop_images and page_index < len(crop_images) else None
                    corrected, stats = await asyncio.to_thread(
                        postcorrect_html_fragment, raw_full, crop_image=crop_img
                    )
                    if stats.get("changed"):
                        await queue.put({
                            "type": "replace",
                            "pageIndex": page_index,
                            "html": corrected,
                            "postCorrection": stats,
                        })
            elif "<table" in raw_full and ('rowspan="0"' in raw_full or "rowspan='0'" in raw_full):
                collapsed = collapse_rowspan_continuations(raw_full)
                if collapsed != raw_full:
                    await queue.put({
                        "type": "replace",
                        "pageIndex": page_index,
                        "html": collapsed,
                    })
            timing = _fragment_timing(result, first_html_s, perf_counter() - started)
            _log_fragment_timing(page_index, result, finish_reason, timing)
            done = {"type": "done", "pageIndex": page_index, "finishReason": finish_reason}
            if diagnostics or include_timing:
                done["timing"] = timing
            if diagnostics:
                spec = getattr(output, "spec_decode_metrics", None)
                if spec is not None:
                    done["speculative_decoding"] = spec.to_dict()
            await queue.put(done)
        except Exception:
            logger.exception("HTML generation failed for page %d", page_index)
            await queue.put({"type": "error", "pageIndex": page_index, "message": "HTML generation failed"})

    yield encode({"type": "metadata", **metadata,
                  "pages": [{"pageIndex": i, **page} for i, page in enumerate(pages)]})
    tasks = [asyncio.create_task(forward(i, iterator)) for i, iterator in enumerate(outputs)]
    try:
        remaining = len(tasks)
        while remaining:
            item = await queue.get()
            remaining -= item["type"] in ("done", "error")
            yield encode(item)
        yield encode({"type": "complete"})
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
