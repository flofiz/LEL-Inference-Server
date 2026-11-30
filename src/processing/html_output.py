"""HTML output stays a fragment; do not parse, rewrite or render model HTML."""

import asyncio
from contextlib import aclosing
import json
import logging
import re
from time import perf_counter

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


def _log_fragment_timing(page_index, result, finish_reason, first_html_s, total_s):
    stats = getattr(result, "metrics", None)
    prompt_tokens = getattr(result, "prompt_token_ids", None)

    def duration(start, end):
        begin, finish = getattr(stats, start, 0), getattr(stats, end, 0)
        return finish - begin if 0 < begin <= finish else None

    def seconds(value):
        return f"{value:.3f}" if value is not None else "n/a"

    logger.info(
        "HTR_HTML_TIMING request_id=%s fragment=%d finish=%s prompt_tokens=%s "
        "generated_tokens=%s preemptions=%s queue_s=%s prefill_s=%s "
        "decode_s=%s engine_ttft_s=%s first_html_s=%s total_s=%s",
        getattr(result, "request_id", "n/a"), page_index, finish_reason,
        len(prompt_tokens) if prompt_tokens is not None else "n/a",
        getattr(stats, "num_generation_tokens", "n/a"),
        getattr(stats, "num_preemptions", "n/a"),
        seconds(duration("queued_ts", "scheduled_ts")),
        seconds(duration("scheduled_ts", "first_token_ts")),
        seconds(duration("first_token_ts", "last_token_ts")),
        seconds(getattr(stats, "first_token_latency", 0) or None),
        seconds(first_html_s), seconds(total_s),
    )


async def stream_html_fragments(metadata, pages, outputs):
    """Multiplex one delta iterator per crop as independently ordered NDJSON."""
    def encode(event):
        return (json.dumps(event, ensure_ascii=False) + "\n").encode("utf-8")

    queue = asyncio.Queue(maxsize=64)

    async def forward(page_index, iterator):
        try:
            started = perf_counter()
            first_html_s = None
            finish_reason = None
            async with aclosing(iterator) as stream:
                async for result in stream:
                    output, = result.outputs
                    if output.text:
                        if first_html_s is None:
                            first_html_s = perf_counter() - started
                        await queue.put({"type": "delta", "pageIndex": page_index, "html": output.text})
                    if output.finish_reason is not None:
                        finish_reason = output.finish_reason
            if finish_reason is None:
                raise RuntimeError("vLLM returned no final HTML status")
            _log_fragment_timing(page_index, result, finish_reason, first_html_s, perf_counter() - started)
            await queue.put({"type": "done", "pageIndex": page_index, "finishReason": finish_reason})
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
