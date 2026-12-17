"""Convert HTML transcription output into legacy JSON shapes plus structural metadata."""

import asyncio
from bisect import bisect_left
from contextlib import aclosing
from html import escape
from html.parser import HTMLParser
import json
import logging
import math
import re
from time import perf_counter

from processing.html_output import _fragment_timing, _log_fragment_timing
from processing.postprocessing import bounding_box_to_polygon, offset_polygon, rescale_coords
from processing.stream_metrics import token_text_spans

logger = logging.getLogger("ray.serve")

ALLOWED_TAGS = frozenset(
    "p h1 h2 h3 h4 h5 h6 span table caption thead tbody tfoot tr th td "
    "aside signature page_number del br em strong i b sub sup".split()
)
DANGEROUS_TAGS = frozenset({"script", "style", "iframe", "object", "embed", "svg", "math"})
VOID_TAGS = frozenset({"br"})
SAFE_TABLE_ATTRS = ("colspan", "rowspan")
SAFE_REL_ATTRS = ("id", "data-target")

_OPEN_FENCE = re.compile(r"\A\s*```html[ \t]*\r?\n", re.IGNORECASE)
_CLOSE_FENCE = re.compile(r"(?:\A|\r?\n)[ \t]*```[ \t]*(?:\r?\n)*\Z")


def parse_coord_attr(coord_str: str):
    """Parse 'xmin,ymin,xmax,ymax,angle' into (xmin, ymin, xmax, ymax, angle) or None."""
    if not coord_str:
        return None
    parts = [p.strip() for p in coord_str.split(",")]
    if len(parts) != 5:
        return None
    try:
        xmin = float(parts[0])
        ymin = float(parts[1])
        xmax = float(parts[2])
        ymax = float(parts[3])
        angle = int(round(float(parts[4])))
    except ValueError:
        return None
    if not (math.isfinite(xmin) and math.isfinite(ymin) and math.isfinite(xmax) and math.isfinite(ymax)):
        return None
    if xmin > xmax or ymin > ymax:
        return None
    return xmin, ymin, xmax, ymax, angle


def coord_to_polygon(xmin, ymin, xmax, ymax, angle, ratios, offset):
    """Convert normalized [0, 1000] crop coordinates into original image pixel polygon points."""
    polygon = bounding_box_to_polygon(xmin, ymin, xmax, ymax, angle)
    polygon = rescale_coords(polygon, ratios)
    polygon = offset_polygon(polygon, offset)
    return [[int(x), int(y)] for x, y in polygon]


def _append_child(container: list, item) -> None:
    if isinstance(item, str):
        if not item:
            return
        if container and isinstance(container[-1], str):
            container[-1] += item
            return
    container.append(item)


def _strip_trailing_close_fence(children: list) -> None:
    """Remove a trailing Markdown closing fence ``` from the root children list."""
    while children and isinstance(children[-1], str):
        cleaned = _CLOSE_FENCE.sub("", children[-1])
        if cleaned == children[-1]:
            break
        if cleaned:
            children[-1] = cleaned
            break
        children.pop()


class HtmlStreamJsonParser(HTMLParser):
    """Incremental HTML-to-JSON parser tracking shapes, structure tree, and token logprobs."""

    def __init__(self, ratios: tuple[float, float], offset_x: int):
        super().__init__(convert_charrefs=True)
        self.ratios = ratios
        self.offset_x = offset_x
        self.root_children: list = []
        self._stack: list[dict] = []
        self._skip_depth = 0

        # Token span tracking for O(log N) perplexity scoring
        self._char_offset = 0
        self._span_starts: list[int] = []
        self._span_ends: list[int] = []
        self._span_logprobs: list[float] = []
        self._span_weights: list[float] = []
        self._current_piece_start = 0
        self._current_piece_end = 0

        # Opening ```html fence buffering
        self._in_opening_fence = True
        self._fence_buf = ""
        self._pending_fence_spans: list[tuple[str, float, float]] = []

        # Emitted shapes waiting to be collected by the caller
        self._emitted: list[tuple[dict, dict, float, float]] = []

    def _active_children(self) -> list:
        if self._stack:
            node = self._stack[-1]["node"]
            children = node.get("children")
            if children is None:
                children = []
                node["children"] = children
            return children
        return self.root_children

    def _active_coord_frame(self):
        for frame in reversed(self._stack):
            if frame["coord_ctx"] is not None:
                return frame
        return None

    def _record_span(self, piece: str, logprob: float, weight: float) -> None:
        start = self._char_offset
        end = start + len(piece)
        self._char_offset = end
        self._span_starts.append(start)
        self._span_ends.append(end)
        self._span_logprobs.append(logprob)
        self._span_weights.append(weight)
        self._current_piece_start = start
        self._current_piece_end = end

    def _score_range(self, start: int, end: int) -> tuple[float, float]:
        if end <= start or not self._span_ends:
            return 0.0, 0.0
        idx = bisect_left(self._span_ends, start + 1)
        total = 0.0
        weight = 0.0
        n = len(self._span_ends)
        while idx < n and self._span_starts[idx] < end:
            s_start = self._span_starts[idx]
            s_end = self._span_ends[idx]
            s_len = s_end - s_start
            if s_len > 0:
                overlap = min(s_end, end) - max(s_start, start)
                if overlap > 0:
                    frac = self._span_weights[idx] * overlap / s_len
                    total += self._span_logprobs[idx] * frac
                    weight += frac
            idx += 1
        return total, weight

    def _score_ranges(self, ranges: list[tuple[int, int]]) -> tuple[float, float]:
        if not ranges:
            return 0.0, 0.0
        # Merge adjacent/overlapping ranges so a token piece isn't double-counted.
        merged: list[tuple[int, int]] = []
        for start, end in ranges:
            if end <= start:
                continue
            if merged and start <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(merged[-1][1], end))
            else:
                merged.append((start, end))
        total = 0.0
        weight = 0.0
        for start, end in merged:
            s_sum, s_cnt = self._score_range(start, end)
            total += s_sum
            weight += s_cnt
        return total, weight

    def push_span(self, piece: str, logprob: float, weight: float) -> list[tuple[dict, dict, float, float]]:
        """Feed one token text span and return any newly completed (shape, node, char_sum, char_count)."""
        if not piece:
            return []
        if self._in_opening_fence:
            self._fence_buf += piece
            self._pending_fence_spans.append((piece, logprob, weight))
            opening = _OPEN_FENCE.match(self._fence_buf)
            if opening is not None:
                self._in_opening_fence = False
                remainder = self._fence_buf[opening.end():]
                # Attribute remainder to the last span's logprob/weight
                self._fence_buf = ""
                self._pending_fence_spans.clear()
                if remainder:
                    self._feed_piece(remainder, logprob, weight)
            else:
                stripped = self._fence_buf.lstrip().lower()
                if "```html".startswith(stripped) or (
                    stripped.startswith("```html") and "\n" not in self._fence_buf
                ):
                    return []
                self._in_opening_fence = False
                pending = self._pending_fence_spans
                self._fence_buf = ""
                self._pending_fence_spans = []
                for p_piece, p_lp, p_w in pending:
                    self._feed_piece(p_piece, p_lp, p_w)
        else:
            self._feed_piece(piece, logprob, weight)

        if not self._emitted:
            return []
        out = self._emitted
        self._emitted = []
        return out

    def _feed_piece(self, piece: str, logprob: float, weight: float) -> None:
        self._record_span(piece, logprob, weight)
        self.feed(piece)

    def finish(self) -> list[tuple[dict, dict, float, float]]:
        """Flush any buffered data, close open tags, and return remaining shapes."""
        if self._in_opening_fence:
            self._in_opening_fence = False
            pending = self._pending_fence_spans
            self._fence_buf = ""
            self._pending_fence_spans = []
            if not _OPEN_FENCE.match("".join(p for p, _, _ in pending) + "\n"):
                for p_piece, p_lp, p_w in pending:
                    self._feed_piece(p_piece, p_lp, p_w)

        self.close()
        while self._stack:
            self._pop_frame(len(self._stack) - 1)
        _strip_trailing_close_fence(self.root_children)
        out = self._emitted
        self._emitted = []
        return out

    def handle_starttag(self, tag, attrs):
        tag = tag.lower()
        if self._skip_depth > 0:
            if tag in DANGEROUS_TAGS:
                self._skip_depth += 1
            return
        if tag in DANGEROUS_TAGS:
            self._skip_depth = 1
            return
        if tag not in ALLOWED_TAGS:
            return

        attrs_dict = dict(attrs)
        safe_attrs = {}
        if tag in ("td", "th"):
            for key in SAFE_TABLE_ATTRS:
                val = attrs_dict.get(key)
                if val and val.isascii() and val.isdecimal():
                    safe_attrs[key] = val
        for key in SAFE_REL_ATTRS:
            val = attrs_dict.get(key)
            if val:
                safe_attrs[key] = val

        node: dict = {"tag": tag}
        if safe_attrs:
            node["attrs"] = safe_attrs

        coord_frame = self._active_coord_frame()
        if coord_frame is not None:
            coord_frame["coord_ctx"]["has_child_elements"] = True

        coord_ctx = None
        if coord_frame is None and "coord" in attrs_dict:
            parsed = parse_coord_attr(attrs_dict["coord"])
            if parsed is not None:
                coord_ctx = {
                    "coords": parsed,
                    "start_offset": self._current_piece_start,
                    "text_ranges": [],
                    "text_parts": [],
                    "has_child_elements": False,
                }
            else:
                logger.warning("Attribut coord invalide ignoré: %r", attrs_dict["coord"])

        _append_child(self._active_children(), node)
        if tag not in VOID_TAGS:
            self._stack.append({"tag": tag, "node": node, "coord_ctx": coord_ctx})

    def handle_endtag(self, tag):
        tag = tag.lower()
        if self._skip_depth > 0:
            if tag in DANGEROUS_TAGS:
                self._skip_depth -= 1
            return
        if tag not in ALLOWED_TAGS or tag in VOID_TAGS:
            return
        for idx in range(len(self._stack) - 1, -1, -1):
            if self._stack[idx]["tag"] == tag:
                while len(self._stack) > idx:
                    self._pop_frame(len(self._stack) - 1)
                break

    def handle_startendtag(self, tag, attrs):
        tag_l = tag.lower()
        self.handle_starttag(tag_l, attrs)
        if tag_l not in VOID_TAGS:
            self.handle_endtag(tag_l)

    def handle_data(self, data):
        if self._skip_depth > 0 or not data:
            return
        coord_frame = self._active_coord_frame()
        if coord_frame is not None:
            ctx = coord_frame["coord_ctx"]
            ctx["text_parts"].append(data)
            ctx["text_ranges"].append((self._current_piece_start, self._current_piece_end))
        _append_child(self._active_children(), data)

    def _pop_frame(self, idx: int) -> None:
        frame = self._stack.pop(idx)
        ctx = frame["coord_ctx"]
        if ctx is None:
            return
        node = frame["node"]
        label = "".join(ctx["text_parts"])
        if not label:
            return
        xmin, ymin, xmax, ymax, angle = ctx["coords"]
        polygon = coord_to_polygon(xmin, ymin, xmax, ymax, angle, self.ratios, self.offset_x)
        line_sum, line_count = self._score_range(ctx["start_offset"], self._current_piece_end)
        char_sum, char_count = self._score_ranges(ctx["text_ranges"])
        shape = {
            "label": label,
            "points": polygon,
            "char_perplexity": round(math.exp(-char_sum / char_count), 3) if char_count else 0,
            "line_perplexity": round(math.exp(-line_sum / line_count), 3) if line_count else 0,
        }
        if angle != 0:
            node["angle"] = angle
        if not ctx["has_child_elements"]:
            node.pop("children", None)
        self._emitted.append((shape, node, char_sum, char_count))


def _concat_node_text(children: list) -> str:
    parts = []
    for child in children:
        if isinstance(child, str):
            parts.append(child)
        elif isinstance(child, dict):
            parts.append(_concat_node_text(child.get("children", ())))
    return "".join(parts)


def _shape_bbox(points: list) -> tuple[int, int, int, int]:
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    return min(xs), min(ys), max(xs), max(ys)


def reconstruct_html_fragment(page_structure: dict, shapes: list[dict]) -> str:
    """Reconstruct a raw HTML fragment (with coord attributes) from structure + shapes."""
    width = page_structure.get("width") or 1
    height = page_structure.get("height") or 1
    offset_x = page_structure.get("offsetX") or 0

    def render_node(node) -> str:
        if isinstance(node, str):
            return escape(node, quote=False)
        tag = node["tag"]
        if tag not in ALLOWED_TAGS:
            return "".join(render_node(c) for c in node.get("children", ()))
        attrs = dict(node.get("attrs") or {})
        shape_idx = node.get("shapeIndex")
        if shape_idx is not None and 0 <= shape_idx < len(shapes):
            shape = shapes[shape_idx]
            points = shape.get("points") or []
            if points:
                bx1, by1, bx2, by2 = _shape_bbox(points)
                nx1 = round(((bx1 - offset_x) / width) * 1000)
                ny1 = round((by1 / height) * 1000)
                nx2 = round(((bx2 - offset_x) / width) * 1000)
                ny2 = round((by2 / height) * 1000)
                angle = node.get("angle", 0)
                attrs["coord"] = f"{nx1},{ny1},{nx2},{ny2},{angle}"
            attr_str = "".join(f' {k}="{escape(str(v), quote=True)}"' for k, v in attrs.items())
            children = node.get("children")
            label = shape.get("label", "")
            if children and _concat_node_text(children) == label:
                inner = "".join(render_node(c) for c in children)
            else:
                inner = escape(label, quote=False)
            return f"<{tag}{attr_str}>{inner}</{tag}>"

        attr_str = "".join(f' {k}="{escape(str(v), quote=True)}"' for k, v in attrs.items())
        if tag in VOID_TAGS:
            return f"<{tag}{attr_str}>"
        inner = "".join(render_node(c) for c in node.get("children", ()))
        return f"<{tag}{attr_str}>{inner}</{tag}>"

    return "".join(render_node(c) for c in page_structure.get("children", ()))


def _collapse_rowspan_continuations_in_structure(children: list) -> None:
    """Collapse `<td rowspan="0"></td>` continuation nodes in parsed table sections."""
    def _walk(nodes: list) -> None:
        for node in nodes:
            if not isinstance(node, dict):
                continue
            tag = node.get("tag")
            sub = node.get("children")
            if not isinstance(sub, list):
                continue
            if tag == "table":
                for sec in sub:
                    if not isinstance(sec, dict) or sec.get("tag") not in ("tbody", "tfoot"):
                        continue
                    trs = [c for c in (sec.get("children") or ()) if isinstance(c, dict) and c.get("tag") == "tr"]
                    if not trs:
                        continue
                    active_rs: dict[int, int] = {}
                    col_owner: dict[int, tuple[dict, int]] = {}
                    for tr in trs:
                        tr_children = tr.get("children")
                        if not isinstance(tr_children, list):
                            continue
                        next_rs = {c: rem - 1 for c, rem in active_rs.items() if rem > 1}
                        kept_children = []
                        col = 0
                        for cell in tr_children:
                            if not isinstance(cell, dict) or cell.get("tag") not in ("td", "th"):
                                kept_children.append(cell)
                                continue
                            while col in active_rs:
                                col += 1
                            attrs = cell.get("attrs") or {}
                            try:
                                cs = max(1, int(attrs.get("colspan", 1)))
                            except (ValueError, TypeError):
                                cs = 1
                            raw_rs = attrs.get("rowspan")
                            cell_sub = cell.get("children") or ()
                            has_content = bool(_concat_node_text(cell_sub).strip()) or any(
                                isinstance(c, dict) for c in cell_sub
                            )
                            if str(raw_rs).strip() == "0" and not has_content:
                                owner_info = col_owner.get(col)
                                if owner_info is not None and owner_info[1] == cs:
                                    owner = owner_info[0]
                                    o_attrs = owner.setdefault("attrs", {})
                                    try:
                                        cur_rs = max(1, int(o_attrs.get("rowspan", 1)))
                                    except (ValueError, TypeError):
                                        cur_rs = 1
                                    o_attrs["rowspan"] = str(cur_rs + 1)
                                    col += cs
                                    continue
                                attrs.pop("rowspan", None)
                                if not attrs and "attrs" in cell:
                                    cell.pop("attrs", None)
                                orig_rs = 1
                            else:
                                try:
                                    orig_rs = max(1, int(raw_rs if raw_rs is not None else 1))
                                except (ValueError, TypeError):
                                    orig_rs = 1
                            for dc in range(cs):
                                col_owner[col + dc] = (cell, cs)
                                if orig_rs > 1:
                                    next_rs[col + dc] = orig_rs - 1
                            kept_children.append(cell)
                            col += cs
                        tr["children"] = kept_children
                        active_rs = next_rs
            else:
                _walk(sub)

    _walk(children)


async def _consume_crop_html(
    page_index: int,
    page: dict,
    iterator,
    ratios: tuple[float, float],
    offset: int,
    special_ids: frozenset,
    on_shape=None,
):
    """Consume one vLLM output iterator, parsing HTML into shapes + structure."""
    parser = HtmlStreamJsonParser(ratios, offset)
    file_logprob = 0.0
    file_length = 0
    char_logprob = 0.0
    char_ppl_count = 0.0
    started = perf_counter()
    first_html_s = None
    finish_reason = None
    last_result = None
    collected = [] if on_shape is None else None

    async def emit(item):
        nonlocal char_logprob, char_ppl_count
        shape, node, c_sum, c_cnt = item
        char_logprob += c_sum
        char_ppl_count += c_cnt
        if on_shape is not None:
            await on_shape(shape, node)
        else:
            collected.append((shape, node))

    try:
        async with aclosing(iterator) as stream:
            async for result in stream:
                last_result = result
                output, = result.outputs
                selected = [
                    (token, probs[token])
                    for token, probs in zip(output.token_ids, output.logprobs or (), strict=True)
                ]
                file_logprob += sum(prob.logprob for _, prob in selected)
                file_length += len(selected)
                if output.text and first_html_s is None:
                    first_html_s = perf_counter() - started
                for text, logprob, weight in token_text_spans(output.text, selected, special_ids):
                    for item in parser.push_span(text, logprob, weight):
                        await emit(item)
                if output.finish_reason is not None:
                    finish_reason = output.finish_reason

        for item in parser.finish():
            await emit(item)

        if last_result is not None and finish_reason is not None:
            timing = _fragment_timing(last_result, first_html_s, perf_counter() - started)
            _log_fragment_timing(page_index, last_result, finish_reason, timing)
    except Exception:
        logger.exception("HTML-to-JSON conversion failed for page %d", page_index)
        finish_reason = "error"

    _collapse_rowspan_continuations_in_structure(parser.root_children)
    page_struct = {"pageIndex": page_index, **page, "children": parser.root_children}
    if finish_reason is not None:
        page_struct["finishReason"] = finish_reason
    return collected, page_struct, file_logprob, file_length, char_logprob, char_ppl_count


async def collect_html_as_json(
    metadata: dict,
    pages: list[dict],
    crops: list,
    outputs: list,
    special_ids: frozenset,
) -> dict:
    """Run all crops concurrently and assemble legacy JSON + structure metadata."""
    results = await asyncio.gather(
        *[
            _consume_crop_html(i, page, iterator, ratios, offset, special_ids)
            for i, (page, iterator, (_, ratios, offset)) in enumerate(
                zip(pages, outputs, crops, strict=True)
            )
        ]
    )

    all_shapes = []
    page_structures = []
    total_file_lp = 0.0
    total_file_len = 0
    total_char_lp = 0.0
    total_char_cnt = 0.0

    for collected, page_struct, f_lp, f_len, c_lp, c_cnt in results:
        for shape, node in collected:
            node["shapeIndex"] = len(all_shapes)
            all_shapes.append(shape)
        page_structures.append(page_struct)
        total_file_lp += f_lp
        total_file_len += f_len
        total_char_lp += c_lp
        total_char_cnt += c_cnt

    metrics = {
        "file_perplexity": math.exp(-total_file_lp / total_file_len) if total_file_len > 0 else 0,
        "char_perplexity": math.exp(-total_char_lp / total_char_cnt) if total_char_cnt > 0 else 0,
    }
    return {
        **metadata,
        "metrics": metrics,
        "shapes": all_shapes,
        "structure": {"version": 1, "pages": page_structures},
    }


async def stream_html_as_json(
    metadata: dict,
    pages: list[dict],
    crops: list,
    outputs: list,
    special_ids: frozenset,
):
    """Stream HTML generation deltas as legacy NDJSON shapes + final structure metadata."""
    def encode(obj) -> bytes:
        return (json.dumps(obj, ensure_ascii=False) + "\n").encode("utf-8")

    yield encode({"metadata": metadata})

    queue: asyncio.Queue = asyncio.Queue(maxsize=128)
    page_structures = [None] * len(pages)

    async def on_shape(shape, node):
        await queue.put(("shape", shape, node))

    async def process_crop(page_index: int, page: dict, iterator, ratios, offset):
        _, page_struct, f_lp, f_len, c_lp, c_cnt = await _consume_crop_html(
            page_index, page, iterator, ratios, offset, special_ids, on_shape=on_shape,
        )
        page_structures[page_index] = page_struct
        await queue.put(("done", page_index, f_lp, f_len, c_lp, c_cnt))

    tasks = [
        asyncio.create_task(process_crop(i, page, iterator, ratios, offset))
        for i, (page, iterator, (_, ratios, offset)) in enumerate(
            zip(pages, outputs, crops, strict=True)
        )
    ]
    next_shape_index = 0
    total_file_lp = 0.0
    total_file_len = 0
    total_char_lp = 0.0
    total_char_cnt = 0.0
    remaining = len(tasks)

    try:
        while remaining:
            item = await queue.get()
            if item[0] == "shape":
                _, shape, node = item
                node["shapeIndex"] = next_shape_index
                next_shape_index += 1
                yield encode(shape)
            else:
                _, _, f_lp, f_len, c_lp, c_cnt = item
                total_file_lp += f_lp
                total_file_len += f_len
                total_char_lp += c_lp
                total_char_cnt += c_cnt
                remaining -= 1

        final_metrics = {
            "file_perplexity": math.exp(-total_file_lp / total_file_len) if total_file_len > 0 else 0,
            "char_perplexity": math.exp(-total_char_lp / total_char_cnt) if total_char_cnt > 0 else 0,
        }
        structure = {"version": 1, "pages": page_structures}
        yield encode({"metadata": {"metrics": final_metrics, "structure": structure}})
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
