"""Tests for HTML-to-JSON conversion, structure metadata, and HTML reconstruction."""

import asyncio
import json
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace

import pytest

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
RECONSTRUCT_HTML = Path(__file__).resolve().parents[1] / "reconstruct-lettres-en-lumieres.html"


@pytest.fixture(autouse=True)
def _prepend_src(monkeypatch):
    monkeypatch.syspath_prepend(str(SRC_DIR))


def _token_probs(text: str, logprob: float = -0.1):
    """Create fake token_ids and logprobs for a chunk of text."""
    token_ids = []
    logprobs = []
    for idx, ch in enumerate(text):
        tid = 1000 + idx
        token_ids.append(tid)
        logprobs.append({tid: SimpleNamespace(decoded_token=ch, logprob=logprob)})
    return token_ids, logprobs


def test_incremental_parser_emits_shapes_and_builds_structure():
    from processing.html_json import HtmlStreamJsonParser, reconstruct_html_fragment

    html = (
        '```html\n'
        '<p><span coord="100,200,500,240,0">Bonjour &amp; bienvenue</span></p>'
        '<table><tbody><tr><td colspan="2"><span coord="100,300,400,340,0">'
        'Total <del>42</del> 43</span></td></tr></tbody></table>'
        '<script>alert(1)</script>'
        '<aside><span coord="50,400,200,430,0">Note</span></aside>'
        '\n```'
    )
    parser = HtmlStreamJsonParser(ratios=(1000 / 800, 1000 / 1000), offset_x=100)
    emitted = []
    for i in range(0, len(html), 5):
        chunk = html[i:i + 5]
        emitted.extend(parser.push_span(chunk, -0.1 * len(chunk), float(len(chunk))))
    emitted.extend(parser.finish())

    assert len(emitted) == 3
    shapes = []
    for idx, (shape, node, _, _) in enumerate(emitted):
        node["shapeIndex"] = idx
        shapes.append(shape)

    assert [s["label"] for s in shapes] == [
        "Bonjour & bienvenue",
        "Total 42 43",
        "Note",
    ]
    for s in shapes:
        assert len(s["points"]) == 4
        assert s["char_perplexity"] > 1.0
        assert s["line_perplexity"] > 1.0

    # Check first shape coordinates: x in [100..500] on 800px crop + offset 100 -> [180..500]
    xs0 = [p[0] for p in shapes[0]["points"]]
    ys0 = [p[1] for p in shapes[0]["points"]]
    assert min(xs0) == 180 and max(xs0) == 500
    assert min(ys0) == 200 and max(ys0) == 240

    page_struct = {"pageIndex": 0, "offsetX": 100, "width": 800, "height": 1000, "children": parser.root_children}
    reconstructed = reconstruct_html_fragment(page_struct, shapes)
    assert "<script>" not in reconstructed
    assert "alert(1)" not in reconstructed
    assert '<td colspan="2">' in reconstructed
    assert "<del>42</del>" in reconstructed
    assert "Bonjour &amp; bienvenue" in reconstructed
    assert '<aside><span coord="50,400,200,430,0">Note</span></aside>' in reconstructed

    # Editing shapes[0]["label"] should be reflected in reconstructed HTML
    shapes[0]["label"] = "Bonsoir & merci"
    edited = reconstruct_html_fragment(page_struct, shapes)
    assert "Bonsoir &amp; merci" in edited


def test_stream_and_collect_html_as_json_consistency():
    from processing.html_json import collect_html_as_json, reconstruct_html_fragment, stream_html_as_json

    crop0_html = '```html\n<p><span coord="10,20,300,50,0">Ligne gauche</span></p>\n```'
    crop1_html = '```html\n<p><span coord="20,30,400,60,0">Ligne droite</span></p>\n```'

    def make_outputs(chunk_size):
        async def gen(text, delay):
            for i in range(0, len(text), chunk_size):
                if delay:
                    await asyncio.sleep(0)
                piece = text[i:i + chunk_size]
                tids, lps = _token_probs(piece, -0.05)
                is_last = i + chunk_size >= len(text)
                yield SimpleNamespace(
                    outputs=[SimpleNamespace(
                        text=piece,
                        token_ids=tids,
                        logprobs=lps,
                        finish_reason="stop" if is_last else None,
                    )],
                    request_id="req",
                    prompt_token_ids=[1, 2],
                    metrics=None,
                )
        return [gen(crop0_html, True), gen(crop1_html, False)]

    metadata = {"imageWidth": 1200, "imageHeight": 900, "model": "qwen-test"}
    pages = [
        {"offsetX": 0, "width": 600, "height": 900},
        {"offsetX": 600, "width": 600, "height": 900},
    ]
    crops = [
        ({"side": "left"}, (1000 / 600, 1000 / 900), 0),
        ({"side": "right"}, (1000 / 600, 1000 / 900), 600),
    ]

    async def run():
        collected = await collect_html_as_json(metadata, pages, crops, make_outputs(100), frozenset())
        stream_lines = []
        async for raw in stream_html_as_json(metadata, pages, crops, make_outputs(7), frozenset()):
            stream_lines.append(json.loads(raw.decode("utf-8")))
        return collected, stream_lines

    collected, stream_lines = asyncio.run(run())

    assert collected["imageWidth"] == 1200
    assert collected["imageHeight"] == 900
    assert collected["model"] == "qwen-test"
    assert len(collected["shapes"]) == 2
    assert [s["label"] for s in collected["shapes"]] == ["Ligne gauche", "Ligne droite"]
    assert collected["structure"]["version"] == 1
    assert len(collected["structure"]["pages"]) == 2

    assert stream_lines[0] == {"metadata": metadata}
    stream_shapes = [item for item in stream_lines if "metadata" not in item]
    final_meta = stream_lines[-1]["metadata"]
    assert sorted(s["label"] for s in stream_shapes) == ["Ligne droite", "Ligne gauche"]
    assert "structure" in final_meta
    assert "metrics" in final_meta

    # Even if crop1 arrived before crop0 in stream, shapeIndex in structure must map to stream_shapes!
    stream_pages = final_meta["structure"]["pages"]
    assert "Ligne gauche" in reconstruct_html_fragment(stream_pages[0], stream_shapes)
    assert "Ligne droite" in reconstruct_html_fragment(stream_pages[1], stream_shapes)


def test_reconstruct_webpage_js_rebuilds_html_from_json_with_image_data():
    node = shutil.which("node")
    if not node:
        pytest.skip("node is not installed")

    html_src = RECONSTRUCT_HTML.read_text(encoding="utf-8")
    script_start = html_src.index("<script>") + len("<script>")
    script_end = html_src.rindex("// UI wiring")
    js_helpers = html_src[script_start:script_end]

    sample_json = {
        "imageWidth": 800,
        "imageHeight": 600,
        "imageData": "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=",
        "shapes": [
            {
                "label": "Ligne un",
                "points": [[80, 60], [400, 60], [400, 90], [80, 90]],
                "char_perplexity": 1.05,
                "line_perplexity": 1.08,
            }
        ],
        "structure": {
            "version": 1,
            "pages": [
                {
                    "pageIndex": 0,
                    "offsetX": 0,
                    "width": 800,
                    "height": 600,
                    "finishReason": "stop",
                    "children": [
                        {"tag": "p", "children": [{"tag": "span", "shapeIndex": 0}]}
                    ],
                }
            ],
        },
    }

    runner = f"""
{js_helpers}
const data = {json.dumps(sample_json)};
reconstructFromJson(data).then(res => {{
    console.log(JSON.stringify(res));
}}).catch(err => {{
    console.error(err);
    process.exit(1);
}});
"""
    proc = subprocess.run([node, "-e", runner], capture_output=True, text=True, check=True)
    result = json.loads(proc.stdout)
    assert result["hasStructure"] is True
    assert result["segmentCount"] == 1
    assert result["shapeCount"] == 1
    assert 'data:image/png;base64,' in result["viewerHtml"]
    assert 'data-segment="1-1"' in result["viewerHtml"]
    assert 'Ligne un' in result["viewerHtml"]
    assert '<p><span coord="100,100,500,150,0">Ligne un</span></p>' in result["rawHtml"]

    # Also verify flat points [x1, y1, x2, y2, ...] (e.g. after points.flat() on client)
    flat_json = json.loads(json.dumps(sample_json))
    flat_json["shapes"][0]["points"] = [80, 60, 400, 60, 400, 90, 80, 90]
    flat_runner = f"""
{js_helpers}
reconstructFromJson({json.dumps(flat_json)}).then(res => {{
    console.log(JSON.stringify(res));
}});
"""
    flat_proc = subprocess.run([node, "-e", flat_runner], capture_output=True, text=True, check=True)
    flat_result = json.loads(flat_proc.stdout)
    assert flat_result["segmentCount"] == 1
    assert 'data-segment="1-1"' in flat_result["viewerHtml"]
