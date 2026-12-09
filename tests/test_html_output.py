"""Tests for the HTML transcription path without a GPU or Ray Serve."""

import asyncio
import json
from itertools import cycle
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
from starlette.exceptions import HTTPException


@pytest.fixture
def html_output(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "src"))
    from processing import html_output

    return html_output


@pytest.mark.parametrize(
    ("text", "fragment"),
    [
        ('```html\n<p><span coord="1,2,3,4,0">Un  texte</span></p>\n```',
         '<p><span coord="1,2,3,4,0">Un  texte</span></p>'),
        (' ```HTML\r\n<table><td rowspan="2"></td></table>\r\n```\r\n',
         '<table><td rowspan="2"></td></table>'),
        ("```html\n<p>Fragment tronqué", "<p>Fragment tronqué"),
        ("<p>Texte ``` conservé</p>", "<p>Texte ``` conservé</p>"),
    ],
)
def test_unwrap_html_only_removes_outer_fences(html_output, text, fragment):
    assert html_output.unwrap_html_fragment(text) == fragment


@pytest.mark.parametrize("pbd", [False, True])
def test_html_transcription_preserves_crop_order_and_budget(html_output, monkeypatch, pbd):
    from inference.engine import HTREngine
    from templates.tasks.HTML import HTML_PBD_PROMPT, HTML_PROMPT

    expected_prompt = HTML_PBD_PROMPT if pbd else HTML_PROMPT

    def get_inputs(contents, tokenizer, prompt, system, **options):
        assert contents == b"image"
        assert prompt == expected_prompt
        assert options == {
            "qwen_version": "qwen35", "enable_thinking": False,
            "patch_size": 32, "max_patches": 800,
        }
        yield {"side": "left"}, (1000 / 600, 1000 / 900), 0
        yield {"side": "right"}, (1000 / 620, 1000 / 900), 550

    ids = cycle(("left-id", "right-id"))
    monkeypatch.setitem(sys.modules, "processing.preprocessing", SimpleNamespace(get_inputs=get_inputs))
    monkeypatch.setitem(sys.modules, "vllm.sampling_params", SimpleNamespace(
        RequestOutputKind=SimpleNamespace(FINAL_ONLY="final", DELTA="delta"),
        SamplingParams=lambda **kwargs: kwargs,
    ))
    monkeypatch.setitem(sys.modules, "vllm.utils", SimpleNamespace(random_uuid=lambda: next(ids)))
    completed = []

    async def generate(inputs, params, request_id):
        assert params == {"temperature": 0.0, "max_tokens": 16_384, "output_kind": "final"}
        side = inputs["side"]
        assert request_id == side + "-id"
        if side == "left":
            await asyncio.sleep(0)
        completed.append(side)
        yield SimpleNamespace(outputs=[SimpleNamespace(
            text=f'```html\n<p id="{side}">Écrit</p>\n```',
            finish_reason="length" if side == "right" else "stop",
        )])

    async def read_image(request):
        return b"image", {"imageWidth": 1170, "imageHeight": 900, "model": "qwen"}

    htr = HTREngine.__new__(HTREngine)
    htr.enable_thinking = False
    htr.image_settings = {"patch_size": 32, "max_patches": 800}
    htr.html_prompt = expected_prompt
    htr._read_image = read_image
    config = SimpleNamespace(max_model_len=html_output.HTML_CONTEXT_LENGTH)
    htr.engine = SimpleNamespace(
        vllm_config=SimpleNamespace(model_config=config),
        get_tokenizer=lambda: None,
        generate=generate,
    )

    response = asyncio.run(htr.transcribe_html(None))
    assert completed == ["right", "left"]
    assert response.media_type == "application/json"
    assert json.loads(response.body) == {
        "imageWidth": 1170,
        "imageHeight": 900,
        "model": "qwen",
        "pages": [
            {"html": '<p id="left">Écrit</p>', "offsetX": 0, "width": 600, "height": 900, "finishReason": "stop"},
            {"html": '<p id="right">Écrit</p>', "offsetX": 550, "width": 620, "height": 900, "finishReason": "length"},
        ],
    }
    stream = asyncio.run(htr.transcribe_html(None, stream=True))
    assert stream.headers["server-timing"].startswith("htr_preprocess;dur=")
    assert stream.headers["x-htr-fragment-ids"] == "left-id, right-id"
    config.max_model_len = 8192
    with pytest.raises(HTTPException) as error:
        asyncio.run(htr.transcribe_html(None))
    assert error.value.status_code == 503


def test_html_stream_keeps_each_crops_deltas_ordered(html_output, caplog):
    caplog.set_level("INFO", logger="ray.serve")

    async def run():
        right_ready = asyncio.Event()

        def result(text, reason=None):
            return SimpleNamespace(
                outputs=[SimpleNamespace(text=text, finish_reason=reason)],
                request_id="test-fragment", prompt_token_ids=[1, 2, 3],
                metrics=SimpleNamespace(
                    queued_ts=10.0, scheduled_ts=12.0, first_token_ts=15.0, last_token_ts=19.0,
                    first_token_latency=5.5, num_generation_tokens=24, num_preemptions=1,
                ),
            )

        async def left():
            yield result("<table>")
            await right_ready.wait()
            yield result("</table>", "stop")

        async def right():
            yield result("<p>Droite</p>", "length")
            right_ready.set()

        pages = [{"offsetX": 0}, {"offsetX": 100}]
        return [json.loads(line) async for line in html_output.stream_html_fragments(
            {"imageWidth": 200}, pages, [left(), right()], diagnostics=True,
        )]

    events = asyncio.run(run())
    assert events[0]["pages"] == [{"pageIndex": 0, "offsetX": 0}, {"pageIndex": 1, "offsetX": 100}]
    deltas = [(event["pageIndex"], event["html"]) for event in events if event["type"] == "delta"]
    assert deltas == [(0, "<table>"), (1, "<p>Droite</p>"), (0, "</table>")]
    assert {event["pageIndex"]: event["finishReason"] for event in events if event["type"] == "done"} == {
        0: "stop", 1: "length",
    }
    assert events[-1] == {"type": "complete"}
    assert all(event["timing"]["prefill_s"] == 3.0 for event in events if event["type"] == "done")
    timings = [r.getMessage() for r in caplog.records if r.getMessage().startswith("HTR_HTML_TIMING ")]
    assert len(timings) == 2
    for timing in timings:
        assert "request_id=test-fragment" in timing
        assert "prompt_tokens=3 generated_tokens=24 preemptions=1" in timing
        assert "queue_s=2.000 prefill_s=3.000 decode_s=4.000 engine_ttft_s=5.500" in timing
        assert "first_html_s=n/a" not in timing


def test_closing_html_stream_cancels_active_generation(html_output):
    async def run():
        closed = asyncio.Event()

        async def output():
            try:
                yield SimpleNamespace(outputs=[SimpleNamespace(text="<table>", finish_reason=None)])
                await asyncio.Future()
            finally:
                closed.set()

        stream = html_output.stream_html_fragments({}, [{}], [output()])
        await anext(stream)  # metadata
        await anext(stream)  # first delta
        await stream.aclose()
        assert closed.is_set()

    asyncio.run(run())


def test_benchmark_diagnostics_requires_enabled_local_request(html_output):
    from inference.engine import HTREngine

    htr = HTREngine.__new__(HTREngine)
    request = SimpleNamespace(
        headers={"x-htr-benchmark": "1"},
        client=SimpleNamespace(host="127.0.0.1"),
        url=SimpleNamespace(hostname="127.0.0.1"),
    )
    assert not htr.benchmark_requested(request)
    htr.benchmark_diagnostics = True
    assert htr.benchmark_requested(request)
    request.url.hostname = "lel.cotedor.fr"
    assert not htr.benchmark_requested(request)
    request.url.hostname = "127.0.0.1"
    request.client.host = "192.0.2.1"
    assert not htr.benchmark_requested(request)


def test_html_transcription_avoids_double_decode_on_real_upload_path(html_output, monkeypatch, caplog):
    from io import BytesIO
    from PIL import Image
    from inference.engine import HTREngine
    from processing import preprocessing
    from templates.tasks.HTML import HTML_PBD_PROMPT

    caplog.set_level("INFO", logger="ray.serve")
    pil_open_calls = 0
    orig_open = Image.open

    def counted_open(*args, **kwargs):
        nonlocal pil_open_calls
        pil_open_calls += 1
        return orig_open(*args, **kwargs)

    monkeypatch.setattr(preprocessing.Image, "open", counted_open)
    monkeypatch.setitem(sys.modules, "vllm.sampling_params", SimpleNamespace(
        RequestOutputKind=SimpleNamespace(FINAL_ONLY="final", DELTA="delta"),
        SamplingParams=lambda **kwargs: kwargs,
    ))
    ids = cycle(("left-id", "right-id"))
    monkeypatch.setitem(sys.modules, "vllm.utils", SimpleNamespace(random_uuid=lambda: next(ids)))

    buf = BytesIO()
    Image.new("RGB", (320, 160), color=(210, 210, 210)).save(buf, format="PNG")
    payload = buf.getvalue()

    class FakeUpload:
        filename = "double.png"

        async def read(self):
            return payload

    class FakeRequest:
        headers = {}
        client = None
        url = SimpleNamespace(hostname="localhost")

        async def form(self):
            return {"image": FakeUpload()}

    class FakeTokenizer:
        def apply_chat_template(self, messages, **options):
            return "prompt"

    async def generate(inputs, params, request_id):
        yield SimpleNamespace(outputs=[SimpleNamespace(text="<p>OK</p>", finish_reason="stop")])

    htr = HTREngine.__new__(HTREngine)
    htr.name = "qwen"
    htr.logger = html_output.logger
    htr.enable_thinking = False
    htr.is_pbd = True
    htr.image_settings = {"patch_size": 32, "max_patches": 3072}
    htr.html_prompt = HTML_PBD_PROMPT
    htr.engine = SimpleNamespace(
        vllm_config=SimpleNamespace(model_config=SimpleNamespace(max_model_len=html_output.HTML_CONTEXT_LENGTH)),
        get_tokenizer=lambda: FakeTokenizer(),
        generate=generate,
    )

    response = asyncio.run(htr.transcribe_html(FakeRequest(), stream=True))
    assert pil_open_calls == 1
    assert "htr_preprocess;dur=" in response.headers["server-timing"]
    assert "htr_read;dur=" in response.headers["server-timing"]
    assert any("HTR_HTML_PREPROCESS " in r.getMessage() for r in caplog.records)
