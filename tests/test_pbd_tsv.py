import asyncio
import json
import logging
from pathlib import Path
import sys
from types import SimpleNamespace


def test_pbd_tsv_uses_box_prompt_without_regex(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "src"))
    from inference.engine import HTREngine
    from templates.tasks.HTR import QWEN35_PBD_USER

    def render_inputs(image, tokenizer, prompt, system, **options):
        assert prompt.startswith("[FORMAT:tsv_box]")
        assert options["patch_size"] == 32 and options["max_patches"] == 800
        return [({}, (1, 1), 0)]

    def regex(**kwargs):
        raise AssertionError("PBD must not use the AR regex")

    monkeypatch.setitem(sys.modules, "processing.preprocessing", SimpleNamespace(get_inputs=render_inputs))
    monkeypatch.setitem(sys.modules, "vllm.sampling_params", SimpleNamespace(
        RequestOutputKind=SimpleNamespace(DELTA="delta"), SamplingParams=lambda **kw: kw,
        StructuredOutputsParams=regex,
    ))
    monkeypatch.setitem(sys.modules, "vllm.utils", SimpleNamespace(random_uuid=lambda: "test"))

    async def generate(inputs, params, request_id):
        assert params["structured_outputs"] is None
        yield SimpleNamespace(outputs=[SimpleNamespace(text="", token_ids=[], logprobs=[])])
        text = "œuvre\t10\t20\t30\t40\t0\n"
        yield SimpleNamespace(outputs=[SimpleNamespace(
            text=text, token_ids=[1, 248049],
            logprobs=[{1: SimpleNamespace(decoded_token="œuvre", logprob=-0.2)},
                      {248049: SimpleNamespace(decoded_token="<|box_start|>", logprob=-0.1)}],
        )])

    async def connected():
        return False

    htr = HTREngine.__new__(HTREngine)
    htr.logger = logging.getLogger("test")
    htr.is_pbd = True
    htr.enable_thinking = False
    htr.image_settings = {"patch_size": 32, "max_patches": 800}
    htr.tsv_prompt = QWEN35_PBD_USER
    htr.engine = SimpleNamespace(
        generate=generate, get_tokenizer=lambda: SimpleNamespace(all_special_ids=[248049]),
    )
    response = asyncio.run(htr(
        SimpleNamespace(is_disconnected=connected), b"image", "", {},
        {"max_tokens": 100, "logprobs": 1},
    ))
    assert json.loads(response.body)["shapes"][0]["label"] == "œuvre"
