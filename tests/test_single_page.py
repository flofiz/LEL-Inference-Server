"""Tests for single-page (no landscape split) preprocessing and demo UI logic."""

import asyncio
from io import BytesIO
import json
from pathlib import Path
import shutil
import subprocess

from PIL import Image
import pytest

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
DEMO_HTML = Path(__file__).resolve().parents[1] / "demo-lettres-en-lumieres.html"


@pytest.fixture(autouse=True)
def _prepend_src(monkeypatch):
    monkeypatch.syspath_prepend(str(SRC_DIR))


def test_cut_image_and_get_inputs_respect_split_false():
    from processing import preprocessing

    class Tokenizer:
        def apply_chat_template(self, messages, **options):
            return "prompt"

    buf = BytesIO()
    Image.new("RGB", (640, 320), color=(212, 180, 120)).save(buf, format="PNG")
    raw = buf.getvalue()

    # Default split=True splits landscape images into 2 crops
    split_results = list(preprocessing.get_inputs(
        raw, Tokenizer(), "prompt", "system", "qwen35", patch_size=32, max_patches=3072,
    ))
    assert len(split_results) == 2

    # split=False keeps landscape image as a single crop at offset 0
    single_results = list(preprocessing.get_inputs(
        raw, Tokenizer(), "prompt", "system", "qwen35", patch_size=32, max_patches=3072, split=False,
    ))
    assert len(single_results) == 1
    assert single_results[0][2] == 0

    async_single = asyncio.run(preprocessing.get_inputs_async(
        raw, Tokenizer(), "prompt", "system", "qwen35", patch_size=32, max_patches=3072, split=False,
    ))
    assert len(async_single) == 1
    assert async_single[0][2] == 0


def test_demo_compute_target_size_single_page_uses_3k_budget_for_landscape():
    node = shutil.which("node")
    if not node:
        pytest.skip("node is not installed")

    html = DEMO_HTML.read_text(encoding="utf-8")
    assert 'id="single-page"' in html

    fn_start = html.index("function computeTargetSize(")
    fn_end = html.index("async function prepareUploadFileMainThread(")
    compute_fn = html[fn_start:fn_end]

    runner = f"""
const patchSize = 32;
const maxPatches = 3072;
const qwen3kCropPixels = maxPatches * patchSize * patchSize;
{compute_fn}
const doubleRes = computeTargetSize(4362, 3070, false);
const singleRes = computeTargetSize(4362, 3070, true);
console.log(JSON.stringify({{doubleRes, singleRes}}));
"""
    proc = subprocess.run([node, "-e", runner], capture_output=True, text=True, check=True)
    res = json.loads(proc.stdout)

    # Double page keeps ~6.1M px (for 2x3K crops)
    assert res["doubleRes"]["targetW"] * res["doubleRes"]["targetH"] > 5_000_000
    # Single page caps at 3K patches (3072 * 32 * 32 = 3,145,728 px)
    assert res["singleRes"]["needsResize"] is True
    assert res["singleRes"]["targetW"] * res["singleRes"]["targetH"] <= 3072 * 32 * 32
    assert res["singleRes"]["targetW"] % 32 == 0
    assert res["singleRes"]["targetH"] % 32 == 0
