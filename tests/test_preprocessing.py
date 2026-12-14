from io import BytesIO
from pathlib import Path

from PIL import Image
import pytest


@pytest.fixture
def preprocessing(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "src"))
    from processing import preprocessing

    return preprocessing


@pytest.mark.parametrize(("version", "step", "limit"), [
    ("qwen25", 28, 1280),
    ("qwen35", 32, 3072),
])
def test_default_resize_and_coordinate_ratios(preprocessing, version, step, limit):
    original = Image.new("RGB", (1000, 3000))
    image, ratios = preprocessing.reshape_image(original, version)
    width, height = image.size
    assert width % step == height % step == 0
    assert 0 < width * height <= limit * step**2
    assert ratios == ((width / 1000, height / 3000) if version == "qwen25" else (1, 1000 / 3000))


def test_get_inputs_preserves_budget_per_crop(preprocessing):
    class Tokenizer:
        def apply_chat_template(self, messages, **options):
            assert messages[1]["content"][0]["type"] == "image"
            return "prompt"

    image = BytesIO()
    Image.new("RGB", (320, 160), color=(212, 180, 120)).save(image, format="PNG")
    results = list(preprocessing.get_inputs(
        image.getvalue(), Tokenizer(), "prompt", "system", "qwen35",
        patch_size=64, max_patches=4,
    ))
    assert [offset for _, _, offset in results] == [0, 155]
    for inputs, _, _ in results:
        crop = inputs["multi_modal_data"]["image"][0]
        assert crop.size == (128, 64)
        # No lossy JPEG encode/decode round-trip in get_inputs.
        assert crop.getpixel((0, 0)) == (212, 180, 120)


def test_resize_never_produces_empty_dimensions(preprocessing):
    image, _ = preprocessing.reshape_image(
        Image.new("RGB", (1, 1000)), "qwen35", max_patches=4,
    )
    assert image.size == (32, 128)


def test_get_inputs_async_parallelizes_double_page_crops(preprocessing, monkeypatch):
    import asyncio
    import threading

    class Tokenizer:
        def __init__(self):
            self.calls = 0

        def apply_chat_template(self, messages, **options):
            self.calls += 1
            assert messages[1]["content"][0]["type"] == "image"
            return "prompt"

    image = BytesIO()
    Image.new("RGB", (320, 160), color=(200, 175, 130)).save(image, format="PNG")
    barrier = threading.Barrier(2, timeout=2.0)
    real_reshape = preprocessing.reshape_image

    def parallel_reshape(crop, *args, **kwargs):
        # Blocks unless both halves of the double page run on distinct worker threads.
        barrier.wait()
        return real_reshape(crop, *args, **kwargs)

    monkeypatch.setattr(preprocessing, "reshape_image", parallel_reshape)
    tokenizer = Tokenizer()
    results = asyncio.run(preprocessing.get_inputs_async(
        image.getvalue(), tokenizer, "prompt", "system", "qwen35",
        patch_size=64, max_patches=4,
    ))
    assert tokenizer.calls == 1
    assert [offset for _, _, offset in results] == [0, 155]
    for inputs, _, _ in results:
        crop = inputs["multi_modal_data"]["image"][0]
        assert crop.size == (128, 64)
        assert crop.getpixel((0, 0)) == (200, 175, 130)


def test_get_inputs_and_size_async_decodes_image_once(preprocessing, monkeypatch):
    import asyncio

    decode_calls = 0
    orig_decode = preprocessing._decode_and_split_bytes_with_size

    def counted_decode(image_bytes):
        nonlocal decode_calls
        decode_calls += 1
        return orig_decode(image_bytes)

    monkeypatch.setattr(preprocessing, "_decode_and_split_bytes_with_size", counted_decode)

    class Tokenizer:
        def apply_chat_template(self, messages, **options):
            return "prompt"

    image = BytesIO()
    Image.new("RGB", (320, 160), color=(10, 20, 30)).save(image, format="PNG")
    crops, size = asyncio.run(preprocessing.get_inputs_and_size_async(
        image.getvalue(), Tokenizer(), "prompt", "system", "qwen35",
        patch_size=64, max_patches=4,
    ))
    assert decode_calls == 1
    assert size == (320, 160)
    assert [offset for _, _, offset in crops] == [0, 155]


def test_reshape_skips_resize_when_already_grid_aligned(preprocessing, monkeypatch):
    # 960 * 32 * 32 = 983040 min_pixels; 960x1024 = 983040 pixels and both dims % 32 == 0.
    original = Image.new("RGB", (960, 1024))

    def fail_resize(*args, **kwargs):
        raise AssertionError("Image.resize should not be called when already aligned")

    monkeypatch.setattr(original, "resize", fail_resize)
    image, ratios = preprocessing.reshape_image(original, "qwen35", patch_size=32, max_patches=3072)
    assert image is original
    assert ratios == (1000 / 960, 1000 / 1024)
