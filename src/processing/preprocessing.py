import asyncio
import base64
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from math import sqrt
import os

import cv2
import numpy as np
from PIL import Image

from processing.image_config import image_settings

_PREPROCESS_WORKERS = min(32, max(8, (os.cpu_count() or 4) * 2))
_PREPROCESS_EXECUTOR = ThreadPoolExecutor(
    max_workers=_PREPROCESS_WORKERS,
    thread_name_prefix="htr-preprocess",
)


def crop_and_get_boxes(image, offset=0):
    try:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    except Exception:
        gray = image
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)
    if len(contours) == 0:
        return image, (0, 0)
    min_x = 10000000
    max_x = 0
    min_y = 10000000
    max_y = 0
    max_area = cv2.contourArea(contours[0])
    main_contour = [cnt for cnt in contours if cv2.contourArea(cnt) > max_area * 0.80]
    for cnt in main_contour:
        page_contour = cnt
        epsilon = 0.05 * cv2.arcLength(page_contour, True)
        page_contour = cv2.approxPolyDP(page_contour, epsilon, True)
        min_x = min(min(page_contour[:, :, 0].flatten()) + 15, min_x)
        max_x = max(max(page_contour[:, :, 0].flatten()) - 15, max_x)
        min_y = min(min(page_contour[:, :, 1].flatten()) + 15, min_y)
        max_y = max(max(page_contour[:, :, 1].flatten()) - 15, max_y)

    mask = np.zeros_like(gray)
    cv2.drawContours(mask, [page_contour], 0, 255, -1)
    image = image[min_y:max_y, min_x:max_x]
    return image, (min_y, min_x)


# Reshape gere a la fois le reshape de l'image mais aussi les ratios
# pour passer de la sortie qwen a la taille d'origine
def reshape_image(image, qwen_version="qwen25", *, patch_size=None, max_patches=None):
    img_width, img_height = image.size
    settings = image_settings(qwen_version, patch_size=patch_size, max_patches=max_patches)
    patch_size, max_patches = settings["patch_size"], settings["max_patches"]
    max_pixels = max_patches * patch_size**2
    min_pixels = min(960, max_patches) * patch_size**2
    if img_width * img_height < min_pixels:
        ratio = min_pixels / (img_width * img_height)
    elif img_width * img_height > max_pixels:
        ratio = max_pixels / (img_width * img_height)
    else:
        ratio = 1.0
    grid_w, grid_h = (max(1, int(dim * sqrt(ratio) / patch_size)) for dim in image.size)
    if grid_w * grid_h > max_patches:
        if grid_w >= grid_h:
            grid_w = max_patches // grid_h
        else:
            grid_h = max_patches // grid_w
    new_size = grid_w * patch_size, grid_h * patch_size
    if new_size != image.size:
        image = image.resize(new_size, Image.LANCZOS)
    new_img_width, new_img_height = image.size
    if qwen_version == "qwen25":
        ratios = (new_img_width / img_width, new_img_height / img_height)
    elif qwen_version == "qwen35":
        ratios = (1000 / img_width, 1000 / img_height)
    return image, ratios


def cut_image(image, split=True):
    width, height = image.size
    if split and width > height:
        milieu = width / 2
        split_left = int(milieu * 1.05)
        split_right = int(milieu * 0.95)
        # C-level PIL crops avoid copying the entire full-res RGB buffer into NumPy.
        g_image = image.crop((0, 0, split_left, height))
        d_image = image.crop((split_right, 0, width, height))
        return [g_image, d_image], [0, split_right]
    return [image], [0]


def render_chat_prompt(tokenizer, PROMPT, SYSTEM, qwen_version="qwen25", enable_thinking=False):
    messages = [
        {
            "role": "system",
            "content": [{"type": "text", "text": SYSTEM}],
        },
        {
            "role": "user",
            "content": [
                {"type": "image", "image": "placeholder"},
                {"type": "text", "text": PROMPT},
            ],
        },
    ]
    template_options = {"enable_thinking": enable_thinking} if qwen_version == "qwen35" else {}
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        **template_options,
    )


def _decode_and_split_bytes_with_size(image_bytes, split=True):
    with Image.open(BytesIO(image_bytes)) as opened:
        rgb_image = opened.convert("RGB")
    crops, offsets = cut_image(rgb_image, split=split)
    return crops, offsets, rgb_image.size


def _decode_and_split_bytes(image_bytes, split=True):
    crops, offsets, _ = _decode_and_split_bytes_with_size(image_bytes, split=split)
    return crops, offsets


def _iter_resized_crops(image, qwen_version="qwen25", *, patch_size=None, max_patches=None, split=True):
    image = image.convert("RGB")
    images, offsets = cut_image(image, split=split)
    for crop, offset in zip(images, offsets):
        resized, ratios = reshape_image(
            crop, qwen_version, patch_size=patch_size, max_patches=max_patches
        )
        yield resized, ratios, offset


def prepare_image(image, qwen_version="qwen25", *, patch_size=None, max_patches=None, split=True):
    for crop, ratios, offset in _iter_resized_crops(
        image, qwen_version, patch_size=patch_size, max_patches=max_patches, split=split
    ):
        buffered = BytesIO()
        crop.save(buffered, format="JPEG")
        img_str = base64.b64encode(buffered.getvalue()).decode("utf-8")
        yield img_str, ratios, offset


def _build_engine_dict(crop, text_prompt):
    # vLLM expects the raw RGB PIL image matching the single <|image_pad|> placeholder.
    return {
        "prompt": text_prompt,
        "multi_modal_data": {
            "image": [crop],
        },
    }


def get_inputs(
    image,
    tokenizer,
    PROMPT,
    SYSTEM,
    qwen_version="qwen25",
    *,
    enable_thinking=False,
    patch_size=None,
    max_patches=None,
    text_prompt=None,
    split=True,
):
    pil_image = Image.open(BytesIO(image))
    settings = image_settings(qwen_version, patch_size=patch_size, max_patches=max_patches)
    rendered_prompt = text_prompt or render_chat_prompt(
        tokenizer, PROMPT, SYSTEM, qwen_version=qwen_version, enable_thinking=enable_thinking
    )
    for crop, ratios, offset in _iter_resized_crops(pil_image, qwen_version, split=split, **settings):
        yield _build_engine_dict(crop, rendered_prompt), ratios, offset


async def get_inputs_and_size_async(
    image,
    tokenizer,
    PROMPT,
    SYSTEM,
    qwen_version="qwen25",
    *,
    enable_thinking=False,
    patch_size=None,
    max_patches=None,
    text_prompt=None,
    split=True,
):
    """Decode once, extract `(width, height)`, and resize all page crops concurrently."""
    settings = image_settings(qwen_version, patch_size=patch_size, max_patches=max_patches)
    loop = asyncio.get_running_loop()
    raw_crops, offsets, image_size = await (
        loop.run_in_executor(_PREPROCESS_EXECUTOR, _decode_and_split_bytes_with_size, image)
        if split
        else loop.run_in_executor(
            _PREPROCESS_EXECUTOR, lambda: _decode_and_split_bytes_with_size(image, split=False)
        )
    )
    rendered_prompt = text_prompt
    if rendered_prompt is None:
        rendered_prompt = await loop.run_in_executor(
            _PREPROCESS_EXECUTOR,
            lambda: render_chat_prompt(
                tokenizer, PROMPT, SYSTEM,
                qwen_version=qwen_version, enable_thinking=enable_thinking,
            ),
        )
    resized = await asyncio.gather(
        *(
            loop.run_in_executor(
                _PREPROCESS_EXECUTOR,
                lambda c=crop: reshape_image(c, qwen_version, **settings),
            )
            for crop in raw_crops
        )
    )
    crops = [
        (_build_engine_dict(crop, rendered_prompt), ratios, offset)
        for (crop, ratios), offset in zip(resized, offsets, strict=True)
    ]
    return crops, image_size


async def get_inputs_async(
    image,
    tokenizer,
    PROMPT,
    SYSTEM,
    qwen_version="qwen25",
    *,
    enable_thinking=False,
    patch_size=None,
    max_patches=None,
    text_prompt=None,
    split=True,
):
    """Decode once and resize all page crops concurrently across the preprocess thread pool."""
    crops, _ = await get_inputs_and_size_async(
        image, tokenizer, PROMPT, SYSTEM,
        qwen_version=qwen_version, enable_thinking=enable_thinking,
        patch_size=patch_size, max_patches=max_patches, text_prompt=text_prompt, split=split,
    )
    return crops
