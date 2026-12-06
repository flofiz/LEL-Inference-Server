"""Resize settings; defaults also cover direct callers outside Ray Serve."""

DEFAULTS = {"qwen25": (28, 1280), "qwen35": (32, 3072)}


def image_settings(qwen_version, *, patch_size=None, max_patches=None):
    try:
        default_patch_size, default_max_patches = DEFAULTS[qwen_version]
    except KeyError as exc:
        raise ValueError(f"Unsupported Qwen image format: {qwen_version}") from exc
    patch_size = default_patch_size if patch_size is None else patch_size
    max_patches = default_max_patches if max_patches is None else max_patches
    if type(patch_size) is not int or patch_size < 2 or patch_size % 2:
        raise ValueError("patch_size must be a positive even integer (vision merge factor 2)")
    if type(max_patches) is not int or max_patches < 1:
        raise ValueError("max_patches must be a positive integer")
    return {"patch_size": patch_size, "max_patches": max_patches}
