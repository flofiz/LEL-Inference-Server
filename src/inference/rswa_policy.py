"""Fail-closed contract for the BF16 Qwen3.5 RSWA export."""

import json
import os
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path

TARGET = "Qwen3_5ForConditionalGeneration"
DRAFT = "Qwen3_5MTP"
PBD_TARGET = "PBDQwen35ForConditionalGeneration"
PBD_DRAFT = "PBDQwen35MTP"
BACKEND = "TRITON_ATTN"
MTP_SETTINGS = (0, 1, 2, 3)
REQUIRED_METADATA = {
    "allow_rswa": True,
    "version": 1,
    "policy": "causal_prefix_response_window",
    "native_vllm_autoload": False,
}


@dataclass(frozen=True)
class Policy:
    window: int | None
    metadata: dict
    box_position: str | None = None
    full_layers: tuple[int, ...] = ()

    @property
    def is_pbd(self):
        return self.box_position is not None


def with_window(policy, window):
    """Return policy with an overridden positive integer RSWA window."""
    if window is None:
        return policy
    if type(window) is not int or window < 1:
        raise ValueError("RSWA window must be a positive integer")
    return replace(policy, window=window)


def install_rswa_window_property(model_config_cls=None):
    """Allow hf_config/hf_text_config.rswa_window to override ModelConfig.rswa_window."""
    if model_config_cls is None:
        from vllm.config import ModelConfig as model_config_cls

    prop = getattr(model_config_cls, "rswa_window", None)
    if not isinstance(prop, property) or getattr(prop.fget, "_lel_rswa_override", False):
        return
    orig_fget = prop.fget

    def _rswa_window(self):
        for cfg in (getattr(self, "hf_text_config", None), getattr(self, "hf_config", None)):
            val = getattr(cfg, "rswa_window", None)
            if type(val) is int and val >= 1:
                return val
        return orig_fget(self)

    _rswa_window._lel_rswa_override = True
    model_config_cls.rswa_window = property(_rswa_window)


def apply_config_window(config, window):
    """Override rswa_window on loaded target and draft model configs."""
    models = [config.model_config]
    spec = getattr(config, "speculative_config", None)
    if spec is not None and getattr(spec, "draft_model_config", None) is not None:
        models.append(spec.draft_model_config)
    for model in models:
        for hf in (getattr(model, "hf_config", None), getattr(model, "hf_text_config", None)):
            if hf is not None:
                hf.rswa_window = window
        if not isinstance(getattr(type(model), "rswa_window", None), property):
            model.rswa_window = window


def architectures(is_pbd):
    return (PBD_TARGET, PBD_DRAFT) if is_pbd else (TARGET, DRAFT)


def _json_object(path):
    value = json.loads(path.read_bytes())
    if not isinstance(value, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return value


def _same_metadata(value, expected):
    # Unlike Python dict equality, this distinguishes bool, int and float.
    return json.dumps(value, sort_keys=True) == json.dumps(expected, sort_keys=True)


def discover(model):
    """Return None for ordinary checkpoints, never for an incomplete RSWA export."""
    directory = Path(model).resolve()
    config_path = directory / "config.json"
    manifest_path = directory / "rswa_training.json"
    pbd_path = directory / "pbd_config.json"
    has_manifest = manifest_path.exists() or manifest_path.is_symlink()
    has_pbd = pbd_path.exists() or pbd_path.is_symlink()
    if not config_path.is_file():
        if has_manifest or has_pbd:
            raise ValueError("RSWA checkpoint config.json missing")
        return None
    config = _json_object(config_path)
    text = config.get("text_config", {})
    if not isinstance(text, dict):
        raise ValueError("Checkpoint text_config must be an object")
    if "rswa_window" in config or "rswa_window" in text:
        raise ValueError("Checkpoint must not set an unnamespaced rswa_window")
    if (not has_manifest and not has_pbd and "rswa_training" not in config
            and "rswa_training" not in text and config.get("architectures") != [PBD_TARGET]):
        return None
    if has_pbd and not has_manifest and "rswa_training" not in config and "rswa_training" not in text:
        pbd = _json_object(pbd_path)
        if pbd.get("allow_rswa") is False:
            targets = ([TARGET], [PBD_TARGET])
            if config.get("model_type") != "qwen3_5" or config.get("architectures") not in targets:
                raise ValueError("RSWA requires native dense multimodal Qwen3.5")
            if type(text.get("mtp_num_hidden_layers")) is not int or text["mtp_num_hidden_layers"] != 1:
                raise ValueError("RSWA requires exactly one native MTP layer")
            if any(c.get("quantization_config") is not None for c in (config, text)):
                raise ValueError("This RSWA integration supports BF16 weights only")
            if (pbd.get("pbd_enabled") is not True or pbd.get("head_type") != "parallel_pbd"
                    or type(pbd.get("pbd_num_slots")) is not int or pbd["pbd_num_slots"] != 5
                    or pbd.get("pbd_box_position") != "post"):
                raise ValueError("PBD requires an enabled parallel_pbd export with five slots and box position post")
            if pbd.get("rswa_full_layers"):
                raise ValueError("Full-attention PBD cannot declare rswa_full_layers")
            if not (directory / "box_head_state.pt").is_file():
                raise ValueError("PBD checkpoint is missing box_head_state.pt")
            return Policy(None, {"allow_rswa": False}, box_position="post", full_layers=())
    if not manifest_path.is_file() or "rswa_training" not in config or "rswa_training" not in text:
        raise ValueError("Incomplete RSWA export: require manifest and root/text metadata")

    metadata = _json_object(manifest_path)
    metadata.pop("serving_requirement", None)
    for key, expected in REQUIRED_METADATA.items():
        if type(metadata.get(key)) is not type(expected) or metadata[key] != expected:
            raise ValueError(f"Invalid RSWA manifest field: {key}")
    window = metadata.get("rswa_window")
    if type(window) is not int or window < 1:
        raise ValueError("RSWA window must be a positive integer")
    if metadata.get("backend_train") not in ("flex", "sdpa_dense"):
        raise ValueError("Unknown RSWA training backend")
    required_keys = REQUIRED_METADATA.keys() | {"rswa_window", "backend_train"}
    allowed_keys = required_keys | {"rswa_full_layers"}
    if not (required_keys <= metadata.keys() <= allowed_keys):
        raise ValueError("Unknown RSWA manifest fields")
    raw_full = metadata.get("rswa_full_layers")
    if raw_full is not None:
        if (
            not isinstance(raw_full, list)
            or not raw_full
            or any(type(x) is not int or x < 0 for x in raw_full)
            or len(set(raw_full)) != len(raw_full)
        ):
            raise ValueError("RSWA rswa_full_layers must be a non-empty list of unique non-negative integers")
        full_layers = tuple(sorted(raw_full))
    else:
        full_layers = ()
    if any(not _same_metadata(c["rswa_training"], metadata) for c in (config, text)):
        raise ValueError("RSWA manifest differs from config root/text metadata")
    targets = ([TARGET], [PBD_TARGET]) if has_pbd else ([TARGET],)
    if config.get("model_type") != "qwen3_5" or config.get("architectures") not in targets:
        raise ValueError("RSWA requires native dense multimodal Qwen3.5")
    if type(text.get("mtp_num_hidden_layers")) is not int or text["mtp_num_hidden_layers"] != 1:
        raise ValueError("RSWA requires exactly one native MTP layer")
    if any(c.get("quantization_config") is not None for c in (config, text)):
        raise ValueError("This RSWA integration supports BF16 weights only")
    if not has_pbd:
        return Policy(window, metadata, full_layers=full_layers)
    pbd = _json_object(pbd_path)
    if (pbd.get("pbd_enabled") is not True or pbd.get("head_type") != "parallel_pbd"
            or type(pbd.get("pbd_num_slots")) is not int or pbd["pbd_num_slots"] != 5
            or pbd.get("pbd_box_position") != "post"):
        raise ValueError("PBD requires an enabled parallel_pbd export with five slots and box position post")
    if "rswa_window" in pbd and (type(pbd["rswa_window"]) is not int or pbd["rswa_window"] != window):
        raise ValueError("PBD and RSWA manifest windows differ")
    if "rswa_full_layers" in pbd:
        pbd_fl = pbd["rswa_full_layers"]
        if (
            not isinstance(pbd_fl, list)
            or any(type(x) is not int or x < 0 for x in pbd_fl)
            or tuple(sorted(set(pbd_fl))) != full_layers
        ):
            raise ValueError("PBD and RSWA manifest rswa_full_layers differ")
    if not (directory / "box_head_state.pt").is_file():
        raise ValueError("PBD checkpoint is missing box_head_state.pt")
    return Policy(window, metadata, box_position="post", full_layers=full_layers)


def hf_override(policy, config):
    model_type = config.model_type
    # vLLM probes the callable on a dummy config before parsing the checkpoint.
    if model_type == "dummy_qwen3_5" and config.architectures == [""]:
        return config
    expected = {"qwen3_5": TARGET, "qwen3_5_mtp": DRAFT}.get(model_type)
    if expected is None or config.architectures != [expected]:
        raise ValueError(f"Unexpected RSWA model type/architecture: {model_type}/{config.architectures}")
    for cfg in (config, config.text_config):
        if not _same_metadata(getattr(cfg, "rswa_training", None), policy.metadata):
            raise ValueError("Loaded HF config differs from RSWA manifest")
        cfg.rswa_window = policy.window
    return config


def pbd_hf_override(policy, config):
    if getattr(config, "model_type", None) == "dummy_qwen3_5" and getattr(config, "architectures", None) == [""]:
        return config
    if policy.window is not None:
        config.rswa_window = policy.window
        text_config = getattr(config, "text_config", None)
        if text_config is not None:
            text_config.rswa_window = policy.window
    else:
        text_config = getattr(config, "text_config", None)
    if getattr(policy, "full_layers", ()):
        full_list = list(policy.full_layers)
        config.rswa_full_layers = full_list
        if text_config is not None:
            text_config.rswa_full_layers = full_list
    return config


def engine_options(policy, kwargs, *, mtp_tokens=1, override_window=False):
    if type(mtp_tokens) is not int or mtp_tokens not in MTP_SETTINGS:
        raise ValueError("RSWA supports MTP K=0, 1, 2 or 3")
    kwargs = dict(kwargs)
    vision_graph = kwargs.pop("vision_cuda_graph", False)
    if type(vision_graph) is not bool or (vision_graph and not policy.is_pbd):
        raise ValueError("vision_cuda_graph must be a boolean and is only supported on PBD")
    default_vision_backend = "FLASH_ATTN" if policy.is_pbd else "TORCH_SDPA"
    vision_backend = kwargs.get("mm_encoder_attn_backend", default_vision_backend)
    if vision_backend != "TORCH_SDPA" and not (policy.is_pbd and vision_backend == "FLASH_ATTN"):
        raise ValueError("RSWA mm_encoder_attn_backend must be TORCH_SDPA or FLASH_ATTN (PBD only)")
    if vision_graph and vision_backend != "FLASH_ATTN":
        raise ValueError("PBD vision_cuda_graph requires mm_encoder_attn_backend=FLASH_ATTN")
    options = {
        "attention_config": {"backend": BACKEND},
        "speculative_config": {
            "method": "mtp", "num_speculative_tokens": mtp_tokens, "attention_backend": BACKEND,
        } if mtp_tokens else None,
        "enable_prefix_caching": False,
        "async_scheduling": False,
        "enforce_eager": not policy.is_pbd,
        "mm_encoder_attn_backend": vision_backend,
        "mm_processor_cache_gb": 0,
        "dtype": "bfloat16",
        "kv_cache_dtype": "auto",
        "mamba_ssm_cache_dtype": "float32",
        "tensor_parallel_size": 1,
        "pipeline_parallel_size": 1,
        "data_parallel_size": 1,
        "prefill_context_parallel_size": 1,
        "decode_context_parallel_size": 1,
        "distributed_executor_backend": "mp",
        "scheduler_cls": "inference.rswa_runtime.RSWAScheduler",
        "worker_extension_cls": "inference.rswa_runtime.RSWAWorkerExtension",
    }
    if "hf_overrides" in kwargs:
        raise ValueError("RSWA reserves hf_overrides")
    if policy.is_pbd:
        mm_workers = max(2, int(os.environ.get("VLLM_MM_WORKERS", "8") or "8"))
        options["renderer_num_workers"] = mm_workers
        limits = kwargs.pop("limit_mm_per_prompt", {"image": 1})
        options["limit_mm_per_prompt"] = {**limits, "video": 0}
        if vision_graph:
            options["compilation_config"] = {
                "mode": 0,  # CompilationMode.NONE
                "cudagraph_mode": "NONE",
                "compile_mm_encoder": False,
                "cudagraph_mm_encoder": True,
                "encoder_cudagraph_token_budgets": [2048, 4096, 8192],
                "encoder_cudagraph_max_vision_items_per_batch": 8,
            }
        else:
            options["compilation_config"] = {
                "mode": 0,  # CompilationMode.NONE
                "cudagraph_mode": "FULL_DECODE_ONLY",
                "compile_mm_encoder": False,
                "cudagraph_mm_encoder": False,
            }
    for key, value in options.items():
        if key in kwargs and kwargs[key] != value:
            raise ValueError(f"RSWA requires {key}={value!r}, got {kwargs[key]!r}")
    result = {**kwargs, **options}
    if not policy.is_pbd:
        result["hf_overrides"] = partial(hf_override, policy)
    elif override_window:
        result["hf_overrides"] = partial(pbd_hf_override, policy)
    return result


def assert_vision_config(config, *, is_pbd, expected_graph=None):
    model = config.model_config
    mm = model.multimodal_config
    backend = getattr(mm, "mm_encoder_attn_backend", None)
    backend = getattr(backend, "name", backend)
    allowed = ("TORCH_SDPA", "FLASH_ATTN") if is_pbd else ("TORCH_SDPA",)
    if backend not in allowed or mm.mm_processor_cache_gb != 0:
        raise RuntimeError("RSWA requires a supported vision backend and no multimodal processor cache")
    comp = config.compilation_config
    graph = comp.cudagraph_mm_encoder
    mode_name = getattr(comp.mode, "name", comp.mode)
    cg_name = getattr(comp.cudagraph_mode, "name", comp.cudagraph_mode)
    if expected_graph is not None and graph is not expected_graph:
        raise RuntimeError("Effective vision CUDA graph setting differs from the requested setting")
    if graph:
        if (
            not is_pbd or backend != "FLASH_ATTN" or model.enforce_eager
            or mode_name not in (0, "NONE")
            or cg_name != "NONE"
            or comp.compile_mm_encoder or mm.get_limit_per_prompt("video") != 0
        ):
            raise RuntimeError("RSWA requires PBD image-only CUDA graphs without torch.compile or decoder graphs")
    elif is_pbd:
        if not model.enforce_eager and (
            mode_name not in (0, "NONE")
            or cg_name != "FULL_DECODE_ONLY"
            or comp.compile_mm_encoder
        ):
            raise RuntimeError("PBD CUDA graphs require CompilationMode.NONE and CUDAGraphMode.FULL_DECODE_ONLY")
    elif not model.enforce_eager:
        raise RuntimeError("RSWA requires eager execution unless PBD decoder/vision CUDA graphs are enabled")
    return backend, graph


def assert_config(config, window, *, is_pbd=False):
    model = config.model_config
    spec = config.speculative_config
    target_arch, draft_arch = architectures(is_pbd)
    if window is None:
        if not is_pbd or model.architectures != [target_arch] or getattr(model, "rswa_window", None) is not None:
            raise RuntimeError("RSWA target architecture/window mismatch")
    elif (type(window) is not int or window < 1
            or model.architectures != [target_arch] or model.rswa_window != window):
        raise RuntimeError("RSWA target architecture/window mismatch")
    models = [model]
    backends = [config.attention_config.backend]
    if spec is not None:
        if (spec.method != "mtp" or spec.num_speculative_tokens not in (1, 2, 3)
                or spec.parallel_drafting or spec.use_multi_module_mtp()
                or spec.uses_dynamic_speculative_decoding() or spec.enable_adaptive_verification):
            raise RuntimeError("RSWA requires fixed native sequential MTP with 1 to 3 tokens")
        draft = spec.draft_model_config
        if window is None:
            if draft.architectures != [draft_arch] or getattr(draft, "rswa_window", None) is not None:
                raise RuntimeError("RSWA draft architecture/window mismatch")
        elif draft.architectures != [draft_arch] or draft.rswa_window != window:
            raise RuntimeError("RSWA draft architecture/window mismatch")
        if model.hf_text_config.mtp_num_hidden_layers != 1:
            raise RuntimeError("RSWA requires exactly one native MTP layer")
        models.append(draft)
        backends.append(spec.attention_backend)
    if is_pbd and any(
        getattr(m.hf_config, "pbd_enabled", False) is not True
        or getattr(m.hf_config, "pbd_box_position", None) != "post"
        or getattr(m.hf_config, "pbd_force_close_tag", False) is not True
        for m in models
    ):
        raise RuntimeError("Expected native PBD post activation and BPE-safe forced closing")
    if any(getattr(b, "name", b) != BACKEND for b in backends):
        raise RuntimeError("RSWA requires Triton attention")
    if any(str(m.dtype) != "torch.bfloat16" or m.quantization is not None for m in models):
        raise RuntimeError("RSWA supports only unquantized BF16 target and draft")
    p = config.parallel_config
    if (p.tensor_parallel_size, p.pipeline_parallel_size, p.data_parallel_size,
        p.prefill_context_parallel_size, p.decode_context_parallel_size) != (1, 1, 1, 1, 1):
        raise RuntimeError("RSWA only supports single-GPU inference")
    if p.distributed_executor_backend != "mp":
        raise RuntimeError("RSWA requires the local mp executor")
    if (config.scheduler_config.async_scheduling
            or config.cache_config.enable_prefix_caching
            or config.cache_config.cache_dtype not in ("auto", "bfloat16")
            or config.cache_config.mamba_ssm_cache_dtype != "float32"):
        raise RuntimeError("RSWA requires synchronous execution, BF16 KV, FP32 recurrent state and no prefix cache")
    assert_vision_config(config, is_pbd=is_pbd)
