"""CPU tests of the RSWA checkpoint and engine configuration contract."""

import json
import pickle
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def rswa_policy(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "src"))
    from inference import rswa_policy

    return rswa_policy


@pytest.fixture
def export(tmp_path):
    meta = {
        "allow_rswa": True,
        "rswa_window": 512,
        "policy": "causal_prefix_response_window",
        "version": 1,
        "backend_train": "flex",
        "native_vllm_autoload": False,
    }
    config = {
        "model_type": "qwen3_5",
        "architectures": ["Qwen3_5ForConditionalGeneration"],
        "rswa_training": meta.copy(),
        "text_config": {"rswa_training": meta.copy(), "mtp_num_hidden_layers": 1},
    }
    manifest = {**meta, "serving_requirement": "RSWA cache manager + attention"}
    return tmp_path, config, manifest


def write_export(directory, config, manifest):
    (directory / "config.json").write_text(json.dumps(config), encoding="utf-8")
    (directory / "rswa_training.json").write_text(json.dumps(manifest), encoding="utf-8")


def test_standard_checkpoint_does_not_enable_rswa(rswa_policy, tmp_path):
    path = tmp_path / "config.json"
    path.write_text('{"model_type": "qwen3_5"}', encoding="utf-8")
    assert rswa_policy.discover(tmp_path) is None
    path.write_text('{"text_config": {"rswa_window": 512}}', encoding="utf-8")
    with pytest.raises(ValueError, match="unnamespaced"):
        rswa_policy.discover(tmp_path)


@pytest.mark.parametrize("model_type", ["qwen3_5", "qwen3_5_mtp"])
def test_rswa_override_only_in_memory(rswa_policy, export, model_type):
    directory, config, manifest = export
    write_export(*export)
    path = directory / "config.json"
    original = path.read_bytes()
    policy = rswa_policy.discover(directory)
    options = rswa_policy.engine_options(policy, {"model": str(directory)})
    override = pickle.loads(pickle.dumps(options["hf_overrides"]))
    architecture = rswa_policy.TARGET if model_type == "qwen3_5" else rswa_policy.DRAFT
    hf = SimpleNamespace(
        **{**config, "model_type": model_type, "architectures": [architecture],
           "text_config": SimpleNamespace(**config["text_config"])},
    )
    dummy = SimpleNamespace(model_type="dummy_qwen3_5", architectures=[""])
    assert override(dummy) is dummy
    assert not hasattr(dummy, "rswa_window")
    assert override(hf) is hf
    assert hf.architectures == [architecture]
    assert hf.rswa_window == hf.text_config.rswa_window == 512
    assert options["speculative_config"]["num_speculative_tokens"] == 1
    assert path.read_bytes() == original


@pytest.mark.parametrize(
    "invalid",
    ["missing-manifest", "missing-text", "autoload", "drift", "bool-window", "quantized"],
)
def test_invalid_export_is_rejected(rswa_policy, export, invalid):
    directory, config, manifest = export
    if invalid == "missing-text":
        del config["text_config"]["rswa_training"]
    elif invalid == "autoload":
        manifest["native_vllm_autoload"] = True
    elif invalid == "drift":
        config["text_config"]["rswa_training"]["version"] = True
    elif invalid == "bool-window":
        manifest["rswa_window"] = True
    elif invalid == "quantized":
        config["quantization_config"] = {"quant_method": "compressed-tensors"}
    write_export(*export)
    if invalid == "missing-manifest":
        (directory / "rswa_training.json").unlink()
    with pytest.raises(ValueError, match="RSWA"):
        rswa_policy.discover(directory)


@pytest.mark.parametrize(
    ("key", "value"),
    [("enable_prefix_caching", True), ("tensor_parallel_size", 2),
     ("speculative_config", {"method": "mtp", "num_speculative_tokens": 2}),
     ("hf_overrides", {"rswa_window": 32})],
)
def test_rswa_disallows_overriding_reserved_options(rswa_policy, export, key, value):
    write_export(*export)
    policy = rswa_policy.discover(export[0])
    with pytest.raises(ValueError, match=key):
        rswa_policy.engine_options(policy, {key: value})


@pytest.mark.parametrize("k", [0, 1, 2, 3])
def test_rswa_benchmark_can_disable_or_vary_mtp(rswa_policy, export, k):
    write_export(*export)
    policy = rswa_policy.discover(export[0])
    options = rswa_policy.engine_options(policy, {}, mtp_tokens=k)
    assert options["speculative_config"] == ({
        "method": "mtp", "num_speculative_tokens": k, "attention_backend": "TRITON_ATTN",
    } if k else None)
    assert options["attention_config"]["backend"] == "TRITON_ATTN"
    with pytest.raises(ValueError, match="K=0, 1, 2 or 3"):
        rswa_policy.engine_options(policy, {}, mtp_tokens=4)


@pytest.mark.parametrize("invalid", [None, "pre", "slots", "window", "head", "missing-payload"])
def test_pbd_export_is_post_only_and_leaves_native_autoload(rswa_policy, export, invalid):
    directory, _, _ = export
    write_export(*export)
    metadata = {
        "pbd_enabled": True, "head_type": "parallel_pbd", "pbd_num_slots": 5,
        "pbd_box_position": "post", "rswa_window": 512,
    }
    overrides = {
        "pre": {"pbd_box_position": "pre"}, "slots": {"pbd_num_slots": 4},
        "window": {"rswa_window": 256}, "head": {"head_type": "other"},
    }
    (directory / "pbd_config.json").write_text(json.dumps(metadata | overrides.get(invalid, {})))
    if invalid != "missing-payload":
        (directory / "box_head_state.pt").touch()
    if invalid:
        with pytest.raises(ValueError, match="PBD"):
            rswa_policy.discover(directory)
        return
    policy = rswa_policy.discover(directory)
    assert policy.is_pbd and policy.box_position == "post" and policy.window == 512
    assert "hf_overrides" not in rswa_policy.engine_options(policy, {})


def test_pbd_vision_flags_keep_decoder_and_draft_on_triton(rswa_policy):
    policy = SimpleNamespace(is_pbd=True)
    flash = {"mm_encoder_attn_backend": "FLASH_ATTN"}
    options = rswa_policy.engine_options(policy, flash)
    assert options["enforce_eager"] is True
    assert options["mm_encoder_attn_backend"] == "FLASH_ATTN"
    options = rswa_policy.engine_options(policy, flash | {"vision_cuda_graph": True}, mtp_tokens=3)
    assert options["enforce_eager"] is False
    assert "vision_cuda_graph" not in options
    assert options["compilation_config"]["mode"] == 0
    assert options["compilation_config"]["cudagraph_mode"] == "NONE"
    assert options["compilation_config"]["cudagraph_mm_encoder"] is True
    assert options["limit_mm_per_prompt"] == {"image": 1, "video": 0}
    assert options["attention_config"]["backend"] == "TRITON_ATTN"
    assert options["speculative_config"]["attention_backend"] == "TRITON_ATTN"

    with pytest.raises(ValueError, match="FLASH_ATTN"):
        rswa_policy.engine_options(policy, {"vision_cuda_graph": True})
    with pytest.raises(ValueError, match="only supported on PBD"):
        rswa_policy.engine_options(SimpleNamespace(is_pbd=False), flash | {"vision_cuda_graph": True})
    with pytest.raises(ValueError, match="compilation_config"):
        rswa_policy.engine_options(policy, flash | {"vision_cuda_graph": True, "compilation_config": {
            "cudagraph_mode": "FULL",
        }})


def test_attests_effective_vision_only_graph(rswa_policy):
    config = SimpleNamespace(
        model_config=SimpleNamespace(enforce_eager=False, multimodal_config=SimpleNamespace(
            mm_encoder_attn_backend=SimpleNamespace(name="FLASH_ATTN"), mm_processor_cache_gb=0,
            get_limit_per_prompt=lambda modality: 0 if modality == "video" else 1,
        )),
        compilation_config=SimpleNamespace(
            mode=0, cudagraph_mode=SimpleNamespace(name="NONE"), compile_mm_encoder=False,
            cudagraph_mm_encoder=True,
        ),
    )
    attest = rswa_policy.assert_vision_config
    assert attest(config, is_pbd=True, expected_graph=True) == ("FLASH_ATTN", True)
    config.model_config.enforce_eager = True
    with pytest.raises(RuntimeError, match="image-only"):
        attest(config, is_pbd=True, expected_graph=True)
    config.model_config.enforce_eager = False
    config.compilation_config.cudagraph_mode.name = "FULL"
    with pytest.raises(RuntimeError, match="decoder graphs"):
        attest(config, is_pbd=True, expected_graph=True)
    config.compilation_config.cudagraph_mm_encoder = False
    with pytest.raises(RuntimeError, match="differs"):
        attest(config, is_pbd=True, expected_graph=True)


def test_vision_fork_patch_checks_hash_and_is_idempotent(rswa_policy, monkeypatch, tmp_path):
    from inference import pbd_runtime

    source = b"prefix\n" + pbd_runtime.VISION_EAGER_GUARD + b"suffix\n"
    patched = source.replace(pbd_runtime.VISION_EAGER_GUARD, pbd_runtime.VISION_ONLY_GUARD)
    target = tmp_path / pbd_runtime.VISION_CONFIG_PATH
    target.parent.mkdir(parents=True)
    target.write_bytes(source)
    monkeypatch.setattr(pbd_runtime, "VISION_CONFIG_ORIGINAL", pbd_runtime.digest(source))
    monkeypatch.setattr(pbd_runtime, "VISION_CONFIG_PATCHED", pbd_runtime.digest(patched))

    with pytest.raises(RuntimeError, match="--apply-vision-graph"):
        pbd_runtime.verify_vision_graph_patch(tmp_path)
    pbd_runtime.verify_vision_graph_patch(tmp_path, apply=True)
    pbd_runtime.verify_vision_graph_patch(tmp_path, apply=True)
    assert target.read_bytes() == patched
    target.write_bytes(b"unknown")
    with pytest.raises(RuntimeError, match="Unexpected source hash"):
        pbd_runtime.verify_vision_graph_patch(tmp_path, apply=True)
    assert target.read_bytes() == b"unknown"
