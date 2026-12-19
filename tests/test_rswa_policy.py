"""CPU tests of the RSWA checkpoint and engine configuration contract."""

import json
import pickle
import sys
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
        (directory / "rswa_training.json").unlink(missing_ok=True)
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
    # PBD defaults to FLASH_ATTN + decoder CUDA graphs (FULL_DECODE_ONLY).
    default_options = rswa_policy.engine_options(policy, {})
    assert default_options["enforce_eager"] is False
    assert default_options["mm_encoder_attn_backend"] == "FLASH_ATTN"
    assert default_options["renderer_num_workers"] >= 8
    assert default_options["compilation_config"] == {
        "mode": 0,
        "cudagraph_mode": "FULL_DECODE_ONLY",
        "compile_mm_encoder": False,
        "cudagraph_mm_encoder": False,
    }
    flash = {"mm_encoder_attn_backend": "FLASH_ATTN"}
    options = rswa_policy.engine_options(policy, flash)
    assert options["enforce_eager"] is False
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
        rswa_policy.engine_options(policy, {"mm_encoder_attn_backend": "TORCH_SDPA", "vision_cuda_graph": True})
    with pytest.raises(ValueError, match="only supported on PBD"):
        rswa_policy.engine_options(SimpleNamespace(is_pbd=False), flash | {"vision_cuda_graph": True})
    with pytest.raises(ValueError, match="compilation_config"):
        rswa_policy.engine_options(policy, flash | {"vision_cuda_graph": True, "compilation_config": {
            "cudagraph_mode": "FULL",
        }})


def test_attests_effective_pbd_decoder_and_vision_graphs(rswa_policy):
    config = SimpleNamespace(
        model_config=SimpleNamespace(enforce_eager=False, multimodal_config=SimpleNamespace(
            mm_encoder_attn_backend=SimpleNamespace(name="FLASH_ATTN"), mm_processor_cache_gb=0,
            get_limit_per_prompt=lambda modality: 0 if modality == "video" else 1,
        )),
        compilation_config=SimpleNamespace(
            mode=0, cudagraph_mode=SimpleNamespace(name="FULL_DECODE_ONLY"), compile_mm_encoder=False,
            cudagraph_mm_encoder=False,
        ),
    )
    attest = rswa_policy.assert_vision_config
    assert attest(config, is_pbd=True, expected_graph=False) == ("FLASH_ATTN", False)

    config.compilation_config.cudagraph_mode.name = "FULL"
    with pytest.raises(RuntimeError, match="FULL_DECODE_ONLY"):
        attest(config, is_pbd=True, expected_graph=False)

    config.compilation_config.cudagraph_mode.name = "NONE"
    config.compilation_config.cudagraph_mm_encoder = True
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


def test_pbd_runtime_checks_native_capabilities(monkeypatch):
    from types import ModuleType
    from inference import pbd_runtime

    spec_mod = ModuleType("vllm.v1.worker.gpu.spec_decode.speculator")
    class Draft:
        def _sync_rswa_prefix_lens(self): pass
    spec_mod.DraftModelSpeculator = Draft

    ar_mod = ModuleType("vllm.v1.worker.gpu.spec_decode.target_dependent_ar.speculator")
    class ARSpec(Draft): pass
    ar_mod.TargetDependentARSpeculator = ARSpec

    cfg_mod = ModuleType("vllm.model_executor.models.config")
    cfg_mod._attach_vision_pruning_and_sparse = lambda *a, **kw: None
    cfg_mod.PBDQwen35ForConditionalGenerationConfig = object

    pbd_mod = ModuleType("vllm.model_executor.models.qwen3_5_pbd")
    pbd_mod.PBDQwen35ForConditionalGeneration = object
    pbd_mod.PBDQwen35MTP = object

    sparse_mod = ModuleType("vllm.model_executor.models.qwen3_5_vit_sparse")
    sparse_mod.load_vision_pruning_dict = lambda *a, **kw: None
    sparse_mod.load_vit_sparse_dict = lambda *a, **kw: None

    clib_mod = ModuleType("vllm._C_stable_libtorch")

    for name, mod in {
        "vllm._C_stable_libtorch": clib_mod,
        "vllm.model_executor.models.config": cfg_mod,
        "vllm.model_executor.models.qwen3_5_pbd": pbd_mod,
        "vllm.model_executor.models.qwen3_5_vit_sparse": sparse_mod,
        "vllm.v1.worker.gpu.spec_decode.speculator": spec_mod,
        "vllm.v1.worker.gpu.spec_decode.target_dependent_ar.speculator": ar_mod,
    }.items():
        monkeypatch.setitem(sys.modules, name, mod)
    monkeypatch.setattr(pbd_runtime, "fork_checkout", lambda: Path("/tmp/mock-vllm"))

    assert pbd_runtime.verify_pbd_runtime(multi_step=True, vision_graph=True) == Path("/tmp/mock-vllm")
    delattr(Draft, "_sync_rswa_prefix_lens")
    with pytest.raises(RuntimeError, match="_sync_rswa_prefix_lens"):
        pbd_runtime.verify_pbd_runtime(multi_step=True)


def test_pbd_engine_applies_optimal_env_defaults(rswa_policy, monkeypatch, export, caplog):
    from types import ModuleType
    from inference import engine as engine_mod, pbd_runtime

    directory, _, _ = export
    write_export(*export)
    (directory / "pbd_config.json").write_text(json.dumps({
        "pbd_enabled": True, "head_type": "parallel_pbd", "pbd_num_slots": 5,
        "pbd_box_position": "post", "rswa_window": 512,
    }))
    (directory / "box_head_state.pt").touch()
    (directory / "mtp_weights.safetensors").touch()
    (directory / "vit_sparse.json").write_text(json.dumps({"mode": "none", "halo_skip_enabled": True}))

    for var in ("VLLM_MM_WORKERS", "PBD_COALESCE_STEPS", "QWEN35_VIT_SPARSE_JSON"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(pbd_runtime, "verify_pbd_runtime", lambda **kw: directory)

    captured = {}
    class FakeConfig:
        class model_config:
            class multimodal_config:
                mm_encoder_attn_backend = "FLASH_ATTN"
                mm_processor_cache_gb = 0
                @staticmethod
                def get_limit_per_prompt(m): return 0 if m == "video" else 1
            architectures = ["PBDQwen35ForConditionalGeneration"]
            rswa_window = 512
            enforce_eager = False
            class hf_text_config:
                mtp_num_hidden_layers = 1
            class hf_config:
                pbd_enabled = True
                pbd_box_position = "post"
                pbd_force_close_tag = True
            dtype = "torch.bfloat16"
            quantization = None
        class attention_config:
            backend = "TRITON_ATTN"
        class speculative_config:
            method = "mtp"
            num_speculative_tokens = 3
            attention_backend = "TRITON_ATTN"
            parallel_drafting = False
            @staticmethod
            def use_multi_module_mtp(): return False
            @staticmethod
            def uses_dynamic_speculative_decoding(): return False
            enable_adaptive_verification = False
            class draft_model_config:
                architectures = ["PBDQwen35MTP"]
                rswa_window = 512
                class hf_config:
                    pbd_enabled = True
                    pbd_box_position = "post"
                    pbd_force_close_tag = True
                dtype = "torch.bfloat16"
                quantization = None
        class compilation_config:
            mode = 0
            cudagraph_mode = "FULL_DECODE_ONLY"
            compile_mm_encoder = False
            cudagraph_mm_encoder = False
        class parallel_config:
            tensor_parallel_size = pipeline_parallel_size = data_parallel_size = 1
            prefill_context_parallel_size = decode_context_parallel_size = 1
            distributed_executor_backend = "mp"
        class scheduler_config:
            async_scheduling = False
        class cache_config:
            enable_prefix_caching = False
            cache_dtype = "auto"
            mamba_ssm_cache_dtype = "float32"

    arg_utils = ModuleType("vllm.engine.arg_utils")
    class FakeArgs:
        def __init__(self, **kw):
            captured["args"] = kw
            self.enable_log_requests = False
            self.disable_log_stats = False
        def create_engine_config(self): return FakeConfig
    arg_utils.AsyncEngineArgs = FakeArgs

    async_mod = ModuleType("vllm.engine.async_llm_engine")
    class FakeEngine:
        @staticmethod
        def from_vllm_config(*a, **kw): return object()
    async_mod.AsyncLLMEngine = FakeEngine

    ray_metrics = ModuleType("vllm.v1.metrics.ray_wrappers")
    ray_metrics.RayPrometheusStatLogger = object

    monkeypatch.setitem(sys.modules, "vllm.engine.arg_utils", arg_utils)
    monkeypatch.setitem(sys.modules, "vllm.engine.async_llm_engine", async_mod)
    monkeypatch.setitem(sys.modules, "vllm.v1.metrics.ray_wrappers", ray_metrics)

    htr = engine_mod.HTREngine("test", model=str(directory), mtp_tokens=3, require_rswa=True)
    assert htr.vision_backend == "FLASH_ATTN"
    assert captured["args"]["mm_encoder_attn_backend"] == "FLASH_ATTN"
    assert captured["args"]["enforce_eager"] is False
    assert captured["args"]["compilation_config"]["cudagraph_mode"] == "FULL_DECODE_ONLY"
    assert engine_mod.os.environ["VLLM_MM_WORKERS"] == "2"
    assert engine_mod.os.environ["PBD_COALESCE_STEPS"] == "6"
    assert json.loads(engine_mod.os.environ["QWEN35_VIT_SPARSE_JSON"]) == {
        "mode": "none", "halo_skip_enabled": False,
    }

    import logging
    with caplog.at_level(logging.WARNING, logger="ray.serve"):
        htr_custom = engine_mod.HTREngine(
            "test", model=str(directory), mtp_tokens=3, require_rswa=True, rswa_window=256,
        )
    assert htr_custom.rswa_policy.window == 256
    assert FakeConfig.model_config.rswa_window == 256
    assert FakeConfig.speculative_config.draft_model_config.rswa_window == 256
    assert "non-native RSWA window 256 (checkpoint native window is 512)" in caplog.text


def test_rswa_window_override_validation_and_non_rswa_rejection(rswa_policy, export, monkeypatch, tmp_path):
    from inference import engine as engine_mod

    write_export(*export)
    policy = rswa_policy.discover(export[0])
    assert rswa_policy.with_window(policy, None) is policy
    assert rswa_policy.with_window(policy, 1024).window == 1024
    for bad in (0, -4, True, "256"):
        with pytest.raises(ValueError, match="positive integer"):
            rswa_policy.with_window(policy, bad)

    plain = tmp_path / "plain"
    plain.mkdir()
    (plain / "config.json").write_text('{"model_type": "qwen3_5"}', encoding="utf-8")
    with pytest.raises(ValueError, match="requires an RSWA checkpoint"):
        engine_mod.HTREngine("test", model=str(plain), rswa_window=256)


def test_apply_config_window_supports_readonly_property(rswa_policy):
    class ReadOnlyModelConfig:
        def __init__(self, window):
            self.hf_config = SimpleNamespace()
            self.hf_text_config = SimpleNamespace()
            self._native_window = window

        @property
        def rswa_window(self):
            return self._native_window

    config = SimpleNamespace(
        model_config=ReadOnlyModelConfig(512),
        speculative_config=SimpleNamespace(draft_model_config=ReadOnlyModelConfig(512)),
    )
    rswa_policy.install_rswa_window_property(ReadOnlyModelConfig)
    rswa_policy.install_rswa_window_property(ReadOnlyModelConfig)  # idempotent
    assert config.model_config.rswa_window == 512

    rswa_policy.apply_config_window(config, 256)
    assert config.model_config.rswa_window == 256
    assert config.model_config.hf_config.rswa_window == 256
    assert config.speculative_config.draft_model_config.rswa_window == 256

    pbd_policy = rswa_policy.Policy(256, {}, box_position="post")
    opts = rswa_policy.engine_options(pbd_policy, {}, override_window=True)
    hf = SimpleNamespace(model_type="qwen3_5", architectures=[rswa_policy.PBD_TARGET], text_config=SimpleNamespace())
    opts["hf_overrides"](hf)
    assert hf.rswa_window == 256 and hf.text_config.rswa_window == 256


def test_render_inputs_for_engine_uses_parallel_render_cmpl_async(rswa_policy, monkeypatch):
    import asyncio
    from types import ModuleType
    from inference.engine import HTREngine

    preprocess_mod = ModuleType("vllm.renderers.inputs.preprocess")
    preprocess_mod.parse_model_prompt = lambda cfg, item: ("parsed", cfg.id, item)
    monkeypatch.setitem(sys.modules, "vllm.renderers.inputs.preprocess", preprocess_mod)

    captured = {}

    class FakeRenderer:
        async def render_cmpl_async(self, prompts):
            captured["prompts"] = prompts
            return [{"type": "multimodal", "idx": i} for i, _ in enumerate(prompts)]

    htr = HTREngine.__new__(HTREngine)
    htr.engine = SimpleNamespace(
        renderer=FakeRenderer(),
        vllm_config=SimpleNamespace(model_config=SimpleNamespace(id="qwen35")),
    )
    raw = [{"prompt": "p", "multi_modal_data": {"image": ["left"]}},
           {"prompt": "p", "multi_modal_data": {"image": ["right"]}}]
    rendered = asyncio.run(htr._render_inputs_for_engine(raw))
    assert rendered == [{"type": "multimodal", "idx": 0}, {"type": "multimodal", "idx": 1}]
    assert captured["prompts"] == [("parsed", "qwen35", raw[0]), ("parsed", "qwen35", raw[1])]


def test_stream_multiple_results_cancels_tasks_on_early_close(rswa_policy):
    import asyncio
    import logging
    from inference.engine import HTREngine

    htr = HTREngine.__new__(HTREngine)
    htr.logger = logging.getLogger("test")
    htr.engine = SimpleNamespace(get_tokenizer=lambda: SimpleNamespace(all_special_ids=[]))
    closed = []

    async def slow_gen(tag):
        try:
            yield SimpleNamespace(outputs=[SimpleNamespace(
                text="ligne\t1\t2\t3\t4\t0\n",
                token_ids=[1],
                logprobs=[{1: SimpleNamespace(decoded_token="ligne\t1\t2\t3\t4\t0\n", logprob=-0.1)}],
            )])
            await asyncio.sleep(60)
        finally:
            closed.append(tag)

    async def run():
        stream = htr.stream_multiple_results([slow_gen("left"), slow_gen("right")], [((1, 1), 0), ((1, 1), 500)], {})
        first = await anext(stream)
        assert b'"metadata"' in first
        second = await anext(stream)
        assert b'"ligne"' in second
        # Give the sibling task a tick to enter its try/finally sleep before aborting.
        await asyncio.sleep(0.01)
        await stream.aclose()

    asyncio.run(run())
    assert sorted(closed) == ["left", "right"]


def test_hybrid_rswa_full_layers_manifest_and_fail_closed(rswa_policy, export):
    directory, config, manifest = export
    manifest["rswa_full_layers"] = [11, 23]
    config["rswa_training"]["rswa_full_layers"] = [11, 23]
    config["text_config"]["rswa_training"]["rswa_full_layers"] = [11, 23]
    write_export(*export)
    pbd = {
        "pbd_enabled": True, "head_type": "parallel_pbd", "pbd_num_slots": 5,
        "pbd_box_position": "post", "rswa_window": 512, "rswa_full_layers": [11, 23],
    }
    (directory / "pbd_config.json").write_text(json.dumps(pbd), encoding="utf-8")
    (directory / "box_head_state.pt").touch()

    policy = rswa_policy.discover(directory)
    assert policy.full_layers == (11, 23)

    # Extra unknown field must still be rejected.
    bad_manifest = {**manifest, "unknown_field": 1}
    bad_cfg = json.loads(json.dumps(config))
    bad_cfg["rswa_training"]["unknown_field"] = 1
    bad_cfg["text_config"]["rswa_training"]["unknown_field"] = 1
    write_export(directory, bad_cfg, bad_manifest)
    with pytest.raises(ValueError, match="Unknown RSWA manifest fields"):
        rswa_policy.discover(directory)

    # Mismatched pbd_config rswa_full_layers must be rejected.
    write_export(*export)
    (directory / "pbd_config.json").write_text(json.dumps({**pbd, "rswa_full_layers": [11]}), encoding="utf-8")
    with pytest.raises(ValueError, match="rswa_full_layers differ"):
        rswa_policy.discover(directory)


def test_full_attention_pbd_discovery_and_validation(rswa_policy, export):
    directory, config, _ = export
    del config["rswa_training"]
    del config["text_config"]["rswa_training"]
    (directory / "config.json").write_text(json.dumps(config), encoding="utf-8")
    (directory / "rswa_training.json").unlink(missing_ok=True)
    pbd = {
        "pbd_enabled": True,
        "head_type": "parallel_pbd",
        "pbd_num_slots": 5,
        "pbd_box_position": "post",
        "allow_rswa": False,
        "rswa_window": 512,
    }
    (directory / "pbd_config.json").write_text(json.dumps(pbd), encoding="utf-8")
    (directory / "box_head_state.pt").touch()

    policy = rswa_policy.discover(directory)
    assert policy.is_pbd and policy.window is None and policy.full_layers == ()
    opts = rswa_policy.engine_options(policy, {}, mtp_tokens=3)
    assert opts["speculative_config"]["num_speculative_tokens"] == 3
    assert "hf_overrides" not in opts

    # Fake full-attention config assertion must pass with window=None and is_pbd=True.
    fake_cfg = SimpleNamespace(
        model_config=SimpleNamespace(
            architectures=[rswa_policy.PBD_TARGET],
            dtype="torch.bfloat16",
            quantization=None,
            hf_config=SimpleNamespace(pbd_enabled=True, pbd_box_position="post", pbd_force_close_tag=True),
            hf_text_config=SimpleNamespace(mtp_num_hidden_layers=1),
            multimodal_config=SimpleNamespace(
                mm_encoder_attn_backend="FLASH_ATTN",
                mm_processor_cache_gb=0,
                get_limit_per_prompt=lambda m: 1 if m == "image" else 0,
            ),
            enforce_eager=False,
        ),
        speculative_config=SimpleNamespace(
            method="mtp",
            num_speculative_tokens=3,
            parallel_drafting=False,
            use_multi_module_mtp=lambda: False,
            uses_dynamic_speculative_decoding=lambda: False,
            enable_adaptive_verification=False,
            attention_backend=rswa_policy.BACKEND,
            draft_model_config=SimpleNamespace(
                architectures=[rswa_policy.PBD_DRAFT],
                dtype="torch.bfloat16",
                quantization=None,
                hf_config=SimpleNamespace(pbd_enabled=True, pbd_box_position="post", pbd_force_close_tag=True),
            ),
        ),
        attention_config=SimpleNamespace(backend=rswa_policy.BACKEND),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=1, pipeline_parallel_size=1, data_parallel_size=1,
            prefill_context_parallel_size=1, decode_context_parallel_size=1,
            distributed_executor_backend="mp",
        ),
        scheduler_config=SimpleNamespace(async_scheduling=False),
        cache_config=SimpleNamespace(enable_prefix_caching=False, cache_dtype="auto", mamba_ssm_cache_dtype="float32"),
        compilation_config=SimpleNamespace(
            cudagraph_mm_encoder=False, mode="NONE", cudagraph_mode="FULL_DECODE_ONLY", compile_mm_encoder=False,
        ),
    )
    rswa_policy.assert_config(fake_cfg, None, is_pbd=True)
