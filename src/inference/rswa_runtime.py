"""Attest actual vLLM allocations and forbid unmasked decoding after startup."""

from functools import wraps
import re

import torch
from vllm.logger import init_logger
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.attention.mm_encoder_attention import MMEncoderAttention
from vllm.model_executor.layers.attention.rswa_attention import RSWAAttention
from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
    QwenGatedDeltaNetAttention,
)
from vllm.v1.attention.backends.triton_attn import TritonAttentionImpl
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager, RSWAManager
from vllm.v1.kv_cache_interface import FullAttentionSpec, MambaSpec, RSWASpec

from inference.rswa_policy import (
    PBD_TARGET, architectures, assert_config, assert_vision_config, install_rswa_window_property,
)

install_rswa_window_property()

# EngineCore and GPU workers configure the vllm logger, not the root logger.
logger = init_logger("vllm.rswa")


def _observe_first_eviction(manager):
    remove = manager._remove_blocks_in_range

    def observe(request_id, first_block, last_block):
        blocks = manager.req_to_blocks.get(request_id, ())
        last = min(last_block, len(blocks)) - 1
        was_live = last >= first_block and blocks[last] != manager._null_block
        remove(request_id, first_block, last_block)
        if was_live and blocks[last] == manager._null_block:
            logger.info("RSWA first KV eviction: logical block %d, block size %d",
                        last, manager.block_size)
            del manager._remove_blocks_in_range

    manager._remove_blocks_in_range = observe


def _full_layer_indices(vllm_config):
    raw = getattr(getattr(vllm_config.model_config, "hf_text_config", None), "rswa_full_layers", None)
    return {int(i) for i in raw} if raw else set()


def _layer_index(layer_name):
    match = re.search(r"\.layers\.(\d+)\.", str(layer_name or ""))
    return int(match.group(1)) if match else None


class RSWAScheduler(Scheduler):
    def __init__(self, vllm_config, *args, **kwargs):
        window = vllm_config.model_config.rswa_window
        is_pbd = vllm_config.model_config.architectures == [PBD_TARGET]
        assert_config(vllm_config, window, is_pbd=is_pbd)
        super().__init__(vllm_config, *args, **kwargs)
        if is_pbd and not (self.pbd_enabled and self.pbd_box_position == "post" and self.pbd_force_close_tag):
            raise RuntimeError("Scheduler did not enable native PBD post")
        full_set = _full_layer_indices(vllm_config)
        managers = self.kv_cache_manager.coordinator.single_type_managers
        rswa = [m for m in managers if isinstance(m, RSWAManager)]
        gdn = [m for m in managers if isinstance(m.kv_cache_spec, MambaSpec)]
        full = [m for m in managers if type(m) is FullAttentionManager and type(m.kv_cache_spec) is FullAttentionSpec]
        if window is None:
            if rswa or not full or not gdn or len(full) + len(gdn) != len(managers):
                raise RuntimeError("PBD full-attention scheduler did not allocate the expected Full/GDN groups")
            logger.info("PBD full-attention scheduler ready: full_groups=%d gdn_groups=%d", len(full), len(gdn))
        else:
            expected_full_groups = len(full) > 0 if full_set else len(full) == 0
            if (not rswa or not gdn or not expected_full_groups
                    or len(rswa) + len(gdn) + len(full) != len(managers)
                    or any(m.rswa_window != window for m in rswa)):
                raise RuntimeError("RSWA scheduler did not allocate the expected RSWA/GDN groups")
            _observe_first_eviction(rswa[0])
            logger.info("RSWA scheduler ready: window=%d attention_groups=%d full_groups=%d gdn_groups=%d",
                        window, len(rswa), len(full), len(gdn))


def _guard_forward(forward, window, role=None, *, is_pbd=False):
    @wraps(forward)
    def guarded(layer, query, key, value, kv_cache, attn_metadata, *args, **kwargs):
        nonlocal role
        if window is None:
            if (attn_metadata is None or attn_metadata.rswa_window is not None
                    or attn_metadata.causal is not True):
                raise RuntimeError("Missing or incompatible full-attention causal metadata during Triton forward")
        elif (attn_metadata is None or attn_metadata.rswa_window != window
                or attn_metadata.rswa_prefix_lens is None
                or attn_metadata.rswa_prefix_lens.shape != attn_metadata.seq_lens.shape
                or attn_metadata.causal is not True
                or (not is_pbd and attn_metadata.mm_prefix_range_tensor is not None)):
            raise RuntimeError("Missing or incompatible RSWA metadata during Triton forward")
        output = forward(layer, query, key, value, kv_cache, attn_metadata, *args, **kwargs)
        if role is not None:
            logger.info("RSWA %s ran with causal full-prompt metadata", role)
            role = None
        return output

    return guarded


def _observe_first_vision_replay(manager):
    execute = manager.execute

    def observe(*args, **kwargs):
        output = execute(*args, **kwargs)
        if manager.graph_hits > 0:
            logger.info("RSWA vision CUDA graph replay: %s", manager.get_cumulative_stats())
            del manager.execute
        return output

    manager.execute = observe


class RSWAWorkerExtension:
    def rswa_benchmark_snapshot(self):
        runner = self.model_runner.model_state.encoder_runner
        manager = runner.cudagraph_manager
        return {
            "vision_graph": manager.get_cumulative_stats() if manager is not None else None,
            "encoder_timings": runner.get_encoder_timing_stats() if runner.enable_timing else None,
        }

    def rswa_inspect(self, window, is_pbd=False):
        config = self.vllm_config
        assert_config(config, window, is_pbd=is_pbd)
        target_arch, draft_arch = architectures(is_pbd)
        spec = config.speculative_config
        mtp_tokens = spec.num_speculative_tokens if spec is not None else 0
        target, draft = self.get_model(), self.get_draft_model()
        if type(target).__name__ != target_arch or (
            type(draft).__name__ != draft_arch if mtp_tokens else draft is not None
        ):
            raise RuntimeError("RSWA worker loaded an unexpected target or draft model")
        vision_backend, vision_graph = assert_vision_config(config, is_pbd=is_pbd)
        actual_backend = getattr(target.visual.attn_backend, "name", target.visual.attn_backend)
        if actual_backend != vision_backend:
            raise RuntimeError(f"RSWA vision worker uses {actual_backend}, expected {vision_backend}")
        vision_flash_version = None
        if vision_backend == "FLASH_ATTN":
            attention_layers = [layer for layer in target.visual.modules() if isinstance(layer, MMEncoderAttention)]
            versions = {layer._fa_version for layer in attention_layers if layer.attn_backend.name == vision_backend}
            if len(versions) != 1 or None in versions or any(
                layer.attn_backend.name != vision_backend for layer in attention_layers
            ):
                raise RuntimeError("PBD ViT has no consistent working FlashAttention backend")
            vision_flash_version, = versions
        if vision_graph:
            runner = self.model_runner.model_state.encoder_runner
            manager = runner.cudagraph_manager
            if (
                manager is None or not manager.is_captured() or not manager.supports_modality("image")
                or manager.get_cumulative_stats()["num_budgets"] == 0
            ):
                raise RuntimeError("PBD requested vision CUDA graphs but captured no image graph")
            _observe_first_vision_replay(manager)

        checked = {}
        full_set = _full_layer_indices(config)
        verified_full = set()
        models = [("target", target.language_model)]
        if mtp_tokens:
            models.append(("draft", draft))
        for role, model in models:
            layers = [m for m in model.modules() if isinstance(m, Attention)]
            if not layers or (role == "draft" and len(layers) != 1):
                raise RuntimeError(f"Unexpected RSWA attention layer count in {role}")
            rswa_layers = []
            full_layers_checked = []
            for layer in layers:
                spec = layer.get_kv_cache_spec(config)
                idx = _layer_index(getattr(layer, "layer_name", "")) if role == "target" else None
                if window is None or (role == "target" and idx is not None and idx in full_set):
                    if (type(layer) is not Attention or type(spec) is not FullAttentionSpec
                            or not isinstance(layer.impl, TritonAttentionImpl)
                            or layer.kv_cache.numel() == 0 or layer.kv_cache.dtype != torch.bfloat16):
                        raise RuntimeError(f"Hybrid/Full attention layer {idx} is not backed by BF16 Triton FullAttention cache")
                    if role == "target" and idx is not None:
                        verified_full.add(idx)
                    full_layers_checked.append(layer)
                    continue
                if (not isinstance(layer, RSWAAttention)
                        or not isinstance(spec, RSWASpec) or spec.rswa_window != window
                        or not isinstance(layer.impl, TritonAttentionImpl)
                        or layer.kv_cache.numel() == 0 or layer.kv_cache.dtype != torch.bfloat16):
                    raise RuntimeError(f"RSWA {role} attention is not backed by a BF16 Triton RSWA cache")
                rswa_layers.append(layer)
            if window is not None and not rswa_layers:
                raise RuntimeError(f"Expected at least one RSWA layer in {role}")
            checked[role] = rswa_layers if window is not None else full_layers_checked
        if window is not None and verified_full != full_set:
            raise RuntimeError(f"Hybrid RSWA full layers mismatch: verified={sorted(verified_full)} expected={sorted(full_set)}")

        gdn = [m for m in target.language_model.modules()
               if isinstance(m, QwenGatedDeltaNetAttention)]
        if window is not None and mtp_tokens > 1 and self.model_runner.speculator.supports_decode_metadata_update:
            raise RuntimeError("RSWA multi-step MTP requires fresh attention metadata per draft step")
        if not gdn or any(
            not isinstance(spec := layer.get_kv_cache_spec(config), MambaSpec)
            or spec.dtypes[-1] != torch.float32 or spec.num_speculative_blocks != mtp_tokens
            for layer in gdn
        ):
            raise RuntimeError(f"RSWA requires GDN FP32 recurrent state with native MTP K={mtp_tokens}")

        for role, layers in checked.items():
            for index, layer in enumerate(layers):
                layer.impl.forward = _guard_forward(
                    layer.impl.forward, window, role if index == 0 else None, is_pbd=is_pbd,
                )
        return {"rank": self.rank, "window": window,
                "target": len(checked["target"]) if window is not None else 0,
                "target_full": len(verified_full), "full_layers": sorted(verified_full),
                "draft": len(checked.get("draft", ())) if window is not None else 0,
                "gdn": len(gdn), "runtime_enforced": True,
                "mtp_tokens": mtp_tokens,
                 "pbd": is_pbd,
                 "vision_backend": vision_backend, "vision_cuda_graph": vision_graph,
                 "vision_flash_version": vision_flash_version,
                "block_size": max(layer.get_kv_cache_spec(config).block_size
                                  for layer in checked["target"])}
