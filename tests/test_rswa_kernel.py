"""Smoke tests for vLLM 0.34 on CUDA, independent of Ray and model weights."""

import random
import sys
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace

import pytest


def visible_keys(q, prefix, window):
    """Reference mask in absolute token coordinates (current token included)."""
    return [k for k in range(q + 1) if k < prefix or q - k < window]


def test_reference_mask_boundaries():
    assert visible_keys(q=3, prefix=37, window=2) == [0, 1, 2, 3]
    assert visible_keys(q=128, prefix=37, window=32) == [
        *range(37),
        *range(97, 129),
    ]


def test_rswa_pruned_tiles_match_causal_visibility(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "src"))
    from inference.rswa_patch import PRUNE_HELPER

    def ceil_div(n, d):
        return (n + d - 1) // d

    # Execute the exact integer helper used in the patched source without CUDA.
    namespace = {
        "triton": SimpleNamespace(jit=lambda fn: fn),
        "tl": SimpleNamespace(minimum=min, maximum=max, constexpr=int),
        "cdiv_fn": ceil_div,
    }
    exec(PRUNE_HELPER, namespace)
    prune = namespace["_rswa_pruned_loop"]
    rng = random.Random(42)
    for _ in range(1000):
        seq_len = rng.randint(1, 260)
        prefix = rng.randint(1, 280)  # May extend beyond the current prefill chunk.
        q_lo = rng.randrange(seq_len)
        q_end = rng.randint(q_lo + 1, min(q_lo + 16, seq_len))
        window = rng.randint(1, 96)
        tile_size = rng.choice([8, 16, 32])
        num_tiles = ceil_div(seq_len, tile_size)
        loop_lo = rng.randrange(num_tiles)
        loop_hi = rng.randint(loop_lo + 1, num_tiles)
        kept_hi, gap_first, skipped = prune(
            loop_lo, loop_hi, prefix, q_lo, q_end, window, tile_size,
        )
        actual = [j + (skipped if j >= gap_first else 0) for j in range(loop_lo, kept_hi)]
        visible = {k // tile_size for q in range(q_lo, q_end) for k in visible_keys(q, prefix, window)}
        assert actual == [j for j in range(loop_lo, loop_hi) if j in visible]


@pytest.fixture
def cuda_torch():
    if sys.platform != "linux":
        pytest.skip("The project installs vLLM on Linux only")
    import torch

    assert torch.cuda.is_available(), "CUDA is not available in the project environment"
    assert torch.cuda.is_bf16_supported(), "The test GPU must support BF16"
    return torch


def test_runtime_imports_and_bf16(cuda_torch, monkeypatch):
    torch = cuda_torch
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "src"))
    from inference.pbd_runtime import FORK_VERSION, verify_pbd_runtime

    assert version("vllm") in ("0.34.0", FORK_VERSION)
    if version("vllm") == FORK_VERSION:
        verify_pbd_runtime()
    assert torch.__version__ == "2.14.0+cu130"
    assert version("torchvision") == "0.29.0+cu130"

    # In vLLM 0.34, CUDA ops moved from _C to _C_stable_libtorch.
    import vllm._C_stable_libtorch  # noqa: F401
    from vllm.engine.arg_utils import AsyncEngineArgs  # noqa: F401
    from vllm.engine.async_llm_engine import AsyncLLMEngine  # noqa: F401

    from inference.rswa_runtime import RSWAScheduler, RSWAWorkerExtension  # noqa: F401
    from main import VLLMPredictDeployment  # noqa: F401 — import without starting Ray

    x = torch.ones((16, 16), device="cuda", dtype=torch.bfloat16)
    torch.testing.assert_close(x @ x, torch.full_like(x, 16))


def run_attention_check(torch, *, seq_len, query_len, prefix, poison_gap=False,
                        block_size=32, window=32, split_k=False):
    from vllm.v1.attention.ops.triton_unified_attention import unified_attention

    head_size = 128
    num_blocks = (seq_len + block_size - 1) // block_size
    rng = torch.Generator(device="cuda").manual_seed(42)
    opts = {"device": "cuda", "dtype": torch.bfloat16, "generator": rng}
    q = torch.randn((query_len, 2, head_size), **opts)
    k = torch.randn((num_blocks, block_size, 1, head_size), **opts)
    v = torch.randn(k.shape, **opts)
    out = torch.empty_like(q)
    scale = head_size**-0.5

    def int_tensor(values):
        return torch.tensor(values, dtype=torch.int32, device="cuda")

    if poison_gap:
        # Include invisible positions in tiles that also contain visible keys.
        gap_end = seq_len - query_len - window + 1
        assert gap_end > prefix
        v.view(-1, head_size)[prefix:gap_end].fill_(float("nan"))

    split_k_options = {}
    if split_k:
        segments = 16
        scratch = {"device": "cuda", "dtype": torch.float32}
        shape = (query_len, q.shape[1], segments)
        split_k_options = {
            "seq_threshold_3D": 16,
            "num_par_softmax_segments": segments,
            "softmax_segm_output": torch.empty((*shape, head_size), **scratch),
            "softmax_segm_max": torch.empty(shape, **scratch),
            "softmax_segm_expsum": torch.empty(shape, **scratch),
        }

    unified_attention(
        q=q,
        k=k,
        v=v,
        out=out,
        cu_seqlens_q=int_tensor([0, query_len]),
        max_seqlen_q=query_len,
        seqused_k=int_tensor([seq_len]),
        max_seqlen_k=seq_len,
        softmax_scale=scale,
        causal=True,
        window_size=(-1, -1),
        block_table=int_tensor([list(range(num_blocks))]),
        softcap=0.0,
        q_descale=None,
        k_descale=None,
        v_descale=None,
        rswa_prefix_lens=int_tensor([prefix]),
        rswa_window=window,
        **split_k_options,
    )

    # Gather only visible keys: masked NaNs never enter the FP32 oracle.
    expected = []
    flat_k, flat_v = k.view(-1, head_size), v.view(-1, head_size)
    for query, pos in zip(q, range(seq_len - query_len, seq_len)):
        keys = visible_keys(pos, prefix, window)
        logits = (query.float() @ flat_k[keys].float().T) * scale
        expected.append(logits.softmax(dim=-1) @ flat_v[keys].float())

    assert torch.isfinite(out).all(), "RSWA attention returned NaN or Inf"
    torch.testing.assert_close(out.float(), torch.stack(expected), atol=0.02, rtol=0.02)


@pytest.mark.parametrize(
    ("seq_len", "query_len"), [(16, 16), (130, 1), (130, 2)],
    ids=["causal-prompt-chunk", "decode", "decode-multiple-queries"],
)
def test_rswa_triton_matches_reference(cuda_torch, seq_len, query_len):
    run_attention_check(cuda_torch, seq_len=seq_len, query_len=query_len, prefix=37)


@pytest.mark.parametrize("split_k", [False, True], ids=["2d", "split-k"])
def test_rswa_triton_recycled_gap(cuda_torch, split_k):
    run_attention_check(
        cuda_torch, seq_len=130, query_len=2, prefix=37, poison_gap=True, split_k=split_k,
    )


@pytest.mark.parametrize("split_k", [False, True], ids=["2d", "split-k"])
def test_rswa_triton_16k_decode(cuda_torch, split_k):
    run_attention_check(
        cuda_torch, seq_len=2378 + 16384, query_len=2, prefix=2378,
        window=512, block_size=576, poison_gap=True, split_k=split_k,
    )
