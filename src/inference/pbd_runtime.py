"""Verify the editable PBD fork revision and native ViT-sparse / CUDA-graph / MTP capabilities."""

import argparse
from importlib.metadata import PackageNotFoundError, version
from importlib.util import find_spec
from pathlib import Path
import subprocess

FORK_REVISION = "babf83da392f9206592fa7a295a82ac667005af5"
FORK_VERSION = "0.34.0+lel.pbd"


def fork_checkout():
    try:
        spec = find_spec("vllm")
        if version("vllm") != FORK_VERSION or spec is None or spec.origin is None:
            raise RuntimeError(f"PBD requires editable vLLM {FORK_VERSION}; run scripts/install_vllm_pbd.sh")
        root = Path(spec.origin).resolve().parents[1]
        revision = subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "--verify", "HEAD"],
            text=True, stderr=subprocess.DEVNULL,
        ).strip()
    except (PackageNotFoundError, OSError, subprocess.CalledProcessError) as exc:
        raise RuntimeError("Cannot locate the editable PBD fork; run scripts/install_vllm_pbd.sh") from exc
    if revision != FORK_REVISION:
        raise RuntimeError(f"PBD expects fork revision {FORK_REVISION}, found {revision}")
    return root


def verify_mtp_prefix(root=None, *, apply=False):
    from vllm.v1.worker.gpu.spec_decode.speculator import DraftModelSpeculator
    from vllm.v1.worker.gpu.spec_decode.target_dependent_ar.speculator import (
        TargetDependentARSpeculator,
    )

    if not hasattr(DraftModelSpeculator, "_sync_rswa_prefix_lens"):
        raise RuntimeError("PBD fork is missing DraftModelSpeculator._sync_rswa_prefix_lens for MTP2/3")
    if not issubclass(TargetDependentARSpeculator, DraftModelSpeculator):
        raise RuntimeError("Unexpected TargetDependentARSpeculator hierarchy in PBD fork")


def verify_vision_graph_patch(root=None, *, apply=False):
    from vllm.model_executor.models import config as model_config_mod

    if not hasattr(model_config_mod, "_attach_vision_pruning_and_sparse"):
        raise RuntimeError("PBD fork is missing _attach_vision_pruning_and_sparse")


def verify_pbd_runtime(*, multi_step=False, apply_mtp=False, vision_graph=False, apply_vision_graph=False):
    root = fork_checkout()
    try:
        import vllm._C_stable_libtorch  # noqa: F401
        from vllm.model_executor.models import config as model_config_mod
        from vllm.model_executor.models.config import PBDQwen35ForConditionalGenerationConfig  # noqa: F401
        from vllm.model_executor.models.qwen3_5_pbd import PBDQwen35ForConditionalGeneration, PBDQwen35MTP  # noqa: F401
        from vllm.model_executor.models.qwen3_5_vit_sparse import (  # noqa: F401
            load_vision_pruning_dict,
            load_vit_sparse_dict,
        )
    except ImportError as exc:
        raise RuntimeError("PBD model registration, ViT sparse autoload, or CUDA extensions are missing from the fork") from exc

    if not hasattr(model_config_mod, "_attach_vision_pruning_and_sparse"):
        raise RuntimeError("PBD fork is missing _attach_vision_pruning_and_sparse")
    if multi_step or apply_mtp:
        verify_mtp_prefix(root, apply=apply_mtp)
    if vision_graph or apply_vision_graph:
        verify_vision_graph_patch(root, apply=apply_vision_graph)
    return root


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply-mtp", action="store_true", help="Verify native MTP2/3 RSWA prefix sync")
    parser.add_argument("--check-mtp", action="store_true", help="Verify native MTP2/3 RSWA prefix sync")
    parser.add_argument("--apply-vision-graph", action="store_true", help="Verify native PBD config support")
    parser.add_argument("--check-vision-graph", action="store_true", help="Verify native PBD config support")
    args = parser.parse_args()
    try:
        root = verify_pbd_runtime(
            multi_step=args.check_mtp or args.apply_mtp,
            apply_mtp=args.apply_mtp,
            vision_graph=args.check_vision_graph or args.apply_vision_graph,
            apply_vision_graph=args.apply_vision_graph,
        )
    except (RuntimeError, OSError) as exc:
        parser.exit(1, f"PBD: {exc}\n")
    print(f"PBD vLLM {FORK_VERSION} verified: {root}")
