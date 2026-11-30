"""Verify the editable PBD fork and optionally port audited MTP prefix propagation."""

import argparse
from importlib.metadata import PackageNotFoundError, version
from importlib.util import find_spec
from pathlib import Path
import subprocess

from .rswa_patch import AR_SPEC_PATH, MTP_PATCHED_HASHES, SPEC_PATH, digest, replace_sources, transform

FORK_REVISION = "ffe16470d144997cf25e6734c37e253990d8692a"
FORK_VERSION = "0.34.0+lel.pbd"
MTP_ORIGINAL = {
    SPEC_PATH: "34971403ac2d46b01fecd528529daf2942d013ad044e1391cdfd46abe4824ca6",
    AR_SPEC_PATH: "fb722001fd6f70c0202d4eacc6660a4fb01b265a45a286e4ed1c07c6dd623fa3",
}
MTP_PATCHED = {
    SPEC_PATH: "0692d788260f8ed46e30c3a254e7834e0a24fcb9e91ae802407a9c32dd400aa0",
    AR_SPEC_PATH: MTP_PATCHED_HASHES[AR_SPEC_PATH],
}
VISION_CONFIG_PATH = "vllm/model_executor/models/config.py"
VISION_CONFIG_ORIGINAL = "c5c162c635716e279fa8806c2b25c578b1489da096c4414cc667b1e11a9a1be2"
VISION_CONFIG_PATCHED = "7629a172279b44d21f7ca85575829cb69585b278c2914cd53dce21287b941952"
VISION_EAGER_GUARD = b'''        if not vllm_config.model_config.enforce_eager:
            vllm_config.model_config.enforce_eager = True
            logger.info("PBD: forcing enforce_eager=True for PBD runtime.")
'''
VISION_ONLY_GUARD = b'''        comp = vllm_config.compilation_config
        if comp.cudagraph_mm_encoder:
            from vllm.config.compilation import CompilationMode, CUDAGraphMode

            if (
                vllm_config.model_config.enforce_eager
                or comp.mode != CompilationMode.NONE
                or comp.cudagraph_mode != CUDAGraphMode.NONE
                or comp.compile_mm_encoder
            ):
                raise ValueError("PBD requires encoder-only CUDA graphs without torch.compile")
        elif not vllm_config.model_config.enforce_eager:
            vllm_config.model_config.enforce_eager = True
            logger.info("PBD: forcing enforce_eager=True for PBD runtime.")
'''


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


def verify_mtp_prefix(root, *, apply=False):
    changes = []
    for path, original in MTP_ORIGINAL.items():
        target = root / path
        source = target.read_bytes()
        actual = digest(source)
        if actual == MTP_PATCHED[path]:
            continue
        if actual != original:
            raise RuntimeError(f"Unexpected source hash for PBD MTP file {target}: {actual}")
        if not apply:
            raise RuntimeError("PBD MTP2/3 needs --apply-mtp; start with K=1 or patch the fork")
        patched = transform(path, source)
        if digest(patched) != MTP_PATCHED[path]:
            raise RuntimeError(f"Unexpected patched hash for {target}")
        changes.append((target, patched))
    replace_sources(changes)


def verify_vision_graph_patch(root, *, apply=False):
    target = root / VISION_CONFIG_PATH
    source = target.read_bytes()
    actual = digest(source)
    if actual == VISION_CONFIG_PATCHED:
        return
    if actual != VISION_CONFIG_ORIGINAL:
        raise RuntimeError(f"Unexpected source hash for PBD vision graph file {target}: {actual}")
    if not apply:
        raise RuntimeError("PBD vision CUDA graphs need --apply-vision-graph")
    if source.count(VISION_EAGER_GUARD) != 1:
        raise RuntimeError("Cannot identify the PBD eager guard uniquely")
    patched = source.replace(VISION_EAGER_GUARD, VISION_ONLY_GUARD)
    if digest(patched) != VISION_CONFIG_PATCHED:
        raise RuntimeError(f"Unexpected patched hash for {target}")
    replace_sources([(target, patched)])


def verify_pbd_runtime(*, multi_step=False, apply_mtp=False, vision_graph=False, apply_vision_graph=False):
    root = fork_checkout()
    if multi_step or apply_mtp:
        verify_mtp_prefix(root, apply=apply_mtp)
    if vision_graph or apply_vision_graph:
        verify_vision_graph_patch(root, apply=apply_vision_graph)
    try:
        import vllm._C_stable_libtorch  # noqa: F401
        from vllm.model_executor.models.config import PBDQwen35ForConditionalGenerationConfig  # noqa: F401
        from vllm.model_executor.models.qwen3_5_pbd import PBDQwen35ForConditionalGeneration, PBDQwen35MTP  # noqa: F401
    except ImportError as exc:
        raise RuntimeError("PBD model registration or CUDA extensions are missing from the fork") from exc
    return root


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply-mtp", action="store_true", help="Patch the editable fork for MTP2/3")
    parser.add_argument("--check-mtp", action="store_true", help="Check that MTP2/3 is ready")
    parser.add_argument("--apply-vision-graph", action="store_true", help="Allow CUDA graphs on the vision encoder only")
    parser.add_argument("--check-vision-graph", action="store_true", help="Check that the vision-only graph patch is installed")
    args = parser.parse_args()
    try:
        root = verify_pbd_runtime(
            multi_step=args.check_mtp, apply_mtp=args.apply_mtp,
            vision_graph=args.check_vision_graph, apply_vision_graph=args.apply_vision_graph,
        )
    except (RuntimeError, OSError) as exc:
        parser.exit(1, f"PBD: {exc}\n")
    print(f"PBD vLLM {FORK_VERSION} verified: {root}")
