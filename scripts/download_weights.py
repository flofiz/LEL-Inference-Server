#!/usr/bin/env python3
"""Download the production Qwen3.5-2B distilled PBD+RSWA checkpoint from Hugging Face."""

import argparse
import os
from pathlib import Path
from huggingface_hub import snapshot_download

DEFAULT_REPO_ID = (
    "Paradoxis/Qwen3.5-4B-18122026-sft-html-full-v3072-pbd-distill27b-10m-ase-tables-v6"
)
DEFAULT_DEST = (
    "/home/fizainef/Weights/"
    "Qwen3.5-4B-18122026-sft-html-full-v3072-pbd-distill27b-10m-ase-tables-v6"
)
REQUIRED_FILES = (
    "config.json",
    "model.safetensors",
    "mtp_weights.safetensors",
    "box_head_state.pt",
    "pbd_config.json",
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-id", default=os.environ.get("HTR_HF_REPO", DEFAULT_REPO_ID))
    parser.add_argument("--dest", default=os.environ.get("HTR_MODEL_PATH", DEFAULT_DEST))
    parser.add_argument("--revision", default=None)
    args = parser.parse_args()

    dest = Path(args.dest).expanduser()
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {args.repo_id} -> {dest}")
    snapshot_download(
        repo_id=args.repo_id,
        revision=args.revision,
        local_dir=str(dest),
        ignore_patterns=["checkpoint-*", "checkpoint-*/*", "*.jsonl"],
    )
    import json
    missing = [name for name in REQUIRED_FILES if not (dest / name).is_file()]
    pbd_cfg_path = dest / "pbd_config.json"
    if pbd_cfg_path.is_file():
        pbd_cfg = json.loads(pbd_cfg_path.read_text(encoding="utf-8"))
        if pbd_cfg.get("allow_rswa") is not False and not (dest / "rswa_training.json").is_file():
            missing.append("rswa_training.json")
    if missing:
        raise RuntimeError(f"Downloaded checkpoint is missing required files: {missing}")
    print(f"Checkpoint verified ready at {dest}")


if __name__ == "__main__":
    main()
