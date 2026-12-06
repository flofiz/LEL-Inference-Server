#!/usr/bin/env python3
"""Download the production Qwen3.5-2B distilled PBD+RSWA checkpoint from Hugging Face."""

import argparse
import os
from pathlib import Path
from huggingface_hub import snapshot_download

DEFAULT_REPO_ID = (
    "Paradoxis/Qwen3.5-2B-05122026-sft-html-rswa-w512-v3072-preprune-t25d1-pbd-distill27b"
)
DEFAULT_DEST = (
    "/home/fizainef/Weights/"
    "Qwen3.5-2B-05122026-sft-html-rswa-w512-v3072-preprune-t25d1-pbd-distill27b"
)
REQUIRED_FILES = (
    "config.json",
    "model.safetensors",
    "mtp_weights.safetensors",
    "box_head_state.pt",
    "pbd_config.json",
    "rswa_training.json",
    "vision_pruning.json",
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
    missing = [name for name in REQUIRED_FILES if not (dest / name).is_file()]
    if missing:
        raise RuntimeError(f"Downloaded checkpoint is missing required files: {missing}")
    print(f"Checkpoint verified ready at {dest}")


if __name__ == "__main__":
    main()
