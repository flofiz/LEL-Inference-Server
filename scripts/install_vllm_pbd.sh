#!/usr/bin/env bash
# Install the Python/Triton fork over an already synchronized Linux CUDA venv.
set -euo pipefail
cd "$(dirname "$0")/.."
python_bin="$PWD/.venv/bin/python"
fork="${VLLM_PBD_DIR:-$PWD/../vllm-pbd}"
branch=feat/qwen35-vit-sparse
revision=babf83da392f9206592fa7a295a82ac667005af5
wheel_name=vllm-0.34.0-cp38-abi3-manylinux_2_28_x86_64.whl
wheel_hash=79ca4b3cd74aec08c4bf476bdf0cb15735b605ae5368526a2faae1e30f044ca2
wheel_dir="${XDG_CACHE_HOME:-$HOME/.cache}/lel-vllm-pbd"
wheel="$wheel_dir/$wheel_name"

if [[ "$(uname -s)-$(uname -m)" != Linux-x86_64 || ! -x "$python_bin" ]]; then
    echo 'Use Linux x86-64 and run uv sync before the first installation.' >&2
    exit 1
fi
if [[ ! -e "$fork" ]]; then
    git clone --branch "$branch" --single-branch https://github.com/flofiz/vllm.git "$fork"
    git -C "$fork" checkout --detach "$revision"
fi
if [[ "$(git -C "$fork" rev-parse HEAD)" != "$revision" ]]; then
    if [[ -n "$(git -C "$fork" status --porcelain --untracked-files=no)" ]]; then
        echo "Existing checkout $fork has local modifications and HEAD != $revision." >&2
        echo "Run 'git -C \"$fork\" restore .' (e.g. to drop old runtime patches) and retry, or set VLLM_PBD_DIR." >&2
        exit 1
    fi
    git -C "$fork" fetch origin "$branch"
    git -C "$fork" checkout --detach "$revision"
fi
mkdir -p "$wheel_dir"
if [[ ! -f "$wheel" ]]; then
    part="$(mktemp "$wheel_dir/download.XXXXXX")"
    trap 'rm -f -- "$part"' EXIT
    curl --fail --location --output "$part" \
        "https://files.pythonhosted.org/packages/0b/2c/55f3b76ceadbfc6d515f16b1c17e2e69136c8e54d47be2a94b9f7326f9bb/$wheel_name"
    printf '%s  %s\n' "$wheel_hash" "$part" | sha256sum --check --status
    mv -- "$part" "$wheel"
    trap - EXIT
fi
printf '%s  %s\n' "$wheel_hash" "$wheel" | sha256sum --check

"$python_bin" -c 'import torch; assert torch.__version__ == "2.14.0+cu130", torch.__version__'
uv pip install --python "$python_bin" 'setuptools>=77.0.3,<81' 'setuptools-scm>=8.0' \
    'setuptools-rust>=1.9.0' 'packaging>=24.2' 'cmake>=3.26.1' ninja wheel jinja2
# The fork has dynamic metadata. Do not inherit the stock project's
# match-runtime build dependency; the checked CUDA torch is already installed.
VLLM_USE_PRECOMPILED=1 VLLM_VERSION_OVERRIDE=0.34.0+lel.pbd VLLM_PRECOMPILED_WHEEL_LOCATION="$wheel" \
    uv --no-config pip install --python "$python_bin" -e "$fork" --reinstall-package vllm --no-build-isolation --no-deps
PYTHONPATH="$PWD/src" "$python_bin" -m inference.pbd_runtime --check-mtp
