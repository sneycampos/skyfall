#!/usr/bin/env bash
# Upload our standalone fused MLX RSI checkpoint to Hugging Face Hub.
#
# Prerequisites (run once):
#   .venv-rsi/bin/hf auth login
#
# Usage:
#   bash scripts/rsi/publish_hf.sh <hf-username>/gemma-4-E2B-skyfall-mlx-4bit-rsi
#   MODEL_DIR=rsi-runs/rsi-v12/fused-model bash scripts/rsi/publish_hf.sh <repo-id>
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
REPO_ID="${1:-}"
MODEL_DIR="${MODEL_DIR:-$ROOT/rsi-runs/rsi-v12/fused-model}"
HF_BIN="$ROOT/.venv-rsi/bin/hf"

if [[ -z "$REPO_ID" ]]; then
  echo "Usage: bash scripts/rsi/publish_hf.sh <hf-username>/<repo-name>" >&2
  exit 2
fi

if [[ ! -f "$MODEL_DIR/model.safetensors" ]]; then
  echo "Error: model.safetensors not found in $MODEL_DIR" >&2
  exit 1
fi

echo "==> Checking Hugging Face authentication..."
"$HF_BIN" auth whoami

echo "==> Creating repo (if needed): https://huggingface.co/${REPO_ID}"
"$HF_BIN" repos create "$REPO_ID" --repo-type model --exist-ok

echo "==> Uploading standalone fused model (${MODEL_DIR}) to ${REPO_ID}..."
"$HF_BIN" upload "$REPO_ID" "$MODEL_DIR" . \
  --repo-type model \
  --commit-message "Upload Skyfall MLX 4-bit Dual-Mode RSI fused checkpoint (rsi-v12)"

echo "==> Published: https://huggingface.co/${REPO_ID}"
