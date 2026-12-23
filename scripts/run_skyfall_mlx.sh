#!/usr/bin/env bash
# 1-command local launcher for Skyfall powered by our standalone fused MLX RSI model.
# Runs 100% locally on 127.0.0.1 (never leaves your Mac).
#
# Usage:
#   bash scripts/run_skyfall_mlx.sh --app              # Start MLX server + launch SkyfallApp GUI
#   bash scripts/run_skyfall_mlx.sh act "Open Safari"  # Start MLX server (if needed) + run Skyfall CLI
#   bash scripts/run_skyfall_mlx.sh --status           # Check if MLX server is running
#   bash scripts/run_skyfall_mlx.sh --stop             # Stop background MLX server
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PORT="${SKYFALL_MLX_PORT:-8765}"
URL="http://127.0.0.1:${PORT}"
PID_FILE="/tmp/skyfall-mlx-${PORT}.pid"
LOG_FILE="/tmp/skyfall-mlx-${PORT}.log"

# Pick newest standalone fused RSI champion automatically unless overridden.
# If SKYFALL_HF_REPO is set and no local model is found, download it via hf CLI.
resolve_model() {
  if [[ -n "${SKYFALL_MLX_MODEL:-}" ]]; then
    echo "$SKYFALL_MLX_MODEL"
    return
  fi
  for cand in \
    "$ROOT/rsi-runs/rsi-v12/fused-model" \
    "$ROOT/rsi-runs/rsi-v11/fused-model" \
    "$ROOT/rsi-runs/rsi-v10/fused-model" \
    "$ROOT/rsi-runs/rsi-v9/fused-model" \
    "$ROOT/rsi-runs/rsi-v8/fused-model" \
    "$ROOT/models/skyfall-mlx-4bit-rsi" \
    "$ROOT/models/gemma-4-E2B-it-MLX-4bit"; do
    if [[ -f "$cand/config.json" ]]; then
      echo "$cand"
      return
    fi
  done
  if [[ -n "${SKYFALL_HF_REPO:-}" ]]; then
    local dest="$ROOT/models/skyfall-mlx-4bit-rsi"
    local hf_bin="$ROOT/.venv-rsi/bin/hf"
    [[ -x "$hf_bin" ]] || hf_bin="$(command -v hf || true)"
    if [[ -z "$hf_bin" ]]; then
      echo "Error: hf CLI not found; install huggingface-hub or set SKYFALL_MLX_MODEL." >&2
      exit 1
    fi
    echo "==> Downloading ${SKYFALL_HF_REPO} into ${dest}..." >&2
    "$hf_bin" download "$SKYFALL_HF_REPO" --local-dir "$dest" >&2
    echo "$dest"
    return
  fi
  echo "Error: no local MLX model found under $ROOT/rsi-runs or $ROOT/models (set SKYFALL_MLX_MODEL or SKYFALL_HF_REPO)" >&2
  exit 1
}

is_healthy() {
  curl -sf "${URL}/health" >/dev/null 2>&1
}

stop_server() {
  if [[ -f "$PID_FILE" ]]; then
    PID="$(cat "$PID_FILE")"
    if kill -0 "$PID" 2>/dev/null; then
      kill "$PID" 2>/dev/null || true
      echo "Stopped Skyfall MLX server (PID $PID)"
    fi
    rm -f "$PID_FILE"
  else
    echo "Skyfall MLX server is not running (no PID file at $PID_FILE)."
  fi
}

ensure_server() {
  if is_healthy; then
    return 0
  fi
  MODEL_DIR="$(resolve_model)"
  echo "==> Starting local Skyfall MLX server on ${URL}"
  echo "    Model: ${MODEL_DIR}"
  nohup "$ROOT/.venv-rsi/bin/python" -u "$ROOT/scripts/rsi/mlx_server.py" \
    --model "$MODEL_DIR" \
    --port "$PORT" > "$LOG_FILE" 2>&1 &
  SRV_PID=$!
  echo "$SRV_PID" > "$PID_FILE"
  for _ in $(seq 1 60); do
    if is_healthy; then
      echo "==> MLX server ready (PID $SRV_PID, log: $LOG_FILE)"
      return 0
    fi
    sleep 0.25
  done
  echo "Error: MLX server failed to become healthy. Check $LOG_FILE" >&2
  tail -n 20 "$LOG_FILE" >&2 || true
  exit 1
}

case "${1:-}" in
  --stop)
    stop_server
    exit 0
    ;;
  --status)
    if is_healthy; then
      echo "Skyfall MLX server RUNNING at ${URL} ($(curl -sf "${URL}/health"))"
    else
      echo "Skyfall MLX server STOPPED (${URL})"
    fi
    exit 0
    ;;
  --app|"")
    ensure_server
    APP_BUNDLE="$ROOT/build/Skyfall.app"
    if [[ ! -d "$APP_BUNDLE" ]]; then
      echo "==> Building Skyfall.app (release)..."
      bash "$ROOT/scripts/build_app.sh" --release
    fi
    echo "==> Launching Skyfall.app with SKYFALL_MLX_URL=${URL}"
    open -n --env "SKYFALL_MLX_URL=${URL}" "$APP_BUNDLE"
    ;;
  *)
    ensure_server
    export SKYFALL_MLX_URL="$URL"
    CLI_BIN="$ROOT/swift/.build/release/skyfall"
    if [[ ! -x "$CLI_BIN" ]]; then
      echo "==> Building skyfall CLI (release)..."
      swift build -c release --package-path "$ROOT/swift" --product skyfall
    fi
    exec "$CLI_BIN" "$@"
    ;;
esac
