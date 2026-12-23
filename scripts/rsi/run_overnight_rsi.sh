#!/usr/bin/env bash
# Safe, resumable Skyfall MLX QLoRA RSI runner + automatic end-to-end Skyfall CLI benchmark.
# Usage:
#   bash scripts/rsi/run_overnight_rsi.sh rsi-v5 6
#   RESUME=1 bash scripts/rsi/run_overnight_rsi.sh rsi-v5 25
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
RUN_NAME="${1:-rsi-v5}"
GENS="${2:-6}"
RESUME_FLAG=()
[[ "${RESUME:-0}" == "1" ]] && RESUME_FLAG=(--resume)
TEACHER_FLAG=()
[[ -n "${TEACHER_DATA:-}" ]] && TEACHER_FLAG=(--teacher-data "$TEACHER_DATA")
INIT_FLAG=()
[[ -n "${INIT_ADAPTER:-}" ]] && INIT_FLAG=(--init-adapter "$INIT_ADAPTER")
EXTRA_EVAL_FLAG=()
[[ -n "${EXTRA_EVAL:-}" ]] && EXTRA_EVAL_FLAG=(--extra-eval "$EXTRA_EVAL")
LR_VAL="${LR:-5.5e-5}"
EPOCHS_VAL="${EPOCHS:-2}"
ROLLOUT_VAL="${ROLLOUT_SIZE:-160}"
MAX_TRAIN_VAL="${MAX_TRAIN:-140}"
MAX_GPU_VAL="${MAX_GPU_GB:-11.0}"
MAX_WIRED_VAL="${MAX_WIRED_GB:-8.0}"
CACHE_MB_VAL="${CACHE_MB:-1536}"
YIELD_MS_VAL="${GPU_YIELD_MS:-10}"

echo "==> Running Skyfall Joint RSI ($RUN_NAME, target=$GENS gens, epochs=$EPOCHS_VAL, lr=$LR_VAL, GPU<=${MAX_GPU_VAL}GB, wired<=${MAX_WIRED_VAL}GB)"
nice -n 10 "$ROOT/.venv-rsi/bin/python" -u "$ROOT/scripts/rsi/rsi_loop.py" \
  --run "$RUN_NAME" \
  --generations "$GENS" \
  --heldout-size 160 \
  --rollout-size "$ROLLOUT_VAL" \
  --replay-cap 90 \
  --max-train-samples "$MAX_TRAIN_VAL" \
  --epochs "$EPOCHS_VAL" \
  --rank 12 \
  --num-layers 8 \
  --lr "$LR_VAL" \
  --grad-accum 4 \
  --max-gpu-gb "$MAX_GPU_VAL" \
  --max-wired-gb "$MAX_WIRED_VAL" \
  --cache-mb "$CACHE_MB_VAL" \
  --gpu-yield-ms "$YIELD_MS_VAL" \
  ${TEACHER_FLAG[@]+"${TEACHER_FLAG[@]}"} \
  ${INIT_FLAG[@]+"${INIT_FLAG[@]}"} \
  ${EXTRA_EVAL_FLAG[@]+"${EXTRA_EVAL_FLAG[@]}"} \
  ${RESUME_FLAG[@]+"${RESUME_FLAG[@]}"}

OUT_DIR="$ROOT/rsi-runs/$RUN_NAME/cli-bench"
mkdir -p "$OUT_DIR"

echo "==> Starting local loopback MLX server for champion ($RUN_NAME)"
"$ROOT/.venv-rsi/bin/python" -u "$ROOT/scripts/rsi/mlx_server.py" \
  --adapter "$ROOT/rsi-runs/$RUN_NAME/champion" \
  --port 8765 > "$OUT_DIR/mlx_server.log" 2>&1 &
SRV_PID=$!
trap 'kill $SRV_PID 2>/dev/null || true' EXIT

for _ in $(seq 1 40); do
  curl -sf http://127.0.0.1:8765/health >/dev/null && break
  sleep 0.5
done

export SKYFALL_MLX_URL="http://127.0.0.1:8765"
BIN="$ROOT/swift/.build/release/skyfall"

echo "==> 1/4 bench speed (runs=10, uncached)"
"$BIN" bench speed --runs 10 --seed 1 --out "$OUT_DIR/speed.json" | tail -n 10

echo "==> 2/4 bench speed (runs=10, --vision-cache)"
"$BIN" bench speed --runs 10 --seed 1 --vision-cache --out "$OUT_DIR/speed_vcache.json" | tail -n 10

echo "==> 3/4 bench tasks (52 multi-step)"
"$BIN" bench tasks --out "$OUT_DIR/tasks.json" | tail -n 22

echo "==> 4/4 eval_cascade.sh (17 tasks)"
bash "$ROOT/scripts/eval_cascade.sh" | tee "$OUT_DIR/eval_cascade.txt" | tail -n 22

echo "==> Fusing winning LoRA champion into standalone 4-bit MLX checkpoint"
"$ROOT/.venv-rsi/bin/python" -u "$ROOT/scripts/rsi/fuse_champion.py" \
  --adapter "$ROOT/rsi-runs/$RUN_NAME/champion" \
  --out "$ROOT/rsi-runs/$RUN_NAME/fused-model"

echo "==> Done! Report: $ROOT/rsi-runs/$RUN_NAME/REPORT.md | CLI bench: $OUT_DIR | Fused: $ROOT/rsi-runs/$RUN_NAME/fused-model"
