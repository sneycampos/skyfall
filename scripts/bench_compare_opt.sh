#!/usr/bin/env bash
# Reproducible Skyfall efficiency benchmark runner (M4 Pro / Apple Core AI NPU).
# Runs everyday, speed (uncached + vision-cache), 52 multi-step tasks, and 17-task eval.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT_DIR="${1:-$ROOT/build/bench-opt}"
RUNS="${RUNS:-10}"
mkdir -p "$OUT_DIR"

export SKYFALL_LITERT_LIB="${SKYFALL_LITERT_LIB:-$ROOT/build/runtime/lib/liblitert-lm.dylib}"
export SKYFALL_DISPATCH_LIB_DIR="${SKYFALL_DISPATCH_LIB_DIR:-$ROOT/build/runtime/lib}"

if [[ ! -f "$SKYFALL_LITERT_LIB" ]]; then
  echo "Runtime dylib not found at $SKYFALL_LITERT_LIB — run scripts/fetch_runtime.sh first." >&2
  exit 1
fi

echo "==> Building release binaries"
(cd "$ROOT/swift" && swift build -c release --product skyfall && swift build -c release --product skyfall-voice-bench)

BIN="$ROOT/swift/.build/release/skyfall"

echo "==> 1/4 bench everyday"
"$BIN" bench everyday --out "$OUT_DIR/everyday.json" | tail -n 15

echo "==> 2/4 bench speed (runs=$RUNS, uncached)"
"$BIN" bench speed --runs "$RUNS" --seed 1 --out "$OUT_DIR/speed.json" | tail -n 12

echo "==> 3/4 bench speed (runs=$RUNS, --vision-cache)"
"$BIN" bench speed --runs "$RUNS" --seed 1 --vision-cache --out "$OUT_DIR/speed_vcache.json" | tail -n 12

echo "==> 4/4 bench tasks (52 multi-step)"
"$BIN" bench tasks --out "$OUT_DIR/tasks.json" | tail -n 20

echo "==> eval_cascade.sh (17 tasks)"
bash "$ROOT/scripts/eval_cascade.sh" | tee "$OUT_DIR/eval_cascade.txt" | tail -n 20

echo "==> Results written to $OUT_DIR"
