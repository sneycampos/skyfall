#!/usr/bin/env python3
"""Fuse an RSI LoRA champion adapter directly into a standalone 4-bit MLX checkpoint.

Eliminates per-layer LoRA matmul overhead at inference time so `mlx_server.py`
can serve the fused model directly with `--model <fused-dir>` (no `--adapter`).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import mlx.core as mx
from mlx.utils import tree_unflatten
from mlx_lm import load
from mlx_lm.utils import save_config, save_model

sys.path.insert(0, str(Path(__file__).resolve().parent))
from generator import build_real_fixture_eval
from scorer import (
    apply_lora,
    benchmark_cached_fused_latency,
    load_lora_weights,
    resolve_target_token_ids,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Fuse RSI LoRA champion into standalone MLX model")
    parser.add_argument("--model", default="models/gemma-4-E2B-it-MLX-4bit")
    parser.add_argument("--adapter", required=True, help="Path to champion adapter directory")
    parser.add_argument("--out", required=True, help="Output directory for standalone fused MLX model")
    args = parser.parse_args()

    mx.set_memory_limit(11 * 1024**3)
    mx.set_wired_limit(8 * 1024**3)
    mx.set_cache_limit(1024 * 1024**2)

    repo_root = Path(__file__).resolve().parents[2]
    model_path = repo_root / args.model
    adapter_dir = repo_root / args.adapter
    out_dir = repo_root / args.out

    cfg = json.loads((adapter_dir / "adapter_config.json").read_text(encoding="utf-8"))
    rank = int(cfg.get("rank", 12))
    num_layers = int(cfg.get("num_layers", 8))

    t0 = time.perf_counter()
    model, tokenizer = load(str(model_path))
    apply_lora(model, rank=rank, num_layers=num_layers, scale=float(rank * 2), dropout=0.0, use_grad_checkpoint=False)
    load_lora_weights(model, adapter_dir)
    model.eval()

    # Fuse every LoRA layer in place back into quantized linear weights
    fused_modules = []
    for name, module in model.named_modules():
        if hasattr(module, "fuse"):
            fused_modules.append((name, module.fuse(dequantize=False)))
    if not fused_modules:
        raise RuntimeError("No LoRA modules found to fuse.")
    model.update_modules(tree_unflatten(fused_modules))
    mx.eval(model.parameters())
    print(f"Fused {len(fused_modules)} LoRA modules in {time.perf_counter() - t0:.2f}s", flush=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    save_model(out_dir, model)
    tokenizer.save_pretrained(str(out_dir))
    base_cfg = json.loads((model_path / "config.json").read_text(encoding="utf-8"))
    save_config(base_cfg, out_dir / "config.json")
    for extra in ("generation_config.json", "preprocessor_config.json", "processor_config.json", "chat_template.jinja"):
        src = model_path / extra
        if src.exists():
            (out_dir / extra).write_bytes(src.read_bytes())

    # Reload standalone fused model and verify speed
    del model
    mx.clear_cache()
    t1 = time.perf_counter()
    fused_model, fused_tok = load(str(out_dir))
    _, target_ids_mx = resolve_target_token_ids(fused_tok)
    fixtures = build_real_fixture_eval(repo_root)
    bench = benchmark_cached_fused_latency(fused_model, fused_tok, target_ids_mx, fixtures[0], runs=10)
    print(
        f"Verified standalone fused model ({out_dir}) loaded in {time.perf_counter() - t1:.2f}s | "
        f"cached fused single-call p50={bench['cached_fused_p50_ms']}ms "
        f"(prefill {bench['prefix_tokens']} toks = {bench['prefill_ms']}ms)",
        flush=True,
    )


if __name__ == "__main__":
    main()
