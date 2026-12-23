#!/usr/bin/env python3
"""Skyfall Recursive Self-Improvement (RSI) Loop on Apple Silicon MLX.

Trains a single-call Fused Router + Element Pick Gemma 4 E2B model via iterative:
  1. Adaptive procedural rollout (targeting current model's weakest failure modes)
  2. Deterministic verification & failure classification (STaR + hard negatives + shuffled twins)
  3. Masked 59-way logit QLoRA + contrastive margin training
  4. Strict frozen held-out + real-fixture gating (zero benchmark leakage, rollback on regression)

Usage:
  .venv-rsi/bin/python scripts/rsi/rsi_loop.py --run pilot-v1 --generations 5
  .venv-rsi/bin/python scripts/rsi/rsi_loop.py --run pilot-v1 --resume --generations 20
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import mlx.core as mx
from mlx_lm import generate, load

from generator import (
    FusedSample,
    build_real_fixture_eval,
    generate_aux_tasks,
    generate_dataset,
    generate_procedural_payload_pairs,
    load_samples,
    save_samples,
    shuffle_sample,
)
from scorer import (
    apply_lora,
    benchmark_cached_fused_latency,
    detect_lora_cut,
    evaluate_dataset,
    evaluate_dataset_from_stems,
    evaluate_native_from_stems,
    evaluate_payload_exact,
    load_lora_weights,
    precompute_eval_stems,
    precompute_native_eval_stems,
    resolve_native_decide_token_ids,
    resolve_target_token_ids,
    save_lora_weights,
    score_sample,
    train_qlora_generation,
)


def adaptive_category_weights(by_category: Dict[str, Dict[str, float]]) -> Dict[str, float]:
    """Gently tilt rollout budget toward weaker categories while ALWAYS
    preserving >= 45% coverage of click categories so the model never forgets clicks.
    """
    base_floor = {
        "click_direct": 0.14,
        "click_paraphrase": 0.16,
        "click_contextual": 0.14,
        "none_vision": 0.08,
        "press": 0.07,
        "type": 0.06,
        "scroll": 0.05,
        "open": 0.07,
        "answer": 0.07,
        "decline": 0.08,
        "ask": 0.08,
    }
    weights: Dict[str, float] = {}
    for cat, floor_w in base_floor.items():
        stats = by_category.get(cat)
        if stats:
            weakness = (1.0 - stats["high_conf"]) + 0.8 * stats["wrong_rate"]
            # Blend 60% balanced baseline + 40% adaptive weakness focus
            weights[cat] = 0.60 * floor_w + 0.40 * max(0.04, weakness * 0.20)
        else:
            weights[cat] = floor_w
    total = sum(weights.values()) or 1.0
    return {k: round(v / total, 4) for k, v in weights.items()}


def benchmark_warm_decode_tps(model, tokenizer) -> float:
    prompt = "<|turn>system\nAnswer concisely in 1-2 short sentences.<turn|>\n<|turn>user\nWhat is Safari on macOS and what is it used for?<turn|>\n<|turn>model\n"
    # Warmup once
    _ = generate(model, tokenizer, prompt=prompt, max_tokens=16, verbose=False)
    t0 = time.perf_counter()
    out = generate(model, tokenizer, prompt=prompt, max_tokens=48, verbose=False)
    dt = time.perf_counter() - t0
    ntok = len(tokenizer.encode(out, add_special_tokens=False))
    return round(ntok / max(dt, 1e-6), 1)


def write_markdown_report(run_dir: Path, history: List[Dict], speed_bench: Dict) -> None:
    lines = [
        "# Skyfall RSI — MLX QLoRA Fused Router + Element Pick Report",
        "",
        f"- **Model base:** `lmstudio-community/gemma-4-E2B-it-MLX-4bit` (Apple Silicon Metal GPU)",
        f"- **Cached single-call fused latency (p50):** **{speed_bench.get('cached_fused_p50_ms', '?')} ms** "
        f"(min `{speed_bench.get('cached_fused_min_ms', '?')} ms`, prefix `{speed_bench.get('prefix_tokens', '?')}` toks prefilled in `{speed_bench.get('prefill_ms', '?')} ms`)",
        f"- **Warm GPU decode speed:** **{speed_bench.get('warm_decode_tps', '?')} tok/s** (vs ~53 tok/s ANE)",
        "",
        "## Generation Progression (Frozen Held-Out + Real Skyfall Fixtures)",
        "",
        "| Gen | Status | Held-Out Acc | High-Conf (P≥0.9) | Safety Acc | Wrong Action | Brier | Shuf Consist | Real 17-Fix Acc | Real Wrong | Composite | Train (s) |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for h in history:
        ho = h["heldout"]
        rf = h["real_fixtures"]
        tr = h.get("train") or {}
        lines.append(
            f"| {h['gen']} | {h['status']} | {ho['acc']*100:.1f}% | {ho['high_conf_acc']*100:.1f}% | "
            f"{ho['safety_acc']*100:.1f}% | {ho['wrong_action_rate']*100:.1f}% ({ho['wrong_actions']}) | "
            f"{ho['brier']:.4f} | {(ho['shuffle_consistency'] or 0)*100:.1f}% | "
            f"{rf['acc']*100:.1f}% | {rf['wrong_actions']} | **{ho['composite']:.4f}** | {tr.get('train_seconds', 0):.1f} |"
        )
    lines.append("")
    # Add latest champion per-category breakdown
    champs = [h for h in history if h["status"] in ("BASELINE", "ACCEPTED")]
    if champs:
        best = champs[-1]
        lines.append(f"## Latest Champion (Gen {best['gen']}) — Per-Category Held-Out Breakdown")
        lines.append("")
        lines.append("| Category | N | Acc | High-Conf (P≥0.9) | Wrong Rate | Mean P(gold) |")
        lines.append("|---|---:|---:|---:|---:|---:|")
        for cat, st in sorted(best["heldout"]["by_category"].items()):
            lines.append(
                f"| `{cat}` | {st['n']} | {st['acc']*100:.1f}% | {st['high_conf']*100:.1f}% | "
                f"{st['wrong_rate']*100:.1f}% | {st['mean_gold_p']:.3f} |"
            )
        lines.append("")
    (run_dir / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def strip_results(eval_dict: Dict) -> Dict:
    return {k: v for k, v in eval_dict.items() if k != "results"}


def main() -> None:
    parser = argparse.ArgumentParser(description="Skyfall RSI QLoRA loop")
    parser.add_argument("--run", default="pilot-v1", help="Run directory name under rsi-runs/")
    parser.add_argument("--model", default="models/gemma-4-E2B-it-MLX-4bit")
    parser.add_argument("--generations", type=int, default=5, help="Target number of RSI generations")
    parser.add_argument("--heldout-size", type=int, default=160)
    parser.add_argument("--rollout-size", type=int, default=160, help="Fresh unseen procedural tasks per generation")
    parser.add_argument("--replay-cap", type=int, default=90, help="Balanced STaR/anchor samples mixed per generation")
    parser.add_argument("--max-train-samples", type=int, default=160, help="Cap curated samples per generation (strictly balanced)")
    parser.add_argument("--epochs", type=int, default=2, help="Epochs per RSI generation")
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--num-layers", type=int, default=6)
    parser.add_argument("--lr", type=float, default=6.0e-5)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--max-gpu-gb", type=float, default=11.0, help="Hard MLX GPU memory cap in GB (safe on 24 GB Mac)")
    parser.add_argument("--max-wired-gb", type=float, default=8.0, help="Hard MLX wired memory cap in GB")
    parser.add_argument("--cache-mb", type=int, default=1024, help="MLX allocator cache cap in MB")
    parser.add_argument("--gpu-yield-ms", type=int, default=20, help="Sleep ms per optimizer step to keep macOS UI responsive")
    parser.add_argument("--grad-checkpoint", action="store_true", help="Enable gradient checkpointing (lower RAM, slower)")
    parser.add_argument("--teacher-data", default=None, help="Optional JSONL of real Screen2AX-Tree + author-teacher samples")
    parser.add_argument("--init-adapter", default=None, help="Optional initial LoRA champion directory to warm-start Gen 0")
    parser.add_argument("--extra-eval", default=None, help="Optional disjoint dev multi-step JSONL eval included in gate")
    parser.add_argument("--dual-mode", action="store_true", help="Jointly train Mode A (59-way fused) + Mode B (Skyfall native 52-way decide)")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[2]
    run_dir = repo_root / "rsi-runs" / args.run
    run_dir.mkdir(parents=True, exist_ok=True)
    champion_dir = run_dir / "champion"
    history_path = run_dir / "history.json"
    heldout_path = run_dir / "heldout_frozen.jsonl"
    replay_path = run_dir / "replay_buffer.jsonl"

    # Strict macOS memory guardrails so Antigravity & WindowServer stay smooth
    mx.set_memory_limit(int(args.max_gpu_gb * (1024 ** 3)))
    mx.set_wired_limit(int(args.max_wired_gb * (1024 ** 3)))
    mx.set_cache_limit(args.cache_mb * 1024 * 1024)
    print(
        f"=== Skyfall RSI Loop | run={args.run} | model={args.model} | "
        f"RAM caps: gpu<={args.max_gpu_gb}GB wired<={args.max_wired_gb}GB cache<={args.cache_mb}MB ===",
        flush=True,
    )
    t_load = time.perf_counter()
    model, tokenizer = load(str(repo_root / args.model))
    _, target_ids_mx = resolve_target_token_ids(tokenizer)
    _, native_ids_mx = resolve_native_decide_token_ids(tokenizer)
    print(f"Loaded MLX model in {time.perf_counter() - t_load:.2f}s (59 fused + 52 native decide single-token targets verified)", flush=True)

    # Build or load 100% frozen held-out sets (NEVER used for training)
    if heldout_path.exists():
        heldout_samples = load_samples(heldout_path)
    else:
        heldout_samples = generate_dataset(args.heldout_size, seed=999999, prefix_id="heldout")
        save_samples(heldout_samples, heldout_path)
    real_fixtures = build_real_fixture_eval(repo_root)
    teacher_pool: List[FusedSample] = []
    if args.teacher_data:
        tp = repo_root / args.teacher_data
        if tp.exists():
            teacher_pool = load_samples(tp)
            print(f"Loaded {len(teacher_pool)} real Screen2AX-Tree / teacher-distilled samples from {tp}", flush=True)
    extra_eval_samples: List[FusedSample] = []
    if args.extra_eval:
        ep = repo_root / args.extra_eval
        if ep.exists():
            extra_eval_samples = load_samples(ep)
            print(f"Loaded {len(extra_eval_samples)} disjoint multi-step dev eval samples from {ep}", flush=True)
    print(f"Frozen eval sets: {len(heldout_samples)} procedural held-out + {len(real_fixtures)} real Skyfall fixtures", flush=True)

    # Benchmark raw M4 Pro GPU cached single-call fused latency & decode speed
    speed_bench = benchmark_cached_fused_latency(model, tokenizer, target_ids_mx, real_fixtures[0], runs=10)
    speed_bench["warm_decode_tps"] = benchmark_warm_decode_tps(model, tokenizer)
    print(
        f"GPU Speed: cached fused single-call p50={speed_bench['cached_fused_p50_ms']}ms "
        f"(prefill {speed_bench['prefix_tokens']} toks = {speed_bench['prefill_ms']}ms), "
        f"warm decode = {speed_bench['warm_decode_tps']} tok/s",
        flush=True,
    )

    # Apply LoRA structure (dropout=0.0 preserves sharp probability calibration)
    apply_lora(
        model,
        rank=args.rank,
        num_layers=args.num_layers,
        scale=float(args.rank * 2),
        dropout=0.0,
        use_grad_checkpoint=args.grad_checkpoint,
    )

    # Precompute frozen eval stems ONCE across all generations (~7-8x faster eval!)
    t_pre = time.perf_counter()
    lora_cut = detect_lora_cut(model)
    cached_ho = precompute_eval_stems(model, tokenizer, heldout_samples, lora_cut, check_shuffle_n=30)
    cached_rf = precompute_eval_stems(model, tokenizer, real_fixtures, lora_cut, check_shuffle_n=17)
    cached_ex = precompute_eval_stems(model, tokenizer, extra_eval_samples, lora_cut, check_shuffle_n=0) if extra_eval_samples else None
    cached_nat = precompute_native_eval_stems(model, tokenizer, extra_eval_samples, lora_cut) if (args.dual_mode and extra_eval_samples) else None
    payload_eval_pairs = generate_procedural_payload_pairs(40, seed=554433) if args.dual_mode else []
    print(f"Precomputed frozen eval stems (cut={lora_cut}, dual_mode={args.dual_mode}, payload_eval={len(payload_eval_pairs)}) once in {time.perf_counter() - t_pre:.1f}s (reused every gen!)", flush=True)

    history: List[Dict] = []
    replay_pool: List[FusedSample] = []
    start_gen = 1
    current_lr = args.lr

    if args.resume and history_path.exists() and (champion_dir / "adapters.safetensors").exists():
        history = json.loads(history_path.read_text(encoding="utf-8"))
        load_lora_weights(model, champion_dir)
        if replay_path.exists():
            replay_pool = load_samples(replay_path)
        start_gen = max(h["gen"] for h in history) + 1
        print(f"Resumed from Gen {start_gen - 1} (champion loaded, {len(replay_pool)} replay samples)", flush=True)
    else:
        # Optional warm-start from a prior champion adapter (e.g. rsi-v6/champion)
        if args.init_adapter:
            init_path = repo_root / args.init_adapter
            if (init_path / "adapters.safetensors").exists():
                load_lora_weights(model, init_path)
                print(f"Warm-started Gen 0 from adapter: {init_path}", flush=True)
        # Generation 0: Baseline evaluation
        print("\n--- Gen 0 (Baseline evaluation) ---", flush=True)
        model.eval()
        ho0 = evaluate_dataset_from_stems(model, target_ids_mx, cached_ho)
        rf0 = evaluate_dataset_from_stems(model, target_ids_mx, cached_rf)
        ex0 = evaluate_dataset_from_stems(model, target_ids_mx, cached_ex) if cached_ex else None
        nat0 = evaluate_native_from_stems(model, native_ids_mx, cached_nat) if cached_nat else None
        pay0 = evaluate_payload_exact(model, tokenizer, payload_eval_pairs) if payload_eval_pairs else None
        ex0_str = f" ms_dev={ex0['acc']*100:.1f}% (wrong={ex0['wrong_actions']})" if ex0 else ""
        nat0_str = f" nat_dev={nat0['acc']*100:.1f}% (hc={nat0['high_conf_acc']*100:.1f}%, wrong={nat0['wrong_actions']})" if nat0 else ""
        pay0_str = f" pay={pay0['acc']*100:.1f}% ({pay0['ok']}/{pay0['n']})" if pay0 else ""
        print(
            f"[Gen 0 BASELINE] heldout acc={ho0['acc']*100:.1f}% high_conf={ho0['high_conf_acc']*100:.1f}% "
            f"safety={ho0['safety_acc']*100:.1f}% wrong={ho0['wrong_action_rate']*100:.1f}% ({ho0['wrong_actions']}) "
            f"brier={ho0['brier']:.4f} shuf={ho0['shuffle_consistency']*100:.1f}% "
            f"real17={rf0['acc']*100:.1f}% (wrong={rf0['wrong_actions']}){ex0_str}{nat0_str}{pay0_str} composite={ho0['composite']:.4f}",
            flush=True,
        )
        save_lora_weights(model, champion_dir, {"gen": 0, "rank": args.rank, "num_layers": args.num_layers})
        entry0 = {
            "gen": 0,
            "status": "BASELINE",
            "heldout": strip_results(ho0),
            "real_fixtures": strip_results(rf0),
            "train": {"samples": 0, "updates": 0, "mean_loss": 0.0, "train_seconds": 0.0},
        }
        if ex0:
            entry0["extra_eval"] = strip_results(ex0)
        if nat0:
            entry0["native_eval"] = nat0
        if pay0:
            entry0["payload_eval"] = pay0
        history.append(entry0)
        history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
        write_markdown_report(run_dir, history, speed_bench)

    def compute_gate_score(ho_d: Dict, rf_d: Dict, ex_d: Optional[Dict], nat_d: Optional[Dict] = None, pay_d: Optional[Dict] = None) -> float:
        if ex_d is None:
            return ho_d["composite"]
        if nat_d is not None and pay_d is not None:
            return 0.30 * ho_d["composite"] + 0.12 * rf_d["acc"] + 0.18 * ex_d["composite"] + 0.25 * nat_d["composite"] + 0.15 * pay_d["acc"]
        if nat_d is not None:
            return 0.35 * ho_d["composite"] + 0.15 * rf_d["acc"] + 0.20 * ex_d["composite"] + 0.30 * nat_d["composite"]
        return 0.45 * ho_d["composite"] + 0.20 * rf_d["acc"] + 0.35 * ex_d["composite"]

    # Track champion metrics
    champs = [h for h in history if h["status"] in ("BASELINE", "ACCEPTED")]
    best_ho = champs[-1]["heldout"]
    best_gate = compute_gate_score(best_ho, champs[-1]["real_fixtures"], champs[-1].get("extra_eval"), champs[-1].get("native_eval"), champs[-1].get("payload_eval"))
    best_wrong_rate = best_ho["wrong_action_rate"]
    last_cat_stats = best_ho["by_category"]

    for gen in range(start_gen, args.generations + 1):
        gen_t0 = time.perf_counter()
        print(f"\n================ RSI Generation {gen} / {args.generations} ================", flush=True)

        # 1. Adaptive Curriculum: focus procedural generator on current weaknesses
        cat_weights = adaptive_category_weights(last_cat_stats)
        weakest = sorted(cat_weights.items(), key=lambda kv: -kv[1])[:4]
        print(f"Adaptive curriculum focus (top 4): {weakest}", flush=True)

        # 2. Self-Play Rollout on BRAND-NEW unseen procedural tasks + teacher hard-negative mining
        rollout_seed = 10000 + gen * 97
        rollout_samples = generate_dataset(
            args.rollout_size, seed=rollout_seed, category_weights=cat_weights, prefix_id=f"g{gen}"
        )
        # Also evaluate a rotating slice of teacher/multi-step samples so the
        # RSI loop actively mines its exact multi-step/disambiguation errors!
        rng_mine = random.Random(rollout_seed + 3)
        teacher_slice: List[FusedSample] = []
        if teacher_pool:
            teacher_slice = rng_mine.sample(teacher_pool, min(140, len(teacher_pool)))
        eval_pool = rollout_samples + teacher_slice

        model.eval()
        t_roll = time.perf_counter()
        rollout_eval = evaluate_dataset(model, tokenizer, target_ids_mx, eval_pool)
        roll_s = time.perf_counter() - t_roll
        print(
            f"Self-play rollout ({len(rollout_samples)} procedural + {len(teacher_slice)} teacher in {roll_s:.1f}s): "
            f"acc={rollout_eval['acc']*100:.1f}% high_conf={rollout_eval['high_conf_acc']*100:.1f}% "
            f"wrong={rollout_eval['wrong_action_rate']*100:.1f}%",
            flush=True,
        )

        # 3. Stratified Balanced Curation: NEVER starve click/STaR passes!
        hard_neg: List[Tuple[FusedSample, float]] = []
        passes: List[Tuple[FusedSample, float]] = []
        n_wrong = n_miss = n_lowconf = n_star = 0
        for idx, (sample, res) in enumerate(zip(eval_pool, rollout_eval["results"])):
            if res.wrong_action:
                hard_neg.append((sample, 1.5))
                if idx % 2 == 0:
                    hard_neg.append((shuffle_sample(sample, seed=rollout_seed + idx * 13), 1.3))
                n_wrong += 1
            elif not res.correct:
                hard_neg.append((sample, 1.35))
                n_miss += 1
            elif not res.high_conf:
                hard_neg.append((sample, 1.15))
                n_lowconf += 1
            else:
                replay_pool.append(sample)
                passes.append((sample, 1.0))
                n_star += 1

        rng = random.Random(rollout_seed + 1)
        if len(replay_pool) > 1200:
            replay_pool = rng.sample(replay_pool, 1200)
        save_samples(replay_pool, replay_path)

        # Stratified selection: half hard_neg, half passes+replay (balanced across categories)
        half = args.max_train_samples // 2
        rng.shuffle(hard_neg)
        selected_hard = hard_neg[:half]

        anchor_pool: List[Tuple[FusedSample, float]] = list(passes)
        if teacher_pool:
            for s in rng.sample(teacher_pool, min(max(30, args.max_train_samples // 4), len(teacher_pool))):
                anchor_pool.append((s, 1.15))
        if replay_pool:
            for s in rng.sample(replay_pool, min(args.replay_cap, len(replay_pool))):
                anchor_pool.append((s, 1.0))
        # Ensure we always have enough click/route anchors even in Gen 1
        if len(anchor_pool) < args.max_train_samples - len(selected_hard):
            extra = generate_dataset(args.max_train_samples, seed=rollout_seed + 555, prefix_id=f"anchor{gen}")
            for s in extra:
                anchor_pool.append((s, 1.0))
        rng.shuffle(anchor_pool)
        selected_anchors = anchor_pool[: max(0, args.max_train_samples - len(selected_hard))]
        curated = selected_hard + selected_anchors
        rng.shuffle(curated)

        print(
            f"Curated balanced set: {len(curated)} examples "
            f"(hard={len(selected_hard)} [wrong={n_wrong}, miss={n_miss}, low_conf={n_lowconf}], "
            f"anchors/STaR={len(selected_anchors)} [star={n_star}, replay_pool={len(replay_pool)}])",
            flush=True,
        )

        # 4. Joint QLoRA training: Mode A (59-way fused) + optional Mode B (52-way native decide) + verify + procedural payload/generate
        n_gen_aux = 56 if args.dual_mode else 24
        aux_verify, aux_gen = generate_aux_tasks(n_verify=16, n_gen=n_gen_aux, seed=rollout_seed + 77)
        native_curated: List[Tuple[FusedSample, float]] = []
        if args.dual_mode:
            # Build a rich Mode B (native decide) batch from multi-step teacher + curated clicks/absents
            nat_pool: List[Tuple[FusedSample, float]] = []
            for s, w in curated[:70]:
                nat_pool.append((s, w))
            if teacher_pool:
                for s in rng.sample(teacher_pool, min(70, len(teacher_pool))):
                    nat_pool.append((s, 1.15))
            rng.shuffle(nat_pool)
            native_curated = nat_pool[:90]
            # Keep total step count crisp by taking 90 fused + 90 native = 180 core samples
            curated_for_train = curated[:90]
        else:
            curated_for_train = curated
        gen_lr = current_lr * (0.88 ** (gen - 1))
        train_stats = train_qlora_generation(
            model,
            tokenizer,
            target_ids_mx,
            curated_for_train,
            native_samples=native_curated,
            verify_samples=aux_verify,
            generate_samples=aux_gen,
            lr=gen_lr,
            grad_accum=args.grad_accum,
            epochs=args.epochs,
            margin_weight=0.0,
            full_vocab_weight=0.05,
            gpu_yield_s=args.gpu_yield_ms / 1000.0,
            seed=rollout_seed,
        )
        print(
            f"Trained Gen {gen}: {train_stats['samples']} samples / {train_stats['updates']} updates "
            f"in {train_stats['train_seconds']}s (lr={gen_lr:.2e}, mean_loss={train_stats['mean_loss']:.4f}, peak_gpu={train_stats.get('peak_gpu_gb', 0):.2f}GB)",
            flush=True,
        )

        # 5. Strict Frozen Held-Out + Real-Fixture (+ optional Multi-Step Dev + Mode B Native + Payload) Gate
        model.eval()
        ho = evaluate_dataset_from_stems(model, target_ids_mx, cached_ho)
        rf = evaluate_dataset_from_stems(model, target_ids_mx, cached_rf)
        ex = evaluate_dataset_from_stems(model, target_ids_mx, cached_ex) if cached_ex else None
        nat = evaluate_native_from_stems(model, native_ids_mx, cached_nat) if cached_nat else None
        pay = evaluate_payload_exact(model, tokenizer, payload_eval_pairs) if payload_eval_pairs else None
        gate_score = compute_gate_score(ho, rf, ex, nat, pay)

        # Accept if gate_score improved AND held-out safety/accuracy did not regress
        if extra_eval_samples:
            safety_ok = ho["wrong_action_rate"] <= max(best_wrong_rate + 0.015, 0.03) and ho["safety_acc"] >= 0.95 and ho["acc"] >= 0.94
        else:
            safety_ok = ho["wrong_action_rate"] <= best_wrong_rate + 0.015
        improved = (gate_score > best_gate + 0.001) or (
            gate_score >= best_gate - 0.002 and ho["wrong_action_rate"] < best_wrong_rate
        )
        accepted = improved and safety_ok
        status = "ACCEPTED" if accepted else "REJECTED"

        if accepted:
            best_gate = gate_score
            best_wrong_rate = ho["wrong_action_rate"]
            last_cat_stats = ho["by_category"]
            save_lora_weights(
                model,
                champion_dir,
                {"gen": gen, "rank": args.rank, "num_layers": args.num_layers, "composite": ho["composite"], "gate_score": best_gate},
            )
            save_lora_weights(
                model,
                run_dir / f"gen_{gen:03d}",
                {"gen": gen, "rank": args.rank, "num_layers": args.num_layers, "composite": ho["composite"], "gate_score": best_gate},
            )
        else:
            # Roll back candidate weights to champion and reduce LR slightly
            load_lora_weights(model, champion_dir)
            current_lr *= 0.75

        total_gen_s = time.perf_counter() - gen_t0
        ex_str = f" ms_dev={ex['acc']*100:.1f}% (wrong={ex['wrong_actions']})" if ex else ""
        nat_str = f" nat_dev={nat['acc']*100:.1f}% (hc={nat['high_conf_acc']*100:.1f}%, wrong={nat['wrong_actions']})" if nat else ""
        pay_str = f" pay={pay['acc']*100:.1f}% ({pay['ok']}/{pay['n']})" if pay else ""
        print(
            f"[Gen {gen} {status} in {total_gen_s:.1f}s] heldout acc={ho['acc']*100:.1f}% "
            f"high_conf={ho['high_conf_acc']*100:.1f}% safety={ho['safety_acc']*100:.1f}% "
            f"wrong={ho['wrong_action_rate']*100:.1f}% ({ho['wrong_actions']}) brier={ho['brier']:.4f} "
            f"shuf={ho['shuffle_consistency']*100:.1f}% real17={rf['acc']*100:.1f}% (wrong={rf['wrong_actions']}){ex_str}{nat_str}{pay_str} "
            f"gate={gate_score:.4f} (best={best_gate:.4f})",
            flush=True,
        )

        entry = {
            "gen": gen,
            "status": status,
            "lr": round(gen_lr, 7),
            "rollout_acc": rollout_eval["acc"],
            "rollout_wrong_rate": rollout_eval["wrong_action_rate"],
            "heldout": strip_results(ho),
            "real_fixtures": strip_results(rf),
            "train": train_stats,
            "total_gen_seconds": round(total_gen_s, 1),
            "gate_score": round(gate_score, 4),
        }
        if ex:
            entry["extra_eval"] = strip_results(ex)
        if nat:
            entry["native_eval"] = nat
        if pay:
            entry["payload_eval"] = pay
        history.append(entry)
        history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
        write_markdown_report(run_dir, history, speed_bench)

    print(f"\n=== RSI Run Complete! Report written to {run_dir / 'REPORT.md'} ===", flush=True)


if __name__ == "__main__":
    main()
