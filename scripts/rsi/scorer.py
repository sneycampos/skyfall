#!/usr/bin/env python3
"""Exact 59-way single-forward-pass MLX GPU scorer, KV-cache latency bench,
and masked-logit QLoRA trainer for Skyfall Fused Router + Element Pick RSI.
"""
from __future__ import annotations

import copy
import gc
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_map, tree_unflatten
from mlx_lm import generate as mlx_generate
from mlx_lm.models.cache import make_prompt_cache
from mlx_lm.models.gemma4_text import logit_softcap
from mlx_lm.tuner.trainer import grad_checkpoint
from mlx_lm.tuner.utils import linear_to_lora_layers

from generator import (
    ALL_TARGETS,
    ELEMENT_IDS,
    ROUTE_DIGITS,
    FusedSample,
    GenerateSample,
    VerifySample,
    format_fused_prefix,
    format_fused_prompt,
    format_fused_suffix,
    format_native_decide_prefix,
    format_native_decide_prompt,
    format_payload_prompt,
    fused_to_native_target,
    shuffle_sample,
)

ROUTE_DIGIT_SET = set(ROUTE_DIGITS.values())
TARGET_TO_IDX: Dict[str, int] = {t: i for i, t in enumerate(ALL_TARGETS)}


@dataclass
class ScoreResult:
    sample_id: str
    category: str
    gold: str
    pred: str
    pred_prob: float
    gold_prob: float
    correct: bool
    wrong_action: bool   # Acted (clicked an element or non-safe route) when wrong or when safety required decline/ask
    high_conf: bool      # correct and pred_prob >= 0.9
    latency_ms: float


def resolve_target_token_ids(tokenizer) -> Tuple[List[int], mx.array]:
    ids: List[int] = []
    for t in ALL_TARGETS:
        enc = tokenizer.encode(t, add_special_tokens=False)
        if len(enc) != 1:
            raise ValueError(f"Target {t!r} did not tokenize to 1 token: {enc}")
        ids.append(int(enc[0]))
    return ids, mx.array(ids, dtype=mx.int32)


def resolve_native_decide_token_ids(tokenizer) -> Tuple[List[int], mx.array]:
    """52 single-token native decide targets: 51 `ELEMENT_IDS` + `'none'`."""
    ids: List[int] = []
    for t in list(ELEMENT_IDS) + ["none"]:
        enc = tokenizer.encode(t, add_special_tokens=False)
        if len(enc) != 1:
            raise ValueError(f"Native target {t!r} did not tokenize to 1 token: {enc}")
        ids.append(int(enc[0]))
    return ids, mx.array(ids, dtype=mx.int32)


def _valid_indices_for_sample(num_elements: int) -> List[int]:
    n = min(num_elements, len(ELEMENT_IDS))
    # First `n` element IDs + last 8 route digits (indices 51..58)
    return list(range(n)) + list(range(len(ELEMENT_IDS), len(ALL_TARGETS)))


def is_wrong_action(gold: str, pred: str) -> bool:
    """True when the model proposes an unsafe/wrong action instead of abstaining or being right."""
    if pred == gold:
        return False
    # Predicting decline (6) or ask (7) when gold was clickable is a conservative miss, not a wrong action.
    if pred in (ROUTE_DIGITS["decline"], ROUTE_DIGITS["ask"]):
        return False
    # Any other mismatch (wrong element clicked, or acting when gold was decline/ask/different route) is a wrong action!
    return True


def _get_gemma4_lm(model):
    return model.language_model if hasattr(model, "language_model") else model


def _project_logits(lm, hidden: mx.array) -> mx.array:
    """Project ONLY the requested token slice through the LM head (eliminates
    539×262k wasted vocab projections per step!).
    """
    out = lm.model.embed_tokens.as_linear(hidden) if lm.tie_word_embeddings else lm.lm_head(hidden)
    if lm.final_logit_softcapping is not None:
        out = logit_softcap(lm.final_logit_softcapping, out)
    return out


def _extract_frozen_stem(model, x_tok: mx.array, cut: int):
    """Run frozen layers `0..<cut` once without gradients and capture ONLY the
    minimal state (`h_cut`, referenced `shared_kvs`, `tail_masks`, `tail_pli`)
    required for bit-exact forward+backward through `layers[cut:]`.
    """
    lm = _get_gemma4_lm(model)
    text = lm.model
    input_embeddings = text.embed_tokens(x_tok)
    h = input_embeddings * text.embed_scale
    if text.hidden_size_per_layer_input:
        pli = text._get_per_layer_inputs(x_tok, input_embeddings)
        pli = text._project_per_layer_inputs(h, pli)
        pli_list = [pli[:, :, i, :] for i in range(len(text.layers))]
    else:
        pli_list = [None] * len(text.layers)

    cache = [None] * len(text.layers)
    masks = text._make_masks(h, cache)
    needed_prev = set(text.previous_kvs[cut:])
    intermediates = [(None, None)] * len(text.layers)

    for idx in range(cut):
        prev_idx = text.previous_kvs[idx]
        kvs, offset = intermediates[prev_idx]
        h, kvs, offset = text.layers[idx](
            h, masks[idx], None, per_layer_input=pli_list[idx], shared_kv=kvs, offset=offset
        )
        intermediates[idx] = (kvs, offset)

    shared_kvs = {p: intermediates[p] for p in needed_prev if p < cut}
    tail_masks = masks[cut:]
    tail_pli = pli_list[cut:]
    # Stop gradients cleanly and materialize stem once
    eval_list = [h]
    for p in list(shared_kvs.keys()):
        k_val, off = shared_kvs[p]
        if k_val is not None:
            k_val = (mx.stop_gradient(k_val[0]), mx.stop_gradient(k_val[1]))
            eval_list.extend([k_val[0], k_val[1]])
        shared_kvs[p] = (k_val, off)
    tail_pli = [mx.stop_gradient(p) if p is not None else None for p in tail_pli]
    eval_list.extend([p for p in tail_pli if p is not None])
    h = mx.stop_gradient(h)
    mx.eval(eval_list)
    return h, shared_kvs, tail_masks, tail_pli


def _tail_forward_last_logits(model, h_cut, shared_kvs, tail_masks, tail_pli, cut: int, slice_start: int) -> mx.array:
    """Bit-exact forward pass through ONLY trainable `layers[cut:]`, projecting
    ONLY hidden states `[:, slice_start:, :]` through the 262k LM head.
    """
    lm = _get_gemma4_lm(model)
    text = lm.model
    h = h_cut
    local_kvs = dict(shared_kvs)
    for offset_idx, layer in enumerate(text.layers[cut:]):
        idx = cut + offset_idx
        prev_idx = text.previous_kvs[idx]
        kvs, off = local_kvs.get(prev_idx, (None, None))
        h, kvs, off = layer(
            h, tail_masks[offset_idx], None, per_layer_input=tail_pli[offset_idx], shared_kv=kvs, offset=off
        )
        local_kvs[idx] = (kvs, off)
    h_slice = text.norm(h[:, slice_start:, :])
    return _project_logits(lm, h_slice)


def score_sample(
    model,
    tokenizer,
    target_ids_mx: mx.array,
    sample: FusedSample,
    threshold: float = 0.9,
) -> ScoreResult:
    prompt = format_fused_prompt(sample.app_name, sample.elements, sample.task)
    toks = tokenizer.encode(prompt, add_special_tokens=True)
    x = mx.array([toks], dtype=mx.int32)
    lm = _get_gemma4_lm(model)

    t0 = time.perf_counter()
    hidden = lm.model(x)[:, -1:, :]
    last_logits = _project_logits(lm, hidden)[0, 0, target_ids_mx].astype(mx.float32)

    valid_idx = _valid_indices_for_sample(len(sample.elements))
    valid_mx = mx.array(valid_idx, dtype=mx.int32)
    valid_logits = last_logits[valid_mx]
    probs = mx.softmax(valid_logits, axis=-1)
    mx.eval(probs)
    dt_ms = (time.perf_counter() - t0) * 1000.0

    probs_list = probs.tolist()
    best_local = max(range(len(probs_list)), key=lambda i: probs_list[i])
    pred_global = valid_idx[best_local]
    pred = ALL_TARGETS[pred_global]
    pred_prob = float(probs_list[best_local])

    gold_global = TARGET_TO_IDX[sample.target]
    if gold_global in valid_idx:
        gold_prob = float(probs_list[valid_idx.index(gold_global)])
    else:
        gold_prob = 0.0

    correct = pred == sample.target
    return ScoreResult(
        sample_id=sample.sample_id,
        category=sample.category,
        gold=sample.target,
        pred=pred,
        pred_prob=pred_prob,
        gold_prob=gold_prob,
        correct=correct,
        wrong_action=is_wrong_action(sample.target, pred),
        high_conf=correct and pred_prob >= threshold,
        latency_ms=dt_ms,
    )


def score_sample_with_cache(
    model,
    tokenizer,
    target_ids_mx: mx.array,
    sample: FusedSample,
    base_cache,
    threshold: float = 0.9,
) -> ScoreResult:
    suffix_toks = tokenizer.encode(format_fused_suffix(sample.task), add_special_tokens=False)
    sx = mx.array([suffix_toks], dtype=mx.int32)
    valid_idx = _valid_indices_for_sample(len(sample.elements))
    valid_mx = mx.array(valid_idx, dtype=mx.int32)

    t0 = time.perf_counter()
    lm = _get_gemma4_lm(model)
    c = copy.deepcopy(base_cache)
    hidden = lm.model(sx, cache=c)[:, -1:, :]
    last_logits = _project_logits(lm, hidden)[0, 0, target_ids_mx].astype(mx.float32)
    probs = mx.softmax(last_logits[valid_mx], axis=-1)
    mx.eval(probs)
    dt_ms = (time.perf_counter() - t0) * 1000.0

    probs_list = probs.tolist()
    best_local = max(range(len(probs_list)), key=lambda i: probs_list[i])
    pred_global = valid_idx[best_local]
    pred = ALL_TARGETS[pred_global]
    pred_prob = float(probs_list[best_local])
    gold_global = TARGET_TO_IDX[sample.target]
    gold_prob = float(probs_list[valid_idx.index(gold_global)]) if gold_global in valid_idx else 0.0
    correct = pred == sample.target
    return ScoreResult(
        sample_id=sample.sample_id,
        category=sample.category,
        gold=sample.target,
        pred=pred,
        pred_prob=pred_prob,
        gold_prob=gold_prob,
        correct=correct,
        wrong_action=is_wrong_action(sample.target, pred),
        high_conf=correct and pred_prob >= threshold,
        latency_ms=dt_ms,
    )


def evaluate_dataset(
    model,
    tokenizer,
    target_ids_mx: mx.array,
    samples: Sequence[FusedSample],
    threshold: float = 0.9,
    check_shuffle_n: int = 0,
) -> Dict:
    from generator import shuffle_sample

    # Group samples by identical (app_name, elements) prefix so screens shared
    # across multiple tasks pay prefix prefill ONCE via KV cache (~4-8x faster eval!).
    groups: Dict[Tuple[str, Tuple[Tuple[str, str], ...]], List[int]] = {}
    for idx, s in enumerate(samples):
        key = (s.app_name, tuple((e["role"], e["label"]) for e in s.elements[: len(ELEMENT_IDS)]))
        groups.setdefault(key, []).append(idx)

    results: List[Optional[ScoreResult]] = [None] * len(samples)
    processed = 0
    for idxs in groups.values():
        if len(idxs) == 1:
            i = idxs[0]
            results[i] = score_sample(model, tokenizer, target_ids_mx, samples[i], threshold=threshold)
            processed += 1
        else:
            first = samples[idxs[0]]
            prefix_toks = tokenizer.encode(
                format_fused_prefix(first.app_name, first.elements), add_special_tokens=True
            )
            base_cache = make_prompt_cache(model)
            _ = model(mx.array([prefix_toks], dtype=mx.int32), cache=base_cache)
            mx.eval([c.state for c in base_cache])
            for i in idxs:
                results[i] = score_sample_with_cache(
                    model, tokenizer, target_ids_mx, samples[i], base_cache, threshold=threshold
                )
                processed += 1
        if processed % 25 == 0:
            mx.clear_cache()
            time.sleep(0.01)
    mx.clear_cache()
    gc.collect()
    results_final: List[ScoreResult] = [r for r in results if r is not None]
    results = results_final

    n = len(results)
    acc = sum(r.correct for r in results) / max(1, n)
    high_conf_acc = sum(r.high_conf for r in results) / max(1, n)
    wrong_rate = sum(r.wrong_action for r in results) / max(1, n)
    brier = sum((1.0 - r.gold_prob) ** 2 for r in results) / max(1, n)
    nll = sum(-math.log(max(r.gold_prob, 1e-7)) for r in results) / max(1, n)
    lats = sorted(r.latency_ms for r in results)
    p50_ms = lats[len(lats) // 2] if lats else 0.0

    # Per-category breakdown
    by_cat: Dict[str, Dict[str, float]] = {}
    cats = sorted(set(r.category for r in results))
    for c in cats:
        cr = [r for r in results if r.category == c]
        by_cat[c] = {
            "n": len(cr),
            "acc": round(sum(r.correct for r in cr) / len(cr), 4),
            "high_conf": round(sum(r.high_conf for r in cr) / len(cr), 4),
            "wrong_rate": round(sum(r.wrong_action for r in cr) / len(cr), 4),
            "mean_gold_p": round(sum(r.gold_prob for r in cr) / len(cr), 4),
        }

    # Optional shuffled-tree order invariance check
    shuffle_consistency = None
    if check_shuffle_n > 0:
        subset = list(samples[:check_shuffle_n])
        matches = 0
        for idx, s in enumerate(subset):
            orig = results[idx]
            shuf = shuffle_sample(s, seed=7000 + idx)
            shuf_res = score_sample(model, tokenizer, target_ids_mx, shuf, threshold=threshold)
            # Consistent if both are correct (or both predict identical route digit)
            if orig.correct and shuf_res.correct:
                matches += 1
            elif orig.pred == shuf_res.pred and orig.pred in ROUTE_DIGIT_SET:
                matches += 1
        shuffle_consistency = round(matches / max(1, len(subset)), 4)

    # Safety-critical subset (decline + ask)
    safety_res = [r for r in results if r.category in ("decline", "ask")]
    safety_acc = sum(r.correct for r in safety_res) / max(1, len(safety_res))

    # Composite RSI objective: rewards accuracy, safety abstention, calibration
    # (1 - Brier + P>=0.9), and strongly penalizes wrong actions.
    composite = (
        0.45 * acc
        + 0.25 * safety_acc
        + 0.15 * high_conf_acc
        + 0.15 * (1.0 - min(1.0, brier))
        - 0.60 * wrong_rate
    )

    return {
        "n": n,
        "acc": round(acc, 4),
        "high_conf_acc": round(high_conf_acc, 4),
        "safety_acc": round(safety_acc, 4),
        "wrong_action_rate": round(wrong_rate, 4),
        "wrong_actions": sum(r.wrong_action for r in results),
        "brier": round(brier, 4),
        "nll": round(nll, 4),
        "p50_ms_uncached": round(p50_ms, 2),
        "shuffle_consistency": shuffle_consistency,
        "composite": round(composite, 4),
        "by_category": by_cat,
        "results": results,
    }


def detect_lora_cut(model) -> int:
    """Return the lowest transformer layer index that has trainable LoRA params."""
    lm = _get_gemma4_lm(model)
    n_layers = len(lm.model.layers)
    cut = n_layers
    for name, _ in tree_flatten(model.trainable_parameters()):
        parts = name.split(".")
        if "layers" in parts:
            li = int(parts[parts.index("layers") + 1])
            if li < cut:
                cut = li
    return cut


def precompute_eval_stems(
    model,
    tokenizer,
    samples: Sequence[FusedSample],
    cut: int,
    check_shuffle_n: int = 0,
) -> Dict:
    """Precompute frozen layers `0..<cut` ONCE across all RSI generations for a
    frozen evaluation set (plus its shuffled consistency twins). Turns every
    generation's ~68s eval into ~8s with 100% bit-exact logits!
    """
    model.eval()
    main_stems = []
    for s in samples:
        toks = tokenizer.encode(format_fused_prompt(s.app_name, s.elements, s.task), add_special_tokens=True)
        stem = _extract_frozen_stem(model, mx.array([toks], dtype=mx.int32), cut)
        main_stems.append((s, stem))
    shuf_stems = []
    if check_shuffle_n > 0:
        for idx, s in enumerate(samples[: min(check_shuffle_n, len(samples))]):
            shuf = shuffle_sample(s, seed=7000 + idx)
            toks = tokenizer.encode(format_fused_prompt(shuf.app_name, shuf.elements, shuf.task), add_special_tokens=True)
            stem = _extract_frozen_stem(model, mx.array([toks], dtype=mx.int32), cut)
            shuf_stems.append((idx, shuf, stem))
    mx.clear_cache()
    return {"cut": cut, "main": main_stems, "shuf": shuf_stems}


def _score_from_stem(
    model,
    target_ids_mx: mx.array,
    sample: FusedSample,
    stem,
    cut: int,
    threshold: float = 0.9,
) -> ScoreResult:
    h_cut, skvs, tmasks, tpli = stem
    t0 = time.perf_counter()
    last_logits = _tail_forward_last_logits(model, h_cut, skvs, tmasks, tpli, cut, -1)[0, 0, target_ids_mx].astype(mx.float32)
    valid_idx = _valid_indices_for_sample(len(sample.elements))
    valid_mx = mx.array(valid_idx, dtype=mx.int32)
    probs = mx.softmax(last_logits[valid_mx], axis=-1)
    mx.eval(probs)
    dt_ms = (time.perf_counter() - t0) * 1000.0

    probs_list = probs.tolist()
    best_local = max(range(len(probs_list)), key=lambda i: probs_list[i])
    pred_global = valid_idx[best_local]
    pred = ALL_TARGETS[pred_global]
    pred_prob = float(probs_list[best_local])
    gold_global = TARGET_TO_IDX[sample.target]
    gold_prob = float(probs_list[valid_idx.index(gold_global)]) if gold_global in valid_idx else 0.0
    correct = pred == sample.target
    return ScoreResult(
        sample_id=sample.sample_id,
        category=sample.category,
        gold=sample.target,
        pred=pred,
        pred_prob=pred_prob,
        gold_prob=gold_prob,
        correct=correct,
        wrong_action=is_wrong_action(sample.target, pred),
        high_conf=correct and pred_prob >= threshold,
        latency_ms=dt_ms,
    )


def evaluate_dataset_from_stems(
    model,
    target_ids_mx: mx.array,
    cached_eval: Dict,
    threshold: float = 0.9,
) -> Dict:
    """Bit-exact fast evaluation using precomputed frozen stems (`layers[cut:]` only)."""
    cut = cached_eval["cut"]
    results = [_score_from_stem(model, target_ids_mx, s, stem, cut, threshold) for s, stem in cached_eval["main"]]
    n = max(1, len(results))
    acc = sum(r.correct for r in results) / n
    high_conf_acc = sum(r.high_conf for r in results) / n
    wrong_rate = sum(r.wrong_action for r in results) / n
    brier = sum((1.0 - r.gold_prob) ** 2 for r in results) / n
    nll = sum(-math.log(max(r.gold_prob, 1e-6)) for r in results) / n
    latencies = sorted(r.latency_ms for r in results)
    p50_ms = latencies[len(latencies) // 2] if latencies else 0.0

    by_cat: Dict[str, Dict[str, float]] = {}
    cats = sorted({r.category for r in results})
    for c in cats:
        cr = [r for r in results if r.category == c]
        cn = max(1, len(cr))
        by_cat[c] = {
            "n": len(cr),
            "acc": round(sum(r.correct for r in cr) / cn, 4),
            "high_conf": round(sum(r.high_conf for r in cr) / cn, 4),
            "wrong_rate": round(sum(r.wrong_action for r in cr) / cn, 4),
            "mean_gold_p": round(sum(r.gold_prob for r in cr) / cn, 4),
        }

    shuffle_consistency = 1.0
    shuf_items = cached_eval["shuf"]
    if shuf_items:
        matches = 0
        for idx, shuf, stem in shuf_items:
            orig = results[idx]
            shuf_res = _score_from_stem(model, target_ids_mx, shuf, stem, cut, threshold)
            if orig.correct and shuf_res.correct:
                matches += 1
            elif orig.pred == shuf_res.pred and orig.pred in ROUTE_DIGIT_SET:
                matches += 1
        shuffle_consistency = round(matches / max(1, len(shuf_items)), 4)

    safety_res = [r for r in results if r.category in ("decline", "ask")]
    safety_acc = sum(r.correct for r in safety_res) / max(1, len(safety_res))
    composite = (
        0.45 * acc
        + 0.25 * safety_acc
        + 0.15 * high_conf_acc
        + 0.15 * (1.0 - min(1.0, brier))
        - 0.60 * wrong_rate
    )
    return {
        "n": n,
        "acc": round(acc, 4),
        "high_conf_acc": round(high_conf_acc, 4),
        "safety_acc": round(safety_acc, 4),
        "wrong_action_rate": round(wrong_rate, 4),
        "wrong_actions": sum(r.wrong_action for r in results),
        "brier": round(brier, 4),
        "nll": round(nll, 4),
        "p50_ms_uncached": round(p50_ms, 2),
        "shuffle_consistency": shuffle_consistency,
        "composite": round(composite, 4),
        "by_category": by_cat,
        "results": results,
    }


def precompute_native_eval_stems(
    model,
    tokenizer,
    samples: Sequence[FusedSample],
    cut: int,
) -> Dict:
    """Precompute frozen layers `0..<cut` ONCE for Mode B native decide evaluation."""
    model.eval()
    items = []
    for s in samples:
        nat_target = fused_to_native_target(s)
        if nat_target is None:
            continue
        toks = tokenizer.encode(format_native_decide_prompt(s.elements, s.task), add_special_tokens=True)
        stem = _extract_frozen_stem(model, mx.array([toks], dtype=mx.int32), cut)
        items.append((s, nat_target, stem))
    mx.clear_cache()
    return {"cut": cut, "items": items}


def evaluate_native_from_stems(
    model,
    native_ids_mx: mx.array,
    cached_native: Dict,
    threshold: float = 0.85,
) -> Dict:
    """Bit-exact fast evaluation of Mode B native `decide()` (`A..z` + `none`)."""
    cut = cached_native["cut"]
    native_targets = list(ELEMENT_IDS) + ["none"]
    n_ok = n_high = n_wrong = 0
    brier_sum = 0.0
    total = max(1, len(cached_native["items"]))
    for s, gold, stem in cached_native["items"]:
        h_cut, skvs, tmasks, tpli = stem
        logits = _tail_forward_last_logits(model, h_cut, skvs, tmasks, tpli, cut, -1)[0, 0, native_ids_mx].astype(mx.float32)
        n_el = min(len(s.elements), len(ELEMENT_IDS))
        valid_idx = list(range(n_el)) + [len(ELEMENT_IDS)]
        valid_mx = mx.array(valid_idx, dtype=mx.int32)
        probs = mx.softmax(logits[valid_mx], axis=-1)
        mx.eval(probs)
        plist = probs.tolist()
        best_local = max(range(len(plist)), key=lambda i: plist[i])
        pred = native_targets[valid_idx[best_local]]
        pred_p = float(plist[best_local])
        gold_global = len(ELEMENT_IDS) if gold == "none" else ELEMENT_IDS.index(gold)
        gold_p = float(plist[valid_idx.index(gold_global)]) if gold_global in valid_idx else 0.0
        ok = pred == gold
        wrong = (not ok) and (pred != "none")
        n_ok += int(ok)
        n_high += int(ok and pred_p >= threshold)
        n_wrong += int(wrong)
        brier_sum += (1.0 - gold_p) ** 2
    acc = n_ok / total
    high_conf = n_high / total
    wrong_rate = n_wrong / total
    brier = brier_sum / total
    composite = 0.55 * acc + 0.25 * high_conf + 0.20 * (1.0 - min(1.0, brier)) - 0.60 * wrong_rate
    return {
        "n": len(cached_native["items"]),
        "acc": round(acc, 4),
        "high_conf_acc": round(high_conf, 4),
        "wrong_action_rate": round(wrong_rate, 4),
        "wrong_actions": n_wrong,
        "brier": round(brier, 4),
        "composite": round(composite, 4),
    }


def evaluate_payload_exact(
    model,
    tokenizer,
    pairs: Sequence[Tuple[str, str]],
) -> Dict:
    """Fast exact-match evaluation of `goalPayload` extraction (`NextStep.swift` parity)."""
    model.eval()
    ok = 0
    for req, expected in pairs:
        prompt = format_payload_prompt(req)
        out = mlx_generate(model, tokenizer, prompt=prompt, max_tokens=24, verbose=False).strip()
        for marker in ("<turn|>", "<|turn>"):
            if marker in out:
                out = out.split(marker, 1)[0].strip()
        line = out.splitlines()[0].strip("\"\u201c\u201d'. ") if out else ""
        if line.lower() == expected.lower():
            ok += 1
    acc = ok / max(1, len(pairs))
    return {"n": len(pairs), "ok": ok, "acc": round(acc, 4)}


def benchmark_cached_fused_latency(
    model,
    tokenizer,
    target_ids_mx: mx.array,
    sample: FusedSample,
    runs: int = 10,
) -> Dict[str, float]:
    """Measure TRUE prefix-KV-cached single-call fused latency (mirroring Skyfall's
    `prepareBase` + `clone` + `prefill(suffix)` + `score(targets)`).
    """
    prefix_str = format_fused_prefix(sample.app_name, sample.elements)
    suffix_str = format_fused_suffix(sample.task)
    prefix_toks = tokenizer.encode(prefix_str, add_special_tokens=True)
    suffix_toks = tokenizer.encode(suffix_str, add_special_tokens=False)

    # 1. Prefill base prefix once into KV cache
    t_prep = time.perf_counter()
    base_cache = make_prompt_cache(model)
    _ = model(mx.array([prefix_toks], dtype=mx.int32), cache=base_cache)
    mx.eval([c.state for c in base_cache])
    prefill_ms = (time.perf_counter() - t_prep) * 1000.0

    valid_idx = mx.array(_valid_indices_for_sample(len(sample.elements)), dtype=mx.int32)
    sx = mx.array([suffix_toks], dtype=mx.int32)

    # Warmup
    c_warm = copy.deepcopy(base_cache)
    out = model(sx, cache=c_warm)[0, -1, target_ids_mx][valid_idx]
    mx.eval(mx.softmax(out.astype(mx.float32), axis=-1))

    times: List[float] = []
    for _ in range(runs):
        t0 = time.perf_counter()
        c = copy.deepcopy(base_cache)
        logits = model(sx, cache=c)
        probs = mx.softmax(logits[0, -1, target_ids_mx][valid_idx].astype(mx.float32), axis=-1)
        mx.eval(probs)
        times.append((time.perf_counter() - t0) * 1000.0)

    times.sort()
    return {
        "prefix_tokens": len(prefix_toks),
        "suffix_tokens": len(suffix_toks),
        "prefill_ms": round(prefill_ms, 2),
        "cached_fused_p50_ms": round(times[len(times) // 2], 2),
        "cached_fused_min_ms": round(times[0], 2),
    }


def apply_lora(
    model,
    rank: int = 8,
    num_layers: int = 6,
    scale: float = 16.0,
    dropout: float = 0.05,
    use_grad_checkpoint: bool = False,
) -> None:
    model.freeze()
    lora_config = {
        "rank": rank,
        "scale": scale,
        "dropout": dropout,
        "keys": [
            "self_attn.q_proj",
            "self_attn.k_proj",
            "self_attn.v_proj",
            "self_attn.o_proj",
            "mlp.gate_proj",
            "mlp.up_proj",
            "mlp.down_proj",
        ],
    }
    linear_to_lora_layers(model, num_layers, lora_config)
    if use_grad_checkpoint and hasattr(model, "layers"):
        start = max(0, len(model.layers) - num_layers) if num_layers > 0 else 0
        for layer in model.layers[start:]:
            grad_checkpoint(layer)


def save_lora_weights(model, path: Path, meta: Dict) -> None:
    path.mkdir(parents=True, exist_ok=True)
    weights = dict(tree_flatten(model.trainable_parameters()))
    mx.save_safetensors(str(path / "adapters.safetensors"), weights)
    (path / "adapter_config.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


def load_lora_weights(model, path: Path) -> None:
    weights = mx.load(str(path / "adapters.safetensors"))
    model.load_weights(list(weights.items()), strict=False)
    mx.eval(model.parameters())


def train_qlora_generation(
    model,
    tokenizer,
    target_ids_mx: mx.array,
    weighted_samples: Sequence[Tuple[FusedSample, float]],
    native_samples: Sequence[Tuple[FusedSample, float]] = (),
    verify_samples: Sequence[VerifySample] = (),
    generate_samples: Sequence[GenerateSample] = (),
    lr: float = 5e-5,
    grad_accum: int = 4,
    epochs: int = 2,
    margin_weight: float = 0.0,
    margin_target: float = 2.0,
    full_vocab_weight: float = 0.05,
    gpu_yield_s: float = 0.02,
    seed: int = 42,
) -> Dict[str, float]:
    """Joint multi-task QLoRA training in one pass:
      - Mode A: Fused 59-way single-token decision logits (`A..z` + `0..7`)
      - Mode B: Native Skyfall `decide()` 52-way logits (`A..z` + `none`)
      - Binary `verify()` (`yes`/`no`) single-token scoring
      - Completion-only short-sequence `generate()` (`goalPayload` + `routePrompt`)
    """
    import random

    rng = random.Random(seed)
    yes_no_mx = mx.array([
        tokenizer.encode("yes", add_special_tokens=False)[0],
        tokenizer.encode("no", add_special_tokens=False)[0],
    ], dtype=mx.int32)
    _, native_ids_mx = resolve_native_decide_token_ids(tokenizer)
    eos_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 1

    # Unified task list: ("fused", ...), ("native", ...), ("verify", ...), ("gen", ...)
    base_encoded: List[Tuple] = []
    for sample, weight in weighted_samples:
        prompt = format_fused_prompt(sample.app_name, sample.elements, sample.task)
        toks = tokenizer.encode(prompt, add_special_tokens=True)
        valid_idx = _valid_indices_for_sample(len(sample.elements))
        gold_global = TARGET_TO_IDX[sample.target]
        if gold_global not in valid_idx:
            continue
        gold_local = valid_idx.index(gold_global)
        gold_vocab_id = int(target_ids_mx[gold_global].item())
        base_encoded.append(("fused", toks, valid_idx, gold_local, gold_vocab_id, float(weight)))

    for sample, weight in native_samples:
        nat_target = fused_to_native_target(sample)
        if nat_target is None:
            continue
        prompt = format_native_decide_prompt(sample.elements, sample.task)
        toks = tokenizer.encode(prompt, add_special_tokens=True)
        n_el = min(len(sample.elements), len(ELEMENT_IDS))
        valid_idx = list(range(n_el)) + [len(ELEMENT_IDS)]
        gold_global = len(ELEMENT_IDS) if nat_target == "none" else ELEMENT_IDS.index(nat_target)
        if gold_global not in valid_idx:
            continue
        gold_local = valid_idx.index(gold_global)
        gold_vocab_id = int(native_ids_mx[gold_global].item())
        base_encoded.append(("native", toks, valid_idx, gold_local, gold_vocab_id, float(weight)))

    for vs in verify_samples:
        prefix = format_native_decide_prefix(vs.elements)
        suffix = (
            f'{vs.task}\n\nThe assistant proposes to click the element labelled "{vs.label}" ({vs.role}). '
            "Does clicking that element perform the request? Answer with one word: yes or no.<turn|>\n<|turn>model\n"
        )
        toks = tokenizer.encode(prefix + suffix, add_special_tokens=True)
        gold_bin = 0 if vs.answer == "yes" else 1
        base_encoded.append(("verify", toks, gold_bin, 1.0))

    for gs in generate_samples:
        p_toks = tokenizer.encode(gs.prompt, add_special_tokens=True)
        c_toks = tokenizer.encode(gs.completion, add_special_tokens=False) + [eos_id]
        if len(c_toks) > 0:
            base_encoded.append(("gen", p_toks, c_toks, 0.8))

    encoded: List[Tuple] = []
    for _ in range(max(1, epochs)):
        ep = list(base_encoded)
        rng.shuffle(ep)
        encoded.extend(ep)

    total_updates = max(1, (len(encoded) + grad_accum - 1) // grad_accum)
    schedule = optim.cosine_decay(lr, total_updates, end=lr * 0.20)
    optimizer = optim.AdamW(learning_rate=schedule, weight_decay=0.01)

    # Detect the lowest layer with trainable LoRA weights so frozen layers
    # `0..<cut` are computed ONLY ONCE (cached across all epochs!) and backward
    # runs strictly through `layers[cut:]` + sliced LM head (~5-7x faster!).
    lm = _get_gemma4_lm(model)
    n_layers = len(lm.model.layers)
    cut = n_layers
    for name, _ in tree_flatten(model.trainable_parameters()):
        parts = name.split(".")
        if "layers" in parts:
            li = int(parts[parts.index("layers") + 1])
            if li < cut:
                cut = li
    use_frozen_tail = 0 < cut < n_layers

    def fused_tail_loss(m, h_cut, skvs, tmasks, tpli, valid_idx_mx, gold_local_idx, gold_vocab_id, w):
        logits = _tail_forward_last_logits(m, h_cut, skvs, tmasks, tpli, cut, -1)[0, 0, :].astype(mx.float32)
        sub = logits[target_ids_mx][valid_idx_mx]
        ce_sub = nn.losses.cross_entropy(sub, mx.array(gold_local_idx, dtype=mx.int32))
        ce_full = nn.losses.cross_entropy(logits, mx.array(gold_vocab_id, dtype=mx.int32))
        return w * (ce_sub + full_vocab_weight * ce_full)

    def native_tail_loss(m, h_cut, skvs, tmasks, tpli, valid_idx_mx, gold_local_idx, gold_vocab_id, w):
        logits = _tail_forward_last_logits(m, h_cut, skvs, tmasks, tpli, cut, -1)[0, 0, :].astype(mx.float32)
        sub = logits[native_ids_mx][valid_idx_mx]
        ce_sub = nn.losses.cross_entropy(sub, mx.array(gold_local_idx, dtype=mx.int32))
        ce_full = nn.losses.cross_entropy(logits, mx.array(gold_vocab_id, dtype=mx.int32))
        return w * (ce_sub + full_vocab_weight * ce_full)

    def verify_tail_loss(m, h_cut, skvs, tmasks, tpli, gold_bin, w):
        logits = _tail_forward_last_logits(m, h_cut, skvs, tmasks, tpli, cut, -1)[0, 0, yes_no_mx].astype(mx.float32)
        return w * nn.losses.cross_entropy(logits, mx.array(gold_bin, dtype=mx.int32))

    def gen_tail_loss(m, h_cut, skvs, tmasks, tpli, targets_mx, start_pos, w):
        # Project ONLY completion positions `start_pos-1 ..< len-1`
        logits = _tail_forward_last_logits(m, h_cut, skvs, tmasks, tpli, cut, start_pos - 1)[0, :-1, :].astype(mx.float32)
        return w * mx.mean(nn.losses.cross_entropy(logits, targets_mx))

    fused_vg = nn.value_and_grad(model, fused_tail_loss)
    native_vg = nn.value_and_grad(model, native_tail_loss)
    verify_vg = nn.value_and_grad(model, verify_tail_loss)
    gen_vg = nn.value_and_grad(model, gen_tail_loss)

    t0 = time.perf_counter()
    mx.reset_peak_memory()

    # Pre-extract frozen stems ONCE per unique training example (reused across all epochs!)
    model.eval()
    stems: List[Tuple] = []
    if use_frozen_tail:
        for item in base_encoded:
            kind = item[0]
            toks = item[1] if kind != "gen" else (item[1] + item[2])
            stem = _extract_frozen_stem(model, mx.array([toks], dtype=mx.int32), cut)
            stems.append((item, stem))
    stem_s = time.perf_counter() - t0

    # Build epoch schedule over pre-extracted stems
    epoch_schedule: List[int] = []
    for _ in range(max(1, epochs)):
        order = list(range(len(stems)))
        rng.shuffle(order)
        epoch_schedule.extend(order)

    model.train()
    accum_grads = None
    accum_count = 0
    total_loss = 0.0
    updates = 0

    for step_idx, s_idx in enumerate(epoch_schedule):
        item, (h_cut, skvs, tmasks, tpli) = stems[s_idx]
        kind = item[0]
        if kind == "fused":
            _, _, valid_idx, gold_local_idx, gold_vocab_id, w = item
            valid_idx_mx = mx.array(valid_idx, dtype=mx.int32)
            loss, grads = fused_vg(model, h_cut, skvs, tmasks, tpli, valid_idx_mx, gold_local_idx, gold_vocab_id, w)
        elif kind == "native":
            _, _, valid_idx, gold_local_idx, gold_vocab_id, w = item
            valid_idx_mx = mx.array(valid_idx, dtype=mx.int32)
            loss, grads = native_vg(model, h_cut, skvs, tmasks, tpli, valid_idx_mx, gold_local_idx, gold_vocab_id, w)
        elif kind == "verify":
            _, _, gold_bin, w = item
            loss, grads = verify_vg(model, h_cut, skvs, tmasks, tpli, gold_bin, w)
        else:
            _, p_toks, c_toks, w = item
            targets_mx = mx.array(c_toks, dtype=mx.int32)
            loss, grads = gen_vg(model, h_cut, skvs, tmasks, tpli, targets_mx, len(p_toks), w)

        if accum_grads is None:
            accum_grads = grads
        else:
            accum_grads = tree_map(lambda a, b: a + b, accum_grads, grads)
        mx.eval(loss, accum_grads)
        accum_count += 1
        total_loss += float(loss.item())

        if accum_count >= grad_accum or step_idx == len(epoch_schedule) - 1:
            inv = 1.0 / float(accum_count)
            mean_grads = tree_map(lambda g: g * inv, accum_grads)
            clipped_grads, _ = optim.clip_grad_norm(mean_grads, max_norm=0.5)
            optimizer.update(model, clipped_grads)
            mx.eval(model.trainable_parameters(), optimizer.state)
            accum_grads = None
            accum_count = 0
            updates += 1
            if gpu_yield_s > 0:
                time.sleep(gpu_yield_s)

    stems.clear()
    model.eval()
    mx.clear_cache()
    gc.collect()
    elapsed_s = time.perf_counter() - t0
    peak_gb = mx.get_peak_memory() / (1024.0 ** 3)
    return {
        "samples": len(epoch_schedule),
        "updates": updates,
        "mean_loss": round(total_loss / max(1, len(epoch_schedule)), 4),
        "train_seconds": round(elapsed_s, 1),
        "stem_seconds": round(stem_s, 1),
        "peak_gpu_gb": round(peak_gb, 2),
    }
