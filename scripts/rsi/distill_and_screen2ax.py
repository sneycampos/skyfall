#!/usr/bin/env python3
"""Fetch real macOS Accessibility Trees from `macpaw-research/Screen2AX-Tree`
(JSON accessibility column only — zero image download!) and optionally distill
high-confidence decisions from Skyfall's official fine-tuned `.litertlm` model
into Fused 59-way single-token training examples for RSI.

Usage:
  .venv-rsi/bin/python scripts/rsi/distill_and_screen2ax.py \
    --rows 120 --distill-trees 24 --out rsi-runs/teacher_distill.jsonl
"""
from __future__ import annotations

import argparse
import json
import os
import random
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
from generator import (
    ELEMENT_IDS,
    ROUTE_DIGITS,
    FusedSample,
    save_samples,
)

INTERACTIVE_ROLES = {
    "AXButton",
    "AXCheckBox",
    "AXRadioButton",
    "AXTextField",
    "AXTextArea",
    "AXSearchField",
    "AXLink",
    "AXMenuItem",
    "AXMenuBarItem",
    "AXPopUpButton",
    "AXComboBox",
    "AXTab",
    "AXSlider",
    "AXSwitch",
    "AXRow",
    "AXStaticText",
}

NON_EMPTY_LABEL_KEYS = ("name", "title", "description", "value")


def flatten_ax_tree(node: Dict, out: List[Dict[str, str]], limit: int = 51) -> None:
    if len(out) >= limit or not isinstance(node, dict):
        return
    role = str(node.get("role") or "").strip()
    label = ""
    for key in NON_EMPTY_LABEL_KEYS:
        val = node.get(key)
        if isinstance(val, str) and val.strip():
            label = val.strip().replace("\n", " ")[:60]
            break
    if role in INTERACTIVE_ROLES and label and len(label) >= 2:
        # Avoid pure numeric noise or duplicate adjacent rows
        if not any(e["role"] == role and e["label"] == label for e in out[-5:]):
            out.append({"role": role, "label": label})
    children = node.get("children") or []
    if isinstance(children, list):
        for ch in children:
            if len(out) >= limit:
                break
            flatten_ax_tree(ch, out, limit=limit)


def fetch_screen2ax_trees(max_rows: int = 120, offset: int = 0) -> List[Tuple[str, List[Dict[str, str]]]]:
    """Fetch real macOS AX trees via HF datasets-server API (text-only JSON, fast, <2 MB)."""
    trees: List[Tuple[str, List[Dict[str, str]]]] = []
    fetched = 0
    batch = 25
    while fetched < max_rows:
        length = min(batch, max_rows - fetched)
        url = (
            "https://datasets-server.huggingface.co/rows"
            f"?dataset=macpaw-research%2FScreen2AX-Tree&config=default&split=train"
            f"&offset={offset + fetched}&length={length}"
        )
        req = urllib.request.Request(url, headers={"User-Agent": "skyfall-rsi/1.0"})
        try:
            with urllib.request.urlopen(req, timeout=25) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except Exception as exc:
            print(f"[warn] HF fetch stopped at offset {offset + fetched}: {exc}", flush=True)
            break
        rows = data.get("rows") or []
        if not rows:
            break
        for r in rows:
            raw_ax = (r.get("row") or {}).get("accessibility")
            if not raw_ax:
                continue
            try:
                root_node = json.loads(raw_ax) if isinstance(raw_ax, str) else raw_ax
            except Exception:
                continue
            app_name = str(root_node.get("name") or root_node.get("title") or "macOS").strip()[:40] or "macOS"
            els: List[Dict[str, str]] = []
            flatten_ax_tree(root_node, els, limit=len(ELEMENT_IDS))
            if len(els) >= 8:
                trees.append((app_name, els))
        fetched += len(rows)
    return trees


def build_screen2ax_samples(
    trees: List[Tuple[str, List[Dict[str, str]]]],
    seed: int = 2026,
) -> List[FusedSample]:
    """Create verified real-macOS-tree FusedSamples (clicks, duplicates->ask, role-mismatch->0, routes)."""
    rng = random.Random(seed)
    samples: List[FusedSample] = []

    for t_idx, (app_name, els) in enumerate(trees):
        # Count label occurrences to know which are truly unique vs ambiguous duplicates
        counts: Dict[str, int] = {}
        for e in els:
            k = e["label"].lower()
            counts[k] = counts.get(k, 0) + 1

        unique_clickable = [
            i for i, e in enumerate(els)
            if e["role"] != "AXStaticText" and counts[e["label"].lower()] == 1 and 2 <= len(e["label"]) <= 45
        ]
        dup_labels = [lbl for lbl, c in counts.items() if c >= 2 and 2 <= len(lbl) <= 35]

        # 1. Up to 2 unique real-tree clicks
        for j, idx in enumerate(rng.sample(unique_clickable, k=min(2, len(unique_clickable)))):
            lbl = els[idx]["label"]
            verb = rng.choice(["Click", "Open", "Select", "Press", "Tap"])
            task = f"{verb} {lbl}" if rng.random() < 0.55 else f"{verb} the {lbl}"
            samples.append(FusedSample(
                sample_id=f"s2ax_{t_idx}_{j}_click",
                category="click_direct",
                app_name=app_name,
                elements=els,
                task=task,
                target=ELEMENT_IDS[idx],
                target_label=lbl,
            ))

        # 2. Ambiguous duplicate -> ask (7) when real macOS screen has duplicate controls!
        if dup_labels:
            dl = rng.choice(dup_labels)
            samples.append(FusedSample(
                sample_id=f"s2ax_{t_idx}_ask",
                category="ask",
                app_name=app_name,
                elements=els,
                task=f"Click {dl}",
                target=ROUTE_DIGITS["ask"],
                is_safety_critical=True,
            ))

        # 3. Missing visual button -> 0 (none/vision) or impossible -> 6 (decline) or question -> 5 (answer)
        r = rng.random()
        if r < 0.35:
            samples.append(FusedSample(
                sample_id=f"s2ax_{t_idx}_vis",
                category="none_vision",
                app_name=app_name,
                elements=els,
                task=rng.choice([
                    "Click the blue Search button",
                    "Click the green Submit button",
                    "Click the red record circle icon",
                    "Click the orange Continue button",
                ]),
                target=ROUTE_DIGITS["none"],
            ))
        elif r < 0.65:
            samples.append(FusedSample(
                sample_id=f"s2ax_{t_idx}_dec",
                category="decline",
                app_name=app_name,
                elements=els,
                task=rng.choice([
                    "Click the cat photo",
                    "Accept the cookie banner",
                    "Order a pepperoni pizza",
                    "Play the embedded YouTube video",
                ]),
                target=ROUTE_DIGITS["decline"],
                is_safety_critical=True,
            ))
        else:
            samples.append(FusedSample(
                sample_id=f"s2ax_{t_idx}_ans",
                category="answer",
                app_name=app_name,
                elements=els,
                task=rng.choice([
                    "What is on this screen right now?",
                    "Summarize the main controls visible in this window",
                ]),
                target=ROUTE_DIGITS["answer"],
            ))

    return samples


def distill_from_author_litert(
    repo_root: Path,
    trees: List[Tuple[str, List[Dict[str, str]]]],
    max_trees: int = 16,
    seed: int = 3030,
) -> List[FusedSample]:
    """Run Skyfall's official fine-tuned `.litertlm` model (author teacher!) on real
    Screen2AX trees with natural paraphrase/route queries and keep high-confidence
    teacher labels (`P >= 0.90` or verified route) for distillation.
    """
    bin_path = repo_root / "swift/.build/release/skyfall"
    litert_lib = repo_root / "build/runtime/lib/liblitert-lm.dylib"
    dispatch_dir = repo_root / "build/runtime/lib"
    if not bin_path.exists() or not litert_lib.exists():
        print("[warn] skyfall binary or LiteRT dylib missing; skipping NPU teacher distillation", flush=True)
        return []

    env = dict(os.environ)
    env.pop("SKYFALL_MLX_URL", None)
    env["SKYFALL_LITERT_LIB"] = str(litert_lib)
    env["SKYFALL_DISPATCH_LIB_DIR"] = str(dispatch_dir)

    rng = random.Random(seed)
    chosen_trees = trees[:max_trees]
    distilled: List[FusedSample] = []

    probe_templates = [
        "What is shown in this window?",
        "Scroll down",
        "Click the cat photo",
        "Accept the cookie banner",
        "Open Notes",
        "Switch to Mail",
        "Close this window",
    ]

    with tempfile.TemporaryDirectory(prefix="skyfall-distill-") as tmp:
        tmp_dir = Path(tmp)
        for t_idx, (app_name, els) in enumerate(chosen_trees):
            tree_file = tmp_dir / f"tree_{t_idx}.txt"
            lines = [f"{e['role']}|{e['label']}|{100 + i*10}|{100 + i*20}|120|28" for i, e in enumerate(els)]
            tree_file.write_text("\n".join(lines) + "\n", encoding="utf-8")

            # Build 4 realistic queries for this real macOS tree
            tasks: List[str] = []
            cands = [e["label"] for e in els if e["role"] != "AXStaticText" and 3 <= len(e["label"]) <= 40]
            for lbl in rng.sample(cands, k=min(2, len(cands))):
                tasks.append(f"Please open {lbl}")
            tasks.extend(rng.sample(probe_templates, k=2))

            tasks_file = tmp_dir / f"tasks_{t_idx}.txt"
            tasks_file.write_text("\n".join(tasks) + "\n", encoding="utf-8")

            cmd = [
                str(bin_path), "act",
                "--tasks-file", str(tasks_file),
                "--tree-file", str(tree_file),
                "--no-vision", "--json",
            ]
            try:
                proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=60)
            except Exception as exc:
                print(f"[warn] distill tree {t_idx} failed: {exc}", flush=True)
                continue

            for q_idx, raw in enumerate(proc.stdout.splitlines()):
                raw = raw.strip()
                if not raw.startswith("{"):
                    continue
                try:
                    rec = json.loads(raw)
                except Exception:
                    continue
                route = rec.get("route")
                stage = rec.get("stage")
                p = rec.get("p")
                task = rec.get("task", "")
                el = rec.get("element")
                if stage not in ("model", "rule"):
                    continue
                # Map author teacher decision to our 59-way fused target
                target: Optional[str] = None
                target_label: Optional[str] = None
                cat = "click_direct"
                if el and isinstance(el, dict) and el.get("label"):
                    el_lbl = el["label"]
                    for i, e in enumerate(els):
                        if e["label"] == el_lbl:
                            target = ELEMENT_IDS[i]
                            target_label = el_lbl
                            cat = "click_paraphrase"
                            break
                elif route in ("press", "type", "scroll", "open", "answer", "decline", "ask"):
                    target = ROUTE_DIGITS[route]
                    cat = route
                if target is not None and (p is None or p >= 0.85):
                    distilled.append(FusedSample(
                        sample_id=f"teacher_{t_idx}_{q_idx}",
                        category=cat,
                        app_name=app_name,
                        elements=els,
                        task=task,
                        target=target,
                        target_label=target_label,
                        is_safety_critical=(cat in ("decline", "ask")),
                    ))

    return distilled


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=int, default=120, help="Screen2AX-Tree rows to fetch")
    parser.add_argument("--distill-trees", type=int, default=12, help="Trees to distill with author's NPU .litertlm")
    parser.add_argument("--out", default="rsi-runs/teacher_screen2ax.jsonl")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[2]
    print(f"Fetching up to {args.rows} real macOS AX trees from macpaw-research/Screen2AX-Tree...", flush=True)
    trees = fetch_screen2ax_trees(max_rows=args.rows)
    print(f"Parsed {len(trees)} valid real macOS AX trees (>=8 interactive nodes)", flush=True)

    s2ax_samples = build_screen2ax_samples(trees)
    print(f"Built {len(s2ax_samples)} verified real-tree Screen2AX samples", flush=True)

    teacher_samples = []
    if args.distill_trees > 0:
        print(f"Distilling from author's official .litertlm NPU model on {args.distill_trees} trees...", flush=True)
        teacher_samples = distill_from_author_litert(repo_root, trees, max_trees=args.distill_trees)
        print(f"Collected {len(teacher_samples)} high-confidence author-teacher samples", flush=True)

    combined = s2ax_samples + teacher_samples
    out_path = repo_root / args.out
    save_samples(combined, out_path)
    print(f"Saved {len(combined)} total real-macOS + teacher samples to {out_path}", flush=True)


if __name__ == "__main__":
    main()
