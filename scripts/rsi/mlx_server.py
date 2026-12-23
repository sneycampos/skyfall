#!/usr/bin/env python3
"""Local loopback-only (127.0.0.1) MLX inference server for Skyfall RSI benchmarking.

Serves Gemma 4 E2B 4-bit + optional RSI LoRA adapter with KV-cached single-call
Fused Router + Element Pick (`/fused_route`), `/decide`, `/generate`, and `/verify`.
"""
from __future__ import annotations

import argparse
import copy
import json
import re
import sys
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import mlx.core as mx
from mlx_lm import load, stream_generate
from mlx_lm.models.cache import make_prompt_cache

sys.path.insert(0, str(Path(__file__).resolve().parent))
from generator import (
    ALL_TARGETS,
    DIGIT_TO_ROUTE,
    ELEMENT_IDS,
    ROUTE_DIGITS,
    format_fused_prefix,
    format_fused_suffix,
)
from scorer import apply_lora, load_lora_weights, resolve_target_token_ids

ITEM_RE = re.compile(r'^([A-Za-z0-9_]+)(?:\s+"(.*)")?$')


def parse_router_summary(summary: str) -> List[Dict[str, str]]:
    """Parse Skyfall's `role "label"; role "label"` summary back into element dicts."""
    if not summary.strip():
        return []
    out: List[Dict[str, str]] = []
    for chunk in summary.split("; "):
        part = chunk.strip()
        if not part:
            continue
        m = ITEM_RE.match(part)
        if m:
            out.append({"role": m.group(1), "label": m.group(2) or ""})
        else:
            out.append({"role": "AXElement", "label": part})
    return out[: len(ELEMENT_IDS)]


class MlxEngine:
    def __init__(self, model_path: str, adapter_dir: Optional[str], rank: int, num_layers: int):
        mx.set_memory_limit(10 * 1024**3)
        mx.set_wired_limit(7 * 1024**3)
        mx.set_cache_limit(1024 * 1024**2)

        t0 = time.perf_counter()
        self.model, self.tokenizer = load(model_path)
        if adapter_dir:
            cfg_path = Path(adapter_dir) / "adapter_config.json"
            if cfg_path.exists():
                cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
                rank = int(cfg.get("rank", rank))
                num_layers = int(cfg.get("num_layers", num_layers))
            apply_lora(self.model, rank=rank, num_layers=num_layers, scale=float(rank * 2), dropout=0.0, use_grad_checkpoint=False)
            load_lora_weights(self.model, Path(adapter_dir))
            self.model.eval()
            print(f"Loaded RSI adapter from {adapter_dir} (rank={rank}, layers={num_layers})", flush=True)
        self.load_ms = (time.perf_counter() - t0) * 1000.0
        _, self.target_ids_mx = resolve_target_token_ids(self.tokenizer)
        self.yes_no_mx = mx.array([
            self.tokenizer.encode("yes", add_special_tokens=False)[0],
            self.tokenizer.encode("no", add_special_tokens=False)[0],
        ], dtype=mx.int32)
        self.none_tok_id = self.tokenizer.encode("none", add_special_tokens=False)[0]

        # KV cache slots: fused router+decide, plain decide, shuffled, shortcut
        self.caches: Dict[str, Tuple[str, object]] = {}
        self.last_app: str = "macOS"
        self.last_elements: List[Dict[str, str]] = []
        # Last fused click decision keyed by (task, prefix_key) so Skyfall's
        # follow-up `decide()` reuses it in 0.0 ms (true single-call fused!)
        self.last_fused_click: Optional[Tuple[str, List[Dict[str, str]], Optional[int], float]] = None

        # Warm Metal shaders once
        _ = self._get_or_prefill("warmup", "<|turn>system\nReady.<turn|>\n<|turn>user\n")
        print(f"MLX server ready in {self.load_ms:.1f} ms", flush=True)

    def _get_or_prefill(self, slot: str, prefix_str: str) -> Tuple[object, float]:
        cached = self.caches.get(slot)
        if cached is not None and cached[0] == prefix_str:
            return cached[1], 0.0
        t0 = time.perf_counter()
        toks = self.tokenizer.encode(prefix_str, add_special_tokens=True)
        cache = make_prompt_cache(self.model)
        _ = self.model(mx.array([toks], dtype=mx.int32), cache=cache)
        mx.eval([c.state for c in cache])
        self.caches[slot] = (prefix_str, cache)
        return cache, (time.perf_counter() - t0) * 1000.0

    def prepare_router(self, app_name: Optional[str], summary: str) -> float:
        self.last_app = app_name or "macOS"
        self.last_elements = parse_router_summary(summary)
        prefix = format_fused_prefix(self.last_app, self.last_elements)
        _, ms = self._get_or_prefill("fused", prefix)
        return ms

    def fused_route(self, task: str) -> Dict:
        prefix = format_fused_prefix(self.last_app, self.last_elements)
        base_cache, prefill_ms = self._get_or_prefill("fused", prefix)
        n_el = min(len(self.last_elements), len(ELEMENT_IDS))
        valid_idx = list(range(n_el)) + list(range(len(ELEMENT_IDS), len(ALL_TARGETS)))
        valid_mx = mx.array(valid_idx, dtype=mx.int32)

        t0 = time.perf_counter()
        sx = mx.array([self.tokenizer.encode(format_fused_suffix(task), add_special_tokens=False)], dtype=mx.int32)
        c = copy.deepcopy(base_cache)
        logits = self.model(sx, cache=c)[0, -1, self.target_ids_mx].astype(mx.float32)
        probs = mx.softmax(logits[valid_mx], axis=-1)
        mx.eval(probs)
        route_ms = (time.perf_counter() - t0) * 1000.0

        plist = probs.tolist()
        best_local = max(range(len(plist)), key=lambda i: plist[i])
        pred_global = valid_idx[best_local]
        pred = ALL_TARGETS[pred_global]
        p = float(plist[best_local])

        if pred in ELEMENT_IDS:
            el_idx = ELEMENT_IDS.index(pred)
            # Probability of click route = sum of all element probs + none prob
            click_p = float(sum(plist[: n_el + 1]))
            self.last_fused_click = (task, self.last_elements, el_idx, p)
            return {
                "route": "click",
                "p": max(p, click_p),
                "prefill_ms": prefill_ms,
                "route_ms": route_ms,
                "element_index": el_idx,
                "element_p": p,
            }
        elif pred == ROUTE_DIGITS["none"]:
            click_p = float(sum(plist[: n_el + 1]))
            self.last_fused_click = (task, self.last_elements, None, p)
            return {
                "route": "click",
                "p": max(p, click_p),
                "prefill_ms": prefill_ms,
                "route_ms": route_ms,
                "element_index": None,
                "element_p": p,
            }
        else:
            self.last_fused_click = None
            return {
                "route": DIGIT_TO_ROUTE[pred],
                "p": p,
                "prefill_ms": prefill_ms,
                "route_ms": route_ms,
            }

    def decide(self, elements: List[Dict[str, str]], task: str, slot: str = "base") -> Dict:
        # True single-call reuse when `fused_route` just solved this exact click!
        if slot == "base" and self.last_fused_click is not None:
            f_task, f_els, f_idx, f_p = self.last_fused_click
            self.last_fused_click = None
            if f_task == task and len(f_els) <= len(elements):
                # Map label match if elements order matches prefix
                if f_idx is None:
                    return {"index": None, "p": f_p, "prefill_ms": 0.0, "decide_ms": 0.0, "reused_fused": True}
                if f_idx < len(f_els) and f_idx < len(elements) and f_els[f_idx]["label"] == elements[f_idx]["label"]:
                    return {"index": f_idx, "p": f_p, "prefill_ms": 0.0, "decide_ms": 0.0, "reused_fused": True}

        # Otherwise run exact single-pass scoring on the element list (used by
        # decideShuffled, decideShortcuts, and NextStep multi-step direct decide!).
        # Include the non-click "absent/other" route digits {0=none, 3=scroll,
        # 4=open, 5=answer, 6=decline, 7=ask} in the softmax so probability mass
        # the fused model places on "not on this screen" (decline/scroll/open/ask)
        # is properly aggregated into `none` instead of being masked out and
        # forcing a hallucinated element click.
        n_el = min(len(elements), len(ELEMENT_IDS))
        # Preserve frontmost app for multi-step decides within the same app;
        # only fall back to "macOS" for shortcut lists.
        app_for_decide = "macOS" if slot == "shortcut" else self.last_app
        prefix = format_fused_prefix(app_for_decide, elements[:n_el])
        base_cache, prefill_ms = self._get_or_prefill(slot, prefix)
        # Aggregate absent/impossible mass (`0=none`, `6=decline`) into `none`
        # without letting `open`/`scroll`/`answer`/`ask` steal clicks from
        # visible controls (e.g. "turn off Bluetooth" on AXRow "Bluetooth").
        non_click_digits = [
            len(ELEMENT_IDS) + offset
            for offset in (0, 6)  # 0=none, 6=decline
        ]
        valid_idx = list(range(n_el)) + non_click_digits
        valid_mx = mx.array(valid_idx, dtype=mx.int32)

        t0 = time.perf_counter()
        sx = mx.array([self.tokenizer.encode(format_fused_suffix(task), add_special_tokens=False)], dtype=mx.int32)
        c = copy.deepcopy(base_cache)
        logits = self.model(sx, cache=c)[0, -1, self.target_ids_mx].astype(mx.float32)
        probs = mx.softmax(logits[valid_mx], axis=-1)
        mx.eval(probs)
        decide_ms = (time.perf_counter() - t0) * 1000.0

        plist = probs.tolist()
        p_none = float(sum(plist[n_el:]))
        if n_el == 0:
            return {"index": None, "p": p_none, "prefill_ms": prefill_ms, "decide_ms": decide_ms, "reused_fused": False}
        best_el = max(range(n_el), key=lambda i: plist[i])
        best_el_p = float(plist[best_el])
        if p_none >= best_el_p:
            return {"index": None, "p": p_none, "prefill_ms": prefill_ms, "decide_ms": decide_ms, "reused_fused": False}
        return {"index": best_el, "p": best_el_p, "prefill_ms": prefill_ms, "decide_ms": decide_ms, "reused_fused": False}

    def generate_text(self, prompt: str, max_tokens: int) -> Dict:
        # Properly format Gemma 4 turn tags for both plain prompts (like
        # `payloadPrompt`) and system-wrapped prompts (`routePrompt`/`treeTextAnswer`).
        p = prompt.strip()
        if "<|turn>" not in p:
            p = f"<|turn>user\n{p}<turn|>\n<|turn>model\n"
        elif not p.endswith("<|turn>model"):
            p = p + "\n<|turn>model\n"
        else:
            p = p + "\n"
        t0 = time.perf_counter()
        first_ms: Optional[float] = None
        chunks: List[str] = []
        for resp in stream_generate(self.model, self.tokenizer, prompt=p, max_tokens=max_tokens):
            if first_ms is None:
                first_ms = (time.perf_counter() - t0) * 1000.0
            chunks.append(resp.text)
        total_ms = (time.perf_counter() - t0) * 1000.0
        text = "".join(chunks).strip()
        for marker in ("<turn|>", "<|turn>"):
            if marker in text:
                text = text.split(marker, 1)[0].strip()
        return {"text": text, "first_token_ms": first_ms or total_ms, "total_ms": total_ms}

    def verify(self, label: str, role: str, task: str) -> Dict:
        prefix = format_fused_prefix(self.last_app, self.last_elements)
        base_cache, _ = self._get_or_prefill("fused", prefix)
        suffix = (
            f'{task}\n\nThe assistant proposes to click the element labelled "{label}" ({role}). '
            "Does clicking that element perform the request? Answer with one word: yes or no.<turn|>\n<|turn>model\n"
        )
        t0 = time.perf_counter()
        sx = mx.array([self.tokenizer.encode(suffix, add_special_tokens=False)], dtype=mx.int32)
        c = copy.deepcopy(base_cache)
        logits = self.model(sx, cache=c)[0, -1, self.yes_no_mx].astype(mx.float32)
        probs = mx.softmax(logits, axis=-1)
        mx.eval(probs)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        p_yes = float(probs[0].item())
        return {"text": "yes" if p_yes >= 0.5 else "no", "p_yes": p_yes, "ms": dt_ms}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="models/gemma-4-E2B-it-MLX-4bit")
    parser.add_argument("--adapter", default=None, help="Path to RSI LoRA champion directory")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--num-layers", type=int, default=6)
    args = parser.parse_args()

    engine = MlxEngine(args.model, args.adapter, args.rank, args.num_layers)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *a):
            return

        def _send(self, code: int, obj: Dict):
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            if self.path == "/health":
                self._send(200, {"ok": True, "load_ms": engine.load_ms})
            else:
                self._send(404, {"error": "not found"})

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8")) if length else {}
            try:
                if self.path == "/prepare_router":
                    ms = engine.prepare_router(body.get("app_name"), body.get("summary", ""))
                    self._send(200, {"prefill_ms": ms})
                elif self.path == "/fused_route":
                    self._send(200, engine.fused_route(body["task"]))
                elif self.path == "/prepare":
                    els = body.get("elements", [])
                    slot = body.get("slot", "base")
                    prefix = format_fused_prefix(engine.last_app, els[: len(ELEMENT_IDS)])
                    _, ms = engine._get_or_prefill(slot, prefix)
                    self._send(200, {"prefill_ms": ms})
                elif self.path == "/decide":
                    self._send(200, engine.decide(body.get("elements", []), body["task"], slot=body.get("slot", "base")))
                elif self.path == "/generate":
                    self._send(200, engine.generate_text(body["prompt"], int(body.get("max_tokens", 64))))
                elif self.path == "/verify":
                    self._send(200, engine.verify(body["label"], body["role"], body["task"]))
                else:
                    self._send(404, {"error": "unknown route"})
            except Exception as exc:
                self._send(500, {"error": str(exc)})

    server = HTTPServer(("127.0.0.1", args.port), Handler)
    print(f"Listening on http://127.0.0.1:{args.port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
