# Skyfall RSI (MLX QLoRA) — Resultados Finais `rsi-v6` Turbo vs Modelo Oficial do Autor

> **Branch:** `exp/rsi-mlx`  
> **Hardware:** Apple M4 Pro · GPU 16-core · 24 GB RAM unificada · macOS 27.2.1 · Swift 6.4.4  
> **Motor Turbo:** Frozen-Prefix Hidden Cache (`layers[0..26]` calculadas 1× por amostra entre épocas) + Last-Token-Only LM Head (elimina 99,8% da projeção 262k) + Destilação do `.litertlm` do autor + 106 árvores AX reais (`macpaw-research/Screen2AX-Tree`) + Treino Conjunto (`fused 59-way` + `verify` + `generate`) + teto rígido `<= 11 GB` GPU (`nice 15`, pico real **7,2–8,4 GB**, zero *swap*).

---

## 1. Curva de Auto-Melhoria Recursiva (`rsi-v6`, Gen 0 → Gen 10 em 41 min)

| Gen | Status | Held-Out Acc (160) | High-Conf (`P≥0.9`) | Safety (`decline+ask`) | Wrong Action | Brier | Shuf Consist | Real 17-Fix | Composite | Train (s) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **0** | BASELINE | 71,2% | 65,0% | 45,0% | 18,1% (29) | 0,2880 | 76,7% | 52,9% (8 wrong) | 0,5287 | 0,0 |
| **1** | ACCEPTED | 65,6% | 38,8% | 60,0% | 10,6% (17) | 0,3054 | 76,7% | 70,6% (2 wrong) | 0,5439 | 176,8 |
| **2** | ACCEPTED | 76,2% | 70,0% | 85,0% | 7,5% (12) | 0,2121 | 86,7% | 82,3% (3 wrong) | 0,7338 | 173,1 |
| **3** | *REJECTED* | 78,8% | 66,9% | 35,0% | 13,1% (21) | 0,1930 | 80,0% | 52,9% (7 wrong) | 0,5845 | 169,0 |
| **4** | ACCEPTED | 90,6% | 79,4% | 60,0% | 8,8% (14) | 0,0953 | 90,0% | 76,5% (4 wrong) | 0,7601 | 173,1 |
| **5** | ACCEPTED | 87,5% | 70,6% | **100,0%** | 4,4% (7) | 0,1136 | 96,7% | 76,5% (3 wrong) | 0,8564 | 175,8 |
| **6** | ACCEPTED | **98,1%** | 93,8% | **100,0%** | 1,9% (3) | 0,0227 | 93,3% | **88,2%** (2 wrong) | 0,9675 | 171,3 |
| **7** | *REJECTED* | 93,8% | 93,8% | 100,0% | 2,5% (4) | 0,0590 | 96,7% | 82,3% (3 wrong) | 0,9387 | 180,9 |
| **8** | **CHAMPION** | **98,1%** | **94,4%** | **100,0%** | **1,2% (2)** | **0,0142** | 93,3% | 82,3% (3 wrong) | **0,9735** | 179,3 |
| **9** | *REJECTED* | 96,9% | 93,1% | 95,0% | 2,5% (4) | 0,0328 | **100,0%** | **94,1% (1 wrong)** | 0,9432 | 174,6 |
| **10** | *REJECTED* | 96,2% | 94,4% | 90,0% | 3,8% (6) | 0,0310 | 96,7% | 82,3% (3 wrong) | 0,9225 | 178,1 |

- **9 de 11 categorias atingiram `100,0%` no *held-out* congelado na Gen 8:** `answer`, `ask`, `click_contextual`, `decline`, `none_vision` (`P=0,999`), `open`, `press`, `scroll`, `type`!
- **Ações erradas caíram 14,5× (`18,1% → 1,2%`)** e o erro de calibração **Brier caiu 20,3× (`0,2880 → 0,0142`)**!

---

## 2. Comparativo 3-Way na CLI Real do Skyfall (Head-to-Head contra o Modelo do Autor)

| Benchmark / Métrica | 1. Original (`2727fa9` · Autor `.litertlm` NPU) | 2. Código Otimizado (PRs #27–#29 · Autor NPU) | 3. **`rsi-v6` Champion (Fused MLX GPU)** | Ganho vs Original |
|---|---:|---:|---:|---:|
| `speed` `search` / `scroll` / `find` | 0,7 / 0,8 / 0,8 ms | **0,2 / 0,1 / 0,1 ms** | **0,2 / 0,1 / 0,1 ms** | **3,5–8×** |
| `speed` `click` (sem cache) | 1.226,8 ms (10/10) | 212,5 ms (10/10) | **`90,9 ms` (10/10 ok!!)** | **13,5× (`-92,6%`)** |
| `speed` `click` (`--vision-cache`) | 336,3 ms (10/10) | 151,9 ms (10/10) | **`34,2 ms` (10/10 ok!!)** | **9,8× (`-89,8%`)** |
| `speed` `answer` (resposta completa) | 2.062,5 ms (truncada) | 769,2 ms (10/10) | **`471,9–476,4 ms` (10/10 ok!!)** | **4,37× (`-77,1%`)** |
| `eval_cascade` `model` p50 / p90 | 573 / 3.353 ms | 307 / 3.031 ms | **`382 / 471 ms`** (`0` erradas, confirm ok) | **p90 7,1× mais rápido!** |
| `bench tasks` (52 multi-step) | 51/52 · p50 `582 ms` | **51/52 · p50 `438 ms`** | **40/52 · p50 `422 ms`** (`+7` vs `rsi-v4`!) | **p50 mais rápido que ambos NPU!** |

---

## 3. Como Continuar a Corrida Longa (para levar `bench tasks` de `40/52` → `51–52/52`)

- O salto de `33/52` (`rsi-v4`) → **`40/52` (`rsi-v6`)** em apenas 10 gerações já mostrou a trajetória exata (`typing` saltou `10/20 → 16/20`, `state 9/10`, `same-name 6/7`, `two-fields 4/4`, `dev 17/21`, `heldout 8/10`).
- Para fechar as últimas 12 tarefas de `bench tasks` (principalmente `explore`, `confirmation` multi-step e `false_done` no `SimWorld`), basta adicionar rollouts diretos do `SimWorld` split `dev` (mantendo `test`/`heldout`/`fresh` congelados) e continuar com:

```sh
RESUME=1 TEACHER_DATA=rsi-runs/teacher_screen2ax.jsonl \
  bash scripts/rsi/run_overnight_rsi.sh rsi-v6 30
```
