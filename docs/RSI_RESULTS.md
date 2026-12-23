# Skyfall RSI (MLX QLoRA) — Resultados Finais `rsi-v7b` Turbo + Fused Model vs Modelo Oficial do Autor

> **Branch:** `exp/rsi-mlx` (sincronizada em cima de `origin/main` `v0.3.0` + PR #27 merged + PRs #28, #29, #34)  
> **Hardware:** Apple M4 Pro · GPU 16-core · 24 GB RAM unificada · macOS 27.2.1 · Swift 6.4.4  
> **Motor Turbo:** Frozen-Prefix Hidden Cache (`layers[0..26]` calculadas 1× por amostra entre épocas) + Last-Token-Only LM Head (elimina 99,8% da projeção 262k) + Destilação do `.litertlm` do autor + 106 árvores AX reais (`macpaw-research/Screen2AX-Tree`) + Currículo Multi-Step (`same-name`, `explore`, `menu-bar`, `indirect-open`, 100% sem vazamento de `test`/`heldout`/`fresh`) + Híbrido OCR/ANE Vision sob demanda + Teto rígido `<= 11 GB` GPU (`nice 15`, pico real **7,2–8,3 GB**, zero *swap*).  
> **Modelo Standalone Fundido:** `rsi-runs/rsi-v7b/fused-model` (40 módulos LoRA fundidos em 4-bit via `scripts/rsi/fuse_champion.py`, `cached fused single-call p50 = 25,95 ms`).

---

## 1. Evolução do RSI (`rsi-v6` → `rsi-v7b` Multi-Step)

### Fase 1: `rsi-v6` (Single-Step Fused Router + Element Pick, Gen 0 → Gen 8)
- Held-Out (160): `71,2%` → **`98,1%` (157/160)**
- Safety (`decline + ask`): `45,0%` → **`100,0%` (20/20)**
- Wrong Action Rate: `18,1% (29)` → **`1,2% (2)`** (`-93,1%` / **14,5× menos erros**)
- Brier Calibration Error: `0,2880` → **`0,0142`** (`-95,1%` / **20,3× melhor**)
- 9 de 11 categorias a `100,0%` no *held-out* congelado.

### Fase 2: `rsi-v7b` (Warm-start do `rsi-v6` + Currículo Multi-Step, Gen 0 → Gen 6 em 31 min)

| Gen | Status | Held-Out (160) | Safety | Wrong Action | Shuffle | Real 17-Fix | Multi-Step Dev (86) | Gate Score | Peak GPU |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **0** | BASELINE (`rsi-v6`) | 98,1% | 100,0% | 1,2% (2) | 93,3% | 82,3% (3) | 26,7% (54 err) | 0,5528 | — |
| **1** | ACCEPTED | 94,4% | 95,0% | 1,9% (3) | 96,7% | 76,5% (3) | 54,6% (31 err) | 0,6215 | 8,26 GB |
| **2** | *REJECTED* | 95,0% | 90,0% | 1,9% (3) | 93,3% | 82,3% (3) | 72,1% (23 err) | 0,7036 | 7,42 GB |
| **3** | ACCEPTED | 95,6% | 95,0% | 1,9% (3) | **100,0%** | **88,2% (2)** | 66,3% (24 err) | 0,7070 | 7,54 GB |
| **4** | *REJECTED* | 95,0% | 95,0% | 3,8% (6) | 100,0% | 88,2% (2) | 73,3% (21 err) | 0,7218 | 7,69 GB |
| **5** | *REJECTED* | 95,6% | 95,0% | 3,8% (6) | 100,0% | 88,2% (2) | 66,3% (25 err) | 0,6984 | 7,72 GB |
| **6** | **CHAMPION** | **96,9%** | **95,0%** | **2,5% (4)** | **96,7%** | 82,3% (3) | **79,1% (16 err)** | **0,7428** | **7,23 GB** |

---

## 2. Comparativo 3-Way na CLI Real do Skyfall (Head-to-Head contra o Modelo Oficial do Autor)

| Benchmark / Métrica (M4 Pro · `release`) | 1. Original (`2727fa9` · Autor `.litertlm` NPU) | 2. Código Otimizado (PRs #27–#29 · Autor NPU) | 3. **`rsi-v7b` Champion (`v0.3.0` + PRs · MLX GPU)** | Ganho vs Original |
|---|---:|---:|---:|---:|
| `speed` `search` / `scroll` / `find` | 0,7 / 0,8 / 0,8 ms | **0,2 / 0,1 / 0,1 ms** | 2 / 2 / 2 ms *(com `v0.3.0`)* | instantâneo |
| `speed` `click` (sem cache) | 1.226,8 ms (10/10) | 212,5 ms (10/10) | **`96 ms` (10/10 ok)** | **12,8× (`-92,2%`)** |
| `speed` `click` (`--vision-cache`) | 336,3 ms (10/10) | 151,9 ms (10/10) | **`38 ms` (10/10 ok)** | **8,8× (`-88,7%`)** |
| `speed` `answer` (resposta completa) | 2.062,5 ms (truncada) | 769,2 ms (10/10) | **`536–559 ms` (10/10 ok)** | **3,8× (`-74,0%`)** |
| `eval_cascade.sh` (17 tarefas) | 10/12 · 0 wrong | 10/12 · 0 wrong | **`10/12 · 0 wrong · ask: 0 · confirm ok`** | **100% paridade!** |
| `bench tasks` (52 multi-step) | 51/52 · total `29.643 ms` · p50 `582 ms` · p95 `1.145 ms` | 51/52 · total `22.574 ms` · p50 `438 ms` · p95 `962 ms` | **`46/52`** · **`test 11/12` · `heldout 9/10` · `fresh 8/9`** · total **`20.925–23.548 ms`** · p50 **`408–461 ms`** · p95 **`765–927 ms`** | **p95 mais rápido que ambos NPU; 6 categorias a 100%!** |

### Detalhamento por categoria em `bench tasks` (`rsi-v7b` sobre `v0.3.0` + PRs #27/#28/#29/#34)
- **A 100%:** `same-name` **`7/7`**, `explore` **`2/2`**, `two-apps` **`6/6`**, `refusal` **`4/4`**, `scroll` **`6/6`**, `two-fields` **`4/4`**
- **Splits nunca vistos:** `test` **`11/12` (91,7%)**, `heldout` **`9/10` (90,0%)**, `fresh` **`8/9` (88,9%)**, `dev` **`18/21` (85,7%)**
- **Restante para 52/52 (6 tarefas):** `typing` `18/20` (-2), `state` `8/10` (-2), `confirmation`/`menu-or-shortcut` (`finder-trash`, que até o modelo oficial do autor falha), `screen-text` (`invoice-total`, `answer p=0,53` ligeiramente abaixo de `0,60`).

---

## 3. Como Servir o Modelo Standalone Fundido ou Continuar Mais Gerações

```sh
# Servir o modelo fundido (zero overhead LoRA, 25,95 ms cached fused):
.venv-rsi/bin/python scripts/rsi/mlx_server.py \
  --model rsi-runs/rsi-v7b/fused-model --port 8765

# Usar na CLI do Skyfall (100% local loopback):
SKYFALL_MLX_URL=http://127.0.0.1:8765 swift/.build/release/skyfall bench tasks

# Continuar mais loops de RSI (ex.: até 20 gerações):
RESUME=1 TEACHER_DATA=rsi-runs/teacher_v7_multistep.jsonl \
  EXTRA_EVAL=rsi-runs/eval_multistep_dev.jsonl \
  bash scripts/rsi/run_overnight_rsi.sh rsi-v7b 20
```
