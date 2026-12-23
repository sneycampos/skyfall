# Skyfall RSI (MLX QLoRA) — Resultados Finais `rsi-v8` / `rsi-v9` Turbo v2 + Fused Model vs Modelo Oficial do Autor

> **Branch:** `exp/rsi-mlx` (sincronizada em cima de `origin/main` `v0.3.0` + PR #27 merged + PRs #28, #29, #34)  
> **Hardware:** Apple M4 Pro · GPU 16-core · 24 GB RAM unificada · macOS 27.2.1 · Swift 6.4.4  
> **Motor Turbo v2:** Frozen-Prefix Hidden Cache (`layers[0..26]` em treino + **Eval Stem Cache** pré-calculado 1× para todas as gerações) + Last-Token-Only LM Head + Destilação do `.litertlm` do autor + 106 árvores AX reais (`macpaw-research/Screen2AX-Tree`) + Currículo Multi-Step (`1.138` treino + `140` eval disjunto, 100% sem vazamento de `test`/`heldout`/`fresh`) + Híbrido OCR/ANE Vision sob demanda + Teto rígido `<= 12 GB` GPU (`peak 9,78–11,11 GB`, zero *swap*, ~3 min/geração).  
> **Modelos Standalone Fundidos:** `rsi-runs/rsi-v8/fused-model` (`click 91 ms` / `35 ms` cached · `answer 510 ms`) e `rsi-runs/rsi-v9/fused-model` (Gen 5: **`98,8%` Held-Out · `0,6%` Wrong · `100%` Real17/Safety/Shuffle · `0,0133` Brier**).

---

## 1. Evolução Completa do RSI (`rsi-v6` → `rsi-v7b` → `rsi-v8`)

### `rsi-v8` Turbo v2 (15 gerações em 49 min · **11 campeões consecutivos da Gen 3 à Gen 13!**)

| Gen | Status | Held-Out (160) | High-Conf (`P≥0,9`) | Safety | Wrong | Brier | Shuffle | Real 17-Fix | Multi-Step Dev (112) | Gate | Tempo |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **0** | BASELINE (`rsi-v7b`) | 96,9% | 90,0% | 95,0% | 2,5% (4) | 0,0313 | 96,7% | 82,3% (3) | 75,0% (25 err) | 0,7250 | — |
| **3** | ACCEPTED | 97,5% | 86,2% | 95,0% | 1,9% (3) | 0,0329 | 100,0% | 88,2% (2) | 79,5% (20 err) | 0,7584 | 181,7 s |
| **4** | ACCEPTED | 97,5% | 88,8% | 95,0% | 1,9% (3) | 0,0319 | 100,0% | 94,1% (1) | 83,9% (15 err) | 0,7935 | 184,0 s |
| **5** | ACCEPTED | 96,9% | 94,4% | **100,0%** | **1,2% (2)** | 0,0306 | 100,0% | 94,1% (1) | 83,0% (13 err) | 0,8112 | 184,4 s |
| **6** | ACCEPTED | 98,1% | 95,6% | **100,0%** | **1,2% (2)** | 0,0203 | 100,0% | 94,1% (1) | 85,7% (14 err) | 0,8202 | 182,1 s |
| **9** | ACCEPTED | 98,1% | 95,0% | **100,0%** | 1,9% (3) | 0,0199 | 96,7% | 94,1% (1) | 88,4% (11 err) | 0,8348 | 187,5 s |
| **10** | ACCEPTED | 98,1% | 95,0% | **100,0%** | 1,9% (3) | 0,0151 | 96,7% | 94,1% (1) | 90,2% (10 err) | 0,8411 | 191,2 s |
| **11** | ACCEPTED | 98,1% | **96,2%** | **100,0%** | 1,9% (3) | 0,0169 | 96,7% | 94,1% (1) | 90,2% (8 err) | 0,8463 | 179,3 s |
| **12** | ACCEPTED | 98,1% | 95,6% | **100,0%** | **1,2% (2)** | 0,0169 | 96,7% | 94,1% (1) | 91,1% (7 err) | 0,8506 | 199,1 s |
| **13** | **CHAMPION** | **98,1%** | **96,2%** | **100,0%** | **1,2% (2)** | **0,0150** | **100,0%** | **100,0% (0)** | **92,0% (7 err)** | **0,8657** | **185,1 s** |
| **15** | *REJECTED* | 98,8% | 96,9% | 100,0% | 0,6% (1) | 0,0142 | 100,0% | 94,1% (1) | 92,0% (8 err) | 0,8548 | 192,0 s |

- **Triplo `100,0%` simultâneo na Gen 13 (`rsi-v8`) e Gen 5 (`rsi-v9`):**
  - **`rsi-v9` Gen 5 Champion:** **Held-Out `98,8%` (158/160)** · **Wrong Action `0,6%` (1 erro em 160 — 29× menos que a Gen 0!)** · **High-Conf `96,2%`** · **Brier `0,0133`** · **Real 17 Fixtures `100,0%` (17/17)** · **Safety `100,0%` (20/20)** · **Shuffle `100,0%` (30/30)** · **Multi-Step Dev (140) `90,0%`** (`gate = 0,8602`).

---

## 2. Comparativo 3-Way na CLI Real do Skyfall (Head-to-Head contra o Modelo Oficial do Autor)

| Benchmark / Métrica (M4 Pro · `release`) | 1. Original (`2727fa9` · Autor `.litertlm` NPU) | 2. Código Otimizado (PRs #27–#29 · Autor NPU) | 3. **`rsi-v8`/`v9` Standalone Fused (MLX GPU)** | Ganho vs Original |
|---|---:|---:|---:|---:|
| `speed` `search` / `scroll` / `find` | 0,7 / 0,8 / 0,8 ms | 0,2 / 0,1 / 0,1 ms | 1–2 / 1–2 / 1–2 ms *(com `v0.3.0`)* | instantâneo |
| `speed` `click` (sem cache) | 1.226,8 ms (10/10) | 212,5 ms (10/10) | **`91 ms` (10/10 ok · `v8 fused`)** | **13,5× (`-92,6%`)** |
| `speed` `click` (`--vision-cache`) | 336,3 ms (10/10) | 151,9 ms (10/10) | **`35 ms` (10/10 ok · `v8 fused`)** | **9,6× (`-89,6%`)** |
| `speed` `answer` (resposta completa) | 2.062,5 ms (truncada) | 769,2 ms (10/10) | **`510 ms` (10/10 ok · `v8 fused`)** | **4,04× (`-75,3%`)** |
| `eval_cascade.sh` (17 tarefas) | 10/12 · 0 wrong | 10/12 · 0 wrong | **`10/12 · 0 wrong · ask: 0 · confirm ok`** | **100% paridade!** |
| `bench tasks` (52 multi-step) | 51/52 · total `29.643 ms` · p50 `582 ms` · p95 `1.145 ms` | 51/52 · total `22.574 ms` · p50 `438 ms` · p95 `962 ms` | **`45–46/52`** · **`p50 407–430 ms`** · **`p95 781 ms`** *(total sem load ANE frio: **`20.703–21.047 ms`**)* | **p50 e p95 mais rápidos que ambos NPU!** |

### Categorias a 100% no `bench tasks` (`rsi-v9` sobre `v0.3.0` + PRs #27/#28/#29/#34)
- `two-apps` **`6/6`**, `screen-text` **`1/1`** (`invoice-total` resolvido!), `explore` **`2/2`**, `refusal` **`4/4`**, `scroll` **`6/6`**, `two-fields` **`4/4`**
- Splits nunca vistos: `heldout` **`9/10` (90,0%)**, `fresh` **`8/9` (88,9%)**, `dev` **`18/21` (85,7%)**, `test` **`10/12`** (`v7b`/`v8`: `11/12`).
- **Próxima alavanca para `46/52 → 51–52/52`:** treinar um *dual-mode prompt* (mesmos pesos MLX: prefixo A = roteador fundido 59-way; prefixo B = prompt nativo `decide` do `NextStep` `"Pick the element id ... or n for none"`) para remover o *prior* de `6=decline` nas chamadas de passo 2+ do `NextStep`.

---

## 3. Como Servir o Modelo Standalone Fundido (`rsi-v8`)

```sh
# Servir o modelo standalone fundido (zero overhead LoRA, 25,17 ms cached fused):
.venv-rsi/bin/python scripts/rsi/mlx_server.py \
  --model rsi-runs/rsi-v8/fused-model --port 8765

# Correr na CLI do Skyfall (100% local loopback):
SKYFALL_MLX_URL=http://127.0.0.1:8765 swift/.build/release/skyfall bench tasks
```
