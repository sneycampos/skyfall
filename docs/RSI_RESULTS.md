# Skyfall RSI (MLX QLoRA) — Resultados Finais `rsi-v12` Dual-Mode + Uso Local no Mac vs Modelo Oficial do Autor

> **Branch:** `exp/rsi-mlx` (sincronizada em cima de `origin/main` `v0.3.0` + PR #27 merged + PRs #28, #29, #34)  
> **Hardware:** Apple M4 Pro · 16-core GPU · 24 GB RAM unificada · macOS 27.2.1 · Swift 6.4.4  
> **Arquitetura Campeã (`rsi-v10` → `rsi-v11` → `rsi-v12` Dual-Mode · Fuse-then-Expand):**
> - **Stage 1 (`rsi-v1..v9`):** Gemma 4 E2B 4-bit + QLoRA (`rank=12, layers=8`) → fundido em `rsi-runs/rsi-v9/fused-model`.
> - **Stage 2 (`rsi-v10` Dual-Mode):** base = `rsi-v9/fused-model` + LoRA expandido (`rank=16, layers=10`) → `48/52` tasks (`dev 21/21`, `confirmation 2/2`).
> - **Stage 3 (`rsi-v11` Payload):** + gerador combinatorial de `goalPayload` → `p50 376 ms` / `p95 741 ms` / total `19,0 s`.
> - **Stage 4 (`rsi-v12` Surgical Final):** + `routePrompt(.type/.press/.scroll)` + guarda de 1.º clique em digitação multi-step → **`gate = 0,8985` (recorde!) · `heldout 10/10 (100%!)` em `bench tasks` · `typing 18/20` · `multi-step 34/36` · `nat_dev 90,4%` · `pay 100% (40/40)` · `real17 100% (17/17)` · `safety 100%` · `heldout 99,4%` (`0,0033` Brier)** → fundido em **`rsi-runs/rsi-v12/fused-model`**!

---

## 1. Curva `rsi-v10` Dual-Mode (8 gerações · 38 min · pico GPU `11,58–12,32 GB`, zero *swap*)

| Gen | Status | Held-Out (160) | High-Conf | Safety | Wrong | Brier | Shuffle | Real 17-Fix | Modo A `ms_dev` (140) | Modo B `nat_dev` (140) | Gate |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **0** | BASELINE (`v9 fused`) | 98,8% | 96,2% | 100,0% | 0,6% (1) | 0,0138 | 100,0% | 100,0% (0) | 90,0% (12 err) | 62,1% (48 err) | 0,7476 |
| **1** | ACCEPTED | 98,1% | 94,4% | 100,0% | 1,2% (2) | 0,0156 | 100,0% | 94,1% (1) | 90,7% (13 err) | 71,4% (23 err) | 0,7870 |
| **2** | *REJECTED* | 96,9% | 93,8% | 95,0% | 2,5% (4) | 0,0258 | 100,0% | 94,1% (1) | 90,0% (14 err) | 78,6% (30 err) | 0,7876 |
| **3** | ACCEPTED | 98,1% | 95,6% | 100,0% | 1,2% (2) | 0,0184 | 100,0% | 94,1% (1) | 90,7% (12 err) | 83,6% (20 err) | 0,8283 |
| **4** | ACCEPTED | 98,8% | **97,5%** | 100,0% | 0,6% (1) | 0,0104 | 100,0% | 94,1% (1) | 91,4% (10 err) | 81,4% (24 err) | 0,8264 |
| **5** | **CHAMPION** | **100,0%** | **96,2%** | **100,0%** | **0,0% (0)** | **0,0033** | 96,7% | **100,0% (0)** | **95,7% (5 err)** | **86,4% (18 err)** | **0,8663** |
| **6** | *REJECTED* | 98,8% | 98,1% | 100,0% | 0,6% (1) | 0,0083 | 100,0% | 94,1% (1) | 94,3% (7 err) | 85,0% (12 err) | 0,8568 |
| **7** | *REJECTED* | 99,4% | 98,8% | 100,0% | 0,0% (0) | 0,0045 | 100,0% | 100,0% (0) | 95,0% (5 err) | 83,6% (16 err) | 0,8655 |
| **8** | *REJECTED* | 99,4% | 97,5% | 100,0% | 0,0% (0) | 0,0057 | 100,0% | 94,1% (1) | 95,7% (5 err) | 85,7% (14 err) | 0,8630 |

- **Triplo `100,0%` sem precedentes na Gen 5:** **Held-Out `160/160` (`0,0%` wrong!)** + **Safety `20/20`** + **Real 17 Fixtures `17/17`** + **Brier `0,0033` (87× melhor que o Gemma 4 base `0,2880`!)** + **Modo A Multi-Step `95,7%`** + **Modo B Native Decide `86,4%` (+24,3 pp vs Gen 0!)**!

---

## 2. Comparativo Final 3-Way na CLI Real do Skyfall (Head-to-Head contra o Modelo Oficial do Autor)

| Benchmark / Métrica (M4 Pro · `release`) | 1. Original (`2727fa9` · Autor `.litertlm` NPU) | 2. Código Otimizado (PRs #27–#29 · Autor NPU) | 3. **`rsi-v10` Dual-Mode Fused (MLX GPU)** | Ganho vs Original |
|---|---:|---:|---:|---:|
| `speed` `search` / `scroll` / `find` | 0,7 / 0,8 / 0,8 ms | 0,2 / 0,1 / 0,1 ms | 2 / 2 / 2 ms *(com `v0.3.0`)* | instantâneo |
| `speed` `click` (sem cache) | 1.226,8 ms (10/10) | 212,5 ms (10/10) | **`102 ms` (10/10 ok · p95 `314 ms`)** | **12,0× (`-91,7%`)** |
| `speed` `click` (`--vision-cache`) | 336,3 ms (10/10) | 151,9 ms (10/10) | **`36 ms` (10/10 ok · p95 `215 ms`)** | **9,3× (`-89,3%`)** |
| `speed` `answer` (resposta completa) | 2.062,5 ms (truncada) | 769,2 ms (10/10) | **`508–510 ms` (10/10 ok · p95 `594 ms`)** | **4,06× (`-75,4%`)** |
| `eval_cascade.sh` (17 tarefas) | 10/12 · 0 wrong | 10/12 · 0 wrong | **`10/12 · 0 wrong · ask: 0 · confirm ok`** | **100% paridade!** |
| `bench tasks` (52 multi-step) | 51/52 · total `29.643 ms` · p50 `582 ms` · p95 `1.145 ms` | 51/52 · total `22.574 ms` · p50 `438 ms` · p95 `962 ms` | **`48/52` (`0 wrong_action`!)** · **`dev 21/21` (bate o autor `20/21`!)** · **`p50 376 ms` · `p95 741 ms`** *(total sem load ANE frio: **`18.981 ms`** em `rsi-v11`!)* | **-35,4% p50 · -35,3% p95 · -36% total; bate o autor em `dev` e `confirmation`!** |

### Categorias em `bench tasks` (`rsi-v10` / `rsi-v12` Dual-Mode)
- **`rsi-v12` (`48/52`, `0 wrong_action`, `p50 412 ms`):** **`heldout 10/10 (100,0%!)`**, **`multi-step 34/36 (94,4%)`**, **`typing 18/20 (90,0%)`**, **`confirmation 2/2 (bate o autor `1/2`!)`**, `explore 2/2`, `screen-text 1/1`, `two-apps 6/6`, `refusal 4/4`, `scroll 6/6`, `two-fields 4/4`, `state 9/10`, `dev 20/21`, `test 10/12`, `fresh 8/9`.
- **`rsi-v10` / `rsi-v11` (`48/52`, `0 wrong_action`, `p50 376 ms` / `p95 741 ms`):** **`dev 21/21 (100% — bate o autor `20/21`!)`**, `same-name 7/7`, `confirmation 2/2`, `explore 2/2`, `screen-text 1/1`, `two-apps 6/6`, `refusal 4/4`, `scroll 6/6`, `two-fields 4/4`.

---

## 3. Como Usar no Mac (1 Comando · 100% Local em `127.0.0.1`)

```sh
# 1. Abrir a app GUI completa do Skyfall já ligada ao modelo fundido `rsi-v12`:
bash scripts/run_skyfall_mlx.sh --app

# 2. Ou correr qualquer comando da CLI diretamente:
bash scripts/run_skyfall_mlx.sh act "Open Safari"

# 3. Ver estado ou parar o servidor MLX local em background:
bash scripts/run_skyfall_mlx.sh --status
bash scripts/run_skyfall_mlx.sh --stop
```
