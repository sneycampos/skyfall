# Skyfall — Auditoria Profunda de Performance & Plano de Otimização Extrema

> **Commit base:** `2727fa9` (`PycKamil/skyfall`)  
> **Ambiente de referência:** Apple M4 Pro · macOS 27.2.1 (26B131) · Swift 6.4.4  
> **Data:** 2026-12-23  
> **Objetivo:** Reduzir drasticamente a latência ponta-a-ponta (regras, AX tree, router/prefill, vision grounding, decode/TTFT, multi-step e voz) e aumentar a precisão de grounding e routing, superando os números publicados sem comprometer nenhuma garantia local-first ou de segurança do Skyfall.

---

## 1. Validação dos *Findings* Externos contra o Código Real

Abaixo está a verificação linha a linha das 6 hipóteses levantadas inicialmente face à implementação real do repositório:

| # | Hipótese (*Finding*) | Veredito no Código | Evidência Exata | Ação no Plano |
|---|---|---|---|---|
| **1** | **Prefill em background na mudança de janela** | **Parcialmente implementado, mas com gatilho errado e travado em ecrãs reais** | `RealSession.prefetchTree()` (`RealSession.swift:1548-1579`) só dispara em *hold-to-talk* (`:755`) e VAD (`:1121`), **nunca** em `didActivateApplicationNotification`. Além disso, `guard elements.count <= maxModelIds` (`:1571`, limite = 51) cancela **todo** o prefill (incluindo `prepareRouter`) na maioria das apps reais (Safari, Mail, Finder, Electron), e `model.prepare` pré-calcula ansiosamente `base` + `shuffledBase` (`Model.swift:600-604`). | Implementar trigger *debounced* na ativação de app/janela (e acordar `WebAccessibility.wake(pid:)` proativamente), remover a trava `<= 51` para `prepareRouter`, usar top-51 estável para prefill especulativo, e tornar `shuffledBase` estritamente *lazy*. |
| **2** | **Fundir Router + Escolha do elemento / eliminar dupla chamada** | **Alto impacto — hoje há até 3 prefills completos + evicção de KV-cache** | `Cascade.swift:1572` chama `prepareModel()` (`base` + `shuffledBase`) **antes** do router correr — desperdiçando 2 prefills completos em toda rota não-click (`answer`, `open`, `scroll`, `type`, `press`, `decline`, `ask`). `prepareRouterBase` (`Model.swift:789-803`) usa formato incompatível (`Router.swift:97-114` vs `Model.swift:222-224`), causando um 3.º prefill. Além disso, `keymapFallback` (`Cascade.swift:1597`) e `.press` (`:1775`) chamam `decide(shortcutElements)` e **evictam** `base` logo antes de `elementFallback` (`:1603`). Nota: `LitertLib.swift` não expõe *constrained decoding*, mas `litert_lm_session_run_text_scoring` permite pontuar alvos single-token numa só chamada. | **Fase imediata (zero risco no modelo fine-tunado):** tornar `prepareBase` e `prepareShuffledBase` estritamente *lazy*, criar slot de KV-cache dedicado `shortcutBase` para nunca evictar `base`, eliminar dupla execução de `ruleStages()`, cachear `Keymap` por mtime, corrigir bug `"type "`/`"type in "` em `Grammar.swift`. **Fase avançada (opt-in validável):** modo experimental `--fused-router` / prefixo unificado. |
| **3** | **Visão por recorte + detetor leve de UI + Apple Vision OCR** | **Maior ganho isolado (~1.154 ms → <100 ms em alvos com texto)** | O Skyfall **já tem** `ScreenText.swift` antes do VLM! Mas `lineSaying` (`ScreenText.swift:92-99`) exige `words(line.text) == wanted` exato: em `bench speed click` (`"Click the blue Search button"`), `normalizePhrase` mantém `"blue search"`, enquanto o botão diz `"Search"` → falha sempre no OCR e cai no VLM (762 ms)! Além disso, `VisionCache.key` lê a imagem do disco e faz SHA-256 **mesmo quando `args.visionCache == nil`** (`Cascade.swift:1712, 1972`); `VisionCache` só tem 1 slot e não cacheia OCR; `model.ground` manda sempre o ecrã inteiro em 1440 px JPEG q=0.9 via disco. | (a) Matching inteligente e seguro em `ScreenText.lineSaying` (remoção de descritores visuais/cor/posição/tipo quando há **1 única** linha correspondente, preservando anti-ambiguidade); (b) `VisionCache` LRU multi-entrada com cache de OCR `[ScreenLine]` + gating estrito quando `visionCache == nil` + pre-warm do Vision OCR; (c) **Window-crop + resolução adaptativa** (`frontWindowFrame` + JPEG 0.80 / maxWidth otimizado) + propostas de ROI via `VNDetectRectanglesRequest` quando necessário. |
| **4** | **Arquitetura híbrida ANE + GPU (MLX) & velocidade de decode** | **Diagnóstico refinado: há ganhos imediatos no próprio LiteRT-LM antes de duplicar pesos com MLX** | `Engine.init` (`Engine.swift:104`) fixa `("npu", "gpu", "cpu")`. MLX-Swift não carrega `.litertlm` (exigiria pesos MLX separados +1,5–3 GB RAM/disco). Porém, `answer` leva **2.037 ms** porque: (1) paga `prepareModel` desperdiçado + `route` (~230 ms); (2) `treeTextAnswer` (`Cascade.swift:1249-1271`) envia até 200 nós / 3.000 chars e bate no teto de `96` tokens (~53 tok/s = 1.815 ms) cortando a frase a meio!; (3) `converse()` faz `trimmingCharacters` `O(N²)` por chunk (`Model.swift:872`); (4) `Bench.swift` não mede `first_text_ms` (TTFT real de streaming). | Tornar o backend de texto configurável (`SKYFALL_TEXT_BACKEND` / `--text-backend npu\|gpu`) para testar NPU vs GPU empiricamente no mesmo `.litertlm`, corrigir `O(N²)` no streaming e `engineSettingsDelete` leak em `Engine.swift`, medir `first_text_ms` (TTFT) + breakdown completo (`route_ms`, `capture_ms`, `read_text_ms`, `safety_ms`) em `Bench.swift`, e compactar `treeTextAnswer` para respostas completas e concisas. Documentar roadmap MLX-Swift híbrido. |
| **5** | **Modelo em dois níveis / MoE para precisão** | **Não implementado; seams naturais já existem** | `Cascade` usa 1 único `any Model`. Os limiares `routeThreshold` (0.8), `threshold` (0.9), `overflowThreshold` (0.8) e `verify` são pontos ideais de escalamento por incerteza. | Arquitetar e documentar interface `EscalatingModel` (2B ANE rápido → 7B–12B/MoE local apenas nos ~5–10% de casos incertos/multi-step difíceis). |
| **6** | **Fine-tuning em falhas reais + memória por app** | **Nenhuma memória por app existe hoje** | Apenas caches efémeros (`VisionCache` 1 slot, `TreeFreshness`, `AppIndex`). | Implementar **`AppActionMemory`** persistente e segura por app (`(bundleId, normalizedPhrase) -> (role, label, subrole, menuPath)`), **somente** para ações de baixo risco confirmadas, sempre re-resolvendo na árvore AX atual (match único) e passando integralmente por `finish()` (safety/confirmação). |

---

## 2. Gargalos Exclusivos Descobertos na Nossa Auditoria (Fora dos *Findings*)

Além dos 6 pontos acima, a auditoria completa do código revelou **10 gargalos concretos de alta prioridade**:

1. **`Cascade.swift:1572` + `Model.swift:598-605` — Prefill ansioso desperdiçado**:
   - `prepareModel()` corre antes de `route()` e pré-calcula tanto `base` como `shuffledBase`. Em todas as rotas não-click, 100% deste trabalho é jogado fora; em clicks que falham na árvore (indo a visão) ou pedem confirmação/ask, `shuffledBase` é desperdiçado.
2. **`ClosedMenus.swift:36-78` + `NextStep.swift:484` — Walk de menus fechados sem cache (até 300 ms/chamada)**:
   - `closedMenuCommands(pid:)` percorre a barra de menus inteira via IPC AX (budget 300 ms) em cada pedido curto sem match no ecrã e repetidamente dentro do loop `for part in open` em multi-step.
   - **Fix**: cache por `pid` com TTL curto + invalidação por alteração de menu/foco/app.
3. **`AXWalk.swift:204, 384-399, 458` — 2 a 4 round-trips IPC Mach por nó AX**:
   - Lê `AXRole` separadamente (`:384`), depois `readElement` relê todos os `walkAttributes` incluindo `AXRole` (`:395`); `formSwitch` relê tudo (`:204`); `AXWindow` lê `AXRole` em todos os filhos para ordenar toolbars (`:458`) antes de entrar no `walk()`; `supportsPress` chama `AXUIElementCopyActionNames` em nós inertes; `elementIds()` aloca `[String]` de 51 posições **para cada elemento** (`:399`).
   - **Fix**: batch único com `AXUIElementCopyMultipleAttributeValues`, reutilização dos atributos já lidos e constante estática para `elementIds`.
4. **`Cascade.swift:1306, 1559, 1766` — Dupla execução de regras e leitura repetida de `keymap.json`**:
   - Pedidos que chegam ao modelo correm `ruleStages()` duas vezes (`cascadeRules` e `decideStages`), aplicam `CustomWords.apply` 3–4× e leem + parseiam `keymap.json` do disco 2–3× por pedido.
   - **Fix**: cache de `Keymap` validado por mtime + propagar resultados de normalização/regras.
5. **`Cascade.swift:2114` — IPC AX ao vivo em `finish()` mesmo em rotas passivas e fixtures**:
   - `finish()` invoca `focusedField()` e `openDialogText()` (até 40 hops `AXParent` + BFS de 60 nós) em **toda** decisão — inclusive `answer`, `ask`, `scroll`, `open` e quando `args.treeFile != nil` (fixtures!).
   - **Fix**: consultar apenas em árvores ao vivo e somente quando `needsConfirmationAction` realmente precisa desses sinais.
6. **`FieldText.swift:23-29` & `Switches.swift:26-31` — Compilação de `NSRegularExpression` no hot path**:
   - Regexes recompiladas do zero a cada chamada. Hoist para `static let`.
7. **`Engine.swift:129-132, 317-322, 489` & `Model.swift:706, 726, 872` — Bugs e micro-gargalos no FFI**:
   - Leak de `engineSettingsDelete(settings)` no caminho de sucesso; lock morto `StreamChannel.lock`; `strdup`/`free` por alvo a cada `Session.score`; bug latente de `--shortlist` em `prepareBase` vs `decideOn`; `O(N²)` `trimmingCharacters` em cada chunk de `converse()`; erro de contagem de `modelCalls` em `Bench.swift:577-588` (estimado em vez de medido).
8. **`LiveControl.swift:77-92` & `StageLog.swift:312-323` — I/O síncrono de disco no hot path**:
   - `createDirectory` + open + seek + write + close na thread do chamador a cada evento. Passar para fila serial assíncrona com `FileHandle` reutilizado.
9. **`SkyfallVoice` & `UnifiedVoiceSession` — Contenção de threads e alocações a 50 Hz**:
   - `decodeParakeetPartial` e `enqueueParakeetFinal` disparam `transcribe` concorrentemente em `Task.detached` (competindo pelos mesmos 4 threads CPU da Sherpa); `SpeechSegmenter` aloca `[Float]` slice a cada 20 ms e faz `removeFirst` `O(n)` (`PauseDetector` idem); `Sherpa.swift:234-236` faz 3 alocações para padding.
10. **`TargetReader.swift` & `RealSession.swift` — Polling e dupla computação**:
    - `TargetReader.race` vaza task de 500 ms em toda leitura rápida; `refreshSpeculation` calcula `treeFingerprint` duas vezes; `warmedModelOrWaiting` faz polling `Task.sleep(20ms)`; `NextStep.swift` chama `goalPayload` (`model.generate`) antes de verificar partes determinísticas (`open`/`switch`).

---

## 3. Plano de Implementação (Ondas)

### Onda 1 — Baseline Real ("Antes")
- Build release limpo do commit `2727fa9`.
- Download verificado do runtime LiteRT-LM (`scripts/fetch_runtime.sh`) + `gemma-4-E2B-skyfall_coreai_4k.litertlm`.
- Captura dos números **Antes** em:
  1. `skyfall bench speed --runs 10 --seed 1` (e com `--vision-cache`)
  2. `skyfall bench everyday`
  3. `skyfall bench tasks` (52 tarefas multi-step — precisão + latência + contagem real de chamadas ao modelo)
  4. `scripts/eval_cascade.sh` (17 tarefas)
  5. `skyfall-voice-bench decide --iters 200` + micro-benchmarks de componentes (OCR, VisionCache, Keymap, Regex, AX parsing, Voice framing)

### Onda 2 — Implementação Paralela via Swarm (`gemini-helium-high`)
- **Worker `opt-engine`** (`SkyfallLiteRT/Engine.swift`, `SkyfallCore/Model.swift`):
  - `prepareBase` + `prepareShuffledBase` lazy (via método dedicado ou sob demanda), slot separado `shortcutBase` para evitar evicção do KV-cache da tela, fix do bug `--shortlist`, backend configurável (`SKYFALL_TEXT_BACKEND`), fix de leak `engineSettingsDelete` + lock morto, eliminação de `strdup`/`free` por alvo em `Session.score`, fix de `O(N²)` em `converse()`, contador atómico real de chamadas ao modelo (`realModelCalls`).
- **Worker `opt-cascade`** (`Cascade.swift`, `Grammar.swift`, `Keymap.swift`, `ClosedMenus.swift`, `AXWalk.swift`, `Elements.swift`, `FieldText.swift`, `Switches.swift`, `NextStep.swift`, `AppActionMemory.swift`):
  - Remover `prepareModel()` ansioso antes do router; eliminar dupla execução de `ruleStages()`; cache de `Keymap` por mtime; cache per-PID de `closedMenuCommands`; `AXWalk` com IPC batching + `static let elementIds`; gated `focusedField()`/`openDialogText()` em `finish()`; hoist de regexes em `FieldText` e `Switches`; fix `"type in "` em `Grammar.swift`; adiar `goalPayload` em `NextStep.swift`; adicionar `AppActionMemory` (segura por app).
- **Worker `opt-vision`** (`ScreenText.swift`, `VisionCache.swift`, `Screen.swift`, `Safety.swift`, `Bench.swift`, `skyfall/main.swift`):
  - Matching inteligente e anti-ambiguidade em `ScreenText.lineSaying` (remoção segura de descritores visuais/UI com match único); `VisionCache` LRU multi-entrada com cache de OCR `[ScreenLine]`, fast hex encoding e gating quando `visionCache == nil`; pre-warm assíncrono do Vision OCR; captura com window-crop + qualidade JPEG 0.80 / `VISION_MAX_WIDTH` adaptativo + `VNDetectRectanglesRequest` ROI helper; observabilidade completa em `Bench.swift` (`route_ms`, `capture_ms`, `read_text_ms`, `safety_ms`, `first_text_ms`, `real_model_calls`) e suporte a `--text-backend`.
- **Worker `opt-session`** (`RealSession.swift`, `TargetReader.swift`, `LiveControl.swift`, `StageLog.swift`, `UnifiedVoiceSession.swift`, `SpeechSegmenter.swift`, `PauseDetector.swift`, `Sherpa.swift`, `WebAccessibility.swift`):
  - Prefill em background debounced na mudança de app ativa (`didActivateApplicationNotification`), removendo trava `<= 51` para `prepareRouter` e acordando `WebAccessibility.wake(pid:)` proativamente; eliminar duplo `treeFingerprint`; cancelar timer leaked em `TargetReader.race`; mover `ActionLog`/`StageLog` para fila serial assíncrona com handle reutilizado; evitar contenção partial vs final no Parakeet; reduzir alocações em `SpeechSegmenter`, `PauseDetector` e `Sherpa`.

### Onda 3 — Validação, Benchmarks "Depois" & Revisão Final
- Rodar `swift test` completo + `SKYFALL_REAL_MODEL=1 swift test`.
- Re-executar todos os benchmarks no mesmo M4 Pro e comparar **Antes vs Depois** (latência p50/p95, TTFT, chamadas reais ao modelo, precisão nas 52 tasks e 17 eval tasks).
- Testar empiricamente `SKYFALL_TEXT_BACKEND=gpu` vs `npu` no mesmo modelo `.litertlm`.
- Documentar todos os resultados finais aqui e disponibilizar `scripts/bench_compare_opt.sh` para reprodução fácil a qualquer momento.

---

## 4. Descoberta Crítica Extra durante a Medição — Bug `routerUseLetters` (5× no Router!)

Durante o *profiling* da nossa nova telemetria (`route_ms`), descobrimos um gargalo escondido no código upstream (`Model.swift:668, 862`) que **nenhum *finding* anterior havia detetado**:

- `routeOn` começava **todas as chamadas** com `var useLetters = false`, tentando pontuar os nomes completos das 8 rotas (`click, press, type, scroll, open, answer, decline, ask`).
- Como o tokenizador do Gemma 4 divide palavras de rota em múltiplos tokens, `session.score(targets:)` **falhava 100% das vezes**, entrava no `catch`, descartava `routerBase`, e **re-prefillava o prompt de letras do zero** (~84 ms).
- Na chamada seguinte, `prepareRouter` voltava a usar `useLetters = false`, **evictando** o KV-cache de letras e pagando **outros ~84 ms** de prefill desperdiçado — totalizando **~242 ms** em cada pedido quando a inferência real do router (`clone` 0,2 ms + `prefill` 20,7 ms + `score` 27,7 ms) custa apenas **~49 ms**!
- **Correção:** persistir `routerUseLetters` no `inferenceLoop` do `FfiModel` assim que o primeiro fallback ocorre (`Model.swift:591, 672, 863`). Resultado imediato: **`route_ms` caiu de ~242 ms → ~53 ms (-78% / ~4,6× mais rápido)** com **zero impacto em precisão** (pois o modelo já estava a usar letras em 100% das chamadas).

---

## 5. Teste Empírico do *Finding #4* (`--text-backend gpu` no LiteRT-LM)

Adicionámos suporte configurável via `SKYFALL_TEXT_BACKEND` / `--text-backend <npu|gpu|cpu>` em `Engine.swift` e `skyfall/main.swift` e testámos diretamente no M4 Pro com `gemma-4-E2B-skyfall_coreai_4k.litertlm`:

- Resultado: `litert_lm_engine_create` devolve `FAILED_PRECONDITION: !model_signatures.input_positions.empty() Input positions not found.`
- **Conclusão empírica:** o artefacto `.litertlm` oficial do Skyfall é compilado exclusivamente com assinaturas do Apple Core AI NPU (`prefill_128`, `decode`, `verify`). Para explorar decode em GPU (MLX-Swift ou LiteRT GPU), é obrigatório manter um segundo conjunto de pesos quantizados (~1,5–3 GB extra de disco/RAM). Com as otimizações aplicadas no próprio pipeline NPU (`routerUseLetters`, `prepare` lazy, `treeTextAnswer` compacto), já reduzimos `answer` de **2.062,5 ms → 736,9 ms (-64,3%)** com **TTFT real de 155 ms** sem duplicar memória nem download.

---

## 6. Resultados Medidos no M4 Pro (Antes vs Depois)

> Medições reais em release build (`swift build -c release`) no mesmo **Apple M4 Pro · macOS 27.2.1 · Swift 6.4.4** com o modelo oficial `gemma-4-E2B-skyfall_coreai_4k.litertlm` (SHA-256 verificado) e `libLiteRtDispatch_AppleCoreAI.dylib`.  
> Reproduzível a qualquer momento via `bash scripts/bench_compare_opt.sh`.

### 6.1 `skyfall bench speed` — Sem Vision Cache (`--runs 10 --seed 1`)

| Cenário | Antes (p50) | Depois (p50) | Melhoria | Speedup | Breakdown Depois (mediana) | OK |
|---|---:|---:|---:|---:|---|---:|
| `search` (rule) | 0,7 ms | **0,2 ms** | **-71,4%** | **3,50×** | `calls = 0` | 10/10 |
| `scroll` (rule) | 0,8 ms | **0,1 ms** | **-87,5%** | **8,00×** | `calls = 0` | 10/10 |
| `find` (rule) | 0,8 ms | **0,1 ms** | **-87,5%** | **8,00×** | `calls = 0` | 10/10 |
| `click` (vision) | 1.226,8 ms | **212,5 ms** | **-82,7%** | **5,77×** | `route 53,9` + `decide 87,4` + `OCR 69,2` (**0 VLM frames**) | 10/10 |
| `answer` (model) | 2.062,5 ms | **769,2 ms** | **-62,7%** | **2,68×** | `route 54,5` + `answer 709,7` (**TTFT `first_text_ms` = 162,7 ms**) | 10/10 |

### 6.2 `skyfall bench speed --vision-cache` (`--runs 10 --seed 1`)

| Cenário | Antes (p50) | Depois (p50) | Melhoria | Speedup | Breakdown Depois (mediana) | OK |
|---|---:|---:|---:|---:|---|---:|
| `search` (rule) | 0,6 ms | **0,2 ms** | **-66,7%** | **3,00×** | `calls = 0` | 10/10 |
| `scroll` (rule) | 0,4 ms | **0,1 ms** | **-75,0%** | **4,00×** | `calls = 0` | 10/10 |
| `find` (rule) | 0,5 ms | **0,1 ms** | **-80,0%** | **5,00×** | `calls = 0` | 10/10 |
| `click` (cached) | 336,3 ms | **151,9 ms** | **-54,8%** | **2,21×** | `route 56,7` + `decide 90,8` + cache hit | 10/10 |
| `answer` (model) | 2.063,9 ms | **736,9 ms** | **-64,3%** | **2,80×** | `route 51,1` + `answer 683,9` (**TTFT `first_text_ms` = 155,1 ms**) | 10/10 |

### 6.3 `skyfall bench tasks` (52 Tarefas Multi-Step Reais)

| Métrica | Antes (`2727fa9`) | Depois | Melhoria |
|---|---:|---:|---:|
| Tarefas aprovadas | **51 / 52** | **51 / 52** | 0 regressões |
| Tempo total (52 tarefas) | 29.643 ms | **22.574 ms** | **-7.069 ms (-23,8%)** |
| Latência p50 | 582 ms | **438 ms** | **-24,7% (1,33×)** |
| Latência p95 | 1.145 ms | **962 ms** | **-16,0%** |
| Latência máxima | 1.335 ms | **1.013 ms** | **-24,1%** |
| Chamadas ao modelo (`generate`) | 205 (`42`) | **201 (`38`)** | -4 chamadas `generate` (adiadas) |

### 6.4 `skyfall bench everyday` (11 Casos) & `scripts/eval_cascade.sh` (17 Tarefas)

| Suite / Métrica | Antes (`2727fa9`) | Depois | Melhoria |
|---|---:|---:|---:|
| `everyday` soma (11 casos) | 84,54 ms | **22,40 ms** | **-73,5% (3,77×)** |
| `everyday` mediana | 1,01 ms | **0,45 ms** | **-55,4% (2,24×)** |
| `eval_cascade` exatidão | 10/12 doable · 5 abstain · 0 wrong | **10/12 doable · 5 abstain · 0 wrong** | 0 regressões, confirm ok |
| `eval_cascade` `rule` p50 | 1 ms | **0 ms** | Instantâneo |
| `eval_cascade` `model` p50 | 573 ms | **307 ms** | **-46,4% (1,87×)** |
| `eval_cascade` `open` p50 | 257 ms | **50 ms** | **-80,5% (5,14×)** |
| `eval_cascade` `vision` (alvos sem texto) | 1.283 ms | **1.120 ms** | **-12,7%** |

---

## 7. Roadmap Futuro (Otimizações de Médio/Longo Prazo)

1. **Prefixo Unificado / Router + Elemento Fundido (Fine-tuning dedicado):** como o checkpoint atual `gemma-4-E2B-skyfall` foi treinado com prompts separados para router e decide, fundir ambos num só prefixo com tokens de rota + `A..z` em 1 única chamada `session.score` (eliminando mais ~85 ms nos cliques) requer um pequeno passo de fine-tuning SFT no mesmo dataset do Skyfall.
2. **Arquitetura Híbrida ANE + MLX-Swift (Finding #4):** para respostas longas (>50 tokens), adicionar um backend opcional MLX-Swift 4-bit dedicado ao decode GPU (enquanto ANE faz prefill/scoring) pode elevar o decode de ~55 tok/s para >120 tok/s no M4 Pro, ao custo de ~1,5–2 GB extra de pesos.
3. **Escalamento em Dois Níveis (Finding #5):** conectar um modelo local 7B–12B/MoE nos seams já existentes (`routeThreshold = 0.8`, `threshold = 0.9`, `overflowThreshold = 0.8`) apenas quando o 2B devolver baixa confiança ou abstiver em tarefas multi-step complexas (como o único caso restante `finder-trash` nos 52 tasks).
4. **Integração UI/Onboarding da `AppActionMemory`:** a infraestrutura segura `AppActionMemory` já foi implementada e testada em `SkyfallCore`; o próximo passo de produto é expô-la nas Definições (com visualização e limpeza de memórias por app).

