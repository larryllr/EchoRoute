# Breaking Both Walls of Fine-Grained MoE Decoding: Lossless Multi-Token Drafting (`LLR-MTP`) and Strictly Causal Working-Set Routing (`EchoRoute`)

**Author:** Liangrui Li (`kuankuanllr@gmail.com`)

> **Full-Stack Paper Twin (Markdown + KaTeX Edition)** | Companion LaTeX: [echoroute_llrmtp_paper.tex](file:///C:/Users/%E5%AE%BD%E5%AE%BD/.gemini/antigravity/scratch/plan-b-glidemtp/paper/echoroute_llrmtp_paper.tex) & [references.bib](file:///C:/Users/%E5%AE%BD%E5%AE%BD/.gemini/antigravity/scratch/plan-b-glidemtp/paper/references.bib) | Plugin: [echoroute/](file:///C:/Users/%E5%AE%BD%E5%AE%BD/.gemini/antigravity/scratch/plan-b-glidemtp/echoroute/echoroute/__init__.py) | Reproducibility Index: [REPRODUCIBILITY.md](file:///C:/Users/%E5%AE%BD%E5%AE%BD/.gemini/antigravity/scratch/plan-b-glidemtp/release/REPRODUCIBILITY.md)

---

## Abstract

Decoding fine-grained Mixture-of-Experts (MoE) LLMs (`64–512` experts/layer) hits **two consecutive walls**:
1. **Wall 1 — The Drafting Wall**: Plain autoregressive (AR) decoding on `Qwen3.8-125B NVFP4` runs at `186.1 tok/s` (`5.37 ms/tok`), while quantizing its native 2.7B MTP head (`Q4-dense / Q2-expert / top-6/8`) degrades held-out acceptance ($\tau_{12}: 5.01 \to 4.61$).
2. **Wall 2 — The MoE Verification Memory Wall**: Once lossless drafting lowers draft time below `1 ms`, verifying $T$ tokens loads $|U(T)| \to \min(E, TK)$ distinct experts (`|U| = 32.16` on 125B), consuming `91%` of window time — so extending draft horizon (`s8 -> s12`) increases accepted tokens (`4.94 -> 5.69`) yet *reduces* throughput (`455.9 -> 432.1 tok/s`).

We explicitly separate **base-model bit-exactness**, **router-level causal state equivalence**, and **full-model accuracy/speed trade-offs**:
- **Stage 1 (`LLR-MTP` — 14/14 Bit-Exact on Bilingual-14 vs. Original Base Model)**: Exact-template 5-domain on-policy harvesting (`3.74M` tokens, `89.6%` on-policy), alternating Q4/Q8 QAT + stochastic top-$K$ multi-step distillation, WiSE-FT ($\alpha = 0.55$), zero-calibration overlay runtime, and SM120 verify tuning. Raises held-out Q4/Q2 acceptance by `+20.2%` to `+35.5%` ($\tau_8: 4.25 \to 5.10$, $\tau_{12}: 4.61 \to 6.25$), accelerating `Qwen3.8-125B NVFP4` decode throughput from `186.1` to **`468.7–488.4 tok/s` (`2.52×–2.62×`, `14/14` bit-exact on Bilingual-14)**.
- **Stage 2 (`EchoRoute` — Zero-Training Causal Working-Set Routing)**: Biases tail routing toward a bounded causal working-set echo ($|\operatorname{supp}(m_{t,\ell})| \le W_{\text{cap}}$, `98 KB` across 48L) with commits bound strictly to absolute sequence positions (`EchoRoute-Block`), guaranteeing **router-level state equivalence across arbitrary linear window splits** (Theorem 1) while intentionally modifying tail routing relative to the unmodified base model. Version-bound 125B operating points atop `LLR-MTP` (all Blackwell SM120 figures are **decode throughput**, `dec_tps`):
  - `EchoRoute-v7-W24-pt0.13`: **`522.2 tok/s` (`+10.4%`, `2.81×` vs AR)**, GSM8K-200 `83.0% (+1.0%)`, HumanEval-164 `93.29% (+0.61%)`, `14/14` full-model parity;
  - `EchoRoute-v8-W24-pt0.13` (Single-CTA fused, speed-only sweep): **`526.6 tok/s` (`+12.4%`, `2.83×` vs AR)**;
  - `EchoRoute-v8-W12-pt0.25`: **`537.7 tok/s` (`+14.7%`, `2.89×` vs AR)**, GSM8K-200 `86.5% (+4.5%)`, HumanEval-164 `82.93%`, `14/14` parity, `+7.8%` standalone AR (`200.7 tok/s`);
  - `EchoRoute-v8-W12-pt1.0`: **`557.4 tok/s` (`+18.9%`, `3.00×` vs AR; `487.9 tok/s` wall-clock)**, GSM8K-200 `85.0% (+3.0%)`, HumanEval-164 `86.59%`, `13/14` parity.
- **Live NVIDIA L4 Plugin Evaluation (`echoroute`, benchmarked as `coact_moe 0.8.2`, `OLMoE-1B-7B` BF16)**:
  - Fixed-shape `B=1, T=16` verify step: `49.80 ms` (same-kernel Triton Base; `72.46 ms` stock HF) → **`42.76 ms` (`+16.5%`, `balanced`)** and **`40.90 ms` (`+21.8%`, `fast`)**;
  - Actual 64-token `model.generate()`: `29.19 tok/s` (Triton Base; `30.74 tok/s` stock HF) → **`27.65 tok/s` (`-5.3%`, `balanced`)** and **`27.14 tok/s` (`-7.0%`, `fast`)**;
  - ARC-Challenge (200q): `92/200 (46.0%)` preserved **only for `balanced`** (`83/200` for `fast`);
  - Rollback consistency: `0` index mismatches / `0.0` state diff at the **router level** (fixed logits) vs. **`8/9` (`balanced`) / `7/9` (`fast`)** greedy token matches in **full 16-layer BF16 rollback**.
- **Live NVIDIA L4 Native C++/CUDA Evaluation (`Qwen4-35B-A3B` UD-Q4\_K\_M in `Strata q4_lite`, 256E, 40L)**, **Zero-Training Instant Mode**, & **Restricted-Cache Partial-VRAM Offload Showdown**:
  - **Zero-Training Instant `LLR-MTP` Mode** (30s Zipf profile + balanced 32K Q4 head + online `Dynamic-d2t` + GDN-aware `MoE-Survival` stopping, `0` gradient steps, unmodified target verification): reaches **`102.20 dec / 95.91 wall`** on Bilingual-14 (`1.66×` AR, `+16.3%` vs. same-wave official 248K MTP) and **`89.67 dec / 83.55 wall`** on Wave 2 `OOD-ENZH-12` (`+15.5%` dec / `+18.2%` wall vs. same-wave official MTP; Wave 2 uses revised prompt text under the same 12 IDs so `89.67` and Wave 1 `84.24` are not directly ranked across waves, and Wave 2 did not log token-by-token parity vs. AR), while Single-CTA fused `EchoRoute v2` eliminates hook overhead (`-25.9%` $T=5$ $|U|$ at $N=4$: `83.51 → 86.13–88.90`; adaptive EN peaks at **`105.1 tok/s`**);
  - **Optional 45-min Single-L4 Distilled Mode** (`LLR-MTP-32K`, 32K `d2t` + Q4\_0 QAT + WiSE-FT $\alpha=0.70$, shared Wave 1 L4 `Strata` campaign with companion work `LuckySpec`) lifts Bilingual-14 from `59.58` dec / `54.15` wall (AR) and `93.87 / 84.75` (official 248K MTP `N=2`) to **`116.81 dec / 106.29 wall` (`1.96×` AR, `+24.4%` vs official)**; stacking **`EchoRoute balanced`** (zero pruning) improves decode throughput across B14 (**`119.36 dec / 108.45 wall`**, `2.00×` AR), GSM8K (`116.65 → 124.39 dec / 87.55 → 107.37 wall`), HumanEval-164 (`137.13 → 138.40 dec`; wall `117.73 → 117.45`), and MATH-100 (`134.22 → 138.47 dec / 125.75 → 129.36 wall`) with **`0.0%` drop on ARC-Challenge (`189/200`, `94.5%`) and HumanEval-164 (`148/164`, `90.24%`)** (`MATH-100: 68 → 71/100`, `WikiText-2 PPL: 7.76 → 7.83`). Empirical Wave 1 `Strata` token-by-token parity vs. AR in `planb_master.log`: official MTP `N=2` **`2/14`**, distilled `N=4` **`1/14`**, adaptive **`0/14`**, `EchoRoute balanced` **`1/14`** (batch-dependent Q4/BF16 GEMM rounding);
  - **Restricted-Cache Partial-VRAM Offload on 24 GB L4 (`--expert-cache 5120` = `10.98 GiB / 58.3%` coverage, `STRATA_ROUTE_TAIL_SKIP=0`) & Full-24GB Quality**: unguarded upstream residency biasing (`Strata #4402`, `+1.5` prior) explodes WT-2 PPL (`7.75 → 9.47`, `+22.3%`), collapses GSM8K (`97 → 66/100`), and slows B14 (`84.80 → 80.12`). Relative to `OFF1`'s `6.16%` expert-cache miss rate (`93.84%` hit): strictly zero-pruning **`OFF3` (`EchoRoute v2-Res`, `100%` kept)** cuts miss rate to `1.39%` (**`-77.4%`**) with `84.49 / 79.35` B14, `107.83 / 92.80` GSM8K, **`96/100` GSM8K**, and **`188/200 (94.0%)` ARC-C** (`8.13` PPL); **`OFF4` (`EchoRoute v2-Res-Fast`, gentle GDN tail pruning retaining `99.96%` of pairs)** cuts miss rate to `1.35%` (**`-78.1%`**) with **`86.00 / 80.75`** B14 and **`107.99 / 93.31`** GSM8K (`+8.23` over `#4402`) while matching `OFF1` on **`97/100` GSM8K (`+31` pp vs. `#4402`)** and **`190/200 (95.0%)` ARC-C** (`8.20` PPL). On full 24 GB VRAM, zero-pruning **`EchoRoute v2_bal`** reaches **`192/200 (96.0%)` ARC-C, `98/100` GSM8K, `151/164 (92.07%)` HumanEval-164** (vs. non-causal `CoPrune` at `185/200`, `91/100`, `143/164`, `9.05` PPL).

---

## 1. Empirical Performance Model (Fixed-Assumption Fitted Estimate)

$$t_{\text{verify}}(T, |U|) = 4.49\text{ ms} + 0.293\,(T - 1)\text{ ms} + 0.0879\,|U|\text{ ms} \quad (\text{< 0.6\% fit residual on Blackwell SM120})$$

- **Fixed-Assumption Fitted Estimate**: Under Eq. (3) holding acceptance (`tpw = 4.40`), window length (`T = 5.15`), draft latency (`0.81 ms`), and grouped-GEMM efficiency constant, compressing `|U|` from `32.16` to `K = 10.0` gives a fitted reference estimate of **`+26.2%` (`~592–599 tok/s`)** — a linear model reference rather than a hard hardware bound.

---

## 2. Stage 1 (`LLR-MTP`) Lossless Drafting & External 35B `DFlash-16` Reference

| Stage 1 Configuration (Blackwell RTX PRO 6000) | Bit-Exact | All-5 / B14 | EN / Code | ZH / Math | JSON / `dl` | Draft / Ver (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| *Step 0 Held-Out*: Native Q8 (top-10) | — | $\tau_8=4.46$ / $\tau_{12}=5.01$ | Code `5.17` | Math `6.75` | JSON `5.54` | — |
| *Step 0 Held-Out*: Fast Q4/Q2 (top-$K$) | — | $\tau_8=4.25$ / $\tau_{12}=4.61$ | Code `4.73` | Math `6.19` | JSON `5.11` | — |
| **`LLR-MTP` Distilled (Q8, top-10)** | — | **$\tau_8=5.14$ / $\tau_{12}=6.29$** | **Code `6.69`** | **Math `8.54`** | **JSON `6.68`** | — |
| **`LLR-MTP` Distilled (Fast Q4/Q2, top-$K$)** | — | **$\tau_8=5.10$ / $\tau_{12}=6.25$** | **Code `6.62`** | **Math `8.46`** | **JSON `6.69`** | — |
| 125B Plain AR (`spec=0`) | **14/14** | 186.1 tok/s (`1.00×`) | — | — | `dl=1.00` | 0.00 / 5.37 |
| 125B Native MTP8 (`gy24_pre0`) | **14/14** | 471.5 tok/s (`2.53×`) | EN11: 500.4 | ZH3: 389.9 | `dl=5.05` | 1.01 / 9.19 |
| *Memory Wall Paradox*: Q8 `s8 -> s12` | **14/14** | 455.9 → **432.1 (-5.2%)** | 484.8 → 459.8 | 374.8 → 354.4 | `dl: 4.94 → 5.69` | Verify `|U|↑` |
| **`LLR-MTP` Champ (WiSE $\alpha=0.55$, Q4/Q2, $K=8$)** | **14/14** | **488.4 tok/s (`2.62×`)** | **EN11: 517.6** | **ZH3: 405.3** | **JSON: 564.4** (`5.06`) | **0.87** / 8.85 |
| *External 35B Ref*: Native MTP8 Lossless | **14/14** | B14: 560.6 tok/s | HE164: 90.85% @ 788.2 | GSM200: 84.5% @ 677.0 | `dl=3.73` | — |
| *External 35B Ref*: `DFlash-16` Lossless *(not `LLR-MTP`)* | **14/14** | B14: 639.4 (+14.1%) | HE164: 90.85% @ 991.5 | GSM200: 84.5% @ 763.0 | `dl=5.19` / 9.89 | — |

---

## 3. Version-Bound 125B Decode Throughput Leaderboard (`Qwen3.8-125B NVFP4`, Blackwell RTX PRO 6000)

> All throughput columns below report **decode throughput** (`dec_tps`; e.g., `557.4` decode tok/s corresponds to `487.87` wall-clock tok/s including prefill/harness overhead; raw JSON files record both).

| Tier / Build-Bound Configuration | Full-Model (`s8≡s0`) | Bilingual-14 (`dec_tps`, $\Delta$ S1) | Cum. vs. AR | GSM8K-200 (Acc @ dec tok/s) | HumanEval-164 (Acc @ dec tok/s) | AR (`T=1`) | $\|U\|$ (kept%) | Raw JSON Record |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| Plain AR (`spec=0`) | **14/14** | 186.1 | `1.00×` | — | — | 186.1 (5.37) | 10.00 (100%) | `stage2e_v7` |
| **Tier 1: `LLR-MTP`** (Same-Proc Anchor) | **14/14** | 468.7–473.3 (+0.0%) | `2.52–2.54×` | 82.0% @ 510.5 | 92.68% @ 572.7 | 186.1 (5.37) | 32.14 (100%) | `stage2g` / `p1_only` |
| **Tier 1: `LLR-MTP`** (Peak Sweep) | **14/14** | 488.4 | `2.62×` | — | — | — | — | `KMCP_V5_MASTER` |
| `EchoRoute-v6-B4` (`kc=3, τ=0`, unfused) | **14/14** | 519.4 (+9.8%) | `2.79×` | 80.5% @ 569.2 | 92.68% @ 648.1 | 185.9 (5.38) | 21.05 (100%) | `stage2d_results` |
| **`EchoRoute-v7-W24-pt0.13`** (unfused, `cum24`) | **14/14** | **522.2 (+10.4%)** | **`2.81×`** | **83.0% (+1.0%)** @ 573.5 | **93.29% (+0.6%)** @ 657.8 | 186.1 (5.37) | 20.5→19.8 (96.8%) | `stage2e_v7` |
| **`EchoRoute-v8-W24-pt0.13`** (Single-CTA fused) | — | **526.6 (+12.4%)** | **`2.83×`** | — | — | — | 20.0→19.4 (96.9%) | `stage2g_v8` |
| **`EchoRoute-v8-W12-pt0.25`** (soft prune) | **14/14** | **537.7 (+14.7%)** | **`2.89×`** | **86.5% (+4.5%)** @ 571.3 | 82.93% @ 621.6 | **200.7 (4.98)** | 22.5→15.5 (68.8%) | `final_p8_soft` |
| **`EchoRoute-v8-W12-pt1.0`** (peak causal) | `13/14`* | **557.4 (+18.9%)** | **`3.00×`** | **85.0% (+3.0%)** @ 572.9 | 86.59% @ 633.5 | **200.7 (4.99)** | 22.5→15.5 (68.8%) | `stage2g_v8` |
| `EchoRoute-v8 × DriftGuard` (`r2=0`) | Semi | **574.7 (+22.6%)** | **`3.09×`** | — | — | 200.7 (4.99) | 25.8→18.2 (70.5%) | `stage2g_v8` |
| `LuckySpec-Full` (`Turbo`, Non-Causal) | No | 609.9–635.8 (+35.6%) | `3.42×` | 81.5% @ 678.2 | 92.68% @ 754.6 | 186.1 (+0.0%) | 37.9→12.8 (33.7%) | `p1_only` / `stage2h` |
| `LuckySpec Max` (`k_min=1`, Non-Causal) | No | 640.5 (+36.7%) | `3.44×` | **72.0% (36/50)** *(GSM50)* | — | 186.1 (+0.0%) | 38.1→10.6 (28.0%) | `stage2g_v8` |
| `EchoRoute-v8.2 × LuckySpec` (`S1/S4`) | No | 598.4–602.0 (+28.9%) | `3.23×` | **88.0% (44/50, +16.0 pp vs Max)** *(GSM50)* | — | 196+ | 29.2→10.5–12.9 | `v82_results` |
| `EchoRoute-v8.2 × LuckySpec` (`S6`) | No | 617.5 (+32.2%) | `3.32×` | 82.0% (41/50) *(GSM50)* | — | 196+ | 29.2→10.4 (33.1%) | `v82_results` |
| `EchoRoute-v6 × LuckySpec` (`B16_Turbo`) | No | 589.0 (+24.5%) | `3.17×` | 84.0% @ 647.8 | 91.46% @ 696.8 | — | 26.0→12.2 (46.9%) | `stage2d_results` |

*\*`EchoRoute-v8-W12-pt1.0` matches 13/14 prompts bit-exact (1 tie mismatch on `code_edit_1`).*

---

## 4. Live NVIDIA L4 Plugin Benchmark (`OLMoE-1B-7B`, BF16, 64E, $K=8$)

> Logged on `coact_moe 0.8.2` (`l4_plugin_benchmark.json/.log`), released with identical routing math, presets, and Triton kernels as `echoroute 1.0.0`.

| L4 Metric / Regime | Stock HF | Triton Base | `balanced` (`τ=0.0`) | `fast` (`τ=0.10`) |
| :--- | :---: | :---: | :---: | :---: |
| **Fixed `SpecVerify (B=1, T=16)`** | 72.46 ms | 49.80 ms (MoE 43.49) | **42.76 ms** (**+16.5%** Fair E2E / **+21.7%** MoE, **1.69×** vs HF) | **40.90 ms** (**+21.8%** Fair E2E / **+31.7%** MoE, **1.77×** vs HF) |
| **Fixed `SpecVerify (B=1, T=8)`** | 62.96 ms | 39.29 ms (MoE 32.47) | **37.07 ms** (**+6.0%** Fair E2E / **+18.5%** MoE, **1.70×** vs HF) | **38.37 ms** (**+2.4%** Fair E2E / **+26.7%** MoE, **1.64×** vs HF) |
| **Fixed `BatchSpec (B=4, T=4)`** | 73.69 ms | 52.11 ms (MoE 44.34) | **47.29 ms** (**+10.2%** Fair E2E / **+11.3%** MoE, **1.56×** vs HF) | **45.68 ms** (**+14.1%** Fair E2E / **+16.2%** MoE, **1.61×** vs HF) |
| **Fixed `BatchAR (B=8, T=1)`** | 65.25 ms | 43.84 ms (MoE 36.71) | **40.73 ms** (**+7.6%** Fair E2E / **+9.6%** MoE, **1.60×** vs HF) | **40.01 ms** (**+9.6%** Fair E2E / **+12.6%** MoE, **1.63×** vs HF) |
| **Actual `model.generate()` (64 tok)** | 30.74 tok/s | 29.19 tok/s | **27.65 tok/s** (**-5.3%** vs Triton Base) | **27.14 tok/s** (**-7.0%** vs Triton Base) |
| **ARC-Challenge (200q)** | — | 92/200 (46.0%) | **92/200 (46.0%, Δ=0.0%)** *(`balanced` only)* | 83/200 (41.5%, -4.5%) |
| **WikiText-2 PPL (8,160 tok)** | — | 17.65 (`U16=43.1`) | 18.86 (`U16=34.7`, 100% kept, 0 dead) | 20.82 (`U16=31.7`, 98.6% kept, 0 dead) |
| **Router-Level Rollback (fixed $z$)** | — | — | **0 idx mismatch, 0.0 $m$ diff** | **0 idx mismatch, 0.0 $m$ diff** |
| **Full-Model 16L BF16 Rollback** | — | — | **8/9 greedy tok** (`max_diff=2.86, Δm=1.0`) | **7/9 greedy tok** (`max_diff=2.16, Δm=1.0`) |

---

## 5. Full-Stack Native CUDA Evaluation on NVIDIA L4 (`Qwen4-35B-A3B` in `Strata q4_lite`) & `OOD-ENZH-12` Audit

> Raw verified records: `STRATA_QWEN4_L4_PLANB_RESULTS.json`, `OOD_ENZH12_RESULTS.json`, `train_history.json`, `sigma_40.txt`, `strata_q4_planb.patch`, `echoroute_strata.cuh`.

### 5.1 End-to-End Speed & Quality Matrix (`Qwen4-35B-A3B UD-Q4_K_M`, 256E, $K=8$, 40L, L4 24GB)

| Configuration (`Strata q4_lite`, L4 SM89) | B14 dec / wall | WT-2 PPL | ARC-C (200) | GSM8K-100 (`dec/wall`) | HumanEval-164 (`dec/wall`) | MATH-100 (`dec/wall`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Plain AR (`spec=2`) | 59.58 / 54.15 (`1.00×`) | — | — | — | — | — |
| Official Native 248K MTP (`N=2`, peak) | 93.87 / 84.75 (`1.58×`) | — | — | — | — | — |
| Official Native 248K MTP (`N=4` / `N=7`) | 72.71 / 52.43 dec | — | — | — | — | — |
| Zero-Train 32K `d2t` + Q4\_0 (`N=2`) | 104.38 / 92.93 (`1.75×`) | — | — | — | — | — |
| **Stage 1 `LLR-MTP-32K` (`N=4`, 45-min L4)** | **116.81 / 106.29 (`1.96×`)** | **7.76** | **189/200 (94.5%)** | **97/100** @ 116.65 / 87.55 | **148/164 (90.24%)** @ 137.13 / 117.73 | 68/100 @ 134.22 / 125.75 |
| **Stage 1 Adaptive (`N=7`, `--spec-min-p 0.35`)** | **111.87 / 102.83 (`1.88×`)** | — | — | — | — | — |
| **Stage 1+2 `+ EchoRoute balanced` (0-prune)** | **119.36 / 108.45 (`2.00×`)** | 7.83 | **189/200 (94.5%)** | 96/100 @ **124.39 / 107.37** | **148/164 (90.24%)** @ **138.40 / 117.45** | **71/100** @ **138.47 / 129.36** |
| Stage 1+2 `+ EchoRoute fast` / `fast_prune` | 117.53 / **119.61** dec | 7.86 | **190/200 (95.0%)** | 96/100 @ **131.00 / 113.43** | — | — |
| `+ MoE-Spec B=14` (budget baseline) | 119.09 / 107.80 | — | — | 92/100 @ 131.42 / 113.61 | 140/164 (85.37%) @ 143.23 / 122.38 | 69/100 @ 135.11 / 124.70 |
| `+ LuckySpec CoPrune` (non-causal) | 114.83 / 103.88 | — | — | 96/100 @ 130.97 / 108.65 | 146/164 (89.02%) @ 146.88 / 125.27 | 68/100 @ 142.12 / 132.45 |
| `+ LuckySpec Full D=3.0` ($k_{\min}=2$) | 128.89 / 115.29 | — | — | 83/100 @ 138.41 / 119.05 | 141/164 (85.98%) @ 151.72 / 132.08 | 71/100 @ 145.69 / 137.07 |
| **Triple Stack (`ER bal + LS Full D=3.0`)** | **129.83 / 117.66 (`2.18×`)** | — | — | 86/100 (+3) @ 139.78 / 118.87 | 141/164 (85.98%) @ 148.20 / 125.84 | 63/100 @ 145.79 / 136.93 |
| `+ LuckySpec Full D=5.5` (peak speed) | **138.81 / 125.15 (`2.33×`)** | — | — | 80/100 @ 141.75 / 123.81 | 133/164 (81.10%) @ 153.72 / 135.96 | 60/100 @ 151.20 / 143.33 |

*Batched serving on L4*: `B=4` AR `140.09 dec / 90.81 wall` → `LLR-MTP-32K` **`164.90 dec / 112.23 wall` (`+17.7%` dec / `+23.6%` wall)**; `B=8` AR `178.73 / 109.97` → `174.39 / 119.42` (`+8.6%` wall).

### 5.1b Zero-Training Instant `LLR-MTP` + `EchoRoute v2` & Restricted-Cache Offload (`10.98 GiB` on 24 GB L4)

> Raw verified record: `STRATA_QWEN4_L4_ZTRAIN_WAVE2.json` (`0` gradient steps; Wave 2 did not log token-by-token AR parity, and Wave 2 `OOD-ENZH-12` uses revised prompt wording under the same 12 IDs as §5.2 — compare within wave against same-wave Official MTP).

| Zero-Training Configuration (Full 24 GB L4, `Strata q4_lite`) | B14 dec / wall | EN / ZH dec | Wave 2 OOD dec / wall | `T=5` $\|U\|$ | Notes |
| :--- | :---: | :---: | :---: | :---: | :--- |
| Plain AR (`dummy`) | `61.50 / 56.76` | `61.5 / 61.3` | `60.95 / 55.26` | `8.00` | Baseline |
| Official Native 248K MTP (`N=2`, `dummy` / `Zipf`) | `87.89 / 80.59` | `88.2 / 86.6` | `77.65 / 70.66` | — | Zipf: `89.90 / 82.37` |
| `+ 0-Train 32K Q4` (`Zipf`, `N=2`) | `96.55 / 87.81` | `96.6 / 96.3` | `83.01 / 74.87` | — | Balanced EN+CJK |
| `+ Dynamic-d2t` (`2048` slots, `N=2`) | `98.63 / 89.49` | `98.9 / 97.6` | `86.54 / 77.83` | — | `+3.53` OOD jump |
| **`+ MoE-Survival 0.35` (`N=6`, Stage 1 Winner)** | **`102.20 / 95.91`** | **`102.3 / 101.7`** | **`89.67 / 83.55`** (`+15.5%` vs. off.) | — | Beats `min-p 0.35` (`96.93/91.22`, OOD `87.77/81.89`) & `SPEC_COST` (`99.84/93.71`, OOD `88.25/82.20`) |
| Fixed `N=4` Base → `+ EchoRoute v2_bal` (0-prune, fused) | `83.51 →` **`86.13 / 80.93`** | `86.5 / 84.9` | `70.37 →` **`73.55 / 68.79`** | **`22.36 → 16.57 (-25.9%)`** | `γ=0` fused `83.39` (0 overhead); `no_ada` `88.90 / 83.47` |
| **Adaptive Winner `+ EchoRoute v2_bal` (`N=6`)** | **`102.11 / 95.98`** | **`105.1` / `92.4`** | `87.18 / 81.52` | — | EN peak `+2.8 tok/s`, acc `66.3%` |

| Restricted-Cache Offload on 24 GB L4 (`--expert-cache 5120` = `10.98 GiB / 58.3%`, `STRATA_ROUTE_TAIL_SKIP=0`) | B14 dec / wall | Cache Hit (Miss) | Rep-4 | GSM8K dec / wall | WT-2 PPL (16,384 tok) | ARC-C (200q) | GSM8K-100 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `OFF0`: Dummy Profile Baseline | `78.02 / 72.14` | `93.15% (6.85%)` | `5.11%` | — | — | — | — |
| **`OFF1`: `LLR-MTP` (`Zipf + Dyn-d2t`, unmodified router)** | `84.80 / 78.01` | `93.84% (6.16%)` | `5.25%` | `103.73 / 88.69` | **`7.75`** | **`190/200 (95.0%)`** | **`97/100`** |
| `OFF2`: Upstream `Strata #4402` (`ROUTE_PRIOR=1.5`) | `80.12 / 75.37` *(slower)* | `99.86% (0.14%)` | `5.70%` | `99.76 / 85.86` | **`9.47 (+22.3%!)`** | `187/200 (93.5%)` | **`66/100 (-31%!)`** |
| **`OFF3`: `LLR-MTP + EchoRoute v2-Res` (strictly 0% pruning, `100%` kept)** | `84.49 / 79.35` | **`98.61% (1.39%)`** *(`-77.4%` miss rate)* | **`3.44%`** | **`107.83 / 92.80`** *(+8.07 vs. `#4402`)* | **`8.13`** | `188/200 (94.0%)` | **`96/100`** *(+30 vs. `#4402`)* |
| **`OFF4`: `LLR-MTP + EchoRoute v2-Res-Fast` (`99.96%` kept pairs)** | **`86.00 / 80.75`** | **`98.65% (1.35%)`** *(`-78.1%` miss rate)* | **`3.75%`** | **`107.99 / 93.31`** *(+8.23 vs. `#4402`)* | **`8.20`** | **`190/200 (95.0%)`** *(matches `OFF1`)* | **`97/100`** *(matches `OFF1`, +31 vs. `#4402`)* |
| `OFF5`: `LLR-MTP + CoPrune` (Non-causal, `54.5%` uniq kept) | `86.25 / 80.51` | `95.25% (4.75%)` | `5.76%` | — | — | — | — |

| Full 24 GB Zero-Train Quality Matrix (atop `Z5c`, `N=6`) | WT-2 PPL (16,384 tok) | ARC-C (200q) | GSM8K-100 (Acc @ dec/wall) | HumanEval-164 (pass@1 @ dec/wall) |
| :--- | :---: | :---: | :---: | :---: |
| `Q0`: Zero-Train `LLR-MTP` (Unmodified router) | **`7.7400`** | `189/200 (94.5%)` | `97/100` @ `114.86 / 101.26` | `148/164 (90.24%)` @ `124.56 / 111.94` |
| **`Q1`: `+ EchoRoute v2_bal` (0-prune, Strictly Causal)** | `7.9883` | **`192/200 (96.0%, +1.5%)`** | **`98/100 (+1%)`** @ **`115.71 / 101.10`** | **`151/164 (92.07%, +1.83%)`** @ **`125.60 / 111.47`** |
| `Q2`: `+ CoPrune` (Non-causal) | `9.0524 (+17.0%)` | `185/200 (92.5%, -2.0%)` | `91/100 (-6%)` @ `120.01 / 106.04` | `143/164 (87.20%, -3.04%)` @ `132.87 / 118.56` |

### 5.2 Strict Out-of-Distribution EN/ZH Generalization Audit (`OOD-ENZH-12`)

| Configuration (`OOD-ENZH-12`, 6 ZH + 6 EN unseen domains) | OOD dec / wall | EN / ZH dec | vs. Official 248K | Acc% / `tpw` | 32K OOV% | B14 dec |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Plain AR (`spec=2`) | 59.99 / 54.18 | 59.9 / 60.1 | `-20.8%` | — / 1.00 | 16.54% | 59.58 |
| Official Native 248K MTP (`N=2`) | 75.72 / 68.46 | 77.4 / 74.1 | `+0.0%` | 50.8% / 2.01 | 16.99% | 93.87 |
| Zero-Train 32K + Q4\_0 (`N=2`) | 83.56 / 75.01 | **87.6** / 79.9 | `+10.4%` | 41.5% / 1.82 | 17.12% | 104.38 |
| `LLR-MTP-32K` Fixed `N=4` (`--spec-min-p 0`) | 73.80 / 68.30 | 76.4 / 71.4 | **`-2.5%`** | 25.2% / 2.00 | 17.02% | **116.81** |
| `LLR-MTP-32K` Fixed `N=4` + `EchoRoute balanced` | 74.27 / 68.87 | 76.3 / 72.3 | `-1.9%` | 25.4% / 2.01 | 17.48% | **119.36** |
| `LLR-MTP-32K` Same-Horizon `N=2` | 83.11 / 74.14 | 84.7 / **81.6** | **`+9.8%`** | 42.6% / 1.84 | 17.74% | 110.67 |
| **`LLR-MTP-32K` Adaptive (`N=7, --spec-min-p 0.35`)** | **84.24 / 78.10** | **87.3 / 81.4** | **`+11.3%` dec / `+14.1%` wall** | **43.1% / 1.96** | 17.12% | **111.87** |

---

## 6. Theorem Scope, Caller Contract, and Related Work Position

- **Theorem 1 (Narrowed Scope)**: Guarantees bit-exact **router-level** equivalence of indices, weights, and post-commit router state across arbitrary **linear** window splits strictly for **`EchoRoute-Block` implementations committing on absolute sequence-position boundaries** (`basalt` SM120 and the `echoroute` Python/Triton plugin), given identical layer input logits, identical initial router state, and deterministic tie-breaking. `Strata` kernels (`echoroute_strata.cuh`, `echoroute_v2_strata.cuh`) instead use **per-token (`B=1`) causal updates** with snapshot commit (`d_commit[1]`), prefill seeding, and static residency masks (`res_layer`). **Tree verification** requires per-node snapshots restored by the terminal accepted node ID (not linear index `n_keep - 1`). **Full-model generation parity** additionally depends on batch-size-invariant floating-point reductions (`14/14` on tested SM120 configs; `8/9` / `7/9` on L4 BF16 `OLMoE`; `2/14` official MTP / `1/14` distilled / `0/14` adaptive / `1/14` `EchoRoute balanced` on Wave 1 `Strata q4_lite`).
- **Plugin Lifecycle Contract**: Call `handle.reset()` at the start of every new request; during linear speculative decoding, `handle.commit(n_keep)` rolls back **only `EchoRoute`'s linear router state**, while the caller separately crops/rolls back the model's KV cache guarded by `if n_keep < W: kv.crop(-(W - n_keep))` (preventing `kv.crop(0)` from truncating caches to length 0 in Transformers 4.57.6 / 5.0.0).
- **Position vs. Cache-Conditional Experts (`arXiv:2412.00099`) & `Strata #4402`**: While Skliar et al. (2024) and `Strata #4402` (`STRATA_ROUTE_PRIOR`) bias router scores toward cached experts, our controlled `10.98 GiB` offload evaluation proves that unguarded `+1.5` biasing explodes WT-2 PPL (`+22.3%`) and collapses GSM8K (`97 → 66/100`). `EchoRoute v2-Res` resolves this with **absolute-position block commits (`EchoRoute-Block`)**, **Core-Tail protection**, **strictly causal margin gating (`EchoRoute-Ada`)**, and **GDN/QSA depth protection**, cutting PCIe misses by `-77.4%` while holding `96/100` GSM8K.
- **Orthogonality to Parallel Block Drafters (`DMTP`, `arXiv:2611.37561`)**: Hybrid native-MTP + parallel DFlash2 drafting (`T=8` verify windows on `Qwen4-35B-A3B`) is directly complementary to both stages: our `Dynamic-d2t` + Q4 head targets MTP LM-head latency, while `EchoRoute v2` directly compresses $|U(T)|$ across `DMTP`'s longer $T=8$ verification windows.
