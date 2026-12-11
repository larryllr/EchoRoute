# Reproducibility & Artifact Manifest (`LLR-MTP` + `EchoRoute`)

This manifest explicitly separates **self-contained runnable artifacts** included directly in `echoroute_llrmtp_release.zip` from **archival experimental scripts and raw result records**, and enumerates all external prerequisites required to re-run the GPU experiments.

---

## 1. Artifact Classification at a Glance

| Bundle Path | Status | What It Covers / External Prerequisites |
| :--- | :--- | :--- |
| `echoroute/` (`v1.0.0`) + `tests/test_echoroute_plugin.py` | **Directly Runnable (Self-Contained)** | Runs out of the box with `torch>=2.1` (CPU or CUDA). Passes 33 self-contained unit tests covering presets, linear rollback, residency-aware causal routing, causal margin gating, GDN/QSA layer protection, pruning, and dispatch parity (`python tests/test_echoroute_plugin.py`). |
| `benchmarks/l4/run_l4_plugin_bench.py` + `l4_plugin_benchmark.json/.log` + `stage3_ablations_roofline.json` | **Original Archival Script & Raw Records** | Unmodified script executed on the pre-rename `coact_moe 0.8.2` build to generate `l4_plugin_benchmark.json/.log`. See Section 2 below for exact re-run instructions against `echoroute 1.0.0` + external dependencies. |
| `benchmarks/l4_qwen4_strata/` + `strata_l4_sources/` | **Archival L4 `Strata` Patch, Scripts, & Raw Records (Wave 1)** | Complete 45-min distilled native C++/CUDA `Strata q4_lite` evaluation on NVIDIA L4 (`Qwen4-35B-A3B`): `strata_q4_planb.patch`, `echoroute_strata.cuh`, `run_strata_q4_planb.py`, `train_mtp_qwen4_l4.py`, `patch_strata_q4.py`, `eval_ood_enzh12.py`, `STRATA_QWEN4_L4_PLANB_RESULTS.json`, `OOD_ENZH12_RESULTS.json`, `train_history.json`, `sigma_40.txt`, `planb_master.log`, `SHA256SUMS.txt`. See Section 2b below. |
| `benchmarks/l4_qwen4_ztrain_v2/` + `strata_l4_ztrain_v2_sources/` | **Archival L4 Zero-Train & Partial-VRAM Offload Wave 2 Records** | Complete zero-training instant `LLR-MTP` (`Zipf + 32K Q4 + Dynamic-d2t + MoE-Survival`) + Single-CTA fused `EchoRoute v2 / v2-Res` + consumer-16GB (`10.98 GiB`) offload showdown vs. `Strata #4402`: `echoroute_v2_strata.cuh`, `patch_strata_ztrain.py`, `run_ztrain_wave2_l4.py`, `STRATA_QWEN4_L4_ZTRAIN_WAVE2.json`, `SHA256SUMS.txt`. See Section 2c below. |
| `basalt_sm120_sources/` (8 C++/CUDA files) | **Archival SM120 Engine Patch Files** | Exact 8 modified/added SM120 routing, verification, and C++ unit-test source files from `basalt v8.2`. Requires overlaying onto the upstream `basalt` C++/CUDA build tree + CUDA 12.8+ SM120 toolchain + base 125B/35B checkpoints (Section 3). |
| `scripts/run_kmcp_v5_option_b.py` | **Original Archival Stage 1 Driver** | Unmodified end-to-end Stage 1 (`LLR-MTP`) harvesting/QAT/WiSE-FT/sweep driver. Requires external base checkpoints, upstream `basalt` binary, helper scripts, and 98 GB Blackwell GPU (Section 4). |
| `benchmarks/sm120/*.json` + `SHA256SUMS.txt` | **Raw Verified Result Records** | Exact JSON outputs produced on live Blackwell RTX PRO 6000 backing every row of Tables 1, 2, 7, 8, 9, and 10 (1-to-1 row index in Section 5). |

---

## 2. Live NVIDIA L4 Benchmark: Version Mapping & Re-Run Prerequisites

- **Archival Provenance**: `benchmarks/l4/l4_plugin_benchmark.json` and `.log` were generated verbatim by the archived `benchmarks/l4/run_l4_plugin_bench.py` running against the pre-rename `coact_moe 0.8.2` package on an NVIDIA L4 (24 GB VRAM, PyTorch `2.14.1+cu130`, Triton `3.8.0`).
- **Correspondence to Released `echoroute 1.0.0`**: `echoroute 1.0.0` (included in `echoroute/`) is a symbol-level rename of `coact_moe 0.8.2` (`coact_moe` → `echoroute`, `CoActConfig` → `EchoRouteConfig`, `CoActHandle` → `EchoRouteHandle`, `coact_route_torch/triton` → `echoroute_torch/triton`) with **100% identical preset hyperparameters (`balanced`, `fast`), routing math, relative-probability pruning, bounded eviction, and Triton kernel bodies**.
- **External Prerequisites to Re-Run L4 Benchmark**:
  1. **Hardware**: NVIDIA L4 (24 GB VRAM) or equivalent CUDA GPU supporting BF16 + Triton.
  2. **Python Packages**: `torch>=2.1` (CUDA), `triton`, `transformers`, `datasets`, `accelerate`, plus `pip install -e echoroute`.
  3. **External Model & Datasets (downloaded from HuggingFace Hub)**:
     - Model: `allenai/OLMoE-1B-7B-0125-Instruct` (BF16, ~14 GB)
     - Evaluation datasets: `wikitext` (`wikitext-2-raw-v1`), `allenai/ai2_arc` (`ARC-Challenge`)
  4. **Import Adaptation**: Because `benchmarks/l4/run_l4_plugin_bench.py` is preserved unmodified as the original archival script, it still contains `import coact_moe`. To re-run it directly against the released `echoroute 1.0.0` package in this bundle, either:
     - Replace symbol references in a working copy: `coact_moe` → `echoroute`, `CoActHandle` → `EchoRouteHandle`, `coact_route_torch` → `echoroute_torch`, `coact_route_triton` → `echoroute_triton` (and guard `kv.crop(-(W - n_keep))` with `if n_keep < W:` for Transformers 4.57.6/5.0.0 compatibility); **or**
     - Add a thin local alias module `coact_moe.py` re-exporting `echoroute` symbols (`from echoroute import *`, `CoActHandle = EchoRouteHandle`, `coact_route_torch = echoroute_torch`, `coact_route_triton = echoroute_triton`).

---

## 2b. Live NVIDIA L4 Native CUDA Evaluation (`Qwen4-35B-A3B` in `Strata q4_lite` — Wave 1 Shared Campaign)

- **Shared Provenance with Companion Paper `LuckySpec` (`cospec-moe-paper1`)**:
  - The Wave 1 L4 `Strata` archive files (`benchmarks/l4_qwen4_strata/STRATA_QWEN4_L4_PLANB_RESULTS.json`, `OOD_ENZH12_RESULTS.json`, `strata_l4_sources/strata_q4_planb.patch`, and companion logs) are **byte-for-byte identical** across both release bundles because both papers' Wave 1 cross-method comparison rows were collected in a single unified L4 `Strata` campaign.
  - Specifically, **Table 4** (shared `Qwen4-35B-A3B` baselines, `LLR-MTP-32K`, `MoE-Spec`, `LuckySpec CoPrune`/`Full`, and `EchoRoute + LuckySpec` co-design rows) and **Table 6** (Wave 1 `OOD-ENZH-12`) originate from this shared campaign; **Table 5** (Wave 2 zero-training stack & restricted-cache offload) is exclusive to this paper.
- **Included Patch, Scripts, & Raw Records**:
  - Patch & CUDA kernel: `strata_l4_sources/strata_q4_planb.patch` (`SHA256 = 9cf579f25e86b4c247ae288a6060809c36890f650460414c0e8a248ed71784cf`), `strata_l4_sources/echoroute_strata.cuh` (`SHA256 = 9c942b22cc8af46d452772f369cd5d90348ab53e394ef31ed717dd01a2e40585`)
  - Exact execution drivers: `strata_l4_sources/run_strata_q4_planb.py`, `strata_l4_sources/train_mtp_qwen4_l4.py`, `strata_l4_sources/patch_strata_q4.py`, `strata_l4_sources/eval_ood_enzh12.py`
  - Verified raw JSON & logs: `benchmarks/l4_qwen4_strata/STRATA_QWEN4_L4_PLANB_RESULTS.json` (`SHA256 = 7abdc807d8a260dbfb5ddf66a0688660dede9e9cc6d8b7decdceffea3ec9b1f5`), `benchmarks/l4_qwen4_strata/OOD_ENZH12_RESULTS.json` (`SHA256 = 91c984fecf557067a2006f8c1dc7b444f80c9d53fc441bce3ddddd15920833c7`), `train_history.json`, `sigma_40.txt`, `planb_master.log`, `SHA256SUMS.txt`.
  - **Empirical Token-by-Token Parity vs. AR (`planb_master.log`)**: Official MTP `N=2` matches `strata_ar` on `2/14` prompts, zero-train 32K Q4 `N=2` on `0/14`, distilled `LLR-MTP-32K N=4` on `1/14`, distilled adaptive (`N=7, --spec-min-p 0.35`) on `0/14`, and `+ EchoRoute balanced` on `1/14` due to batch-dependent Q4/BF16 GEMM rounding in `Strata q4_lite`.
- **External Prerequisites & Critical Companion Module Paths to Re-Run**:
  1. **Hardware**: NVIDIA L4 (24 GB VRAM, SM89) + >=40 GB host RAM + CUDA 12.x toolkit.
  2. **Upstream Engine**: Clone `Niko1221/Strata`, apply `strata_l4_sources/strata_q4_planb.patch` (or run `patch_strata_q4.py`), and build with `-DSTRATA_GEOMETRY=q4_lite -DCMAKE_CUDA_ARCHITECTURES=89`.
  3. **Companion `LuckySpec` Eval Modules (`run_strata_q4_planb.py` lines 103–107 & 1056–1057)**: To reproduce the exact Bilingual-14 prompt list and HumanEval/MATH grading from `STRATA_QWEN4_L4_PLANB_RESULTS.json`, place the companion `LuckySpec` (`cospec-moe-paper1`) `eval/` directory at `/content/luckyspec_l4/eval/` (or on `PYTHONPATH`), specifically:
     - `cospec-moe-paper1/eval/run_g4_full_125b.py` (`26,845 B`, `SHA256 = 68b3f63a999feb54ecd45bddb3d3d1e9357956a21a44e9b12edab8edd318b6e5`) — supplies `BILINGUAL_14`. **Important:** if `run_g4_full_125b` fails to import, `run_strata_q4_planb.py` lines 106–107 silently fall back to `_FALLBACK_B14` (a different 14-prompt list)!
     - `cospec-moe-paper1/eval/graders.py` (`10,067 B`, `SHA256 = 7a231ef335a4b9c94689146fa80a5dc610412b8b5c8962f3319389f2ac760cac`) — supplies exact HumanEval-164 & MATH-100 graders (`P1G`) used at line 1057.
  4. **External Model & Datasets**: `unsloth/Qwen4-35B-A3B-GGUF` (`UD-Q4_K_M` shards + `MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf`), plus HuggingFace datasets `Salesforce/wikitext`, `allenai/ai2_arc`, `openai/gsm8k`, `openai/openai_humaneval`, and `HuggingFaceH4/MATH-500`.

---

## 2c. Live NVIDIA L4 Zero-Training & Restricted-Cache Offload Evaluation (Wave 2, Table 5)

- **Included CUDA Sources, Patch, Driver, & Raw Records (8 Verified Files)**:
  - Patch & CUDA header: `strata_l4_ztrain_v2_sources/strata_ztrain_wave2.patch` (`SHA256 = 3f93dd34cb85e81b1827ef0be16df99eabc01620fe0e41c2e373d63e682baf9f`), `strata_l4_ztrain_v2_sources/echoroute_v2_strata.cuh` (`SHA256 = ca5ee88922d97f45a1d3d4c42a721857e1c8e556fc26791baa17a41fe012afb9`), `strata_l4_ztrain_v2_sources/patch_strata_ztrain.py` (`SHA256 = f8f442b87249c80cfcb20b1497fe4fe6f5cdb26b73fb02945761a6ff5f0cfb69`)
  - Benchmark driver: `strata_l4_ztrain_v2_sources/run_ztrain_wave2_l4.py` (`SHA256 = 1b81194f4c8c2b7f4fc5e8a7215a446ba56ff7864d7cbd8fedc6d99b0104c7c4`)
  - Verified raw JSON & logs: `benchmarks/l4_qwen4_ztrain_v2/STRATA_QWEN4_L4_ZTRAIN_WAVE2.json` (`SHA256 = 9a8312f6e7da5640d5e2be6495d718f9754b1dde351416587707b264d7d10a3c`, covering all 21 Stage 1 arms, all 6 Stage 2 `OFF0`–`OFF5` restricted-cache offload arms on 24 GB L4 with `--expert-cache 5120`, and all 3 Stage 3 `Q0`–`Q2` full-quality arms), `ztrain_wave2_master.log`, `sigma_40.txt`, `calib_expert_freq.txt`, `SHA256SUMS.txt`.
  - **Scope Notes**: (i) Wave 2 scripts did not log token-by-token parity against AR; (ii) Wave 2 `OOD-ENZH-12` uses revised prompt texts under the same 12 scenario IDs as Wave 1 (`OOD_ENZH12_RESULTS.json`), so absolute OOD speeds are compared strictly within each wave against that wave's same-prompt Official MTP anchor; (iii) Panel (b) miss-rate reductions (`-77.4%` for strictly zero-pruning `OFF3`, `-78.1%` for `99.96%`-kept `OFF4`) measure expert-cache miss rate dropping from `OFF1`'s `6.16%` (`93.84%` hit) to `1.39%` / `1.35%`.
- **Re-Run Prerequisites**: Identical to Section 2b (`Niko1221/Strata` + `-DSTRATA_GEOMETRY=q4_lite -DCMAKE_CUDA_ARCHITECTURES=89` + `ninja`); uses **0 training steps** across all arms.

---

## 3. SM120 Native C++/CUDA Implementation (`basalt_sm120_sources/`)

Included verbatim are the 8 modified/added C++/CUDA files from the `basalt v8.2` SM120 build:
- `include/basalt/kernels/coact_route.hpp`
- `include/basalt/kernels/coact_route_dev.cuh`
- `src/kernels/cuda/coact_route.cu`
- `include/basalt/models/qwen4exp/kernels/verify_kernels.hpp`
- `src/models/qwen4exp/kernels/verify_kernels.cu`
- `src/models/qwen4exp/decode/verify/record_layer.cpp`
- `src/models/qwen4exp/kernels/native_moe.cu`
- `tests/kernels/coact_route_test.cpp` (8/8 bit-exact CUDA unit tests)

*(Historical symbol prefix `coact_` is preserved verbatim inside these C++/CUDA files so they apply cleanly to the original `basalt` engine commit.)*

**External Prerequisites to Build & Re-Run**:
- Upstream `basalt` C++/CUDA SM120 engine repository (these 8 files are overlay patch sources, not a standalone CMake project);
- CUDA 12.8+ toolkit targeting `sm_120` on an NVIDIA RTX PRO 6000 Blackwell (98 GB VRAM);
- External target checkpoints (`Qwen3.8-125B NVFP4-DQ6_K`, `Qwen3.6-35B-A3B NVFP4`, and `z-lab/Qwen3.5-35B-A3B-DFlash` for the 35B external reference).

---

## 4. Stage 1 (`LLR-MTP`) Archival Driver & External Artifacts

`scripts/run_kmcp_v5_option_b.py` is preserved unmodified as the **original archival Stage 1 orchestrator** (covering 5-domain rollout harvesting, `enable_thinking=false` formatting, hidden-state harvesting, alternating Q4/Q8 QAT + stochastic top-6/10 + Rank-64 Expert LoRA training, WiSE-FT merging, and SM120 evaluation).

**External Artifacts Required to Re-Run (Not Included in Bundle Due to Size / Upstream Ownership)**:
1. **Base Target Model & Native MTP Weights**: `Qwen3.8-125B NVFP4-DQ6_K` + native 2.7B MTP weights (512E, top-10, QSA+HC), plus `Qwen3.6-35B-A3B NVFP4` and `z-lab/Qwen3.5-35B-A3B-DFlash` (35B external reference).
2. **External Companion Scripts & Prompt Suites**: Benchmark prompt suites (Bilingual-14, GSM8K-200, HumanEval-164) and original harness/overlay helper archives (`kmcp_v5_bundle.tar.gz`, `kmcp_v5_overlay.tar.gz`) referenced at runtime paths `/content/kmcp_work/...`.
3. **Pre-Built SM120 Binary & Trained Stage 1 Overlay Weights (SHA256 Manifest)**:
   - Trained `LLR-MTP` overlay weight archive `qwen38_125b_kmcp_v5.tar.gz` (`759,578,989` bytes):
     `SHA256 = 8f0ec0fed8b145e62e0e72f76775adb93a20004f107a99a116b519191b1b123e`
   - Compiled SM120 binary archive `basalt_kmcp_v5_sm120.tar.xz` (`55,222,844` bytes):
     `SHA256 = f5c8ce4cb4dd643f8ef087d4bb320019ff72cb1edb89e3c1df1455596c2096d3`

---

## 5. Row-by-Row Mapping of Paper Tables to Raw JSON Records

> All SM120 throughput entries in Tables 1, 2, and 8 report **decode throughput** (`dec_tps`, tok/s); Tables 4, 5, and 6 report both `dec_tps` and `wall_tps` side by side; every raw JSON record below stores both `dec_tps` and `wall_tps`.

| Paper Table & Row | Exact Key / Section | Raw File in Bundle |
| :--- | :--- | :--- |
| **Table 1(a)** Step-0 vs. Distilled $\tau_8, \tau_{12}$ (Q8 & Q4/Q2) | `evals[0]` & `best_eval` | `benchmarks/sm120/train_history_v5.json` |
| **Table 1(b)** Native MTP8, Verify Tune (`gy48_pre1`), WiSE $\alpha{=}0.55$ (`488.4`) | `phase2_microbench`, `phase6_sweep.arms.W_a55_q4_k8` | `benchmarks/sm120/KMCP_V5_MASTER_SUMMARY.json` |
| **Table 1(b)** Memory Wall Paradox (`Q8 s8: 455.9 -> s12: 432.1`) | `arms.V4_L2_q8_s8`, `arms.V4_L4_q8_s12` | `benchmarks/sm120/stage3_v4_showdown.json` |
| **Table 1(c)** External 35B `DFlash-16` Reference (`991.5` HE164) | `phase1_35b` | `benchmarks/sm120/KMCP_V5_MASTER_SUMMARY.json` |
| **Table 2** `EchoRoute-v6-B4` (`519.4` dec, GSM `80.5%`, HE `92.68%`, `14/14`) | `full_champions.KMCP_CoAct_B4_causal` | `benchmarks/sm120/stage2d_results.json` |
| **Table 2** `EchoRoute-v7-W24-pt0.13` (`522.2` dec, GSM `83.0%`, HE `93.29%`, `14/14`) | `full_champions.L2_B4_kc2_g2.2_pt0.13_cum24` | `benchmarks/sm120/stage2e_v7_results.json` |
| **Table 2** `EchoRoute-v8-W24-pt0.13` (`526.6` dec, speed-only sweep) | `pure_causal_v8_sweep.V8C_Ref_w24_pt0.13` | `benchmarks/sm120/stage2g_v8_results.json` |
| **Table 2** `EchoRoute-v8-W12-pt0.25` (`537.7` dec, GSM `86.5%`, HE `82.93%`, `14/14`) | top-level (`P8_Causal_w12_pt0.25_v8`) | `benchmarks/sm120/final_p8_soft_causal_results.json` |
| **Table 2** `EchoRoute-v8-W12-pt1.0` (`557.4` dec / `487.87` wall, GSM `85.0%`, HE `86.59%`, `13/14`) | `causal_v8_full_champion` / `V8C_Tight_w12_pt1.0_U1` | `benchmarks/sm120/stage2g_v8_results.json` |
| **Table 2 & 8** `LuckySpec-Full`, `LuckySpec Max` (`36/50`), `S1/S4` (`44/50`), `S6` (`41/50`) | `p1_turbo_only_full`, `S1`, `S4`, `S6`, `C6` | `benchmarks/sm120/p1_only_full_results.json`, `stage2h_v8_results.json`, `v82_results.json` |
| **Table 3** Live NVIDIA L4 Verify Steps, `model.generate()`, ARC-C, PPL, Parity | all top-level keys | `benchmarks/l4/l4_plugin_benchmark.json` & `.log` |
| **Table 4** Live NVIDIA L4 `Qwen4-35B-A3B` (`Strata q4_lite`) Full-Stack & Quality | `stage1_baselines`, `stage3_zerotrain_32k`, `stage4_llr_mtp_sweep`, `stage5_*`, `stage5e_luckyspec_stacking` | `benchmarks/l4_qwen4_strata/STRATA_QWEN4_L4_PLANB_RESULTS.json`, `train_history.json` |
| **Table 5** Live NVIDIA L4 Zero-Training Instant Mode, `10.98 GiB` Partial-VRAM Offload (`OFF0`–`OFF5`), & Full-24GB Quality (`Q0`–`Q2`) | `stage1_ztrain_ladder`, `stage2_partial_offload_10gb`, `stage3_quality_24gb` | `benchmarks/l4_qwen4_ztrain_v2/STRATA_QWEN4_L4_ZTRAIN_WAVE2.json` |
| **Table 6** Strict OOD EN/ZH 12-Scenario Stress Test (`OOD-ENZH-12`) | `arms.*`, `per_item` | `benchmarks/l4_qwen4_strata/OOD_ENZH12_RESULTS.json` |
| **Table 7** `OLMoE-1B-7B` Tier A/B & `Qwen3.6-35B` Parity | verified Stage 0/1/2 summary | `benchmarks/sm120/VERIFIED_STAGE0_1_2_RECORD.json` |
| **Section 7.2** Stage 2D Zero-Train vs. Retraining WiSE Sweep (`520.28` vs. `509–517`) | `wise_sweep` | `benchmarks/sm120/stage2d_results.json` |
| **Section 7.3 & Table 10** OLMoE L4 Component Ablations & Fitted Cross-GPU Projection | all keys | `benchmarks/l4/stage3_ablations_roofline.json` |
