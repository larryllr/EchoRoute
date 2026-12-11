<div align="center">

# EchoRoute & LLR-MTP

**Breaking Both Walls of Fine-Grained MoE Decoding: Lossless Multi-Token Drafting (`LLR-MTP`) and Strictly Causal Working-Set & Residency Routing (`EchoRoute`)**

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25074823.svg)](https://doi.org/10.5281/zenodo.25074823)
[![Paper](https://img.shields.io/badge/Paper-PDF_(16_pages)-b91c1c.svg)](paper/echoroute_llrmtp_paper.pdf)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](https://www.python.org/)
[![Tests](https://img.shields.io/badge/Tests-33%2F33_Plugin_Tests_PASS-16a34a.svg)](#quick-start)
[![Engines](https://img.shields.io/badge/Backends-PyTorch%2FTriton_%7C_Basalt_SM120_%7C_Strata_SM89-0284c7.svg)](#repository-structure)

**Author:** Liangrui Li (`Independent Researcher`, `kuankuanllr@gmail.com`) · **Original Release:** December 11, 2026

</div>

---

## Overview & Explicit Consistency Hierarchy

Fine-grained Mixture-of-Experts (MoE) LLMs (`64–512` experts/layer) encounter **two consecutive decoding walls**:
1. **Wall 1 — The Lossless Drafting Wall:** Quantizing native Multi-Token Prediction (MTP) heads for `< 1 ms` drafting degrades multi-step acceptance, while full-vocabulary `248K` MTP heads stall on low-bandwidth GPUs.
2. **Wall 2 — The MoE Verification Memory Wall:** Verifying $T$ drafted tokens simultaneously activates distinct experts per token, expanding the unique expert union $|U(T)| \to \min(E, TK)$ and saturating HBM/PCIe bandwidth—so longer horizons ($s{=}8 \to 12$) increase accepted tokens ($4.94 \to 5.69$) yet *reduce* throughput ($455.9 \to 432.1$ tok/s).

This repository separates three frequently conflated properties across a clean two-stage stack:
- **Stage 1 (`LLR-MTP`, Draft Side — Unmodified Target Verification):**
  - *Zero-training instant mode*: 30 s empirical Zipf cache profiling + balanced 32K Q4 draft head + online `Dynamic-d2t` (`2,048` dynamic OOV slots) + GDN-aware `MoE-Survival` adaptive stopping.
  - *Optional distilled mode*: Exact-template 5-domain on-policy harvesting + alternating Q4/Q8 QAT + stochastic top-$K$ multi-step KL distillation + WiSE-FT merging.
  - Preserves unmodified target verification (**`14/14` bit-exact** on tested Blackwell SM120 `Qwen3.8-125B` Bilingual-14; empirical AR parity on `Strata q4_lite` is reported explicitly below).
- **Stage 2 (`EchoRoute`, Router/Verify Side — Zero-Training Strictly Causal Working-Set & Residency Routing):**
  - Biases only the $K - k_{\text{core}}$ **tail** routing slots toward a bounded causal working-set echo ($|\operatorname{supp}(m_{t,\ell})| \le W_{\text{cap}}$, `98 KB` across 48 layers) and optional VRAM-residency mask (`EchoRoute-Res`), protected by raw top-$k_{\text{core}}$ anchors, dimensionless per-layer logit scaling ($\gamma_\ell = \tilde{\gamma}\sigma_\ell$), causal margin gating (`EchoRoute-Ada`), and GDN/QSA depth protection.
  - `EchoRoute` intentionally modifies tail expert selection relative to the unmodified base model (not base-model lossless), while absolute-position block commits (`EchoRoute-Block`) prove exact **router-level state equivalence** across arbitrary linear window splits (Theorem 1).

---

## Verified Real-GPU Highlights

### 1. Blackwell RTX PRO 6000 (SM120, `Basalt`) — `Qwen3.8-125B NVFP4` (512E, Top-10, 48L)
*(All SM120 throughput numbers are decode throughput; separate version-bound operating points are reported explicitly.)*

| Configuration | B14 Decode | vs. AR | vs. Stage 1 | GSM8K-200 | HumanEval-164 | Parity / Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| Plain AR (`spec=0`) | 186.1 tok/s | 1.00× | — | — | — | Base reference |
| **Stage 1: `LLR-MTP`** (`W_a55_q4_k8`) | **468.7–488.4 tok/s** | **2.52×–2.62×** | 1.00× | 82.0% | 92.68% | **14/14 bit-exact** (`spec=8 ≡ spec=0`) |
| **+ `EchoRoute-v7-W24-pt0.13`** | **522.2 tok/s** | **2.81×** | **+10.4%** | **83.0%** (+1.0%) | **93.29%** (+0.61%) | 14/14 causal parity |
| **+ `EchoRoute-v8-W24-pt0.13`** (fused) | **526.6 tok/s** | **2.83×** | **+12.4%** | — | — | Single-CTA fused speed sweep |
| **+ `EchoRoute-v8-W12-pt0.25`** | **537.7 tok/s** | **2.89×** | **+14.7%** | **86.5%** (+4.5%) | 82.93% | 14/14 parity; **+7.8%** standalone AR (`200.7`) |
| **+ `EchoRoute-v8-W12-pt1.0`** | **557.4 tok/s** | **3.00×** | **+18.9%** | 85.0% | 86.59% | 13/14 parity (`487.9` wall-clock) |

### 2. NVIDIA L4 (24 GB, SM89, Native C++/CUDA `Strata q4_lite`) — `Qwen4-35B-A3B` (256E, Top-8, 40L)

#### (a) Wave 1: 45-Min Distilled `LLR-MTP-32K` + Zero-Pruning `EchoRoute balanced`
*(Shared L4 `Strata` campaign archived byte-for-byte with companion work [LuckySpec](https://github.com/larryllr/LuckySpec). Empirical exact token-by-token parity vs. `Strata` AR on Bilingual-14 is `2/14` for official MTP `N=2`, `1/14` for distilled `N=4`, `0/14` for adaptive, and `1/14` for `EchoRoute balanced` due to batch-dependent Q4/BF16 GEMMs.)*

| Configuration (L4 `Strata q4_lite`) | B14 dec / wall | vs. AR | WT-2 PPL | ARC-C (200) | GSM8K-100 (dec / wall) | HumanEval-164 (dec / wall) | MATH-100 (dec / wall) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Plain AR (`spec=2`, no MTP) | 59.58 / 54.15 | 1.00× | — | — | — | — | — |
| Official Native MTP 248K (`N=2`, peak) | 93.87 / 84.75 | 1.58× | — | — | — | — | — |
| **Stage 1: `LLR-MTP-32K` (`N=4`)** | **116.81 / 106.29** | **1.96×** | **7.76** | **189/200 (94.5%)** | **97/100** @ 116.65 / 87.55 | **148/164 (90.24%)** @ 137.13 / 117.73 | 68/100 @ 134.22 / 125.75 |
| **+ `EchoRoute balanced` (0-prune)** | **119.36 / 108.45** | **2.00×** | 7.83 | **189/200 (94.5%)** | 96/100 @ **124.39 / 107.37** | **148/164 (90.24%)** @ **138.40** / 117.45 | **71/100** @ **138.47 / 129.36** |
| Stage 1 Adaptive (`N=7`, `min-p 0.35`) | 111.87 / 102.83 | 1.88× | — | — | Wave 1 `OOD-ENZH-12`: **84.24 / 78.10** (**+11.3% dec / +14.1% wall** vs. official `75.72 / 68.46`, 11/12 wins) | — | — |

#### (b) Wave 2: Zero-Training Instant `LLR-MTP` + Restricted-Cache Partial-VRAM Offload (`10.98 GiB`, 24 GB L4)
*(0 gradient steps across all Wave 2 arms. Wave 2 `OOD-ENZH-12` uses revised prompt wording under the same 12 scenario IDs as Wave 1 and is compared strictly within wave against same-wave official MTP; token-by-token parity vs. AR was not logged in Wave 2 scripts.)*

- **Full 24 GB L4 (Zero-Training Stage 1 + Single-CTA Fused `EchoRoute v2`):**
  - Stage 1 Champ (`Zipf + 32K Q4 + Dynamic-d2t 2048 + MoE-Survival 0.35`, `N=6`): **`102.20 dec / 95.91 wall`** on B14 (`1.66×` AR, `+16.3%` vs. same-wave official `87.89 / 80.59`) and **`89.67 dec / 83.55 wall`** on Wave 2 `OOD-ENZH-12` (**`+15.5%` dec / `+18.2%` wall** vs. same-wave official `77.65 / 70.66`, outperforming `min-p 0.35` [`87.77 / 81.89`] and `STRATA_SPEC_COST=1` [`88.25 / 82.20`]).
  - Full 4-benchmark quality atop Stage 1 Champ (`Q0` → `Q1 + EchoRoute v2_bal`, zero pruning): **ARC-C `192/200 (96.0%)`**, **GSM8K `98/100`**, **HumanEval-164 `151/164 (92.07%)`**, WikiText-2 PPL `7.99` (vs. non-causal `CoPrune` `Q2`: `185/200`, `91/100`, `143/164`, `9.05` PPL).
- **Restricted Expert Cache on 24 GB L4 (`--expert-cache 5120` = `10.98 GiB` / `58.3%` coverage, `STRATA_ROUTE_TAIL_SKIP=0`, `N=4`):**

| Offload Arm (`10.98 GiB` Cache) | B14 dec / wall | Cache Hit (Miss) | Miss Δ vs. `OFF1` | GSM8K dec / wall | WT-2 PPL | ARC-C (200) | GSM8K-100 | Kept Pairs |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `OFF1`: `LLR-MTP` (`Zipf+Dyn-d2t`, ref) | 84.80 / 78.01 | 93.84% (6.16%) | 0.0% | 103.73 / 88.69 | **7.75** | **190/200 (95.0%)** | **97/100** | 100% |
| `OFF2`: Upstream `Strata #4402` (`PRIOR=1.5`) | 80.12 / 75.37 | 99.86% (0.14%) | — | 99.76 / 85.86 | 9.47 (+22.3%) | 187/200 (93.5%) | 66/100 (-31 pp) | 100% |
| **`OFF3`: + `EchoRoute v2-Res` (0-prune)** | 84.49 / 79.35 | **98.61% (1.39%)** | **-77.4%** | **107.83 / 92.80** | **8.13** | 188/200 (94.0%) | **96/100 (+30 pp)** | **100%** |
| **`OFF4`: + `EchoRoute v2-Res-Fast`** | **86.00 / 80.75** | **98.65% (1.35%)** | **-78.1%** | **107.99 / 93.31** | **8.20** | **190/200 (95.0%)** | **97/100 (+31 pp)** | **99.96%** |

### 3. Drop-In PyTorch / Triton Plugin (`echoroute`) on NVIDIA L4 (`OLMoE-1B-7B` BF16, 64E)
- **Fixed-shape HBM-bound verify steps (`B=1, T=16`)**: `49.80 ms` (same-kernel Triton baseline; `72.46 ms` stock HF) → **`42.76 ms` (`+16.5%`, `balanced`)** and **`40.90 ms` (`+21.8%`, `fast`)** (`1.69×–1.77×` vs. stock HF).
- **Honest Python dispatch boundary**: Eager single-token `model.generate()` runs `-5.3%` / `-7.0%` slower (`29.19 → 27.65 / 27.14 tok/s`) due to Python host dispatch; ARC-Challenge (`200q`) matches baseline identically for **`balanced` (`92/200`, `46.0%`)** (`83/200` for `fast`). Router-level rollback has `0` index mismatches (`8/9` / `7/9` full-model 16L BF16 greedy matches).

---

## Quick Start

### 1. Standalone PyTorch / Triton Plugin (`echoroute`)
```bash
pip install -e ./echoroute
PYTHONPATH=echoroute python tests/test_echoroute_plugin.py   # 33/33 self-contained tests PASS (CPU or CUDA)
```

```python
import echoroute

# 1-line activation (auto-calibrates per-layer logit std in < 0.6s, zero training)
handle = echoroute.enable(model)                 # preset="balanced" (default, zero pruning)
# handle = echoroute.enable(model, preset="fast")

handle.reset()                                   # call before every new request
handle.speculative_verify = True
out = model(draft_ids, past_key_values=kv, use_cache=True)
if n_keep < W:
    kv.crop(-(W - n_keep))                       # caller crops KV cache
handle.commit(n_keep)                            # rolls back EchoRoute router state to slot n_keep - 1
```

See [`echoroute/README.md`](echoroute/README.md) and [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md) for full `EchoRoute-Ada` / `EchoRoute-Res` options, CUDA-Graph `Strata` SM89 build flags, and `Basalt` SM120 integration details (including the exact `LuckySpec` `graders.py` path requirement for `run_strata_q4_planb.py`).

---

## Repository Structure

- `paper/`: Full 16-page preprint PDF ([`echoroute_llrmtp_paper.pdf`](paper/echoroute_llrmtp_paper.pdf)), LaTeX source (`echoroute_llrmtp_paper.tex`, `references.bib`), and Markdown twin (`ECHOROUTE_LLRMTP_PAPER.md`).
- `echoroute/`: Installable PyTorch/Triton plugin (`router.py`, `kernels.py`, `plugin.py`, `pyproject.toml`, `README.md`).
- `tests/`: 33-test self-contained verification suite (`test_echoroute_plugin.py`).
- `basalt_sm120_sources/`: 8 C++/CUDA SM120 routing, verification, and unit-test source files for `jesdga95/basalt`.
- `strata_l4_sources/` & `strata_l4_ztrain_v2_sources/`: Complete CUDA-Graph SM89 patches (`strata_q4_planb.patch`, `echoroute_strata.cuh`, `strata_ztrain_wave2.patch`, `echoroute_v2_strata.cuh`), training/evaluation scripts, and calibration drivers for `Niko1221/Strata`.
- `benchmarks/`: SHA256-verified raw JSON records and logs across Blackwell SM120 (`sm120/`), NVIDIA L4 Python/Triton (`l4/`), L4 `Strata` Wave 1 (`l4_qwen4_strata/`), and L4 `Strata` Zero-Train & Offload Wave 2 (`l4_qwen4_ztrain_v2/`).
- `REPRODUCIBILITY.md`: Complete manifest classifying self-contained runnable artifacts vs. archived GPU scripts and external dependencies.

---

## Companion Trilogy (Sparse & Hybrid Speculative Decoding, 2026)

`EchoRoute & LLR-MTP` is part of an orthogonal three-paper inference stack authored by **Liangrui Li**:

| Work | Layer & Role | Repository | Preprint DOI |
| :--- | :--- | :--- | :--- |
| **[LLR](https://github.com/larryllr/LLR)** | Draft & tree verification: filtration-exact multi-source logit regrafting + SM120 Gated-DeltaNet tree kernels | `larryllr/LLR` | [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24958174.svg)](https://doi.org/10.5281/zenodo.24958174) |
| **[LuckySpec](https://github.com/larryllr/LuckySpec)** | Verification-side non-causal expert pruning (`CoPrune` / `CoPrune+`) & bounded-deficit `DriftGuard` / `DriftGuard+` | `larryllr/LuckySpec` | [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25074813.svg)](https://doi.org/10.5281/zenodo.25074813) |
| **EchoRoute & LLR-MTP** *(this repo)* | Draft-side lossless multi-token drafting (`LLR-MTP`) + strictly causal working-set & residency routing (`EchoRoute`) | `larryllr/EchoRoute` | [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25074823.svg)](https://doi.org/10.5281/zenodo.25074823) |

## Originality, License & Citation

- **Authorship & Priority**: Original independent work by **Liangrui Li** (`@larryllr`, `kuankuanllr@gmail.com`). See [`NOTICE`](NOTICE) for the full originality declaration and cryptographic SHA-256 artifact fingerprints.
- **License**: Code, plugins, patches, and benchmark scripts are released under the **Apache License 2.0** ([`LICENSE`](LICENSE)); the preprint manuscript ([`paper/echoroute_llrmtp_paper.pdf`](paper/echoroute_llrmtp_paper.pdf)) is licensed under **CC-BY-4.0**.

```bibtex
@misc{li2026echoroute,
  title         = {Breaking Both Walls of Fine-Grained MoE Decoding: Lossless Multi-Token Drafting (LLR-MTP) and Strictly Causal Working-Set Routing (EchoRoute)},
  author        = {Liangrui Li},
  year          = {2026},
  month         = dec,
  publisher     = {Zenodo},
  doi           = {10.5281/zenodo.25074823},
  url           = {https://doi.org/10.5281/zenodo.25074823},
  note          = {Code: https://github.com/larryllr/EchoRoute}
}
```
