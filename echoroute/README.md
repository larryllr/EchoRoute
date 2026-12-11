# `echoroute` — Minimalist Strictly Causal Working-Set MoE Plugin

Zero-training drop-in causal working-set routing and zero-copy Triton active-expert dispatch for HuggingFace / PyTorch Sparse MoE models (OLMoE, Qwen2/3-MoE, Mixtral, DeepSeek, etc.).

> **Version Correspondence**: `echoroute 1.0.0` is a symbol-level rename of the benchmarked `coact_moe 0.8.2` build (`l4_plugin_benchmark.json/.log`), with identical routing math, preset hyperparameters (`balanced` / `fast`), and Triton kernels.

- **Strictly 2 presets**:
  - `balanced` *(default)*: Zero-pruning causal working-set compaction (`w_cap=24, gamma=1.05, prune_tau=0.0`; alters tail expert selection relative to the unmodified base model while preserving `92/200` ARC-Challenge accuracy on L4 `OLMoE-1B-7B`).
  - `fast`: Causal compaction + relative cold-singleton pruning (`w_cap=20, gamma=1.35, prune_tau=0.10`; higher verify-step speed, trades `-4.5%` ARC-C on `OLMoE-1B-7B`).

## Quick Start & Caller Contract

```bash
pip install -e .
```

```python
import echoroute

# 1-line activation (auto-calibrates per-layer logit std in < 0.6s, zero training)
handle = echoroute.enable(model)                 # preset="balanced" (default)
# handle = echoroute.enable(model, preset="fast")

# IMPORTANT: Call reset() at the start of every new request / sequence
handle.reset()

# Linear speculative verification + rollback:
# Note: handle.commit(n_keep) rolls back ONLY EchoRoute's linear router state;
# the caller must separately crop / roll back the model's KV cache!
# Guard with `if n_keep < W:` so full-window acceptance does not call `kv.crop(0)`
# (which truncates the cache to length 0 in Transformers 4.57.6 / 5.0.0).
handle.speculative_verify = True
out = model(draft_ids, past_key_values=kv, use_cache=True)
if n_keep < W:
    kv.crop(-(W - n_keep))   # caller rolls back KV cache
handle.commit(n_keep)        # rolls back EchoRoute router state to slot n_keep - 1

# Toggle, switch preset, inspect stats, or restore original model anytime
handle.set_preset("fast")
handle.disable()
handle.unwrap()

# Advanced EchoRoute v2 options via `wrap(...)` (strictly causal Theorem 1 rollback preserved):
#   - `ada_margin=1.10`: EchoRoute-Ada causal margin gate (prevents confident topic-switch overrides)
#   - `res_bias=1.25, res_gate=True`: EchoRoute-Res VRAM-residency-aware causal routing & gating
#     via `handle.set_resident_masks(per_layer_bool_masks)` for partial-VRAM consumer-GPU offloading
```

> **Tree verification note**: `handle.commit(n_keep)` uses linear slot index `n_keep - 1` and applies to **linear verification windows**. For speculative draft trees, restore snapshots by the terminal accepted tree node ID along the accepted root-to-leaf path.

## Live NVIDIA L4 Results (`OLMoE-1B-7B-0125-Instruct`, BF16, 64E, K=8)

| L4 Metric / Regime | Stock HF | Triton Base | `balanced` (`τ=0.0`) | `fast` (`τ=0.10`) |
| :--- | :---: | :---: | :---: | :---: |
| Fixed `SpecVerify (B=1, T=16)` | 72.46 ms | 49.80 ms (MoE 43.49) | **42.76 ms** (+16.5% Fair E2E / +21.7% MoE, 1.69× vs HF) | **40.90 ms** (+21.8% Fair E2E / +31.7% MoE, 1.77× vs HF) |
| Fixed `BatchSpec (B=4, T=4)` | 73.69 ms | 52.11 ms (MoE 44.34) | **47.29 ms** (+10.2% Fair E2E / +11.3% MoE, 1.56× vs HF) | **45.68 ms** (+14.1% Fair E2E / +16.2% MoE, 1.61× vs HF) |
| Fixed `BatchAR (B=8, T=1)` | 65.25 ms | 43.84 ms (MoE 36.71) | **40.73 ms** (+7.6% Fair E2E / +9.6% MoE, 1.60× vs HF) | **40.01 ms** (+9.6% Fair E2E / +12.6% MoE, 1.63× vs HF) |
| Actual `model.generate()` (64 tok) | 30.74 tok/s | 29.19 tok/s | **27.65 tok/s** (-5.3% vs Triton Base) | **27.14 tok/s** (-7.0% vs Triton Base) |
| ARC-Challenge (200q) | — | 92/200 (46.0%) | **92/200 (46.0%, Δ=0.0%)** | 83/200 (41.5%, -4.5%) |
| WikiText-2 PPL (8,160 tok) | — | 17.65 | 18.86 (0 dead experts) | 20.82 (0 dead experts) |
| Router-Level Rollback (fixed $z$) | — | — | **0 idx mismatch, 0.0 state diff** | **0 idx mismatch, 0.0 state diff** |
| Full-Model 16L BF16 Rollback | — | — | **8/9 greedy tok** (`Δm=1.0`) | **7/9 greedy tok** (`Δm=1.0`) |
