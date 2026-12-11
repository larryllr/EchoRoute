#!/usr/bin/env python3
"""
Live NVIDIA L4 GPU Benchmark for the 1-Click `coact_moe` v8 Plugin (`allenai/OLMoE-1B-7B-0125-Instruct`, BF16, 64E, K=8, 16L).

Measures with 100% apples-to-apples scientific rigor:
  1) Exact Triton zero-copy active-expert numerical parity vs Stock HF `OlmoeSparseMoeBlock`
  2) Exact 16-layer Causal Speculative Rollback Parity: Verify(W=8)+commit(5)+Verify(W=4) == 9x AR(S=1)
     for BOTH presets (`balanced`, `fast`)
  3) Real Full 16-Layer End-to-End `model.forward()` & MoE-Layer CUDA-Event Speedup on L4:
       - Compares Stock HF | Triton Base (CoAct OFF, fair kernel baseline) | `preset="balanced"` | `preset="fast"`
       - Regimes: Speculative Verify (B=1, T=4/8/16), Plain AR Decode (B=1, T=1),
                  Batched Decode (B=4/8, T=1) and Batched Verify (B=4, T=4)
  4) Real `model.generate()` 64-token wall-clock throughput (tok/s)
  5) Zero-Shot Quality Validation: WikiText-2 Test PPL (8,192 tok) + ARC-Challenge (200 questions)
"""
from __future__ import annotations

import copy
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import coact_moe  # noqa: E402


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] [L4-PluginBench] {msg}", flush=True)


def _clone_kv(kv: Any) -> Any:
    return copy.deepcopy(kv)


@torch.no_grad()
def verify_triton_and_causal_parity(model, tok, handle: coact_moe.CoActHandle) -> dict[str, Any]:
    """1) Verify Triton active-expert dispatch matches Stock HF. 2) Verify strict causal rollback parity."""
    prompt = "In Mixture-of-Experts language models, routing tokens to specialized experts improves efficiency."
    ids = tok(prompt, return_tensors="pt").input_ids.cuda()

    # A0) Exact Bit-Level Parity: Triton Fused Router vs PyTorch Reference Router + Exact Rollback Parity
    z_test = torch.randn((2, 12, 64), device="cuda", dtype=torch.float32)
    m0 = torch.zeros((2, 64), device="cuda", dtype=torch.float32)
    u0 = torch.zeros((2, 64), device="cuda", dtype=torch.bool)
    router_parity: dict[str, Any] = {}
    for pname in ("balanced", "fast"):
        pc = coact_moe.PRESETS[pname]
        # 1) Compare coact_route_triton vs coact_route_torch across 12 tokens (B=4, w_cap, prune_tau)
        u_ref = u0.clone()
        i_ref, w_ref, m_ref, _ = coact_moe.coact_route_torch(
            z_test, 8, m0.clone(), mode=pc["mode"], gamma_l=pc["gamma"], beta=pc["beta"],
            k_core=2, w_cap=pc["w_cap"], prune_tau=pc["prune_tau"], block_stride=pc["block_stride"],
            pos0=0, cur_union_in=u_ref,
        )
        i_tri, w_tri, m_tri, _, _, u_tri = coact_moe.coact_route_triton(
            z_test, 8, m0.clone(), mode=pc["mode"], gamma_l=pc["gamma"], beta=pc["beta"],
            k_core=2, w_cap=pc["w_cap"], prune_tau=pc["prune_tau"], block_stride=pc["block_stride"],
            pos0=0, cur_union_in=u0.clone(),
        )
        # 2) Exact speculative rollback parity in Triton router: Verify(8)+commit(5)+Verify(4) == 9x AR(1)
        z_pf = torch.randn((1, 10, 64), device="cuda", dtype=torch.float32)
        z_w1 = torch.randn((1, 8, 64), device="cuda", dtype=torch.float32)
        z_w2 = torch.randn((1, 4, 64), device="cuda", dtype=torch.float32)
        z_seq = torch.cat([z_w1[:, :5], z_w2], dim=1)
        _, _, m_pf, _, _, u_pf = coact_moe.coact_route_triton(
            z_pf, 8, None, mode=pc["mode"], gamma_l=pc["gamma"], beta=pc["beta"],
            k_core=2, w_cap=pc["w_cap"], prune_tau=pc["prune_tau"], block_stride=pc["block_stride"], pos0=0,
        )
        i1, w1, _, ms1, us1, _ = coact_moe.coact_route_triton(
            z_w1, 8, m_pf, mode=pc["mode"], gamma_l=pc["gamma"], beta=pc["beta"],
            k_core=2, w_cap=pc["w_cap"], prune_tau=pc["prune_tau"], block_stride=pc["block_stride"],
            pos0=10, cur_union_in=u_pf, return_snapshots=True,
        )
        i2, w2, _, ms2, us2, _ = coact_moe.coact_route_triton(
            z_w2, 8, ms1[:, 4], mode=pc["mode"], gamma_l=pc["gamma"], beta=pc["beta"],
            k_core=2, w_cap=pc["w_cap"], prune_tau=pc["prune_tau"], block_stride=pc["block_stride"],
            pos0=15, cur_union_in=us1[:, 4], return_snapshots=True,
        )
        i_spec = torch.cat([i1[:, :5], i2], dim=1)
        w_spec = torch.cat([w1[:, :5], w2], dim=1)
        m_spec_r = ms2[:, 3]
        # Sequential AR (S=1)
        m_ar_r, u_ar_r = m_pf.clone(), u_pf.clone()
        is_ar, ws_ar = [], []
        for tt in range(9):
            it, wt, m_ar_r, _, _, u_ar_r = coact_moe.coact_route_triton(
                z_seq[:, tt : tt + 1], 8, m_ar_r, mode=pc["mode"], gamma_l=pc["gamma"], beta=pc["beta"],
                k_core=2, w_cap=pc["w_cap"], prune_tau=pc["prune_tau"], block_stride=pc["block_stride"],
                pos0=10 + tt, cur_union_in=u_ar_r,
            )
            is_ar.append(it)
            ws_ar.append(wt)
        i_ar_r = torch.cat(is_ar, dim=1)
        w_ar_r = torch.cat(ws_ar, dim=1)
        router_parity[pname] = {
            "triton_vs_torch_idx_mismatches": int((i_ref != i_tri).sum().item()),
            "triton_vs_torch_w_max_diff": round(float((w_ref - w_tri).abs().max().item()), 7),
            "triton_vs_torch_m_max_diff": round(float((m_ref - m_tri).abs().max().item()), 7),
            "rollback_idx_mismatches": int((i_spec != i_ar_r).sum().item()),
            "rollback_w_max_diff": round(float((w_spec - w_ar_r).abs().max().item()), 7),
            "rollback_m_max_diff": round(float((m_spec_r - m_ar_r).abs().max().item()), 7),
        }
        log(f"Triton Router Exact Parity [{pname:8s}]: {router_parity[pname]}")

    # A) Numerical parity: Stock HF vs Triton active-expert dispatch (CoAct OFF)
    handle.disable()
    y_stock = model(input_ids=ids, use_cache=False).logits.float()

    handle.enable()
    handle.cfg.mode = "off"
    handle.fast_dispatch = True
    handle.use_triton = True
    y_triton = model(input_ids=ids, use_cache=False).logits.float()

    diff_triton = (y_stock - y_triton).abs()
    cos_triton = F.cosine_similarity(y_stock.reshape(-1), y_triton.reshape(-1), dim=0).item()
    tok_match = (y_stock.argmax(dim=-1) == y_triton.argmax(dim=-1)).float().mean().item()
    parity: dict[str, Any] = {
        "triton_router_exact": router_parity,
        "triton_vs_stock_hf": {
            "has_triton": coact_moe.has_triton_fused_moe(),
            "max_abs_diff": round(float(diff_triton.max().item()), 5),
            "mean_abs_diff": round(float(diff_triton.mean().item()), 6),
            "cosine_sim": round(float(cos_triton), 6),
            "greedy_token_match_pct": round(100.0 * float(tok_match), 2),
        },
        "causal_rollback": {},
    }
    log(
        f"Triton vs StockHF parity: max_diff={parity['triton_vs_stock_hf']['max_abs_diff']} "
        f"mean_diff={parity['triton_vs_stock_hf']['mean_abs_diff']} "
        f"cos={parity['triton_vs_stock_hf']['cosine_sim']} "
        f"greedy_match={parity['triton_vs_stock_hf']['greedy_token_match_pct']}%"
    )

    # B) Strict Causal Rollback Parity on REAL 16-layer OLMoE with KV cache:
    #    Prefill(16) -> Verify(W=8) + commit(5) + Verify(W=4) == Prefill(16) -> 9x AR(S=1)
    pf_ids = ids[:, :16].contiguous()
    w1_ids = ids[:, 16:24].contiguous() if ids.shape[1] >= 28 else torch.randint(100, 10000, (1, 8), device="cuda")
    w2_ids = ids[:, 24:28].contiguous() if ids.shape[1] >= 28 else torch.randint(100, 10000, (1, 4), device="cuda")
    seq_ids = torch.cat([w1_ids[:, :5], w2_ids], dim=1)  # 9 tokens

    for preset in ("balanced", "fast"):
        handle.set_preset(preset)
        handle.enable()
        handle.stateful = True
        handle.auto_reset_prefill_len = 0  # manual control during rollback check

        # Path A: Speculative verify + rollback commit
        handle.reset()
        handle.speculative_verify = False
        pf_out = model(input_ids=pf_ids, use_cache=True)
        kv_a = pf_out.past_key_values

        handle.speculative_verify = True
        o1 = model(input_ids=w1_ids, past_key_values=kv_a, use_cache=True)
        kv_a.crop(-(w1_ids.shape[1] - 5))
        handle.commit(5)
        o2 = model(input_ids=w2_ids, past_key_values=kv_a, use_cache=True)
        handle.commit(4)
        logits_spec = torch.cat([o1.logits[:, :5, :], o2.logits], dim=1).float()
        m_spec = [m.clone() for m in handle.m_state if m is not None]

        # Path B: Sequential AR token-by-token (S=1)
        handle.reset()
        handle.speculative_verify = False
        pf_b = model(input_ids=pf_ids, use_cache=True)
        kv_b = pf_b.past_key_values
        ar_logits = []
        for t in range(seq_ids.shape[1]):
            ot = model(input_ids=seq_ids[:, t : t + 1], past_key_values=kv_b, use_cache=True)
            kv_b = ot.past_key_values
            ar_logits.append(ot.logits)
        logits_ar = torch.cat(ar_logits, dim=1).float()
        m_ar = [m.clone() for m in handle.m_state if m is not None]

        d_l = (logits_spec - logits_ar).abs()
        d_m = max((a - b).abs().max().item() for a, b in zip(m_spec, m_ar))
        top1_eq = int((logits_spec.argmax(dim=-1) == logits_ar.argmax(dim=-1)).sum().item())
        n_tok = int(seq_ids.shape[1])
        parity["causal_rollback"][preset] = {
            "greedy_exact": f"{top1_eq}/{n_tok}",
            "greedy_exact_pct": round(100.0 * top1_eq / n_tok, 2),
            "max_logit_diff": round(float(d_l.max().item()), 5),
            "mean_logit_diff": round(float(d_l.mean().item()), 6),
            "max_state_diff": round(float(d_m), 7),
        }
        log(
            f"Causal Rollback Parity [{preset:8s}]: greedy={top1_eq}/{n_tok} "
            f"max_logit_diff={d_l.max().item():.5f} mean_diff={d_l.mean().item():.6f} state_diff={d_m:.2e}"
        )

    handle.auto_reset_prefill_len = 32
    return parity


@torch.no_grad()
def _measure_streaming_e2e(
    model,
    handle: coact_moe.CoActHandle,
    stream_ids: torch.Tensor,  # [B, L_pf + n_steps * T]
    *,
    arm: str,
    l_pf: int,
    T: int,
    n_warmup: int = 4,
    n_steps: int = 16,
) -> dict[str, Any]:
    """Measure REAL full 16-layer E2E `model.forward()` latency (ms/step), MoE-only ms/step, and step |U|."""
    B = stream_ids.shape[0]
    pf_ids = stream_ids[:, :l_pf].contiguous()

    # Configure arm cleanly
    if arm == "stock_hf":
        handle.disable()
        handle.stateful = False
    elif arm == "triton_base":
        handle.enable()
        handle.cfg.mode = "off"
        handle.stateful = False
        handle.fast_dispatch = True
        handle.use_triton = True
    else:
        handle.set_preset(arm)
        handle.enable()
        handle.stateful = True
        handle.speculative_verify = False
        handle.fast_dispatch = True
        handle.use_triton = True
        handle.auto_reset_prefill_len = 0

    def _run_prefill_and_warm():
        handle.reset()
        out = model(input_ids=pf_ids, use_cache=True)
        kv = out.past_key_values
        pos = l_pf
        for _ in range(n_warmup):
            win = stream_ids[:, pos : pos + T].contiguous()
            out = model(input_ids=win, past_key_values=kv, use_cache=True)
            kv = out.past_key_values
            pos += T
        return kv, pos

    # 1) Measure active step-level |U| and kept_pair_pct (with capture enabled only for this non-timed pass)
    kv, pos = _run_prefill_and_warm()
    handle.enable_capture(True)
    for _ in range(n_steps):
        win = stream_ids[:, pos : pos + T].contiguous()
        out = model(input_ids=win, past_key_values=kv, use_cache=True)
        kv = out.past_key_values
        pos += T
    # Compute exact step-level union |U_step| across all B*T tokens in each forward step!
    u_step_sum = 0.0
    kept_num, kept_den = 0, 0
    for li, (_, _, _, E, K, _) in enumerate(handle.blocks):
        step_ids = handle.captured_ids[li]  # list of n_steps tensors, each [B*T, K]
        step_act = handle.captured_active[li]
        lu = 0.0
        for s_id, s_ac in zip(step_ids, step_act):
            kept_num += int(s_ac.sum().item())
            kept_den += int(s_ac.numel())
            valid = s_id[s_ac]
            lu += float(torch.unique(valid).numel())
        u_step_sum += lu / max(1, len(step_ids))
    u_step = round(u_step_sum / max(1, handle.n_layers), 2)
    kept_pct = round(100.0 * kept_num / max(1, kept_den), 2)
    handle.enable_capture(False)

    # 2) Measure FULL 16-layer E2E `model.forward()` latency (ZERO hooks, ZERO capture!)
    kv, pos = _run_prefill_and_warm()
    torch.cuda.synchronize()
    ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    ev0.record()
    for _ in range(n_steps):
        win = stream_ids[:, pos : pos + T].contiguous()
        out = model(input_ids=win, past_key_values=kv, use_cache=True)
        kv = out.past_key_values
        pos += T
    ev1.record()
    torch.cuda.synchronize()
    e2e_ms = round(ev0.elapsed_time(ev1) / n_steps, 3)

    # 3) Measure MoE-only time across all 16 layers (capture real hidden states entering each MoE block, then time)
    moe_inputs: list[list[torch.Tensor]] = [[] for _ in handle.blocks]
    hooks = []
    for li, blk in enumerate(handle.blocks):
        def _hk(_m, inp, _li=li):
            moe_inputs[_li].append(inp[0].detach())
        hooks.append(blk[1].register_forward_pre_hook(_hk))
    kv, pos = _run_prefill_and_warm()
    # Save exact warmed working-set state after warmup!
    warm_m = [t.clone() if t is not None else None for t in handle.m_state]
    warm_u = [t.clone() if t is not None else None for t in handle.cur_union]
    warm_p = list(handle.pos_state)
    for xs in moe_inputs:
        xs.clear()
    for _ in range(n_steps):
        win = stream_ids[:, pos : pos + T].contiguous()
        out = model(input_ids=win, past_key_values=kv, use_cache=True)
        kv = out.past_key_values
        pos += T
    for hk in hooks:
        hk.remove()

    # Warmup & time pure 16-layer MoE blocks sequentially across the n_steps real inputs
    def _restore_warm():
        for li in range(handle.n_layers):
            handle.m_state[li] = warm_m[li].clone() if warm_m[li] is not None else None
            handle.cur_union[li] = warm_u[li].clone() if warm_u[li] is not None else None
            handle.pos_state[li] = warm_p[li]

    _restore_warm()
    for st in range(min(4, n_steps)):
        for li, blk in enumerate(handle.blocks):
            _ = blk[1](moe_inputs[li][st])
    _restore_warm()
    torch.cuda.synchronize()
    ev0.record()
    for st in range(n_steps):
        for li, blk in enumerate(handle.blocks):
            _ = blk[1](moe_inputs[li][st])
    ev1.record()
    torch.cuda.synchronize()
    moe_ms = round(ev0.elapsed_time(ev1) / n_steps, 3)

    handle.auto_reset_prefill_len = 32
    return {
        "e2e_ms": e2e_ms,
        "moe_ms": moe_ms,
        "non_moe_ms": round(e2e_ms - moe_ms, 3),
        "moe_share_pct": round(100.0 * moe_ms / max(1e-6, e2e_ms), 1),
        "u_step": u_step,
        "kept_pair_pct": kept_pct,
        "tok_per_s": round(1000.0 * (B * T) / max(1e-6, e2e_ms), 1),
    }


@torch.no_grad()
def bench_generate_throughput(model, tok, handle: coact_moe.CoActHandle) -> dict[str, Any]:
    """Real `model.generate()` 64-token greedy AR decode wall-clock test."""
    prompts = [
        "Explain why Mixture-of-Experts models are memory-bandwidth bound during autoregressive decoding:",
        "Write a concise Python implementation of binary search and explain its time complexity:",
    ]
    res: dict[str, Any] = {}
    for arm in ("stock_hf", "triton_base", "balanced", "fast"):
        if arm == "stock_hf":
            handle.disable()
            handle.stateful = False
        elif arm == "triton_base":
            handle.enable()
            handle.cfg.mode = "off"
            handle.stateful = False
            handle.fast_dispatch = True
            handle.use_triton = True
        else:
            handle.set_preset(arm)
            handle.enable()
            handle.stateful = True
            handle.fast_dispatch = True
            handle.use_triton = True
            handle.auto_reset_prefill_len = 32

        # Warmup 1 short generation
        inp0 = tok(prompts[0], return_tensors="pt").to("cuda")
        _ = model.generate(**inp0, max_new_tokens=16, do_sample=False, pad_token_id=tok.eos_token_id)

        tot_tok, tot_s = 0, 0.0
        for p in prompts:
            inp = tok(p, return_tensors="pt").to("cuda")
            n_in = inp.input_ids.shape[1]
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            out = model.generate(**inp, max_new_tokens=64, do_sample=False, pad_token_id=tok.eos_token_id)
            torch.cuda.synchronize()
            tot_s += time.perf_counter() - t0
            tot_tok += int(out.shape[1] - n_in)
        res[arm] = {"new_tokens": tot_tok, "wall_s": round(tot_s, 3), "tok_per_s": round(tot_tok / max(1e-6, tot_s), 2)}
        log(f"Generate 64tok [{arm:11s}]: {res[arm]['tok_per_s']:.2f} tok/s ({res[arm]['wall_s']:.3f}s)")
    return res


@torch.no_grad()
def eval_wikitext_ppl(model, handle: coact_moe.CoActHandle, chunks: list[torch.Tensor]) -> dict[str, Any]:
    res: dict[str, Any] = {}
    for arm in ("baseline", "balanced", "fast"):
        if arm == "baseline":
            handle.enable()
            handle.cfg.mode = "off"
            handle.stateful = False
            handle.fast_dispatch = True
        else:
            handle.set_preset(arm)
            handle.enable()
            handle.stateful = True
            handle.auto_reset_prefill_len = 32

        handle.enable_capture(True)
        nll, n_tok = 0.0, 0
        for ids in chunks:
            handle.reset()
            out = model(input_ids=ids, use_cache=False)
            logits = out.logits[:, :-1, :].float()
            targets = ids[:, 1:]
            nll += float(F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), reduction="sum").item())
            n_tok += int(targets.numel())
        st = handle.stats(windows=(4, 8, 16))
        handle.enable_capture(False)
        res[arm] = {"ppl": round(math.exp(nll / max(1, n_tok)), 4), "tokens": n_tok, **st}
        log(f"WikiText-2 PPL [{arm:8s}]: PPL={res[arm]['ppl']:.4f} U4={st.get('U4')} U8={st.get('U8')} U16={st.get('U16')} kept={st['kept_pair_pct']}%")
    return res


@torch.no_grad()
def eval_arc_challenge(model, tok, handle: coact_moe.CoActHandle, n_q: int = 200) -> dict[str, Any]:
    """Zero-shot ARC-Challenge log-likelihood MCQ evaluation (fast, zero-contamination)."""
    ds = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test")
    items = [ds[i] for i in range(min(n_q, len(ds)))]
    res: dict[str, Any] = {}
    for arm in ("baseline", "balanced", "fast"):
        if arm == "baseline":
            handle.enable()
            handle.cfg.mode = "off"
            handle.stateful = False
            handle.fast_dispatch = True
        else:
            handle.set_preset(arm)
            handle.enable()
            handle.stateful = True
            handle.auto_reset_prefill_len = 0

        correct = 0
        for ex in items:
            q = f"Question: {ex['question']}\nAnswer:"
            q_ids = tok(q, return_tensors="pt").input_ids.cuda()
            q_len = q_ids.shape[1]
            labels = ex["choices"]["label"]
            texts = ex["choices"]["text"]
            gold = labels.index(ex["answerKey"])
            scores = []
            for ch in texts:
                full_ids = tok(q + " " + ch, return_tensors="pt").input_ids.cuda()
                handle.reset()
                logits = model(input_ids=full_ids, use_cache=False).logits.float()
                lp = F.log_softmax(logits[:, q_len - 1 : -1, :], dim=-1)
                tgt = full_ids[:, q_len:]
                tok_lp = lp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
                scores.append(float(tok_lp.mean().item()))
            if int(max(range(len(scores)), key=lambda i: scores[i])) == gold:
                correct += 1
        acc = round(100.0 * correct / len(items), 2)
        res[arm] = {"correct": correct, "total": len(items), "acc_pct": acc}
        log(f"ARC-Challenge ({len(items)}q) [{arm:8s}]: {acc:.2f}% ({correct}/{len(items)})")
    handle.auto_reset_prefill_len = 32
    return res


def main() -> None:
    out_dir = Path("/content/coact_l4_plugin_bench")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "l4_plugin_benchmark.json"

    model_id = "allenai/OLMoE-1B-7B-0125-Instruct"
    log(f"=== Loading {model_id} on {torch.cuda.get_device_name(0)} ===")
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, device_map="cuda").eval()

    # 1-Click Enable + auto-calibration timing
    t0 = time.perf_counter()
    handle = coact_moe.enable(model, preset="balanced", tokenizer=tok)
    cal_s = round(time.perf_counter() - t0, 3)
    log(f"1-click coact_moe.enable(model) ready in {cal_s}s | {handle}")

    # Load real WikiText-2 text
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    text = "\n\n".join(x["text"] for x in ds if len(x["text"].strip()) > 40)
    all_ids = tok(text, return_tensors="pt").input_ids[0]
    ppl_chunks = [all_ids[i * 256 : (i + 1) * 256].unsqueeze(0).cuda() for i in range(32)]  # 8,192 tokens

    report: dict[str, Any] = {
        "model": model_id,
        "plugin_version": coact_moe.__version__,
        "presets": coact_moe.PRESETS,
        "gpu_name": torch.cuda.get_device_name(0),
        "gpu_vram_gb": round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 3), 2),
        "torch_version": torch.__version__,
        "has_triton": coact_moe.has_triton_fused_moe(),
        "calibrate_s": cal_s,
        "layer_scales": list(handle.cfg.layer_scales),
    }

    # 1) Numerical & Causal Rollback Parity
    report["parity"] = verify_triton_and_causal_parity(model, tok, handle)

    # 2) Real Streaming Full 16-Layer E2E & MoE-Layer Speedups on L4
    log("=== Live NVIDIA L4 Full 16-Layer E2E & MoE Speedup Matrix ===")
    regimes = [
        ("AR_B1_T1", 1, 1, 128, 32),
        ("SpecVerify_B1_T4", 1, 4, 128, 20),
        ("SpecVerify_B1_T8", 1, 8, 128, 20),
        ("SpecVerify_B1_T16", 1, 16, 128, 16),
        ("BatchAR_B4_T1", 4, 1, 128, 24),
        ("BatchAR_B8_T1", 8, 1, 128, 24),
        ("BatchSpec_B4_T4", 4, 4, 128, 16),
    ]
    matrix: dict[str, Any] = {}
    for name, bsz, T, l_pf, n_steps in regimes:
        need = l_pf + (4 + n_steps) * T
        rows = [all_ids[b * need : (b + 1) * need] for b in range(bsz)]
        stream = torch.stack(rows, dim=0).cuda()
        entry: dict[str, Any] = {"B": bsz, "T": T, "L_past": l_pf}
        for arm in ("stock_hf", "triton_base", "balanced", "fast"):
            entry[arm] = _measure_streaming_e2e(model, handle, stream, arm=arm, l_pf=l_pf, T=T, n_warmup=4, n_steps=n_steps)
        # Compute clean speedup summaries
        hf_e2e = entry["stock_hf"]["e2e_ms"]
        tb_e2e = entry["triton_base"]["e2e_ms"]
        tb_moe = entry["triton_base"]["moe_ms"]
        u_base = entry["triton_base"]["u_step"]
        for pr in ("balanced", "fast"):
            pe = entry[pr]
            pe["fair_e2e_speedup_pct"] = round(100.0 * (tb_e2e / pe["e2e_ms"] - 1.0), 1)
            pe["fair_moe_speedup_pct"] = round(100.0 * (tb_moe / pe["moe_ms"] - 1.0), 1)
            pe["dropin_vs_hf_e2e_speedup_pct"] = round(100.0 * (hf_e2e / pe["e2e_ms"] - 1.0), 1)
            pe["dropin_vs_hf_e2e_x"] = round(hf_e2e / pe["e2e_ms"], 2)
            pe["u_red_pct"] = round(100.0 * (u_base - pe["u_step"]) / max(1e-6, u_base), 1)
        matrix[name] = entry
        log(
            f"[{name:17s}] HF={hf_e2e:5.2f}ms | Base={tb_e2e:5.2f}ms (MoE={tb_moe:5.2f}, U={u_base:4.1f}) | "
            f"balanced={entry['balanced']['e2e_ms']:5.2f}ms (Fair {entry['balanced']['fair_e2e_speedup_pct']:+5.1f}% E2E / "
            f"{entry['balanced']['fair_moe_speedup_pct']:+5.1f}% MoE, vsHF {entry['balanced']['dropin_vs_hf_e2e_x']:.2f}x, U={entry['balanced']['u_step']:4.1f}) | "
            f"fast={entry['fast']['e2e_ms']:5.2f}ms (Fair {entry['fast']['fair_e2e_speedup_pct']:+5.1f}% E2E / "
            f"{entry['fast']['fair_moe_speedup_pct']:+5.1f}% MoE, vsHF {entry['fast']['dropin_vs_hf_e2e_x']:.2f}x, U={entry['fast']['u_step']:4.1f})"
        )
    report["speed_matrix"] = matrix

    # 3) Real model.generate() 64-token wall-clock test
    log("=== Live `model.generate()` 64-Token Wall-Clock Throughput ===")
    report["generate_64tok"] = bench_generate_throughput(model, tok, handle)

    # 4) Quality Validation: WikiText-2 PPL (8,192 tokens) + ARC-Challenge (200 questions)
    log("=== Quality Validation: WikiText-2 PPL (8,192 tok) & ARC-Challenge (200q) ===")
    report["wikitext2_ppl"] = eval_wikitext_ppl(model, handle, ppl_chunks)
    report["arc_challenge_200"] = eval_arc_challenge(model, tok, handle, n_q=200)

    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    (out_dir / "L4_BENCH_DONE.marker").write_text(time.strftime("%Y-%m-%dT%H:%M:%S") + "\n", encoding="utf-8")
    log(f"=== L4 PLUGIN BENCHMARK COMPLETE -> {out_path} ===")


if __name__ == "__main__":
    main()
