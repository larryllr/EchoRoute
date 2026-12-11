"""Universal 1-line drop-in plugin for ANY HuggingFace / PyTorch Sparse MoE model.

Minimalist 1-Click API (strictly 2 presets — zero mode bloat):
    import echoroute

    handle = echoroute.enable(model)                 # preset="balanced" (default: universal lossless)
    handle = echoroute.enable(model, preset="fast")  # preset="fast" (high-throughput causal pruning)
"""
from __future__ import annotations

import math
import types
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .kernels import dispatch_moe_active, echoroute_triton, has_triton_fused_moe
from .router import PRESETS, EchoRouteConfig, echoroute_torch

_CALIB_TEXT = (
    "In Mixture-of-Experts language models, speculative decoding verifies W candidate tokens in parallel. "
    "Because each token activates K out of E experts independently, the unique expert union |U(W)| grows rapidly "
    "and saturates GPU HBM bandwidth. Write a Python function `def fib(n: int) -> int:` using dynamic programming: "
    "a, b = 0, 1\nfor _ in range(n):\n    a, b = b, a + b\nreturn a\n"
    "Furthermore, solve: A train travels 420 km at 96 km/h while another departs 45 minutes later at 114 km/h."
)


def _discover_moe_blocks(model: nn.Module) -> list[tuple[int, nn.Module, nn.Module, int, int, bool]]:
    """Auto-discover Sparse MoE blocks across OLMoE, Qwen2/3-MoE, Mixtral, DeepSeek, and custom modules."""
    found: list[tuple[int, nn.Module, nn.Module, int, int, bool]] = []
    idx = 0
    for mod in model.modules():
        gate = getattr(mod, "gate", None) or getattr(mod, "router", None)
        experts = getattr(mod, "experts", None)
        if gate is None or experts is None or not hasattr(gate, "weight"):
            continue
        w = gate.weight
        if not isinstance(w, torch.Tensor) or w.ndim != 2:
            continue
        E = int(getattr(gate, "num_experts", w.shape[0]))
        K = int(getattr(gate, "top_k", getattr(mod, "top_k", getattr(mod, "num_experts_per_tok", 2))))
        norm_p = bool(getattr(gate, "norm_topk_prob", getattr(mod, "norm_topk_prob", True)))
        found.append((idx, mod, gate, E, K, norm_p))
        idx += 1
    return found


class EchoRouteHandle:
    """Runtime controller returned by `echoroute.enable(model)` supporting decode & exact speculative rollback."""

    def __init__(
        self,
        model: nn.Module,
        cfg: EchoRouteConfig,
        blocks: list[tuple[int, nn.Module, nn.Module, int, int, bool]],
        *,
        preset: str | None = None,
        stateful: bool = True,
        fast_dispatch: bool = True,
        auto_reset_prefill_len: int = 32,
    ) -> None:
        self.model = model
        self.cfg = cfg
        self.preset = preset
        self.blocks = blocks
        self.n_layers = len(blocks)
        self.enabled = True
        self.stateful = stateful
        self.speculative_verify = False
        self.fast_dispatch = fast_dispatch
        self.use_triton = True
        self.auto_reset_prefill_len = int(auto_reset_prefill_len)

        self.m_state: list[torch.Tensor | None] = [None] * self.n_layers
        self.m_snaps: list[torch.Tensor | None] = [None] * self.n_layers
        self.cur_union: list[torch.Tensor | None] = [None] * self.n_layers
        self.pos_state: list[int] = [0] * self.n_layers
        self.resident_masks: list[torch.Tensor | None] = [None] * self.n_layers
        self._last_snaps_union: list[Any] = [None] * self.n_layers
        self._orig_forwards: list[Any] = [b[1].forward for b in blocks]

        self._capture_ids = False
        self.captured_ids: list[list[torch.Tensor]] = [[] for _ in range(self.n_layers)]
        self.captured_active: list[list[torch.Tensor]] = [[] for _ in range(self.n_layers)]
        self._zstd_acc: list[list[float]] = [[] for _ in range(self.n_layers)]
        self._calibrating = False

    def enable(self) -> "EchoRouteHandle":
        self.enabled = True
        return self

    def disable(self) -> "EchoRouteHandle":
        self.enabled = False
        return self

    def set_preset(self, preset: str) -> "EchoRouteHandle":
        """Switch cleanly between 'balanced' and 'fast' while preserving calibrated per-layer scales."""
        scales = list(self.cfg.layer_scales)
        self.cfg = EchoRouteConfig.from_preset(preset, n_layers=self.n_layers)
        self.cfg.layer_scales = scales
        self.preset = preset.strip().lower()
        self.reset()
        return self

    def reset(self) -> None:
        """Reset per-sequence working-set echo memory (call at start of a new sequence/prompt)."""
        self.m_state = [None] * self.n_layers
        self.m_snaps = [None] * self.n_layers
        self.cur_union = [None] * self.n_layers
        self.pos_state = [0] * self.n_layers
        self._last_snaps_union = [None] * self.n_layers

    def set_resident_masks(self, masks: list[torch.Tensor | None]) -> "EchoRouteHandle":
        """Attach static per-layer VRAM-residency boolean masks [E] for EchoRoute-Res offloading."""
        if len(masks) != self.n_layers:
            raise ValueError(f"Expected {self.n_layers} layer masks, got {len(masks)}.")
        self.resident_masks = [m.bool().detach() if m is not None else None for m in masks]
        return self

    def commit(self, n_keep: int) -> None:
        """Commit accepted prefix length `n_keep` (1 <= n_keep <= W) after a LINEAR speculative verify window.

        Note: Rolls back ONLY EchoRoute's router working-set state to slot `n_keep - 1`.
        The caller must separately crop/roll back the model's KV cache, guarded by `if n_keep < W:`
        (e.g., `if n_keep < W: kv.crop(-(W - n_keep))`) because `kv.crop(0)` truncates caches to length 0
        in Transformers 4.57.6 / 5.0.0. For tree verification, restore snapshots by terminal accepted node ID.
        """
        slot = int(n_keep) - 1
        if slot < 0:
            return
        for li in range(self.n_layers):
            sn = self.m_snaps[li]
            if sn is not None and slot < sn.shape[1]:
                self.m_state[li] = sn[:, slot, :].detach().clone()
                self.pos_state[li] += int(n_keep)
                us = self._last_snaps_union[li]
                if us is not None:
                    if isinstance(us, torch.Tensor):
                        if slot < us.shape[1]:
                            self.cur_union[li] = us[:, slot, :].detach().clone()
                    elif slot < len(us):
                        self.cur_union[li] = us[slot].clone()

    def enable_capture(self, on: bool = True) -> None:
        self._capture_ids = on
        if on:
            self.captured_ids = [[] for _ in range(self.n_layers)]
            self.captured_active = [[] for _ in range(self.n_layers)]

    def routing_stats(self, windows: tuple[int, ...] = (4, 8, 16)) -> dict[str, Any]:
        """Compute active unique-expert union |U(W)|, kept-pair %, and entropy across captured steps."""
        uniq: dict[str, float] = {}
        ents: list[float] = []
        dead = 0
        kept_num = 0
        kept_den = 0
        n_active_layers = 0
        for li, (_, _, _, E, K, _) in enumerate(self.blocks):
            if not self.captured_ids[li]:
                continue
            n_active_layers += 1
            idx = torch.cat(self.captured_ids[li], dim=0)
            act = torch.cat(self.captured_active[li], dim=0)
            kept_num += int(act.sum().item())
            kept_den += int(act.numel())

            valid_idx = idx[act]
            cnt = torch.bincount(valid_idx, minlength=E).float()
            p = cnt / cnt.sum().clamp(min=1.0)
            ents.append(float(-(p * p.clamp(min=1e-12).log()).sum().item() / math.log(E)))
            dead += int((cnt == 0).sum().item())

            for W in windows:
                nw = idx.shape[0] // W
                if nw > 0:
                    w_idx = idx[: nw * W].view(nw, W * K)
                    w_act = act[: nw * W].view(nw, W * K)
                    masked = torch.where(w_act, w_idx, E)
                    oh = torch.zeros((nw, E + 1), dtype=torch.bool)
                    oh.scatter_(1, masked, True)
                    uniq[f"U{W}"] = uniq.get(f"U{W}", 0.0) + float(oh[:, :E].sum(dim=1).float().mean().item())

        denom = max(1, n_active_layers)
        out: dict[str, Any] = {k: round(v / denom, 2) for k, v in uniq.items()}
        out["kept_pair_pct"] = round(100.0 * kept_num / max(1, kept_den), 2)
        out["ent"] = round(sum(ents) / max(1, len(ents)), 4)
        out["dead"] = dead
        return out

    stats = routing_stats

    def unwrap(self) -> None:
        """Restore original model forwards cleanly."""
        for (_, mod, _, _, _, _), orig_f in zip(self.blocks, self._orig_forwards):
            mod.forward = orig_f

    def __repr__(self) -> str:
        backend = "triton-fused" if (self.fast_dispatch and self.use_triton and has_triton_fused_moe()) else "pytorch-sorted"
        return (
            f"EchoRouteHandle(preset={self.preset!r}, enabled={self.enabled}, layers={self.n_layers}, "
            f"gamma={self.cfg.gamma}, w_cap={self.cfg.w_cap}, prune_tau={self.cfg.prune_tau}, "
            f"B={self.cfg.block_stride}, dispatch={backend!r})"
        )


@torch.no_grad()
def calibrate_layer_scales(
    handle: EchoRouteHandle, tokenizer: Any | None = None, input_ids: torch.Tensor | None = None
) -> list[float]:
    """<1s zero-training static per-layer logit std calibration (enables dimensionless cross-model gamma)."""
    device = next(handle.model.parameters()).device
    if input_ids is None:
        if tokenizer is not None:
            input_ids = tokenizer(_CALIB_TEXT, return_tensors="pt").input_ids.to(device)
        else:
            vocab = int(getattr(getattr(handle.model, "config", None), "vocab_size", 0) or 0)
            if vocab <= 0:
                for mod in handle.model.modules():
                    if isinstance(mod, nn.Embedding):
                        vocab = int(mod.num_embeddings)
                        break
            vocab = max(vocab, 16)
            g = torch.Generator(device="cpu").manual_seed(42)
            input_ids = torch.randint(0, min(vocab, 20000), (1, 128), generator=g).to(device)

    prev_en, prev_st, prev_fd = handle.enabled, handle.stateful, handle.fast_dispatch
    handle.enabled = False
    handle.stateful = False
    handle.fast_dispatch = False
    handle._zstd_acc = [[] for _ in range(handle.n_layers)]
    handle._calibrating = True
    try:
        handle.model(input_ids=input_ids, use_cache=False)
    finally:
        handle._calibrating = False
        handle.enabled = prev_en
        handle.stateful = prev_st
        handle.fast_dispatch = prev_fd

    scales = [round(sum(xs) / max(1, len(xs)), 4) if xs else 1.0 for xs in handle._zstd_acc]
    handle.cfg.layer_scales = scales
    return scales


def _attach_handle(model: nn.Module, handle: EchoRouteHandle, auto_calibrate: bool, tokenizer: Any | None) -> EchoRouteHandle:
    for li, mod, gate, E, K, norm_p in handle.blocks:
        orig_fwd = mod.forward
        has_shared = hasattr(mod, "shared_expert") and mod.shared_expert is not None
        has_shared_gate = hasattr(mod, "shared_expert_gate") and mod.shared_expert_gate is not None

        def _make_fwd(
            block: nn.Module,
            li_: int,
            gate_: nn.Module,
            E_: int,
            K_: int,
            norm_p_: bool,
            orig_: Any,
            sh_: bool,
            shg_: bool,
        ):
            def _fwd(self, hidden_states: torch.Tensor, *args, **kwargs):
                if not handle.enabled and not handle._calibrating and not handle._capture_ids:
                    return orig_(hidden_states, *args, **kwargs)

                B, S, H = hidden_states.shape
                h_flat = hidden_states.reshape(-1, H)
                z_raw = F.linear(h_flat, gate_.weight).float()

                if handle._calibrating:
                    handle._zstd_acc[li_].append(float(z_raw.detach().std(dim=-1).mean().item()))
                    return orig_(hidden_states, *args, **kwargs)

                has_pruned = False
                if not handle.enabled or not handle.cfg.active_at(li_):
                    probs = F.softmax(z_raw, dim=-1)
                    wgt, idx = torch.topk(probs, K_, dim=-1)
                    if norm_p_:
                        wgt = wgt / wgt.sum(dim=-1, keepdim=True).clamp(min=6.103515625e-5)
                else:
                    if handle.stateful:
                        if (
                            (handle.m_state[li_] is not None and handle.m_state[li_].shape[0] != B)
                            or (
                                not handle.speculative_verify
                                and handle.auto_reset_prefill_len > 0
                                and S > handle.auto_reset_prefill_len
                            )
                        ):
                            handle.m_state[li_] = None
                            handle.cur_union[li_] = None
                            handle.pos_state[li_] = 0

                    m_in = handle.m_state[li_] if handle.stateful else None
                    bs = handle.cfg.resolve_block_stride(E_, K_)
                    pos0 = handle.pos_state[li_] if handle.stateful else 0
                    pt = handle.cfg.prune_tau_for(li_)
                    am_l = handle.cfg.margin_for(li_)
                    rb_l = handle.cfg.res_bias_for(li_)
                    rm_l = handle.resident_masks[li_]
                    has_pruned = pt > 0.0

                    use_triton_route = (
                        handle.use_triton
                        and has_triton_fused_moe()
                        and z_raw.is_cuda
                        and not z_raw.requires_grad
                        and E_ <= 512
                        and am_l == 0.0
                        and rb_l == 0.0
                        and (not handle.cfg.res_gate or rm_l is None)
                    )
                    if use_triton_route:
                        cu_in = handle.cur_union[li_] if (bs > 1 and handle.stateful) else None
                        idx3, wgt3, m_out, snaps, u_snaps_t, u_out = echoroute_triton(
                            z_raw.view(B, S, E_),
                            K_,
                            m_in,
                            mode=handle.cfg.mode,
                            gamma_l=handle.cfg.gamma_for(li_),
                            beta=handle.cfg.beta,
                            k_core=handle.cfg.resolve_kcore(K_),
                            w_cap=handle.cfg.resolve_wcap(E_),
                            prune_tau=pt,
                            norm_topk_prob=norm_p_,
                            return_snapshots=handle.speculative_verify,
                            block_stride=bs,
                            pos0=pos0,
                            cur_union_in=cu_in,
                        )
                        if handle.stateful:
                            if handle.speculative_verify:
                                handle.m_snaps[li_] = snaps
                                handle._last_snaps_union[li_] = u_snaps_t
                            else:
                                handle.m_state[li_] = m_out
                                if bs > 1:
                                    handle.cur_union[li_] = u_out
                                handle.pos_state[li_] = pos0 + S
                    else:
                        cu = None
                        if bs > 1 and handle.stateful:
                            if handle.cur_union[li_] is None:
                                handle.cur_union[li_] = torch.zeros((B, E_), device=z_raw.device, dtype=torch.bool)
                            cu = handle.cur_union[li_].clone() if handle.speculative_verify else handle.cur_union[li_]

                        u_snaps: list[torch.Tensor] | None = (
                            [] if (handle.stateful and handle.speculative_verify and bs > 1) else None
                        )
                        idx3, wgt3, m_out, snaps = echoroute_torch(
                            z_raw.view(B, S, E_),
                            K_,
                            m_in,
                            mode=handle.cfg.mode,
                            gamma_l=handle.cfg.gamma_for(li_),
                            beta=handle.cfg.beta,
                            k_core=handle.cfg.resolve_kcore(K_),
                            w_cap=handle.cfg.resolve_wcap(E_),
                            prune_tau=pt,
                            ada_margin_l=am_l,
                            res_bias_l=rb_l,
                            resident_mask=rm_l,
                            res_gate=handle.cfg.res_gate,
                            norm_topk_prob=norm_p_,
                            return_snapshots=handle.speculative_verify,
                            block_stride=bs,
                            pos0=pos0,
                            cur_union_in=cu,
                            u_snaps_out=u_snaps,
                        )
                        if handle.stateful:
                            if handle.speculative_verify:
                                handle.m_snaps[li_] = snaps
                                handle._last_snaps_union[li_] = u_snaps
                            else:
                                handle.m_state[li_] = m_out
                                handle.pos_state[li_] = pos0 + S
                    idx = idx3.reshape(B * S, K_)
                    wgt = wgt3.reshape(B * S, K_)

                if handle._capture_ids:
                    handle.captured_ids[li_].append(idx.detach().cpu())
                    handle.captured_active[li_].append((wgt.detach() > 0).cpu())

                if handle.fast_dispatch:
                    out = dispatch_moe_active(
                        self.experts,
                        h_flat,
                        idx,
                        wgt,
                        E_,
                        has_pruned=has_pruned,
                        use_triton=handle.use_triton,
                    ).reshape(B, S, H)
                else:
                    if callable(self.experts) and not isinstance(self.experts, nn.ModuleList):
                        out = self.experts(h_flat, idx, wgt.to(hidden_states.dtype)).reshape(B, S, H)
                    else:
                        out = dispatch_moe_active(
                            self.experts,
                            h_flat,
                            idx,
                            wgt,
                            E_,
                            has_pruned=has_pruned,
                            use_triton=False,
                        ).reshape(B, S, H)

                if sh_:
                    sh_out = self.shared_expert(h_flat)
                    if shg_:
                        sh_out = torch.sigmoid(self.shared_expert_gate(h_flat)) * sh_out
                    out = out + sh_out.reshape(B, S, H)
                return out

            return types.MethodType(_fwd, block)

        mod.forward = _make_fwd(mod, li, gate, E, K, norm_p, orig_fwd, has_shared, has_shared_gate)

    if auto_calibrate and handle.cfg.scale_mode == "static_std":
        calibrate_layer_scales(handle, tokenizer=tokenizer)
    return handle


def enable(
    model: nn.Module,
    preset: str = "balanced",
    *,
    tokenizer: Any | None = None,
    auto_calibrate: bool = True,
) -> EchoRouteHandle:
    """One-click drop-in activation of EchoRoute on ANY HuggingFace / PyTorch Sparse MoE model.

    Presets (strictly 2 clean options):
      - "balanced" (default): Zero-pruning causal working-set compaction (`w_cap=24`, `gamma=1.05`, `prune_tau=0.0`).
      - "fast": Causal compaction + relative cold-singleton pruning (`w_cap=20`, `gamma=1.35`, `prune_tau=0.10`).

    Caller contract:
      - Call `handle.reset()` at the start of every new request / sequence.
      - In speculative decoding, crop/roll back the model's KV cache separately alongside `handle.commit(n_keep)`.
    """
    blocks = _discover_moe_blocks(model)
    if not blocks:
        raise ValueError("No compatible Sparse MoE blocks (gate/router + experts) found in model.")
    cfg = EchoRouteConfig.from_preset(preset, n_layers=len(blocks))
    handle = EchoRouteHandle(
        model,
        cfg,
        blocks,
        preset=preset.strip().lower(),
        stateful=True,
        fast_dispatch=True,
        auto_reset_prefill_len=32,
    )
    return _attach_handle(model, handle, auto_calibrate=auto_calibrate, tokenizer=tokenizer)


def wrap(
    model: nn.Module,
    *,
    preset: str | None = None,
    mode: str = "max_decay",
    gamma: float = 1.05,
    beta: float = 0.25,
    k_core: int | str = "auto",
    w_cap: int = 24,
    prune_tau: float = 0.0,
    prune_l_start: int = 1,
    prune_l_end: int = 9999,
    scale_mode: str = "static_std",
    block_stride: int | str = "auto",
    ada_margin: float = 0.0,
    res_bias: float = 0.0,
    res_gate: bool = False,
    auto_calibrate: bool = True,
    tokenizer: Any | None = None,
    stateful: bool = False,
    fast_dispatch: bool = True,
) -> EchoRouteHandle:
    """Advanced / research wrapper (prefer `echoroute.enable(model, preset='balanced'|'fast')`)."""
    if preset is not None:
        return enable(model, preset=preset, tokenizer=tokenizer, auto_calibrate=auto_calibrate)
    blocks = _discover_moe_blocks(model)
    if not blocks:
        raise ValueError("No compatible Sparse MoE blocks (gate/router + experts) found in model.")
    cfg = EchoRouteConfig(
        mode=mode,
        gamma=gamma,
        beta=beta,
        k_core=k_core,
        w_cap=w_cap,
        prune_tau=prune_tau,
        prune_l_start=prune_l_start,
        prune_l_end=prune_l_end,
        scale_mode=scale_mode,
        block_stride=block_stride,
        ada_margin=ada_margin,
        res_bias=res_bias,
        res_gate=res_gate,
    )
    handle = EchoRouteHandle(
        model,
        cfg,
        blocks,
        preset=None,
        stateful=stateful,
        fast_dispatch=fast_dispatch,
        auto_reset_prefill_len=0,
    )
    return _attach_handle(model, handle, auto_calibrate=auto_calibrate, tokenizer=tokenizer)
