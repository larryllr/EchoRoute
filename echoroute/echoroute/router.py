"""Core engine-agnostic EchoRoute strictly causal working-set router & EchoRoute-Prune math.

Provides exact algorithmic parity with the SM120 CUDA single-CTA implementation:
  - Bounded resident working set (`w_cap` slots with recency+activity eviction & epsilon noise floor)
  - Core-tail invariance (`k_core` raw top experts are strictly protected)
  - Strictly causal cold-singleton pruning (`prune_tau`: keeps top-k_core + all working-set hits `m > 0`,
    drops only weak cold singletons `m == 0 && p_rel < prune_tau`, renormalizes kept weights, and excludes
    pruned singletons from the working-set update)
  - Block-Causal EchoRoute-Block (`block_stride >= 1`): 100% bit-exact parity between parallel speculative
    verification (`W` tokens) and token-by-token autoregressive decoding (`S = 1`).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn.functional as F

MEM_EPS: float = 0.05

# Strictly two clean, battle-tested user-facing presets (no mode bloat):
PRESETS: dict[str, dict[str, Any]] = {
    "balanced": {
        "description": "Zero-pruning causal working-set compaction (100% kept pairs; alters tail routing vs base, preserves 92/200 L4 ARC-C).",
        "mode": "max_decay",
        "gamma": 1.05,
        "beta": 0.25,
        "k_core": "auto",
        "w_cap": 24,
        "prune_tau": 0.0,
        "scale_mode": "static_std",
        "block_stride": 4,
        "protect_ends": 1,
    },
    "fast": {
        "description": "High-throughput causal working-set compaction + relative cold-singleton pruning (zero training).",
        "mode": "max_decay",
        "gamma": 1.35,
        "beta": 0.25,
        "k_core": "auto",
        "w_cap": 20,
        "prune_tau": 0.10,
        "scale_mode": "static_std",
        "block_stride": 4,
        "protect_ends": 1,
    },
}

_ARANGE_CACHE: dict[tuple[torch.device, int], torch.Tensor] = {}


def _get_arange(device: torch.device, n: int) -> torch.Tensor:
    key = (device, n)
    t = _ARANGE_CACHE.get(key)
    if t is None:
        t = torch.arange(n, device=device, dtype=torch.float32)
        _ARANGE_CACHE[key] = t
    return t


@dataclass
class EchoRouteConfig:
    """Hyperparameters for EchoRoute causal working-set routing and EchoRoute-Prune."""

    mode: str = "max_decay"          # "max_decay" (hardware-exact) | "ema" | "off"
    gamma: float = 1.05              # dimensionless boost if scale_mode="static_std", else raw logit boost
    beta: float = 0.25               # working-set echo decay rate
    k_core: int | str = "auto"       # protected raw top-k_core experts ("auto" -> 2 for K<=8, 3 for K>=10)
    w_cap: int = 24                  # bounded resident working-set capacity (0 or >=E means unbounded)
    prune_tau: float = 0.0           # relative cold-singleton pruning threshold (0.0 disables pruning)
    prune_l_start: int = 1           # protect first layer(s) from cold-singleton pruning
    prune_l_end: int = 9999          # protect final layer(s) from cold-singleton pruning
    scale_mode: str = "static_std"   # "static_std" (recommended cross-model!) | "raw"
    block_stride: int | str = 4      # 1 = token-causal, 4/8 = Block-Causal, "auto" -> min(8, max(2, E // (4*K)))
    ada_margin: float = 0.0          # EchoRoute-Ada causal margin gate (* sigma[l]); 0.0 disables
    res_bias: float = 0.0            # EchoRoute-Res tail-only VRAM residency bias (* sigma[l]); 0.0 disables
    res_gate: bool = False           # EchoRoute-Res: only VRAM-resident experts enter echo memory m
    layer_scales: list[float] = field(default_factory=list)
    l_start: int = 0
    l_end: int = 9999

    @classmethod
    def from_preset(cls, preset: str, n_layers: int = 9999) -> "EchoRouteConfig":
        key = preset.strip().lower()
        if key not in PRESETS:
            valid = ", ".join(sorted(PRESETS))
            raise ValueError(f"Unknown EchoRoute preset {preset!r}. Choose one of: {valid}.")
        p = PRESETS[key]
        ends = int(p.get("protect_ends", 1))
        pl_start = ends if n_layers > 2 * ends else 0
        pl_end = (n_layers - ends) if n_layers > 2 * ends else n_layers
        return cls(
            mode=p["mode"],
            gamma=p["gamma"],
            beta=p["beta"],
            k_core=p["k_core"],
            w_cap=p["w_cap"],
            prune_tau=p["prune_tau"],
            prune_l_start=pl_start,
            prune_l_end=pl_end,
            scale_mode=p["scale_mode"],
            block_stride=p["block_stride"],
        )

    def resolve_kcore(self, top_k: int) -> int:
        if self.k_core == "auto":
            kc = 3 if top_k >= 10 else 2
        else:
            kc = int(self.k_core)
        return max(0, min(top_k, kc))

    def resolve_block_stride(self, n_expert: int, top_k: int) -> int:
        if self.block_stride == "auto":
            return min(8, max(2, int(n_expert) // max(1, 4 * int(top_k))))
        return max(1, int(self.block_stride))

    def resolve_wcap(self, n_expert: int) -> int:
        if self.w_cap <= 0 or self.w_cap >= n_expert:
            return n_expert
        return max(1, int(self.w_cap))

    def active_at(self, layer_idx: int) -> bool:
        return (
            self.mode != "off"
            and (self.gamma > 0.0 or self.res_bias > 0.0)
            and self.l_start <= layer_idx < self.l_end
        )

    def prune_tau_for(self, layer_idx: int) -> float:
        if self.prune_tau > 0.0 and self.prune_l_start <= layer_idx < self.prune_l_end:
            return float(self.prune_tau)
        return 0.0

    def gamma_for(self, layer_idx: int) -> float:
        if self.scale_mode == "static_std" and 0 <= layer_idx < len(self.layer_scales):
            return self.gamma * float(self.layer_scales[layer_idx])
        return self.gamma

    def margin_for(self, layer_idx: int) -> float:
        if self.ada_margin <= 0.0:
            return 0.0
        if self.scale_mode == "static_std" and 0 <= layer_idx < len(self.layer_scales):
            return self.ada_margin * float(self.layer_scales[layer_idx])
        return self.ada_margin

    def res_bias_for(self, layer_idx: int) -> float:
        if self.res_bias <= 0.0:
            return 0.0
        if self.scale_mode == "static_std" and 0 <= layer_idx < len(self.layer_scales):
            return self.res_bias * float(self.layer_scales[layer_idx])
        return self.res_bias


def _apply_bounded_ws_update(
    m: torch.Tensor,
    hit: torch.Tensor,
    *,
    one_b_step: float,
    beta_step: float,
    is_max: bool,
    w_cap: int,
) -> torch.Tensor:
    """Bounded causal working-set echo decay + refresh + deterministic eviction."""
    E = m.shape[-1]
    in_old = m > 0.0
    m_dec = m * one_b_step
    if is_max:
        m_ref = torch.where(in_old & hit, torch.ones_like(m_dec), m_dec)
        v_new = 1.0
    else:
        m_ref = torch.where(in_old & hit, (m_dec + beta_step).clamp(max=1.0), m_dec)
        v_new = beta_step

    m_ref = torch.where((~hit) & (m_ref < MEM_EPS), torch.zeros_like(m_ref), m_ref)

    is_new = hit & (~in_old)
    m_cand = torch.where(is_new, torch.full_like(m_ref, v_new), m_ref)

    if 0 < w_cap < E:
        eid = _get_arange(m.device, E).unsqueeze(0)
        prio = (
            torch.where(m_cand > 0.0, m_cand, torch.full_like(m_cand, -1.0))
            + hit.to(torch.float32) * 1.0
            + is_new.to(torch.float32) * 0.25
            - eid * 1e-6
        )
        _, keep_idx = torch.topk(prio, w_cap, dim=-1)
        keep_mask = torch.zeros_like(hit)
        keep_mask.scatter_(1, keep_idx, True)
        return torch.where(keep_mask, m_cand, torch.zeros_like(m_cand))
    return m_cand


def _prune_cold_singletons(
    ib: torch.Tensor,
    w_blk: torch.Tensor,
    m: torch.Tensor,
    *,
    kc: int,
    prune_tau: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Strictly causal EchoRoute-Prune: drop ONLY weak cold singletons (m == 0 && p_rel < prune_tau)."""
    Bsz, n_blk, top_k = ib.shape
    if prune_tau <= 0.0:
        return w_blk, torch.ones_like(ib, dtype=torch.bool)

    min_keep = max(1, kc)
    if min_keep >= top_k:
        return w_blk, torch.ones_like(ib, dtype=torch.bool)

    ws_active = m > 0.0
    row_has_ws = ws_active.any(dim=-1, keepdim=True).unsqueeze(-1)
    in_ws = torch.gather(ws_active, 1, ib.reshape(Bsz, n_blk * top_k)).view(Bsz, n_blk, top_k)
    slot_ge_min = (_get_arange(ib.device, top_k) >= min_keep).view(1, 1, top_k)
    orig_sum = w_blk.sum(dim=-1, keepdim=True)
    p_rel = w_blk / orig_sum.clamp(min=1e-9)
    drop = row_has_ws & slot_ge_min & (~in_ws) & (p_rel < prune_tau)
    keep = ~drop

    w_kept = w_blk.masked_fill(drop, 0.0)
    ksum = w_kept.sum(dim=-1, keepdim=True).clamp(min=1e-9)
    w_out = w_kept * (orig_sum / ksum)
    return w_out, keep


def _select_block_topk(
    zd_blk: torch.Tensor,
    m: torch.Tensor | None,
    *,
    top_k: int,
    kc: int,
    gamma_l: float,
    ada_margin_l: float = 0.0,
    res_bias_l: float = 0.0,
    resident_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    has_res = (res_bias_l > 0.0) and (resident_mask is not None)
    has_echo = (m is not None) and (gamma_l > 0.0)
    if not has_echo and not has_res:
        _, ib = torch.topk(zd_blk, top_k, dim=-1)
        return ib

    bonus = torch.zeros((zd_blk.shape[0], 1, zd_blk.shape[2]), device=zd_blk.device, dtype=zd_blk.dtype)
    if has_echo:
        bonus = bonus + (gamma_l * m).unsqueeze(1)
    if has_res:
        rm = resident_mask.to(device=zd_blk.device, dtype=zd_blk.dtype)
        if rm.ndim == 1:
            rm = rm.view(1, 1, -1)
        elif rm.ndim == 2:
            rm = rm.unsqueeze(1)
        bonus = bonus + res_bias_l * rm

    if ada_margin_l > 0.0:
        # Strictly causal rank-by-rank margin gate (EchoRoute-Ada): exact algorithmic match to CUDA v2 kernel.
        used = torch.zeros_like(zd_blk, dtype=torch.bool)
        cols: list[torch.Tensor] = []
        neg_inf = torch.tensor(-1e9, device=zd_blk.device, dtype=zd_blk.dtype)
        for r in range(top_k):
            raw_avail = torch.where(used, neg_inf, zd_blk)
            raw_v, raw_i = raw_avail.max(dim=-1, keepdim=True)
            if r < kc:
                pick = raw_i
            else:
                bias_avail = torch.where(used, neg_inf, zd_blk + bonus)
                _, bias_i = bias_avail.max(dim=-1, keepdim=True)
                bias_raw_v = torch.gather(zd_blk, -1, bias_i)
                revert = (raw_v - bias_raw_v) > ada_margin_l
                pick = torch.where(revert, raw_i, bias_i)
            cols.append(pick)
            used.scatter_(2, pick, True)
        return torch.cat(cols, dim=-1)

    if kc > 0:
        _, core = torch.topk(zd_blk, kc, dim=-1)
        if top_k <= kc:
            return core
        zsel = zd_blk + bonus
        zsel.scatter_(2, core, -1e9)
        _, tail = torch.topk(zsel, top_k - kc, dim=-1)
        return torch.cat([core, tail], dim=-1)
    _, ib = torch.topk(zd_blk + bonus, top_k, dim=-1)
    return ib


def _compute_weights(zf_blk: torch.Tensor, ib: torch.Tensor, norm_topk_prob: bool) -> torch.Tensor:
    if norm_topk_prob:
        return F.softmax(torch.gather(zf_blk, -1, ib), dim=-1)
    return torch.gather(F.softmax(zf_blk, dim=-1), -1, ib)


def _mark_kept_into_union(cur_u: torch.Tensor, ib_flat: torch.Tensor, keep_flat: torch.Tensor | None) -> None:
    """Deterministically OR kept expert indices into bool tensor cur_u [Bsz, E]."""
    if keep_flat is None:
        cur_u.scatter_(1, ib_flat, True)
    else:
        acc = torch.zeros_like(cur_u, dtype=torch.int32)
        acc.scatter_add_(1, ib_flat, keep_flat.to(torch.int32))
        cur_u.logical_or_(acc > 0)


def echoroute_torch(
    z_raw: torch.Tensor,
    top_k: int,
    m_in: torch.Tensor | None,
    *,
    mode: str = "max_decay",
    gamma_l: float = 1.05,
    beta: float = 0.25,
    k_core: int = 2,
    w_cap: int = 24,
    prune_tau: float = 0.0,
    ada_margin_l: float = 0.0,
    res_bias_l: float = 0.0,
    resident_mask: torch.Tensor | None = None,
    res_gate: bool = False,
    norm_topk_prob: bool = True,
    return_snapshots: bool = False,
    block_stride: int = 1,
    pos0: int = 0,
    cur_union_in: torch.Tensor | None = None,
    u_snaps_out: list[torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Strictly causal Bounded Working-Set EchoRoute v2 (EchoRoute-Ada + EchoRoute-Res + Prune) on RAW router logits."""
    Bsz, S, E = z_raw.shape
    zf = z_raw.float()
    B = max(1, int(block_stride))
    kc = max(0, min(top_k, int(k_core)))
    wc = E if (w_cap <= 0 or w_cap >= E) else max(1, int(w_cap))
    pt = max(0.0, float(prune_tau))
    am = max(0.0, float(ada_margin_l))
    rb = max(0.0, float(res_bias_l))
    rm_bool: torch.Tensor | None = None
    if resident_mask is not None:
        rm_bool = resident_mask.to(device=z_raw.device, dtype=torch.bool)
        if rm_bool.ndim == 1:
            rm_bool = rm_bool.unsqueeze(0)
    one_b = 1.0 - beta
    is_max = (mode == "max_decay")

    def _gate_hit(h: torch.Tensor) -> torch.Tensor:
        if res_gate and rm_bool is not None:
            return h & rm_bool
        return h

    if B > 1 and not return_snapshots and (pos0 // B) == ((pos0 + S - 1) // B):
        with torch.no_grad():
            zd = zf.detach()
            m_eff = m_in.float() if m_in is not None else None
            idx_out = _select_block_topk(
                zd, m_eff, top_k=top_k, kc=kc, gamma_l=gamma_l,
                ada_margin_l=am, res_bias_l=rb, resident_mask=rm_bool,
            )

        wgt = _compute_weights(zf, idx_out, norm_topk_prob)
        with torch.no_grad():
            m_cur = m_eff if m_eff is not None else torch.zeros((Bsz, E), device=z_raw.device, dtype=torch.float32)
            if pt > 0.0 and m_eff is not None:
                wgt, keep = _prune_cold_singletons(idx_out, wgt, m_cur, kc=kc, prune_tau=pt)
                keep_flat: torch.Tensor | None = keep.reshape(Bsz, S * top_k)
            else:
                keep_flat = None

            idx_flat = idx_out.reshape(Bsz, S * top_k)
            if cur_union_in is not None:
                _mark_kept_into_union(cur_union_in, idx_flat, keep_flat)
                if (pos0 + S) % B == 0:
                    one_b_blk = one_b ** B
                    m_next = _apply_bounded_ws_update(
                        m_cur, _gate_hit(cur_union_in), one_b_step=one_b_blk, beta_step=1.0 - one_b_blk, is_max=is_max, w_cap=wc
                    )
                    cur_union_in.zero_()
                else:
                    m_next = m_cur
            else:
                if (pos0 + S) % B == 0:
                    cur_u = torch.zeros((Bsz, E), device=z_raw.device, dtype=torch.bool)
                    _mark_kept_into_union(cur_u, idx_flat, keep_flat)
                    one_b_blk = one_b ** B
                    m_next = _apply_bounded_ws_update(
                        m_cur, _gate_hit(cur_u), one_b_step=one_b_blk, beta_step=1.0 - one_b_blk, is_max=is_max, w_cap=wc
                    )
                else:
                    m_next = m_cur

        return idx_out, wgt, m_next.detach(), None

    with torch.no_grad():
        zd = zf.detach()
        m = m_in.clone().float() if m_in is not None else torch.zeros((Bsz, E), device=z_raw.device, dtype=torch.float32)
        idx_out = torch.empty((Bsz, S, top_k), device=z_raw.device, dtype=torch.long)
        wgt_out = torch.empty((Bsz, S, top_k), device=z_raw.device, dtype=torch.float32)
        snaps = torch.empty((Bsz, S, E), device=z_raw.device, dtype=torch.float32) if return_snapshots else None

        if B == 1:
            for t in range(S):
                z_t = zd[:, t : t + 1, :]
                it = _select_block_topk(
                    z_t, m, top_k=top_k, kc=kc, gamma_l=gamma_l,
                    ada_margin_l=am, res_bias_l=rb, resident_mask=rm_bool,
                )
                wt = _compute_weights(zf[:, t : t + 1, :], it, norm_topk_prob)
                if pt > 0.0:
                    wt, kt = _prune_cold_singletons(it, wt, m, kc=kc, prune_tau=pt)
                    kt_flat: torch.Tensor | None = kt.reshape(Bsz, top_k)
                else:
                    kt_flat = None
                idx_out[:, t : t + 1, :] = it
                wgt_out[:, t : t + 1, :] = wt

                hit = torch.zeros((Bsz, E), device=z_raw.device, dtype=torch.bool)
                _mark_kept_into_union(hit, it.reshape(Bsz, top_k), kt_flat)
                m = _apply_bounded_ws_update(m, _gate_hit(hit), one_b_step=one_b, beta_step=beta, is_max=is_max, w_cap=wc)
                if snaps is not None:
                    snaps[:, t, :] = m
        else:
            one_b_blk = one_b ** B
            beta_blk = 1.0 - one_b_blk
            cur_u = (
                cur_union_in.clone().bool()
                if cur_union_in is not None
                else torch.zeros((Bsz, E), device=z_raw.device, dtype=torch.bool)
            )
            t = 0
            while t < S:
                p = pos0 + t
                rem_in_blk = B - (p % B)
                n_blk = min(S - t, rem_in_blk)
                z_blk = zd[:, t : t + n_blk, :]
                ib = _select_block_topk(
                    z_blk, m, top_k=top_k, kc=kc, gamma_l=gamma_l,
                    ada_margin_l=am, res_bias_l=rb, resident_mask=rm_bool,
                )
                wb = _compute_weights(zf[:, t : t + n_blk, :], ib, norm_topk_prob)
                if pt > 0.0:
                    wb, kb = _prune_cold_singletons(ib, wb, m, kc=kc, prune_tau=pt)
                else:
                    kb = None
                idx_out[:, t : t + n_blk, :] = ib
                wgt_out[:, t : t + n_blk, :] = wb

                if snaps is not None:
                    for u in range(n_blk):
                        ku_flat = kb[:, u, :] if kb is not None else None
                        _mark_kept_into_union(cur_u, ib[:, u, :], ku_flat)
                        if (p + u + 1) % B == 0:
                            m = _apply_bounded_ws_update(
                                m, _gate_hit(cur_u), one_b_step=one_b_blk, beta_step=beta_blk, is_max=is_max, w_cap=wc
                            )
                            cur_u.zero_()
                        snaps[:, t + u, :] = m
                        if u_snaps_out is not None:
                            u_snaps_out.append(cur_u.clone())
                else:
                    kb_flat = kb.reshape(Bsz, n_blk * top_k) if kb is not None else None
                    _mark_kept_into_union(cur_u, ib.reshape(Bsz, n_blk * top_k), kb_flat)
                    if (p + n_blk) % B == 0:
                        m = _apply_bounded_ws_update(
                            m, _gate_hit(cur_u), one_b_step=one_b_blk, beta_step=beta_blk, is_max=is_max, w_cap=wc
                        )
                        cur_u.zero_()
                t += n_blk
            if cur_union_in is not None:
                cur_union_in.copy_(cur_u)

    if z_raw.requires_grad:
        w_grad = _compute_weights(zf, idx_out, norm_topk_prob)
        if pt > 0.0:
            zero_mask = (wgt_out <= 0.0)
            orig_sum = w_grad.sum(dim=-1, keepdim=True)
            w_kept = w_grad.masked_fill(zero_mask, 0.0)
            wgt_out = w_kept * (orig_sum / w_kept.sum(dim=-1, keepdim=True).clamp(min=1e-9))
        else:
            wgt_out = w_grad

    return idx_out, wgt_out, m.detach(), snaps
