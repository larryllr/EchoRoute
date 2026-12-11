#!/usr/bin/env python3
"""
train_mtp_qwen4_l4.py
=====================
Stage 1 LLR-MTP-32K Trainer for Qwen4-35B-A3B on a single 24 GB NVIDIA L4 (SM89),
targeting Niko1221/Strata (`-DSTRATA_GEOMETRY=q4_lite` `--mtp` + `--mtp-q4` + `--mtp-draft-vocab`).

Implements the exact paper Stage 1 LLR-MTP recipe:
  1. 5-Domain Balanced On-Policy Rollout & QTAP R_final [T, 4, 2048] corpus (EN/ZH/Code/Math/JSON,
     strictly disjoint from Bilingual-14, WikiText-2, ARC-Challenge, and GSM8K).
  2. 8-Step Parallel EAGLE-3 Rollout TTT (crushing multi-step exposure bias for N=4..8).
  3. 32K Frequency-Ranked Draft Vocabulary (`d2t` -> `draft_vocab.bin`): computes fast 32K
     student KL + CE loss against exact full-248K teacher distribution restricted to `d2t`,
     while evaluating held-out tau_{2,4,6,8} against EXACT full-248K teacher greedy tokens!
  4. True L2 Weight-Anchor toward native pre-trained Qwen4 MTP weights (W_init).
  5. LDCA (Lossless Drafter-Sparsity Co-Adaptation): stochastic Top-Kd routing (`Kd=4|6` vs `8`)
     + Exact GGML Q4_0 Straight-Through QAT on the 9 large MTP dense projections.
  6. Exact FP32 WiSE-FT blending BEFORE quantization (exporting Strata-native `dense.txt` +
     `dense.bin`, `experts.bin` in Q8_0 / Q4_0 / S2-Q2_0, `experts.txt`, and `draft_vocab.bin`).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import struct
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


# =============================================================================
# 1. Exact Strata / GGML Binary I/O (dense.txt/dense.bin, Q8_0, Q4_0, S2-Q2_0)
# =============================================================================

@dataclass
class DenseTensorMeta:
    name: str
    kind: str   # "f32" | "bf16" | "q8_0" | "q4_0"
    rows: int
    cols: int
    off: int
    nbytes: int


Q4_PROJ_NAMES = {
    "fc_embedding.weight",
    "fc_hidden.weight",
    "self_attn.q_proj.weight",
    "self_attn.k_proj.weight",
    "self_attn.v_proj.weight",
    "self_attn.o_proj.weight",
    "mlp.shared_expert.gate_proj.weight",
    "mlp.shared_expert.up_proj.weight",
    "mlp.shared_expert.down_proj.weight",
}

FROZEN_PASSTHROUGH_NAMES = {
    "token_embd.weight",
    "output.weight",
}


def parse_dense_index(path: Path) -> List[DenseTensorMeta]:
    metas: List[DenseTensorMeta] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) != 6:
                raise ValueError(f"Malformed dense index line: {line}")
            metas.append(DenseTensorMeta(
                name=parts[0],
                kind=parts[1],
                rows=int(parts[2]),
                cols=int(parts[3]),
                off=int(parts[4]),
                nbytes=int(parts[5]),
            ))
    return metas


def dequant_q8_0_bytes(raw: bytes, rows: int, cols: int, device: torch.device) -> torch.Tensor:
    assert cols % 32 == 0, f"q8_0 cols must be multiple of 32, got {cols}"
    nb = cols // 32
    expected = rows * nb * 34
    assert len(raw) == expected, f"q8_0 size mismatch: got {len(raw)}, expected {expected}"
    arr = np.frombuffer(raw, dtype=np.uint8).reshape(rows, nb, 34)
    u = torch.from_numpy(arr.copy()).to(device)
    d = u[..., :2].contiguous().view(torch.float16).float()
    qs = u[..., 2:].contiguous().view(torch.int8).float()
    return (d * qs).reshape(rows, cols)


def quant_q8_0_tensor(w: torch.Tensor) -> bytes:
    rows, cols = w.shape
    assert cols % 32 == 0
    nb = cols // 32
    with torch.no_grad():
        wf = w.detach().float().reshape(rows, nb, 32)
        amax = wf.abs().amax(dim=-1, keepdim=True)
        d_f16 = (amax / 127.0).to(torch.float16)
        d_f32 = d_f16.float()
        inv = torch.where(d_f32 > 0.0, 1.0 / d_f32, torch.zeros_like(d_f32))
        qs = torch.round(wf * inv).clamp(-127.0, 127.0).to(torch.int8)
        d_u8 = d_f16.contiguous().view(torch.uint8)
        q_u8 = qs.contiguous().view(torch.uint8)
        packed = torch.cat([d_u8, q_u8], dim=-1).cpu().numpy()
    return packed.tobytes()


def quant_q4_0_tensor(w: torch.Tensor) -> bytes:
    """Exact GGML block_q4_0 (18 B / 32 vals), matching Strata quantize_q4_0_ref & native_mmvq."""
    rows, cols = w.shape
    assert cols % 32 == 0
    nb = cols // 32
    with torch.no_grad():
        wf = w.detach().float().reshape(rows, nb, 32)
        idx_max = wf.abs().argmax(dim=-1, keepdim=True)
        v_max = wf.gather(-1, idx_max)
        d_f16 = (v_max / -8.0).to(torch.float16)
        d_f32 = d_f16.float()
        inv = torch.where(d_f32 != 0.0, 1.0 / d_f32, torch.zeros_like(d_f32))
        q = torch.trunc(wf * inv + 8.5).clamp(0.0, 15.0).to(torch.uint8)
        lo = q[..., :16]
        hi = q[..., 16:]
        qs = (lo | (hi << 4)).contiguous()
        d_u8 = d_f16.contiguous().view(torch.uint8)
        packed = torch.cat([d_u8, qs], dim=-1).cpu().numpy()
    return packed.tobytes()


def dequant_q4_0_bytes(raw: bytes, rows: int, cols: int, device: torch.device) -> torch.Tensor:
    assert cols % 32 == 0
    nb = cols // 32
    expected = rows * nb * 18
    assert len(raw) == expected
    arr = np.frombuffer(raw, dtype=np.uint8).reshape(rows, nb, 18)
    u = torch.from_numpy(arr.copy()).to(device)
    d = u[..., :2].contiguous().view(torch.float16).float()
    qs = u[..., 2:]
    lo = (qs & 0x0F).to(torch.int16) - 8
    hi = ((qs >> 4) & 0x0F).to(torch.int16) - 8
    q = torch.cat([lo, hi], dim=-1).float()
    return (d * q).reshape(rows, cols)


def fake_quant_q8_0_ste(w: torch.Tensor) -> torch.Tensor:
    orig_dtype = w.dtype
    rows, cols = w.shape
    nb = cols // 32
    wf = w.float().reshape(rows, nb, 32)
    with torch.no_grad():
        amax = wf.abs().amax(dim=-1, keepdim=True)
        d = (amax / 127.0).to(torch.float16).float()
        inv = torch.where(d > 0.0, 1.0 / d, torch.zeros_like(d))
        q = torch.round(wf * inv).clamp(-127.0, 127.0)
        wq = (q * d).reshape(rows, cols).to(orig_dtype)
    return w + (wq - w).detach()


def fake_quant_q4_0_ste(w: torch.Tensor) -> torch.Tensor:
    orig_dtype = w.dtype
    rows, cols = w.shape
    nb = cols // 32
    wf = w.float().reshape(rows, nb, 32)
    with torch.no_grad():
        idx_max = wf.abs().argmax(dim=-1, keepdim=True)
        v_max = wf.gather(-1, idx_max)
        d = (v_max / -8.0).to(torch.float16).float()
        inv = torch.where(d != 0.0, 1.0 / d, torch.zeros_like(d))
        q = torch.trunc(wf * inv + 8.5).clamp(0.0, 15.0) - 8.0
        wq = (q * d).reshape(rows, cols).to(orig_dtype)
    return w + (wq - w).detach()


def load_strata_dense(
    index_path: Path, dense_path: Path, device: torch.device
) -> Tuple[List[DenseTensorMeta], Dict[str, torch.Tensor], Dict[str, bytes]]:
    """Load Strata dense.txt + dense.bin; keep token_embd/output as raw passthrough bytes."""
    metas = parse_dense_index(index_path)
    raw_all = dense_path.read_bytes()
    out: Dict[str, torch.Tensor] = {}
    passthrough: Dict[str, bytes] = {}
    for m in metas:
        chunk = raw_all[m.off : m.off + m.nbytes]
        if m.name in FROZEN_PASSTHROUGH_NAMES:
            passthrough[m.name] = chunk
            continue
        if m.kind == "f32":
            t = torch.from_numpy(np.frombuffer(chunk, dtype=np.float32).copy()).to(device)
            t = t.reshape(m.rows, m.cols) if (m.rows > 1 and m.cols > 1) else t.reshape(m.rows * m.cols)
        elif m.kind == "bf16":
            u16 = torch.from_numpy(np.frombuffer(chunk, dtype=np.uint16).copy()).to(device)
            t = u16.view(torch.bfloat16).float().reshape(m.rows, m.cols)
        elif m.kind == "q8_0":
            t = dequant_q8_0_bytes(chunk, m.rows, m.cols, device)
        elif m.kind == "q4_0":
            t = dequant_q4_0_bytes(chunk, m.rows, m.cols, device)
        else:
            raise ValueError(f"Unsupported dense tensor kind {m.kind} for {m.name}")
        out[m.name] = t
    return metas, out, passthrough


def save_strata_dense(
    out_dir: Path,
    metas: List[DenseTensorMeta],
    tensors: Dict[str, torch.Tensor],
    passthrough: Dict[str, bytes],
    quant_proj_as: str = "q8_0",
    include_passthrough: bool = False,
) -> None:
    """Save Strata-compatible dense.txt + dense.bin (aligned to 256B)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    idx_lines: List[str] = []
    buf = bytearray()
    for m in metas:
        if m.name in FROZEN_PASSTHROUGH_NAMES:
            if not include_passthrough:
                continue
            pad = (-len(buf)) & 255
            if pad:
                buf.extend(b"\x00" * pad)
            off = len(buf)
            raw = passthrough[m.name]
            buf.extend(raw)
            idx_lines.append(f"{m.name} {m.kind} {m.rows} {m.cols} {off} {len(raw)}\n")
            continue
        t = tensors[m.name].detach()
        pad = (-len(buf)) & 255
        if pad:
            buf.extend(b"\x00" * pad)
        off = len(buf)
        kind = m.kind
        if m.name in Q4_PROJ_NAMES and kind in ("q8_0", "q4_0"):
            kind = quant_proj_as
        if kind == "f32":
            raw = t.float().contiguous().cpu().numpy().astype(np.float32).tobytes()
        elif kind == "bf16":
            raw = t.to(torch.bfloat16).contiguous().view(torch.uint16).cpu().numpy().tobytes()
        elif kind == "q8_0":
            raw = quant_q8_0_tensor(t.reshape(m.rows, m.cols))
        elif kind == "q4_0":
            raw = quant_q4_0_tensor(t.reshape(m.rows, m.cols))
        else:
            raise ValueError(f"Unknown kind {kind}")
        buf.extend(raw)
        idx_lines.append(f"{m.name} {kind} {m.rows} {m.cols} {off} {len(raw)}\n")
    (out_dir / "dense.txt").write_text("".join(idx_lines), encoding="utf-8")
    (out_dir / "dense.bin").write_bytes(bytes(buf))


def load_experts_q8(path: Path, n_expert: int, H: int, FF: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    nb_h = H // 32
    nb_ff = FF // 32
    g_bytes = FF * nb_h * 34
    u_bytes = FF * nb_h * 34
    d_bytes = H * nb_ff * 34
    BLOB = g_bytes + u_bytes + d_bytes
    raw = np.fromfile(str(path), dtype=np.uint8)
    assert raw.size >= n_expert * BLOB, f"experts.bin too short: {raw.size} < {n_expert * BLOB}"
    raw = raw[: n_expert * BLOB].reshape(n_expert, BLOB)

    W_gate = torch.empty((n_expert, FF, H), dtype=torch.bfloat16, device=device)
    W_up = torch.empty((n_expert, FF, H), dtype=torch.bfloat16, device=device)
    W_down = torch.empty((n_expert, H, FF), dtype=torch.bfloat16, device=device)

    chunk = 32
    for e0 in range(0, n_expert, chunk):
        e1 = min(n_expert, e0 + chunk)
        ec = e1 - e0
        sub = torch.from_numpy(raw[e0:e1].copy()).to(device)
        for seg, dst, rows, cols, nb in (
            (sub[:, :g_bytes], W_gate, FF, H, nb_h),
            (sub[:, g_bytes : g_bytes + u_bytes], W_up, FF, H, nb_h),
            (sub[:, g_bytes + u_bytes : BLOB], W_down, H, FF, nb_ff),
        ):
            u = seg.reshape(ec, rows, nb, 34)
            d = u[..., :2].contiguous().view(torch.float16).float()
            qs = u[..., 2:].contiguous().view(torch.int8).float()
            dst[e0:e1] = (d * qs).reshape(ec, rows, cols).to(torch.bfloat16)
    return W_gate, W_up, W_down


def save_experts_native(out_dir: Path, W_gate: torch.Tensor, W_up: torch.Tensor, W_down: torch.Tensor, qtype: str = "q4_0") -> None:
    """Export native Q4_0 (gu_type=2, d_type=2) or Q8_0 (gu_type=8, d_type=8) experts.bin + experts.txt."""
    E, FF, H = W_gate.shape
    if qtype == "q4_0":
        qcode = 2
        qfn = quant_q4_0_tensor
        bpb = 18
    elif qtype == "q8_0":
        qcode = 8
        qfn = quant_q8_0_tensor
        bpb = 34
    else:
        raise ValueError(f"Unsupported native expert qtype: {qtype}")
    gu_row = (H // 32) * bpb
    d_row = (FF // 32) * bpb
    blob = 2 * FF * gu_row + H * d_row
    with open(out_dir / "experts.bin", "wb") as f:
        for e in range(E):
            f.write(qfn(W_gate[e]))
            f.write(qfn(W_up[e]))
            f.write(qfn(W_down[e]))
    (out_dir / "experts.txt").write_text(
        f"format native\ngu_type {qcode}\nd_type {qcode}\nn_expert {E}\nn_embd {H}\nn_ff {FF}\nblob_bytes {blob}\n",
        encoding="utf-8",
    )


def _quant_s2_q2_matrix(w: torch.Tensor) -> Tuple[np.ndarray, np.ndarray]:
    R, C = w.shape
    QK = 64
    SC = C // QK
    with torch.no_grad():
        wf = w.detach().float().reshape(R, SC, QK)
        pos_max = wf.amax(dim=-1, keepdim=True).clamp(min=0.0)
        neg_max = (-wf.amin(dim=-1, keepdim=True)).clamp(min=0.0)
        d = torch.maximum(pos_max / 2.0, neg_max).clamp(min=1e-7)
        for _ in range(2):
            q = torch.round(wf / d).clamp(-1.0, 2.0)
            num = (wf * q).sum(dim=-1, keepdim=True)
            den = (q * q).sum(dim=-1, keepdim=True).clamp(min=1e-8)
            d_new = (num / den).clamp(min=1e-7)
            d = torch.where(den > 0.5, d_new, d)
        d_f16 = d.to(torch.float16)
        d_eff = d_f16.float()
        inv = torch.where(d_eff > 0.0, 1.0 / d_eff, torch.zeros_like(d_eff))
        codes = (torch.round(wf * inv).clamp(-1.0, 2.0) + 1.0).to(torch.uint8).reshape(R, C // 4, 4)
        packed = (codes[..., 0] | (codes[..., 1] << 2) | (codes[..., 2] << 4) | (codes[..., 3] << 6))
        return packed.cpu().numpy(), d_f16.squeeze(-1).contiguous().view(torch.uint16).cpu().numpy()


def save_experts_s2(out_dir: Path, W_gate: torch.Tensor, W_up: torch.Tensor, W_down: torch.Tensor) -> None:
    """Export 2-bit S2 Q2_0 experts.bin (Strata legacy s2 format, ~4x smaller HBM than Q8_0!)."""
    E, FF, H = W_gate.shape
    with open(out_dir / "experts.bin", "wb") as f:
        for e in range(E):
            gu = torch.stack([W_gate[e], W_up[e]], dim=1).reshape(2 * FF, H)
            gu_c, gu_s = _quant_s2_q2_matrix(gu)
            d_c, d_s = _quant_s2_q2_matrix(W_down[e])
            f.write(gu_c.tobytes())
            f.write(d_c.tobytes())
            f.write(gu_s.tobytes())
            f.write(d_s.tobytes())
    et = out_dir / "experts.txt"
    if et.exists():
        et.unlink()


# =============================================================================
# 2. Exact Qwen4-35B-A3B Native MTP Model with LDCA Top-K & Q4_0 STE QAT
# =============================================================================

def rms_norm_weighted(x: torch.Tensor, gamma: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    scale = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf * scale * gamma.float()).to(x.dtype)


def apply_partial_rope_neox(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, n_rot: int = 64) -> torch.Tensor:
    half = n_rot // 2
    a = x[..., :half]
    b = x[..., half:n_rot]
    rest = x[..., n_rot:]
    return torch.cat([a * cos - b * sin, a * sin + b * cos, rest], dim=-1)


class FrozenOutputHC(nn.Module):
    def __init__(self, mdir: Path, hc: int = 4, H: int = 2048, hc_lr: int = 256, eps: float = 1e-6, device: torch.device = torch.device("cuda")):
        super().__init__()
        self.hc = hc
        self.H = H
        self.eps = eps
        D = hc * H
        w_norm = torch.from_numpy(np.fromfile(str(mdir / "output_hc_norm.f32"), dtype=np.float32).copy()).reshape(hc, H).to(device)
        w_down = torch.from_numpy(np.fromfile(str(mdir / "output_hc_down.bf16"), dtype=np.uint16).copy()).view(torch.bfloat16).reshape(hc_lr, D).to(device)
        w_up = torch.from_numpy(np.fromfile(str(mdir / "output_hc_up.bf16"), dtype=np.uint16).copy()).view(torch.bfloat16).reshape(D, hc_lr).to(device)
        self.register_buffer("w_norm", w_norm)
        self.register_buffer("w_down", w_down)
        self.register_buffer("w_up", w_up)

    @torch.no_grad()
    def forward(self, R: torch.Tensor) -> torch.Tensor:
        xn = rms_norm_weighted(R.float(), self.w_norm, self.eps).to(torch.bfloat16)
        flat = xn.reshape(*R.shape[:-2], self.hc * self.H)
        lo = F.linear(flat, self.w_down).float() * (1.0 / self.hc)
        lo = F.silu(lo).to(torch.bfloat16)
        gate = F.linear(lo, self.w_up).reshape_as(xn).float()
        return (xn.float() * torch.sigmoid(gate)).mean(dim=-2).to(torch.bfloat16)


class Qwen4NativeMtpL4(nn.Module):
    def __init__(
        self,
        dense_metas: List[DenseTensorMeta],
        dense_tensors: Dict[str, torch.Tensor],
        passthrough_bytes: Dict[str, bytes],
        W_gate_base: torch.Tensor,
        W_up_base: torch.Tensor,
        W_down_base: torch.Tensor,
        meta: dict,
        lora_rank: int = 64,
        lora_alpha: float = 64.0,
    ):
        super().__init__()
        self.dense_metas = dense_metas
        self.passthrough_bytes = passthrough_bytes
        self.H = int(meta["hidden_size"])
        self.HC = int(meta["hc"])
        self.HC_LR = int(meta["hc_lr"])
        self.NH = int(meta["n_head"])
        self.NKV = int(meta["n_head_kv"])
        self.HD = int(meta["head_dim"])
        self.N_ROT = int(meta.get("n_rot", 64))
        self.NE = int(meta["n_expert"])
        self.K_TOP = int(meta["n_expert_used"])
        self.FF = int(meta["moe_ff"])
        self.EPS = float(meta.get("rms_norm_eps", 1e-6))
        self.ROPE_THETA = float(meta.get("rope_theta", 10000000.0))
        self.lora_rank = lora_rank
        self.lora_scale = lora_alpha / float(max(lora_rank, 1))
        self.qat_mode = "none"
        self.active_topk = self.K_TOP

        self.dense_params = nn.ParameterDict()
        self._name_to_key: Dict[str, str] = {}
        self._key_to_name: Dict[str, str] = {}
        self.dense_init_map: Dict[str, torch.Tensor] = {}
        for m in dense_metas:
            if m.name in FROZEN_PASSTHROUGH_NAMES:
                continue
            key = m.name.replace(".", "__")
            self._name_to_key[m.name] = key
            self._key_to_name[key] = m.name
            w0 = dense_tensors[m.name].float().clone()
            self.dense_params[key] = nn.Parameter(w0)
            self.dense_init_map[key] = w0.to(torch.bfloat16).clone()

        self.register_buffer("router_init", dense_tensors["mlp.gate.weight"].to(torch.bfloat16).clone())
        self.register_buffer("W_gate_base", W_gate_base)
        self.register_buffer("W_up_base", W_up_base)
        self.register_buffer("W_down_base", W_down_base)

        dev = W_gate_base.device
        if lora_rank > 0:
            self.lora_A_gu = nn.Parameter(torch.empty((self.NE, lora_rank, self.H), dtype=torch.float32, device=dev))
            self.lora_B_gate = nn.Parameter(torch.zeros((self.NE, self.FF, lora_rank), dtype=torch.float32, device=dev))
            self.lora_B_up = nn.Parameter(torch.zeros((self.NE, self.FF, lora_rank), dtype=torch.float32, device=dev))
            self.lora_A_down = nn.Parameter(torch.empty((self.NE, lora_rank, self.FF), dtype=torch.float32, device=dev))
            self.lora_B_down = nn.Parameter(torch.zeros((self.NE, self.H, lora_rank), dtype=torch.float32, device=dev))
            nn.init.normal_(self.lora_A_gu, mean=0.0, std=1.0 / math.sqrt(self.H))
            nn.init.normal_(self.lora_A_down, mean=0.0, std=1.0 / math.sqrt(self.FF))
        else:
            self.lora_A_gu = None

        theta_scale = float(self.ROPE_THETA ** (-2.0 / self.N_ROT))
        inv_freq = torch.tensor([theta_scale ** p for p in range(self.N_ROT // 2)], dtype=torch.float32, device=dev)
        self.register_buffer("inv_freq", inv_freq)
        self._mask_cache: Dict[Tuple[int, int], List[torch.Tensor]] = {}

    def p(self, name: str) -> torch.Tensor:
        return self.dense_params[self._name_to_key[name]]

    def _lin_proj(self, x: torch.Tensor, name: str) -> torch.Tensor:
        w = self.p(name)
        if self.qat_mode == "q4":
            w = fake_quant_q4_0_ste(w)
        elif self.qat_mode == "q8":
            w = fake_quant_q8_0_ste(w)
        return F.linear(x.to(torch.bfloat16), w.to(torch.bfloat16))

    def _lin_bf16(self, x: torch.Tensor, name: str) -> torch.Tensor:
        return F.linear(x.to(torch.bfloat16), self.p(name).to(torch.bfloat16))

    def _gr_read(self, R: torch.Tensor, prefix: str, has_inject: bool) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        w_norm = self.p(f"{prefix}.hc_norm.weight").reshape(self.HC, self.H)
        xn = rms_norm_weighted(R.float(), w_norm, self.EPS).to(torch.bfloat16)
        flat = xn.reshape(*R.shape[:-2], self.HC * self.H)
        lo = self._lin_bf16(flat, f"{prefix}.input_mix_weight_down.weight").float() * (1.0 / self.HC)
        lo = F.silu(lo).to(torch.bfloat16)
        gate = self._lin_bf16(lo, f"{prefix}.input_mix_weight_up.weight").reshape_as(xn).float()
        mixed = (xn.float() * torch.sigmoid(gate)).mean(dim=-2).to(torch.bfloat16)
        inj = self._lin_bf16(flat, f"{prefix}.block_inject_weight.weight").float() if has_inject else None
        return mixed, inj

    def _gr_write(self, R: torch.Tensor, bo: torch.Tensor, inj: torch.Tensor) -> torch.Tensor:
        w = 2.0 * torch.sigmoid(inj.float() * (1.0 / self.HC))
        return R.float() + w.unsqueeze(-1) * bo.float().unsqueeze(-2)

    def get_merged_experts(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.lora_rank <= 0:
            return self.W_gate_base, self.W_up_base, self.W_down_base
        s = self.lora_scale
        A_gu = self.lora_A_gu.to(torch.bfloat16)
        Wg = self.W_gate_base + (s * torch.bmm(self.lora_B_gate.to(torch.bfloat16), A_gu))
        Wu = self.W_up_base + (s * torch.bmm(self.lora_B_up.to(torch.bfloat16), A_gu))
        Wd = self.W_down_base + (s * torch.bmm(self.lora_B_down.to(torch.bfloat16), self.lora_A_down.to(torch.bfloat16)))
        return Wg, Wu, Wd

    def l2_anchor_loss(self) -> torch.Tensor:
        dev = self.router_init.device
        total_sq = torch.zeros((), dtype=torch.float32, device=dev)
        total_n = 0
        for key, param in self.dense_params.items():
            diff = param.float() - self.dense_init_map[key].float()
            total_sq = total_sq + diff.pow(2).sum()
            total_n += param.numel()
        dense_mse = total_sq / float(max(total_n, 1))
        if self.lora_rank > 0:
            lora_sq = (
                self.lora_B_gate.float().pow(2).sum()
                + self.lora_B_up.float().pow(2).sum()
                + self.lora_B_down.float().pow(2).sum()
            )
            lora_n = self.lora_B_gate.numel() + self.lora_B_up.numel() + self.lora_B_down.numel()
            return dense_mse + 0.5 * (lora_sq / float(max(lora_n, 1)))
        return dense_mse

    def _moe_routed_bucketed(
        self, x: torch.Tensor, top_ids: torch.Tensor, top_w: torch.Tensor,
        Wg: torch.Tensor, Wu: torch.Tensor, Wd: torch.Tensor,
    ) -> torch.Tensor:
        N_tok, H = x.shape
        K = top_ids.shape[1]
        x_bf16 = x.to(torch.bfloat16)
        flat_ids = top_ids.reshape(-1)
        order = torch.argsort(flat_ids, stable=False)
        sorted_eids = flat_ids[order]
        counts = torch.bincount(sorted_eids, minlength=self.NE)
        starts = torch.cumsum(counts, dim=0) - counts
        counts_cpu = counts.tolist()
        starts_cpu = starts.tolist()

        buckets: Dict[int, List[Tuple[int, int, int]]] = {}
        for eid, cnt in enumerate(counts_cpu):
            if cnt == 0:
                continue
            b = 8 if cnt <= 8 else (16 if cnt <= 16 else (32 if cnt <= 32 else (64 if cnt <= 64 else (128 if cnt <= 128 else ((cnt + 63) // 64) * 64))))
            buckets.setdefault(b, []).append((eid, starts_cpu[eid], cnt))

        tok_idx_sorted = order // K
        out_chunks: List[torch.Tensor] = []
        pos_chunks: List[torch.Tensor] = []
        for cap, items in buckets.items():
            Eb = len(items)
            eids_t = torch.tensor([it[0] for it in items], dtype=torch.long, device=x.device)
            src_pos: List[int] = []
            dst_slot: List[int] = []
            for bi, (_, st, cnt) in enumerate(items):
                base = bi * cap
                src_pos.extend(range(st, st + cnt))
                dst_slot.extend(range(base, base + cnt))
            src_pos_t = torch.tensor(src_pos, dtype=torch.long, device=x.device)
            dst_slot_t = torch.tensor(dst_slot, dtype=torch.long, device=x.device)
            gathered_x = x_bf16.index_select(0, tok_idx_sorted.index_select(0, src_pos_t))
            xb = torch.zeros((Eb * cap, H), dtype=torch.bfloat16, device=x.device).index_copy(0, dst_slot_t, gathered_x).view(Eb, cap, H)
            g = torch.bmm(xb, Wg.index_select(0, eids_t).transpose(1, 2))
            u = torch.bmm(xb, Wu.index_select(0, eids_t).transpose(1, 2))
            h = (F.silu(g.float()) * u.float()).to(torch.bfloat16)
            yb = torch.bmm(h, Wd.index_select(0, eids_t).transpose(1, 2))
            out_chunks.append(yb.view(Eb * cap, H).index_select(0, dst_slot_t))
            pos_chunks.append(src_pos_t)

        all_out = torch.cat(out_chunks, dim=0)
        all_orig_pos = order.index_select(0, torch.cat(pos_chunks, dim=0))
        unsorted = torch.zeros((N_tok * K, H), dtype=torch.bfloat16, device=x.device).index_copy(0, all_orig_pos, all_out)
        parts = unsorted.view(N_tok, K, H).float()
        return (parts * top_w.unsqueeze(-1)).sum(dim=1)

    def get_eagle3_masks(self, S: int, K_steps: int, device: torch.device) -> List[torch.Tensor]:
        key = (S, K_steps)
        if key in self._mask_cache and self._mask_cache[key][0].device == device:
            return self._mask_cache[key]
        masks: List[torch.Tensor] = []
        rows = torch.arange(S, device=device).unsqueeze(1)
        cols = torch.arange(S, device=device).unsqueeze(0)
        for j in range(K_steps):
            p_eff = (rows - j).clamp(min=0)
            m0 = cols <= p_eff
            if j == 0:
                m = m0
            else:
                blocks = [m0]
                for step_m in range(1, j + 1):
                    target_col = rows - j + step_m
                    blocks.append((cols == target_col) & (rows >= j))
                m = torch.cat(blocks, dim=1)
            masks.append(m.unsqueeze(0).unsqueeze(0))
        self._mask_cache[key] = masks
        return masks

    def rope_cos_sin(self, S: int, device: torch.device, dtype: torch.dtype) -> Tuple[torch.Tensor, torch.Tensor]:
        pos = torch.arange(S, dtype=torch.float32, device=device)
        angles = pos.unsqueeze(1) * self.inv_freq.unsqueeze(0)
        return (
            torch.cos(angles).to(dtype).view(1, 1, S, self.N_ROT // 2),
            torch.sin(angles).to(dtype).view(1, 1, S, self.N_ROT // 2),
        )

    def forward_step(
        self, R_in: torch.Tensor, emb: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
        k_hist: List[torch.Tensor], v_hist: List[torch.Tensor], attn_mask: Optional[torch.Tensor],
        Wg: torch.Tensor, Wu: torch.Tensor, Wd: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, S, HC, H = R_in.shape
        en = rms_norm_weighted(emb.float(), self.p("pre_fc_norm_embedding.weight"), self.EPS)
        e2 = self._lin_proj(en, "fc_embedding.weight").float()

        R_flat = R_in.float().reshape(B, S, HC * H)
        hn = rms_norm_weighted(R_flat, self.p("pre_fc_norm_hidden.weight"), self.EPS).reshape(B, S, HC, H)
        h2 = self._lin_proj(hn, "fc_hidden.weight").float()
        R = h2 + e2.unsqueeze(-2)

        mixed, inj1 = self._gr_read(R, "attn_hyper_connection", has_inject=True)

        qfull = self._lin_proj(mixed, "self_attn.q_proj.weight").view(B, S, self.NH, 2 * self.HD)
        q = qfull[..., :self.HD]
        q_gate = qfull[..., self.HD:]
        k = self._lin_proj(mixed, "self_attn.k_proj.weight").view(B, S, self.NKV, self.HD)
        v = self._lin_proj(mixed, "self_attn.v_proj.weight").view(B, S, self.NKV, self.HD)

        q = rms_norm_weighted(q.float(), self.p("self_attn.q_norm.weight"), self.EPS).to(torch.bfloat16)
        k = rms_norm_weighted(k.float(), self.p("self_attn.k_norm.weight"), self.EPS).to(torch.bfloat16)

        q = apply_partial_rope_neox(q.transpose(1, 2), cos, sin, self.N_ROT)
        k = apply_partial_rope_neox(k.transpose(1, 2), cos, sin, self.N_ROT)
        v = v.transpose(1, 2)

        if len(k_hist) == 0:
            k_all, v_all, use_causal, mask_arg = k, v, True, None
        else:
            k_all = torch.cat(k_hist + [k], dim=2)
            v_all = torch.cat(v_hist + [v], dim=2)
            use_causal, mask_arg = False, attn_mask

        rep = self.NH // self.NKV
        attn = F.scaled_dot_product_attention(
            q, k_all.repeat_interleave(rep, dim=1), v_all.repeat_interleave(rep, dim=1),
            attn_mask=mask_arg, is_causal=use_causal,
        ).transpose(1, 2).contiguous()
        attn_gated = (attn.float() * torch.sigmoid(q_gate.float())).to(torch.bfloat16).reshape(B, S, self.NH * self.HD)
        bo = self._lin_proj(attn_gated, "self_attn.o_proj.weight").float()

        R = self._gr_write(R, bo, inj1)
        mixed2, inj2 = self._gr_read(R, "mlp_hyper_connection", has_inject=True)

        m2_flat = mixed2.reshape(B * S, H)
        router_logits = self._lin_bf16(m2_flat, "mlp.gate.weight").float()
        probs = F.softmax(router_logits, dim=-1)
        kd = max(1, min(self.K_TOP, int(self.active_topk)))
        top_vals, top_ids = torch.topk(probs, kd, dim=-1)
        top_w = top_vals / top_vals.sum(dim=-1, keepdim=True).clamp(min=2.0 ** -14)

        routed_out = self._moe_routed_bucketed(m2_flat, top_ids, top_w, Wg, Wu, Wd)

        sh_g = self._lin_proj(m2_flat, "mlp.shared_expert.gate_proj.weight").float()
        sh_u = self._lin_proj(m2_flat, "mlp.shared_expert.up_proj.weight").float()
        sh_h = (F.silu(sh_g) * sh_u).to(torch.bfloat16)
        sh_d = self._lin_proj(sh_h, "mlp.shared_expert.down_proj.weight").float()
        sh_gate = torch.sigmoid(self._lin_bf16(m2_flat, "mlp.shared_expert_gate.weight").float())
        y = (routed_out + sh_d * sh_gate).reshape(B, S, H)

        R_out = self._gr_write(R, y, inj2)
        sample_h, _ = self._gr_read(R_out, "hyper_connection_mixer", has_inject=False)
        return R_out, sample_h, k, v, router_logits

    def export_strata_rt(
        self,
        out_dir: Path,
        expert_fmt: str = "q4_0",
        draft_vocab: Optional[np.ndarray] = None,
    ) -> None:
        """Export Strata-native rt/ directory: dense.txt + dense.bin (Q8_0, auto-Q4 via --mtp-q4),
        experts.bin (+ experts.txt if native), and optional draft_vocab.bin."""
        out_dir.mkdir(parents=True, exist_ok=True)
        dense_dict = {self._key_to_name[k]: v for k, v in self.dense_params.items()}
        save_strata_dense(out_dir, self.dense_metas, dense_dict, self.passthrough_bytes, quant_proj_as="q8_0")
        with torch.no_grad():
            Wg, Wu, Wd = self.get_merged_experts()
            if expert_fmt == "s2":
                save_experts_s2(out_dir, Wg, Wu, Wd)
            elif expert_fmt in ("q4_0", "q8_0"):
                save_experts_native(out_dir, Wg, Wu, Wd, qtype=expert_fmt)
            else:
                raise ValueError(f"Unknown expert_fmt={expert_fmt}")
        if draft_vocab is not None:
            draft_vocab.astype(np.int32).tofile(str(out_dir / "draft_vocab.bin"))


# =============================================================================
# 3. Harvested R_final Dataset (Native Strata r_all.bf16 OR QTAP shards)
# =============================================================================

@dataclass
class SeqRecordRef:
    shard_idx: int
    offset: int     # row offset for bf16 dump, or byte offset for QTAP
    seq_id: int
    length: int     # number of valid R rows (tokens length >= length + 1)
    flags: int
    tokens: Optional[np.ndarray] = None

    @property
    def dom_id(self) -> int:
        return (self.flags >> 1) & 7


class RFinalTapCorpus:
    def __init__(self, harvest_dir: Path):
        self.harvest_dir = harvest_dir
        self.meta = json.loads((harvest_dir / "meta.json").read_text(encoding="utf-8"))
        self.H = int(self.meta["hidden_size"])
        self.HC = int(self.meta["hc"])
        self.records: List[SeqRecordRef] = []

        bf16_path = harvest_dir / "r_all.bf16"
        seqs_path = harvest_dir / "seqs.json"
        if bf16_path.exists() and seqs_path.exists():
            self.mode = "bf16"
            D = self.HC * self.H
            self.r_mm = np.memmap(str(bf16_path), dtype=np.uint16, mode="r").reshape(-1, self.HC, self.H)
            seqs = json.loads(seqs_path.read_text(encoding="utf-8"))
            for i, rec in enumerate(seqs):
                toks = np.asarray(rec["tokens"], dtype=np.int32)
                row0 = int(rec["row_start"])
                n_rows = int(rec["n_rows"])
                dom_id = int(rec.get("dom_id", 0))
                onp = int(rec.get("on_policy", 1))
                flags = (dom_id << 1) | onp
                if n_rows > 0 and row0 + n_rows <= self.r_mm.shape[0] and len(toks) >= n_rows + 1:
                    self.records.append(SeqRecordRef(0, row0, i, n_rows, flags, toks))
        else:
            self.mode = "qtap"
            manifest = json.loads((harvest_dir / "manifest.json").read_text(encoding="utf-8"))
            self.G = int(self.meta["group_size"])
            self.n_grp = self.H // self.G
            self.shard_mmaps: List[np.memmap] = []
            for si, sh in enumerate(manifest["shards"]):
                p = harvest_dir / sh["file"]
                mm = np.memmap(str(p), dtype=np.uint8, mode="r")
                self.shard_mmaps.append(mm)
                magic, nt, hh, gs = struct.unpack_from("<IIII", mm, 0)
                assert magic == 0x51544150 and nt == self.HC and hh == self.H and gs == self.G
                off = 16
                for _ in range(int(sh["n_seqs"])):
                    seq_id, L, r_nt, r_h, flags = struct.unpack_from("<IIIII", mm, off)
                    assert r_nt == self.HC and r_h == self.H
                    rec_bytes = 20 + L * 4 + L * self.HC * self.H + L * self.HC * self.n_grp * 2
                    self.records.append(SeqRecordRef(si, off, int(seq_id), int(L), int(flags)))
                    off += rec_bytes

    def read_window(self, rec: SeqRecordRef, start: int, win_len: int) -> Tuple[np.ndarray, torch.Tensor]:
        if self.mode == "bf16":
            # rec.tokens has length >= rec.length + 1; win_len R rows correspond to positions [start..start+win_len-1]
            # and toks[start..start+win_len] has win_len+1 tokens (toks[p] is input, toks[p+1] is next token).
            # Return toks of shape [win_len+1] (slice [:win_len] or [1:S+1]/[2:S+2] works identically!)
            toks = rec.tokens[start : start + win_len + 1].copy()
            r_u16 = np.array(self.r_mm[rec.offset + start : rec.offset + start + win_len], copy=True)
            R_bf16 = torch.from_numpy(r_u16).view(torch.bfloat16)
            return toks, R_bf16
        mm = self.shard_mmaps[rec.shard_idx]
        L = rec.length
        tok_off = rec.offset + 20
        q_off = tok_off + L * 4
        s_off = q_off + L * self.HC * self.H
        toks = np.frombuffer(mm, dtype=np.int32, count=win_len, offset=tok_off + start * 4).copy()
        q = np.frombuffer(mm, dtype=np.int8, count=win_len * self.HC * self.H, offset=q_off + start * self.HC * self.H).reshape(win_len, self.HC, self.n_grp, self.G)
        s = np.frombuffer(mm, dtype=np.float16, count=win_len * self.HC * self.n_grp, offset=s_off + start * self.HC * self.n_grp * 2).reshape(win_len, self.HC, self.n_grp, 1)
        R = torch.from_numpy((q.astype(np.float16) * s).reshape(win_len, self.HC, self.H)).to(torch.bfloat16)
        return toks, R


# =============================================================================
# 4. Fast 32K d2t Teacher Distillation Loss & Exact Full-248K Evaluation
# =============================================================================

@torch.no_grad()
def compute_teacher_32k_targets(
    R_final: torch.Tensor,
    output_hc: FrozenOutputHC,
    lm_head_32k: torch.Tensor,
    lm_head_full: Optional[torch.Tensor],
    t2d: torch.Tensor,
    top_k: int = 64,
    chunk_tok: int = 256,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute teacher top-K distribution over the 32K draft vocab (7.6x faster than 248K!).
    If lm_head_full is provided, exact 248K greedy token is also computed so OOV tokens are masked cleanly."""
    B, W, HC, H = R_final.shape
    S = W - 2
    h_t = output_hc(R_final[:, 1 : S + 1])
    h_flat = h_t.reshape(B * S, H)
    N = h_flat.shape[0]
    dev = h_flat.device
    top_ids = torch.empty((N, top_k), dtype=torch.int32, device=dev)
    top_probs = torch.empty((N, top_k), dtype=torch.float32, device=dev)
    hard_d = torch.empty((N,), dtype=torch.int64, device=dev)
    in_vocab = torch.ones((N,), dtype=torch.float32, device=dev)

    for i0 in range(0, N, chunk_tok):
        i1 = min(N, i0 + chunk_tok)
        logits_d = F.linear(h_flat[i0:i1], lm_head_32k).float()
        vals, idx = torch.topk(logits_d, top_k, dim=-1)
        lse = torch.logsumexp(logits_d, dim=-1, keepdim=True)
        probs = torch.exp(vals - lse)
        probs = probs / probs.sum(dim=-1, keepdim=True).clamp(min=1e-8)
        top_ids[i0:i1] = idx.to(torch.int32)
        top_probs[i0:i1] = probs
        if lm_head_full is not None:
            g_full = F.linear(h_flat[i0:i1], lm_head_full).argmax(dim=-1)
            mapped = t2d[g_full]
            ok = mapped >= 0
            in_vocab[i0:i1] = ok.float()
            hard_d[i0:i1] = torch.where(ok, mapped.long(), idx[:, 0].long())
        else:
            hard_d[i0:i1] = idx[:, 0]

    return (
        top_ids.view(B, S, top_k),
        top_probs.view(B, S, top_k),
        hard_d.view(B, S),
        in_vocab.view(B, S),
    )


def _chunk_kl_ce_fn(
    h_chunk: torch.Tensor,
    lm_head: torch.Tensor,
    t_ids: torch.Tensor,
    t_probs: torch.Tensor,
    t_hard: torch.Tensor,
    valid_mask: torch.Tensor,
    hard_weight: float,
) -> torch.Tensor:
    logits = F.linear(h_chunk.to(torch.bfloat16), lm_head).float()
    log_z = torch.logsumexp(logits, dim=-1, keepdim=True)
    sel_logits = logits.gather(-1, t_ids.long())
    kl_loss = -(t_probs * (sel_logits - log_z)).sum(dim=-1)
    hard_logit = logits.gather(-1, t_hard.long().unsqueeze(-1)).squeeze(-1)
    ce_loss = -(hard_logit - log_z.squeeze(-1))
    per_tok = (1.0 - hard_weight) * kl_loss + hard_weight * ce_loss
    return (per_tok * valid_mask).sum()


def vocab_distill_loss(
    sample_h: torch.Tensor,
    lm_head_d: torch.Tensor,
    t_ids: torch.Tensor,
    t_probs: torch.Tensor,
    t_hard: torch.Tensor,
    valid_mask: torch.Tensor,
    hard_weight: float = 0.25,
    chunk_tok: int = 256,
) -> torch.Tensor:
    B, S, H = sample_h.shape
    N = B * S
    hf = sample_h.reshape(N, H)
    idf = t_ids.reshape(N, -1)
    pf = t_probs.reshape(N, -1)
    hdf = t_hard.reshape(N)
    mf = valid_mask.reshape(N)
    denom = mf.sum().clamp(min=1.0)
    total = sample_h.new_zeros((), dtype=torch.float32)
    for i0 in range(0, N, chunk_tok):
        i1 = min(N, i0 + chunk_tok)
        if mf[i0:i1].sum().item() == 0.0:
            continue
        c_loss = checkpoint(
            _chunk_kl_ce_fn,
            hf[i0:i1], lm_head_d, idf[i0:i1], pf[i0:i1], hdf[i0:i1], mf[i0:i1],
            hard_weight, use_reentrant=False,
        )
        total = total + c_loss
    return total / denom


DOM_NAMES = {0: "en", 1: "zh", 2: "code", 3: "math", 4: "json"}


@torch.no_grad()
def evaluate_multistep_exact(
    model: Qwen4NativeMtpL4,
    output_hc: FrozenOutputHC,
    embed_w: torch.Tensor,
    lm_head_full: torch.Tensor,
    lm_head_32k: torch.Tensor,
    d2t: torch.Tensor,
    corpus: RFinalTapCorpus,
    eval_recs: List[SeqRecordRef],
    K_eval: int = 8,
    seq_len: int = 256,
    eval_topk: int = 8,
    eval_qat: str = "none",
    use_32k_draft: bool = True,
    device: torch.device = torch.device("cuda"),
) -> dict:
    """Evaluates multi-step chain acceptance (tau2, tau4, tau6, tau8) against EXACT FULL-248K teacher greedy."""
    model.eval()
    prev_k, prev_q = model.active_topk, model.qat_mode
    model.active_topk = eval_topk
    model.qat_mode = eval_qat
    Wg, Wu, Wd = model.get_merged_experts()

    dom_stats: Dict[str, dict] = {}
    def get_bucket(name: str) -> dict:
        if name not in dom_stats:
            dom_stats[name] = {"hit": np.zeros(K_eval, dtype=np.float64), "cnt": np.zeros(K_eval, dtype=np.float64), "teacher_match": 0, "teacher_tot": 0}
        return dom_stats[name]

    S = seq_len - 2
    masks = model.get_eagle3_masks(S, K_eval, device)
    cos, sin = model.rope_cos_sin(S, device, torch.bfloat16)

    for rec in eval_recs:
        if rec.length < seq_len:
            continue
        start = max(0, rec.length - seq_len)
        toks_np, R_t = corpus.read_window(rec, start, seq_len)
        toks = torch.from_numpy(toks_np).to(device).unsqueeze(0)
        R_final = R_t.to(device=device, dtype=torch.bfloat16).unsqueeze(0)
        dom = DOM_NAMES.get(rec.dom_id, "en")

        # EXACT 248K teacher greedy token
        h_t = output_hc(R_final[:, 1 : S + 1])[0]
        t_greedy = torch.empty((S,), dtype=torch.int64, device=device)
        for i0 in range(0, S, 256):
            i1 = min(S, i0 + 256)
            t_greedy[i0:i1] = F.linear(h_t[i0:i1], lm_head_full).argmax(dim=-1)

        x_next = toks[0, 2 : S + 2].long()
        t_match = int((t_greedy == x_next).sum().item())
        for bname in ("all", dom):
            bk = get_bucket(bname)
            bk["teacher_match"] += t_match
            bk["teacher_tot"] += S

        emb_0 = F.embedding(toks[:, 1 : S + 1].long(), embed_w)
        R_cur = R_final[:, :S]
        k_hist: List[torch.Tensor] = []
        v_hist: List[torch.Tensor] = []

        step_preds: List[torch.Tensor] = []
        head_use = lm_head_32k if use_32k_draft else lm_head_full
        for j in range(K_eval):
            R_out, sample_h, kc, vc, _ = model.forward_step(
                R_cur, emb_0, cos, sin, k_hist, v_hist, masks[j], Wg, Wu, Wd
            )
            k_hist.append(kc)
            v_hist.append(vc)
            pred = torch.empty((S,), dtype=torch.int64, device=device)
            hf = sample_h[0]
            for i0 in range(0, S, 256):
                i1 = min(S, i0 + 256)
                idx = F.linear(hf[i0:i1], head_use).argmax(dim=-1)
                pred[i0:i1] = d2t[idx] if use_32k_draft else idx
            step_preds.append(pred)
            R_cur = torch.cat([torch.zeros_like(R_out[:, :1]), R_out[:, :-1]], dim=1)

        n_anchors = S - K_eval
        alive = torch.ones((n_anchors,), dtype=torch.bool, device=device)
        for j in range(K_eval):
            p_pred = step_preds[j][j : j + n_anchors]
            p_tgt = t_greedy[j : j + n_anchors]
            alive = alive & (p_pred == p_tgt)
            hit_j = float(alive.sum().item())
            for bname in ("all", dom):
                bk = get_bucket(bname)
                bk["hit"][j] += hit_j
                bk["cnt"][j] += float(n_anchors)

    out: dict = {}
    for bname, bk in dom_stats.items():
        if bk["cnt"][0] == 0:
            continue
        cc = bk["hit"] / np.maximum(bk["cnt"], 1.0)
        out[bname] = {
            "tau2": round(1.0 + float(cc[:2].sum()), 4),
            "tau4": round(1.0 + float(cc[:4].sum()), 4),
            "tau6": round(1.0 + float(cc[:6].sum()), 4),
            "tau8": round(1.0 + float(cc[:8].sum()), 4),
            "acc_chain": [round(float(x), 4) for x in cc.tolist()],
            "teacher_seq_match": round(bk["teacher_match"] / max(bk["teacher_tot"], 1), 4),
        }
    model.active_topk = prev_k
    model.qat_mode = prev_q
    model.train()
    return out


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--harvest-dir", type=Path, required=True)
    ap.add_argument("--mtp-init-dir", type=Path, required=True)
    ap.add_argument("--draft-vocab", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--k-steps", type=int, default=8)
    ap.add_argument("--seq-len", type=int, default=256)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lora-rank", type=int, default=64)
    ap.add_argument("--lr-dense", type=float, default=1.2e-4)
    ap.add_argument("--lr-lora", type=float, default=3.0e-4)
    ap.add_argument("--l2-anchor", type=float, default=5.0e-3)
    ap.add_argument("--router-anchor", type=float, default=0.01)
    ap.add_argument("--hard-weight", type=float, default=0.25)
    ap.add_argument("--step-decay", type=float, default=0.86)
    ap.add_argument("--train-topk", type=int, default=6)
    ap.add_argument("--dual-topk", action="store_true")
    ap.add_argument("--qat-q4-frac", type=float, default=0.60)
    ap.add_argument("--ema-decay", type=float, default=0.994)
    ap.add_argument("--max-train-minutes", type=float, default=45.0)
    ap.add_argument("--eval-every-minutes", type=float, default=10.0)
    ap.add_argument("--eval-seqs", type=int, default=40)
    ap.add_argument("--expert-fmt", type=str, default="q4_0", choices=["q4_0", "q8_0", "s2"])
    ap.add_argument("--export-wise-alphas", type=str, default="0.50,0.70,0.85")
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    t0 = time.time()
    meta = json.loads((args.harvest_dir / "meta.json").read_text(encoding="utf-8"))
    V = int(meta["n_vocab"])
    H = int(meta["hidden_size"])
    HC = int(meta["hc"])
    HC_LR = int(meta["hc_lr"])
    NE = int(meta["n_expert"])
    FF = int(meta["moe_ff"])

    embed_w = torch.from_numpy(np.fromfile(str(args.harvest_dir / "embed_tokens.bf16"), dtype=np.uint16).reshape(V, H)).view(torch.bfloat16).to(device)
    lm_head_full = torch.from_numpy(np.fromfile(str(args.harvest_dir / "lm_head.bf16"), dtype=np.uint16).reshape(V, H)).view(torch.bfloat16).to(device)
    d2t_np = np.fromfile(str(args.draft_vocab), dtype=np.int32)
    d2t = torch.from_numpy(d2t_np.copy()).long().to(device)
    t2d = torch.full((V,), -1, dtype=torch.int32, device=device)
    t2d[d2t] = torch.arange(len(d2t_np), dtype=torch.int32, device=device)
    lm_head_32k = lm_head_full.index_select(0, d2t).contiguous()
    output_hc = FrozenOutputHC(args.harvest_dir / "output_hc", hc=HC, H=H, hc_lr=HC_LR, eps=float(meta.get("rms_norm_eps", 1e-6)), device=device)

    dense_metas, dense_tensors, passthrough = load_strata_dense(args.mtp_init_dir / "dense.txt", args.mtp_init_dir / "dense.bin", device)
    W_gate_base, W_up_base, W_down_base = load_experts_q8(args.mtp_init_dir / "experts.bin", NE, H, FF, device)
    print(f"[LLR-MTP-32K] Loaded init ({len(dense_tensors)} dense, {NE} Q8 experts, d2t={len(d2t_np)}) in {time.time()-t0:.1f}s | VRAM={torch.cuda.memory_allocated()/1e9:.2f} GB", flush=True)

    model = Qwen4NativeMtpL4(
        dense_metas, dense_tensors, passthrough, W_gate_base, W_up_base, W_down_base, meta,
        lora_rank=args.lora_rank, lora_alpha=float(args.lora_rank),
    ).to(device)

    corpus = RFinalTapCorpus(args.harvest_dir)
    by_dom: Dict[int, List[SeqRecordRef]] = {d: [] for d in range(5)}
    for r in corpus.records:
        if r.length >= args.seq_len:
            by_dom.setdefault(r.dom_id, []).append(r)

    rng = random.Random(args.seed)
    eval_recs: List[SeqRecordRef] = []
    train_by_dom: Dict[int, List[SeqRecordRef]] = {}
    active_doms = [d for d, lst in sorted(by_dom.items()) if len(lst) > 0]
    per_dom_eval = max(4, args.eval_seqs // max(1, len(active_doms)))
    for d in active_doms:
        lst = list(by_dom[d])
        rng.shuffle(lst)
        take = min(per_dom_eval, max(1 if len(lst) >= 5 else 0, len(lst) // 10))
        eval_recs.extend(lst[:take])
        train_by_dom[d] = lst[take:] if len(lst) > take else lst
    train_all = [r for lst in train_by_dom.values() for r in lst]
    print(f"[LLR-MTP-32K] Split: train={len(train_all)} eval={len(eval_recs)} doms={[len(by_dom.get(i, [])) for i in range(5)]}", flush=True)

    ev0_full248 = evaluate_multistep_exact(model, output_hc, embed_w, lm_head_full, lm_head_32k, d2t, corpus, eval_recs, K_eval=8, seq_len=args.seq_len, eval_topk=model.K_TOP, eval_qat="none", use_32k_draft=False, device=device)
    ev0_32k_q4 = evaluate_multistep_exact(model, output_hc, embed_w, lm_head_full, lm_head_32k, d2t, corpus, eval_recs, K_eval=8, seq_len=args.seq_len, eval_topk=args.train_topk, eval_qat="q4", use_32k_draft=True, device=device)
    print(f"[LLR-MTP-32K] STEP-0 (248K/Q8/k8): {json.dumps(ev0_full248)}", flush=True)
    print(f"[LLR-MTP-32K] STEP-0 (32K/Q4/k{args.train_topk}): {json.dumps(ev0_32k_q4)}", flush=True)

    dense_p, router_p = [], []
    for k, p in model.dense_params.items():
        (router_p if model._key_to_name[k] == "mlp.gate.weight" else dense_p).append(p)
    lora_p = [p for n, p in model.named_parameters() if n.startswith("lora_")]
    opt = torch.optim.AdamW([
        {"params": dense_p, "lr": args.lr_dense, "weight_decay": 0.0},
        {"params": router_p, "lr": args.lr_dense * 0.35, "weight_decay": 0.0},
        {"params": lora_p, "lr": args.lr_lora, "weight_decay": 0.0},
    ], betas=(0.9, 0.95), eps=1e-8)

    ema_params = {n: p.detach().clone() for n, p in model.named_parameters()}
    best_ema = {n: p.detach().clone() for n, p in model.named_parameters()}

    def score_eval(ev: dict) -> float:
        vals = [ev[d]["tau6"] for d in ("en", "zh", "code", "math", "json") if d in ev]
        bal = float(np.mean(vals)) if vals else ev.get("all", {}).get("tau6", 0.0)
        return 0.45 * bal + 0.35 * ev.get("all", {}).get("tau6", 0.0) + 0.20 * ev.get("all", {}).get("tau4", 0.0)

    best_score = score_eval(ev0_32k_q4)
    best_eval = ev0_32k_q4

    S = args.seq_len - 2
    K_steps = args.k_steps
    masks = model.get_eagle3_masks(S, K_steps, device)
    cos, sin = model.rope_cos_sin(S, device, torch.bfloat16)
    sw = [args.step_decay ** j for j in range(K_steps)]
    sw_sum = sum(sw)
    step_weights = [w / sw_sum for w in sw]

    def sample_batch() -> Tuple[torch.Tensor, torch.Tensor]:
        tb, rb = [], []
        for _ in range(args.batch_size):
            pool = train_by_dom[active_doms[rng.randrange(len(active_doms))]] if (rng.random() < 0.80 and active_doms) else train_all
            rec = pool[rng.randrange(len(pool))]
            max_st = max(0, rec.length - args.seq_len)
            st = rng.randint(0, max_st) if max_st > 0 else 0
            t_np, r_t = corpus.read_window(rec, st, args.seq_len)
            tb.append(t_np)
            rb.append(r_t)
        return (
            torch.from_numpy(np.stack(tb, axis=0)).to(device, non_blocking=True),
            torch.stack(rb, dim=0).to(device=device, dtype=torch.bfloat16, non_blocking=True),
        )

    def swap_shadow(shadow: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        saved = {}
        with torch.no_grad():
            for n, p in model.named_parameters():
                saved[n] = p.detach().clone()
                p.copy_(shadow[n])
        return saved

    history = {
        "meta": meta, "d2t_size": int(len(d2t_np)),
        "step0_248k_q8_k8": ev0_full248, "step0_32k_q4_kd": ev0_32k_q4,
        "evals": [], "train_logs": [],
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    max_sec = args.max_train_minutes * 60.0
    qat_start = max_sec * float(args.qat_q4_frac)
    last_eval = t_start
    opt_step = 0
    r_loss, r_anc, r_n = 0.0, 0.0, 0
    qat_entered = False

    def _step_fn(r_in, emb_in, mask_in, wg, wu, wd, *hist_t):
        nh = len(hist_t) // 2
        return model.forward_step(r_in, emb_in, cos, sin, list(hist_t[:nh]), list(hist_t[nh:]), mask_in, wg, wu, wd)

    model.train()
    while (time.time() - t_start) < max_sec:
        elapsed = time.time() - t_start
        frac = min(1.0, elapsed / max(max_sec, 1.0))
        if elapsed >= qat_start and not qat_entered:
            qat_entered = True
            print(f"[LLR-MTP-32K] >>> Activating Q4_0 STE QAT + LDCA Top-{args.train_topk} at {elapsed/60:.1f}m (step {opt_step})", flush=True)

        mult = max(0.05, frac / 0.03) if frac < 0.03 else (0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * (frac - 0.03) / 0.97)))
        opt.param_groups[0]["lr"] = args.lr_dense * mult
        opt.param_groups[1]["lr"] = args.lr_dense * 0.35 * mult
        opt.param_groups[2]["lr"] = args.lr_lora * mult

        if qat_entered:
            model.qat_mode = "q4" if (rng.random() < 0.75) else "q8"
            model.active_topk = args.train_topk if (not args.dual_topk or rng.random() < 0.70) else model.K_TOP
        else:
            model.qat_mode = "none"
            model.active_topk = args.train_topk if (not args.dual_topk or rng.random() < 0.55) else model.K_TOP

        opt.zero_grad(set_to_none=True)
        sl, sa = 0.0, 0.0
        for _ in range(args.grad_accum):
            toks, R_final = sample_batch()
            t_ids, t_probs, t_hard, in_vocab = compute_teacher_32k_targets(
                R_final, output_hc, lm_head_32k, lm_head_full, t2d, top_k=64,
            )
            emb_0 = F.embedding(toks[:, 1 : S + 1].long(), embed_w)
            Wg, Wu, Wd = model.get_merged_experts()
            R_cur = R_final[:, :S]
            k_hist, v_hist = [], []
            mloss = R_cur.new_zeros((), dtype=torch.float32)

            for j in range(K_steps):
                R_out, sample_h, kc, vc, _ = checkpoint(_step_fn, R_cur, emb_0, masks[j], Wg, Wu, Wd, *(k_hist + v_hist), use_reentrant=False)
                k_hist.append(kc)
                v_hist.append(vc)
                vmask = in_vocab.clone()
                if j > 0:
                    vmask[:, :j] = 0.0
                mloss = mloss + step_weights[j] * vocab_distill_loss(
                    sample_h, lm_head_32k, t_ids, t_probs, t_hard, vmask, hard_weight=args.hard_weight,
                )
                R_cur = torch.cat([torch.zeros_like(R_out[:, :1]), R_out[:, :-1]], dim=1)

            anc = model.l2_anchor_loss()
            if args.l2_anchor > 0.0:
                mloss = mloss + float(args.l2_anchor) * anc
            if args.router_anchor > 0.0:
                mloss = mloss + float(args.router_anchor) * F.mse_loss(model.p("mlp.gate.weight"), model.router_init.float())
            (mloss / float(args.grad_accum)).backward()
            sl += float(mloss.detach().item()) / float(args.grad_accum)
            sa += float(anc.detach().item()) / float(args.grad_accum)

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        opt_step += 1
        ed = min(args.ema_decay, (1.0 + opt_step) / (10.0 + opt_step))
        with torch.no_grad():
            for n, p in model.named_parameters():
                ema_params[n].mul_(ed).add_(p.detach(), alpha=1.0 - ed)
        r_loss += sl
        r_anc += sa
        r_n += 1

        if opt_step % 20 == 0 or opt_step == 1:
            print(f"[LLR-MTP-32K] step={opt_step:4d} qat={model.qat_mode:4s} k={model.active_topk} loss={r_loss/r_n:.4f} anc={r_anc/r_n:.2e} lr={opt.param_groups[0]['lr']:.2e} {elapsed/60:.1f}/{args.max_train_minutes:.0f}m", flush=True)
            history["train_logs"].append({"step": opt_step, "min": round(elapsed/60, 2), "loss": round(r_loss/r_n, 4)})
            r_loss = r_anc = 0.0
            r_n = 0

        if (time.time() - last_eval) >= args.eval_every_minutes * 60.0:
            last_eval = time.time()
            saved = swap_shadow(ema_params)
            ev = evaluate_multistep_exact(model, output_hc, embed_w, lm_head_full, lm_head_32k, d2t, corpus, eval_recs, K_eval=8, seq_len=args.seq_len, eval_topk=args.train_topk, eval_qat="q4", use_32k_draft=True, device=device)
            sc = score_eval(ev)
            is_best = sc > best_score
            if is_best:
                best_score, best_eval = sc, ev
                best_ema = {n: t.clone() for n, t in ema_params.items()}
                model.export_strata_rt(args.out_dir, expert_fmt=args.expert_fmt, draft_vocab=d2t_np)
            swap_shadow(saved)
            history["evals"].append({"step": opt_step, "min": round(elapsed/60, 2), "score": round(sc, 4), "best": is_best, "eval": ev})
            (args.out_dir / "train_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
            print(f"[LLR-MTP-32K] EVAL step={opt_step} score={sc:.4f} {'*BEST*' if is_best else ''} all={ev.get('all')}", flush=True)

    # Final eval + export (alpha=1.0 + WiSE-FT blends)
    swap_shadow(ema_params)
    ev_fin = evaluate_multistep_exact(model, output_hc, embed_w, lm_head_full, lm_head_32k, d2t, corpus, eval_recs, K_eval=8, seq_len=args.seq_len, eval_topk=args.train_topk, eval_qat="q4", use_32k_draft=True, device=device)
    if score_eval(ev_fin) >= best_score:
        best_score, best_eval = score_eval(ev_fin), ev_fin
        best_ema = {n: t.clone() for n, t in ema_params.items()}
    swap_shadow(best_ema)
    ev_best_k8 = evaluate_multistep_exact(model, output_hc, embed_w, lm_head_full, lm_head_32k, d2t, corpus, eval_recs, K_eval=8, seq_len=args.seq_len, eval_topk=model.K_TOP, eval_qat="q4", use_32k_draft=True, device=device)
    print(f"[LLR-MTP-32K] FINAL BEST (32K/Q4/k{args.train_topk}): {json.dumps(best_eval)}", flush=True)
    print(f"[LLR-MTP-32K] FINAL BEST (32K/Q4/k8): {json.dumps(ev_best_k8)}", flush=True)
    model.export_strata_rt(args.out_dir, expert_fmt=args.expert_fmt, draft_vocab=d2t_np)

    wise_root = args.out_dir.parent / "wise_ft_qwen4"
    for a_s in args.export_wise_alphas.split(","):
        a_s = a_s.strip()
        if not a_s:
            continue
        alpha = float(a_s)
        if not (0.0 < alpha < 1.0):
            continue
        wdir = wise_root / f"wise_a{int(round(alpha * 100)):02d}"
        with torch.no_grad():
            for key, param in model.dense_params.items():
                param.copy_(model.dense_init_map[key].float() * (1.0 - alpha) + best_ema[f"dense_params.{key}"].float() * alpha)
            if model.lora_rank > 0:
                model.lora_A_gu.copy_(best_ema["lora_A_gu"])
                model.lora_A_down.copy_(best_ema["lora_A_down"])
                model.lora_B_gate.copy_(best_ema["lora_B_gate"] * alpha)
                model.lora_B_up.copy_(best_ema["lora_B_up"] * alpha)
                model.lora_B_down.copy_(best_ema["lora_B_down"] * alpha)
        model.export_strata_rt(wdir, expert_fmt=args.expert_fmt, draft_vocab=d2t_np)
        print(f"[LLR-MTP-32K] Exported WiSE-FT alpha={alpha:.2f} -> {wdir}", flush=True)

    history["final_best_kd"] = best_eval
    history["final_best_k8"] = ev_best_k8
    history["total_steps"] = opt_step
    (args.out_dir / "train_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(f"[LLR-MTP-32K] DONE! steps={opt_step}, best_score={best_score:.4f}", flush=True)


if __name__ == "__main__":
    main()
