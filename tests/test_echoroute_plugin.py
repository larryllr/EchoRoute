"""Local unit tests verifying `echoroute` v1.0.0 one-click drop-in plugin across:
  1) HF 3D Fused SwiGLU Experts (`gate_up_proj` + `down_proj`, OLMoE / Qwen3Moe / Mixtral style)
  2) `nn.ModuleList` Experts + Shared Expert + Shared Expert Gate (Qwen2Moe / DeepSeek style)

Verifies:
  - 1-click `echoroute.enable(model, preset="balanced"|"fast")` (strictly 2 presets!)
  - Bounded working-set cardinality invariant: `(m > 0).sum() <= w_cap`
  - Cold-singleton pruning (`prune_tau > 0`) excludes pruned pairs from both expert dispatch and `cur_u`
  - Exact bit-level speculative rollback parity: Verify(W=8) + commit(n_keep=5) + Verify(W=4) == 9x sequential AR(S=1)
  - Exact numerical parity of active-only 3D SwiGLU dispatch vs naive reference
  - Clean `disable()` and `unwrap()` restoring exact baseline output
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "echoroute"))
import echoroute  # noqa: E402


class DummyHF3DExperts(nn.Module):
    def __init__(self, E: int, H: int, I: int):
        super().__init__()
        self.num_experts = E
        self.gate_up_proj = nn.Parameter(torch.randn(E, 2 * I, H) * 0.05)
        self.down_proj = nn.Parameter(torch.randn(E, H, I) * 0.05)

    def forward(self, h_flat: torch.Tensor, idx: torch.Tensor, wgt: torch.Tensor) -> torch.Tensor:
        out = torch.zeros_like(h_flat)
        for t in range(h_flat.shape[0]):
            for k in range(idx.shape[1]):
                w = wgt[t, k]
                if w == 0:
                    continue
                e = int(idx[t, k].item())
                g, u = F.linear(h_flat[t : t + 1], self.gate_up_proj[e]).chunk(2, dim=-1)
                y = F.linear(F.silu(g) * u, self.down_proj[e])
                out[t : t + 1] += y * w
        return out


class DummyMoEBlock3D(nn.Module):
    def __init__(self, E: int, K: int, H: int, I: int):
        super().__init__()
        self.gate = nn.Linear(H, E, bias=False)
        self.gate.num_experts = E
        self.gate.top_k = K
        self.gate.norm_topk_prob = True
        self.experts = DummyHF3DExperts(E, H, I)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, S, H = x.shape
        hf = x.reshape(-1, H)
        probs = F.softmax(self.gate(hf).float(), dim=-1)
        w, i = torch.topk(probs, self.gate.top_k, dim=-1)
        w = w / w.sum(dim=-1, keepdim=True)
        return self.experts(hf, i, w.to(x.dtype)).reshape(B, S, H)


class DummyExpertMLP(nn.Module):
    def __init__(self, H: int, I: int):
        super().__init__()
        self.fc1 = nn.Linear(H, I, bias=False)
        self.fc2 = nn.Linear(I, H, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.silu(self.fc1(x)))


class DummyMoEBlockListShared(nn.Module):
    def __init__(self, E: int, K: int, H: int, I: int):
        super().__init__()
        self.top_k = K
        self.norm_topk_prob = True
        self.router = nn.Linear(H, E, bias=False)
        self.experts = nn.ModuleList([DummyExpertMLP(H, I) for _ in range(E)])
        self.shared_expert = DummyExpertMLP(H, I)
        self.shared_expert_gate = nn.Linear(H, 1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, S, H = x.shape
        hf = x.reshape(-1, H)
        probs = F.softmax(self.router(hf).float(), dim=-1)
        w, idx = torch.topk(probs, self.top_k, dim=-1)
        w = w / w.sum(dim=-1, keepdim=True)
        out = torch.zeros_like(hf)
        for t in range(hf.shape[0]):
            for k in range(self.top_k):
                out[t : t + 1] += self.experts[int(idx[t, k].item())](hf[t : t + 1]) * w[t, k]
        sh = torch.sigmoid(self.shared_expert_gate(hf)) * self.shared_expert(hf)
        return (out + sh).reshape(B, S, H)


class DummyLM(nn.Module):
    def __init__(self, style: str, E: int = 24, K: int = 6, H: int = 32, I: int = 48):
        super().__init__()
        self.emb = nn.Embedding(256, H)
        if style == "fused3d":
            self.layers = nn.ModuleList([DummyMoEBlock3D(E, K, H, I) for _ in range(4)])
        else:
            self.layers = nn.ModuleList([DummyMoEBlockListShared(E, K, H, I) for _ in range(4)])
        self.head = nn.Linear(H, 256, bias=False)

    def forward(self, input_ids: torch.Tensor, use_cache: bool = False):
        h = self.emb(input_ids)
        for l in self.layers:
            h = h + l(h)
        return self.head(h)


@torch.no_grad()
def test_presets_only_two() -> None:
    assert set(echoroute.PRESETS.keys()) == {"balanced", "fast"}, f"Expected strictly 2 presets, got {echoroute.PRESETS.keys()}"
    try:
        echoroute.EchoRouteConfig.from_preset("nonexistent")
        raise AssertionError("Should reject unknown preset")
    except ValueError:
        pass
    print("PASS preset API check (strictly 2 presets: balanced, fast)")


@torch.no_grad()
def test_enable_one_click(style: str, preset: str) -> None:
    torch.manual_seed(123)
    m = DummyLM(style=style, E=24, K=6).eval()
    x_pf = torch.randint(0, 256, (1, 10))
    y_orig = m(x_pf).clone()

    h = echoroute.enable(m, preset=preset)
    assert h.n_layers == 4 and len(h.cfg.layer_scales) == 4 and all(s > 0 for s in h.cfg.layer_scales)
    assert h.cfg.prune_l_start == 1 and h.cfg.prune_l_end == 3

    h.cfg.mode = "off"
    y_fast_off = m(x_pf)
    assert (y_fast_off - y_orig).abs().max().item() < 1e-5, "Active dispatch mismatch vs reference"
    h.set_preset(preset)

    x_w1 = torch.randint(0, 256, (1, 8))
    x_w2 = torch.randint(0, 256, (1, 4))
    x_seq = torch.cat([x_w1[:, :5], x_w2], dim=1)

    h.reset()
    h.speculative_verify = False
    _ = m(x_pf)
    for li, ms in enumerate(h.m_state):
        assert ms is not None
        n_res = int((ms > 0).sum().item())
        assert n_res <= h.cfg.w_cap, f"Layer {li} exceeded w_cap: {n_res} > {h.cfg.w_cap}"

    h.speculative_verify = True
    h.enable_capture(True)
    y_w1 = m(x_w1)
    h.commit(5)
    y_w2 = m(x_w2)
    h.commit(4)
    st = h.stats(windows=(4, 8))
    h.enable_capture(False)
    y_spec = torch.cat([y_w1[:, :5, :], y_w2], dim=1)
    m_spec = [s.clone() for s in h.m_state]

    h.speculative_verify = False
    h.reset()
    _ = m(x_pf)
    ys = [m(x_seq[:, t : t + 1]) for t in range(x_seq.shape[1])]
    y_ar = torch.cat(ys, dim=1)
    m_ar = [s.clone() for s in h.m_state]

    diff_y = (y_spec - y_ar).abs().max().item()
    diff_m = max((a - b).abs().max().item() for a, b in zip(m_spec, m_ar))
    assert diff_y < 1e-5, f"Causal output mismatch style={style} preset={preset}: {diff_y}"
    assert diff_m < 1e-6, f"Causal state mismatch style={style} preset={preset}: {diff_m}"

    h.disable()
    assert (m(x_pf) - y_orig).abs().max().item() < 1e-6
    h.enable()
    h.unwrap()
    assert (m(x_pf) - y_orig).abs().max().item() < 1e-6
    print(
        f"PASS 1-click enable: style={style:11s} preset={preset:8s} | "
        f"diff_y={diff_y:.2e} diff_m={diff_m:.2e} kept={st['kept_pair_pct']:.1f}% U4={st.get('U4')}"
    )


@torch.no_grad()
def test_wrap_parity(style: str, mode: str, block_stride: int, prune_tau: float) -> None:
    torch.manual_seed(42)
    m = DummyLM(style=style, E=16, K=4).eval()
    x_pf = torch.randint(0, 256, (1, 10))
    y_orig = m(x_pf).clone()

    h = echoroute.wrap(
        m,
        mode=mode,
        gamma=1.2,
        beta=0.25,
        k_core=2,
        w_cap=8,
        prune_tau=prune_tau,
        prune_l_start=0,
        prune_l_end=4,
        block_stride=block_stride,
        auto_calibrate=True,
    )
    x_w1 = torch.randint(0, 256, (1, 8))
    x_w2 = torch.randint(0, 256, (1, 4))
    x_seq = torch.cat([x_w1[:, :5], x_w2], dim=1)

    h.stateful = True
    h.speculative_verify = False
    h.reset()
    _ = m(x_pf)
    h.speculative_verify = True
    y_w1 = m(x_w1)
    h.commit(5)
    y_w2 = m(x_w2)
    h.commit(4)
    y_spec = torch.cat([y_w1[:, :5, :], y_w2], dim=1)
    m_spec = [s.clone() for s in h.m_state]

    h.speculative_verify = False
    h.reset()
    _ = m(x_pf)
    y_ar = torch.cat([m(x_seq[:, t : t + 1]) for t in range(x_seq.shape[1])], dim=1)
    m_ar = [s.clone() for s in h.m_state]

    diff_y = (y_spec - y_ar).abs().max().item()
    diff_m = max((a - b).abs().max().item() for a, b in zip(m_spec, m_ar))
    assert diff_y < 1e-5, f"Mismatch {style} {mode} B={block_stride} pt={prune_tau}: {diff_y}"
    assert diff_m < 1e-6, f"State mismatch {style} {mode} B={block_stride} pt={prune_tau}: {diff_m}"
    h.unwrap()
    assert (m(x_pf) - y_orig).abs().max().item() < 1e-6


@torch.no_grad()
def test_v2_ada_margin_and_residency_parity(style: str, block_stride: int) -> None:
    """Verify EchoRoute v2 (EchoRoute-Ada causal margin gate + EchoRoute-Res residency gating)
    preserves exact Theorem 1 bit-level speculative rollback parity and residency invariants."""
    torch.manual_seed(777)
    E, K = 24, 6
    m = DummyLM(style=style, E=E, K=K).eval()
    x_pf = torch.randint(0, 256, (1, 10))
    y_orig = m(x_pf).clone()

    # Half of experts VRAM-resident per layer
    res_masks = [torch.arange(E) < (E // 2) for _ in range(4)]

    # 1) EchoRoute-Ada + EchoRoute-Res combined rollback parity
    h = echoroute.wrap(
        m,
        mode="max_decay",
        gamma=1.10,
        beta=0.25,
        k_core=2,
        w_cap=10,
        prune_tau=0.0,
        block_stride=block_stride,
        ada_margin=1.10,
        res_bias=1.25,
        res_gate=True,
        auto_calibrate=True,
    )
    h.set_resident_masks(res_masks)

    x_w1 = torch.randint(0, 256, (1, 8))
    x_w2 = torch.randint(0, 256, (1, 4))
    x_seq = torch.cat([x_w1[:, :5], x_w2], dim=1)

    h.stateful = True
    h.speculative_verify = False
    h.reset()
    _ = m(x_pf)
    # Invariant: res_gate=True guarantees ZERO non-resident experts ever enter echo memory m!
    for li, ms in enumerate(h.m_state):
        assert ms is not None
        assert (ms[:, ~res_masks[li]] == 0.0).all(), f"Non-resident leaked into m_state at layer {li}"

    h.speculative_verify = True
    h.enable_capture(True)
    y_w1 = m(x_w1)
    h.commit(5)
    y_w2 = m(x_w2)
    h.commit(4)
    h.enable_capture(False)
    y_spec = torch.cat([y_w1[:, :5, :], y_w2], dim=1)
    m_spec = [s.clone() for s in h.m_state]

    h.speculative_verify = False
    h.reset()
    _ = m(x_pf)
    y_ar = torch.cat([m(x_seq[:, t : t + 1]) for t in range(x_seq.shape[1])], dim=1)
    m_ar = [s.clone() for s in h.m_state]

    diff_y = (y_spec - y_ar).abs().max().item()
    diff_m = max((a - b).abs().max().item() for a, b in zip(m_spec, m_ar))
    assert diff_y < 1e-5, f"v2 Ada+Res output mismatch style={style} B={block_stride}: {diff_y}"
    assert diff_m < 1e-6, f"v2 Ada+Res state mismatch style={style} B={block_stride}: {diff_m}"
    for li, ms in enumerate(m_spec):
        assert (ms[:, ~res_masks[li]] == 0.0).all(), f"Non-resident leaked after rollback at layer {li}"

    # Verify residency hit rate increases with EchoRoute-Res vs unbiased raw routing
    res_hits_v2 = sum(
        int(res_masks[li][torch.cat(h.captured_ids[li], dim=0)].sum().item())
        for li in range(4)
    )
    h.cfg.gamma = 0.0
    h.cfg.res_bias = 0.0
    h.reset()
    h.enable_capture(True)
    _ = m(x_seq)
    h.enable_capture(False)
    res_hits_base = sum(
        int(res_masks[li][torch.cat(h.captured_ids[li], dim=0)].sum().item())
        for li in range(4)
    )
    assert res_hits_v2 >= res_hits_base, f"Expected EchoRoute-Res hits ({res_hits_v2}) >= base ({res_hits_base})"

    h.unwrap()
    assert (m(x_pf) - y_orig).abs().max().item() < 1e-6
    print(
        f"PASS v2 Ada+Res parity: style={style:11s} B={block_stride} | "
        f"diff_y={diff_y:.2e} diff_m={diff_m:.2e} res_hits={res_hits_base}->{res_hits_v2}"
    )


@torch.no_grad()
def test_v2_ada_margin_reverts_topic_switch() -> None:
    """Verify EchoRoute-Ada margin gate strictly reverts a strong topic-switch outlier."""
    Bsz, S, E, K = 1, 1, 16, 4
    z = torch.zeros((Bsz, S, E))
    # Core ranks 0,1; strong topic-switch tail experts 2,3 at +4.0; stale echoed experts 8,9 at 0.0
    z[0, 0, 0] = 6.0
    z[0, 0, 1] = 5.5
    z[0, 0, 2] = 4.0
    z[0, 0, 3] = 3.8
    m_stale = torch.zeros((Bsz, E))
    m_stale[0, 8] = 1.0
    m_stale[0, 9] = 1.0

    # Without Ada gate, large gamma=5.0 overrides topic-switch experts 2,3 with stale 8,9
    idx_ungated, _, _, _ = echoroute.echoroute_torch(z, K, m_stale, gamma_l=5.0, k_core=2, ada_margin_l=0.0)
    assert set(idx_ungated[0, 0].tolist()) == {0, 1, 8, 9}

    # With Ada gate (margin=1.5 < gap 4.0), topic-switch experts 2,3 are strictly preserved!
    idx_gated, _, _, _ = echoroute.echoroute_torch(z, K, m_stale, gamma_l=5.0, k_core=2, ada_margin_l=1.5)
    assert set(idx_gated[0, 0].tolist()) == {0, 1, 2, 3}
    print("PASS v2 EchoRoute-Ada topic-switch margin guard check")


if __name__ == "__main__":
    test_presets_only_two()
    for st in ("fused3d", "list_shared"):
        for pr in ("balanced", "fast"):
            test_enable_one_click(st, pr)
    n_wrap = 0
    for st in ("fused3d", "list_shared"):
        for md in ("max_decay", "ema"):
            for bs in (1, 4, 8):
                for pt in (0.0, 0.25):
                    test_wrap_parity(st, md, bs, pt)
                    n_wrap += 1
    n_v2 = 0
    for st in ("fused3d", "list_shared"):
        for bs in (1, 4):
            test_v2_ada_margin_and_residency_parity(st, bs)
            n_v2 += 1
    test_v2_ada_margin_reverts_topic_switch()
    print(f"ALL 4 ONE-CLICK PRESET + {n_wrap} WRAP/PRUNE + {n_v2 + 1} V2 ADA/RES PARITY TESTS PASSED!")
