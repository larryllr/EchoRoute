#!/usr/bin/env python3
"""
patch_strata_q4.py
==================
Applies minimal, surgical, zero-overhead-when-off patches to Niko1221/Strata (`q4_lite`, SM89):
  1. STRATA_MTP_TOPK (LDCA): sparse top-Kd routing (Kd in 1..8) in MtpDrafter (default 8 = stock).
  2. Zero-waste `-1` pruned-expert skip in `resident_plan_kernel` (verify_kernels.cu) and
     `w != 0.0f` guard in `combine` / `combine_k10_vec4` (native_moe.cu).
  3. EchoRoute (`STRATA_ECHOROUTE=off|calib|gamma0|balanced|fast|fast_prune`):
     Zero-spill __shared__ SRAM causal EMA router + single-launch CUDA-Graph-safe rollback
     in Verifier::capture_commit + automatic pos0==0 state reset in Prefill.
  4. LuckySpec (`LUCKSPEC_MODE=luckyspec_prune|luckyspec_full|luckyspec_full_d55|moespec_b14|moespec_b16`
     + `LUCKSPEC_PRUNE/KMIN/WMIN/PROTECT/BUDGET_B/PROFILE/DG*`):
     Bit-exact port of Paper 1 CoPrune (Mode 5), MoE-Spec (Mode 6), and 5-gate DriftGuard +
     Bidirectional Red-Zone in generate.cpp (works standalone AND stacked on EchoRoute!).
  5. Multi-shard support in terminal/tools/qwen4_split_gguf.py (for 2-shard unsloth OR 3-shard ggml-org).
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path


def patch_file(path: Path, old: str, new: str, label: str) -> None:
    txt = path.read_text(encoding="utf-8")
    if new in txt:
        print(f"[PATCH SKIP] {label} already applied in {path.name}")
        return
    if old not in txt:
        raise RuntimeError(f"[PATCH FAIL] Anchor not found for {label} in {path}")
    cnt = txt.count(old)
    if cnt != 1:
        raise RuntimeError(f"[PATCH FAIL] Anchor matched {cnt} times for {label} in {path}")
    path.write_text(txt.replace(old, new, 1), encoding="utf-8")
    print(f"[PATCH OK]   {label} -> {path.name}")


DRIFTGUARD_HELPER = r'''
// ========================= LuckySpec DriftGuard Verifier (Strata Port) =========================
namespace strata::luckyspec_dg {
struct Cfg {
    bool  on         = false;
    int   alg        = 0;      // 0=DriftGuard (5 gates), 1=Target log-ratio, 2=Target prob-floor/ratio
    int   redzone    = 1;
    float sharp      = 0.95f;
    float alpha      = 0.14f;
    float min_p      = 0.040f;
    float judi_kl    = 2.00f;
    int   max_rank   = 6;
    int   max_consec = 2;
    float d_max      = 3.00f;
    float gamma      = 0.82f;
};
struct Stats {
    std::atomic<uint64_t> accepted{0};
    std::atomic<uint64_t> relaxed{0};
    std::atomic<uint64_t> blk_red{0};
    std::atomic<uint64_t> blk_sharp{0};
    std::atomic<uint64_t> blk_prob{0};
    std::atomic<uint64_t> blk_consec{0};
    std::atomic<uint64_t> blk_ledger{0};
    float max_L = 0.0f;
};
static Stats g_stats;
static void dump_stats() {
    const uint64_t acc = g_stats.accepted.load();
    const uint64_t rel = g_stats.relaxed.load();
    if (acc == 0 && rel == 0) return;
    std::fprintf(stderr,
        "[LuckySpec-DG] relaxed=%llu/%llu accepted (%.2f%%) blk: red=%llu sharp=%llu prob=%llu consec=%llu ledger=%llu max_L=%.3f\n",
        (unsigned long long) rel, (unsigned long long) acc,
        acc > 0 ? 100.0 * (double) rel / (double) acc : 0.0,
        (unsigned long long) g_stats.blk_red.load(),
        (unsigned long long) g_stats.blk_sharp.load(),
        (unsigned long long) g_stats.blk_prob.load(),
        (unsigned long long) g_stats.blk_consec.load(),
        (unsigned long long) g_stats.blk_ledger.load(),
        (double) g_stats.max_L);
    std::fflush(stderr);
}
static const Cfg& cfg() {
    static const Cfg c = [] {
        Cfg x;
        if (const char* m = std::getenv("LUCKSPEC_MODE")) {
            const std::string s(m);
            if (s == "luckyspec_full" || s == "full") {
                x.on = true; x.alg = 0; x.redzone = 1; x.sharp = 0.95f; x.alpha = 0.14f; x.min_p = 0.040f;
                x.max_rank = 6; x.max_consec = 2; x.d_max = 3.00f; x.gamma = 0.82f;
            } else if (s == "luckyspec_full_d55" || s == "full_d55") {
                x.on = true; x.alg = 0; x.redzone = 1; x.sharp = 0.98f; x.alpha = 0.06f; x.min_p = 0.015f;
                x.max_rank = 12; x.max_consec = 3; x.d_max = 5.50f; x.gamma = 0.85f;
            }
        }
        if (const char* e = std::getenv("LUCKSPEC_DG"))         x.on = std::atoi(e) != 0;
        if (const char* e = std::getenv("LUCKSPEC_DG_ALG"))     x.alg = std::atoi(e);
        if (const char* e = std::getenv("LUCKSPEC_DG_REDZONE")) x.redzone = std::atoi(e);
        if (const char* e = std::getenv("LUCKSPEC_DG_SHARP"))   x.sharp = std::strtof(e, nullptr);
        if (const char* e = std::getenv("LUCKSPEC_DG_ALPHA"))   x.alpha = std::strtof(e, nullptr);
        if (const char* e = std::getenv("LUCKSPEC_DG_MINP"))    x.min_p = std::strtof(e, nullptr);
        if (const char* e = std::getenv("LUCKSPEC_DG_JUDI_KL")) x.judi_kl = std::strtof(e, nullptr);
        if (const char* e = std::getenv("LUCKSPEC_DG_RANK"))    x.max_rank = std::atoi(e);
        if (const char* e = std::getenv("LUCKSPEC_DG_CONSEC"))  x.max_consec = std::atoi(e);
        if (const char* e = std::getenv("LUCKSPEC_DG_DMAX"))    x.d_max = std::strtof(e, nullptr);
        if (const char* e = std::getenv("LUCKSPEC_DG_GAMMA"))   x.gamma = std::strtof(e, nullptr);
        if (x.on) {
            std::atexit(dump_stats);
            std::fprintf(stderr,
                "[LuckySpec-DG] init ON alg=%d redzone=%d sharp=%.2f alpha=%.2f min_p=%.3f judi_kl=%.2f Rmax=%d consec=%d Dmax=%.2f gamma=%.2f\n",
                x.alg, x.redzone, (double) x.sharp, (double) x.alpha, (double) x.min_p, (double) x.judi_kl,
                x.max_rank, x.max_consec, (double) x.d_max, (double) x.gamma);
            std::fflush(stderr);
        }
        return x;
    }();
    return c;
}
static const std::vector<uint8_t>& redzone_mask(int n_vocab) {
    static std::vector<uint8_t> mask;
    static bool loaded = false;
    if (!loaded) {
        loaded = true;
        if (const char* p = std::getenv("STRATA_LUCKSPEC_REDZONE"); p && p[0]) {
            if (std::FILE* f = std::fopen(p, "rb")) {
                mask.resize((size_t) n_vocab, 0u);
                const size_t nr = std::fread(mask.data(), 1, (size_t) n_vocab, f);
                std::fclose(f);
                int n_red = 0;
                for (size_t i = 0; i < nr; ++i) n_red += (mask[i] != 0);
                std::fprintf(stderr, "[LuckySpec-DG] Loaded Red-Zone mask %s: %d / %d protected (%.1f%%)\n",
                             p, n_red, n_vocab, n_vocab > 0 ? 100.0 * n_red / n_vocab : 0.0);
                std::fflush(stderr);
            }
        }
    }
    return mask;
}
static bool eval_mismatch(
    const float* logits, int n_vocab, int32_t id, int32_t d,
    const std::vector<int64_t>& eos_ids,
    float& dg_L, int& dg_consec
) {
    const Cfg& dg = cfg();
    const auto is_eos = [&](int32_t x) {
        return std::find(eos_ids.begin(), eos_ids.end(), (int64_t) x) != eos_ids.end();
    };
    if (d < 0 || id < 0 || d >= n_vocab || id >= n_vocab || is_eos(id) || is_eos(d)) {
        g_stats.blk_red.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    if (dg.alg == 0 && dg.redzone) {
        const auto& rm = redzone_mask(n_vocab);
        if ((int) rm.size() == n_vocab && (rm[(size_t) d] || rm[(size_t) id])) {
            g_stats.blk_red.fetch_add(1, std::memory_order_relaxed);
            return false;
        }
    }
    const float ld = logits[d];
    const float ly = logits[id];
    const float diff_yd = ly - ld;
    const float max_allowed_diff =
        (dg.alg == 1) ? dg.judi_kl :
        (dg.alpha > 1e-6f ? -std::log(dg.alpha) : 50.0f);
    if (diff_yd > max_allowed_diff + 1e-5f) {
        g_stats.blk_prob.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    float max_l = logits[0];
    int rank_d = 1;
    for (int v = 0; v < n_vocab; ++v) {
        const float lv = logits[v];
        if (lv > max_l) max_l = lv;
        if (lv > ld) ++rank_d;
    }
    if (dg.alg == 0 && rank_d > dg.max_rank) {
        g_stats.blk_prob.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    double sum_e = 0.0;
    for (int v = 0; v < n_vocab; ++v) {
        const float df = logits[v] - max_l;
        if (df > -18.0f) sum_e += (double) std::exp(df);
    }
    const float p_y = (float) ((double) std::exp(ly - max_l) / sum_e);
    const float p_d = (float) ((double) std::exp(ld - max_l) / sum_e);
    const float s_def = (p_d > 1e-12f && p_y > p_d) ? std::log(p_y / p_d) : 0.0f;

    bool relax_ok = false;
    if (dg.alg == 1) {
        if (p_d > 1e-12f && std::log(p_y / p_d) <= dg.judi_kl) relax_ok = true;
        else g_stats.blk_prob.fetch_add(1, std::memory_order_relaxed);
    } else if (dg.alg == 2) {
        if (p_d >= dg.min_p && p_d >= dg.alpha * p_y) relax_ok = true;
        else g_stats.blk_prob.fetch_add(1, std::memory_order_relaxed);
    } else {
        if (p_y >= dg.sharp) g_stats.blk_sharp.fetch_add(1, std::memory_order_relaxed);
        else if (rank_d > dg.max_rank || p_d < dg.min_p || p_d < dg.alpha * p_y) g_stats.blk_prob.fetch_add(1, std::memory_order_relaxed);
        else if (dg_consec >= dg.max_consec) g_stats.blk_consec.fetch_add(1, std::memory_order_relaxed);
        else if (dg.gamma * dg_L + s_def > dg.d_max) g_stats.blk_ledger.fetch_add(1, std::memory_order_relaxed);
        else relax_ok = true;
    }
    if (relax_ok) {
        dg_L = dg.gamma * dg_L + s_def;
        dg_consec += 1;
        if (dg_L > g_stats.max_L) g_stats.max_L = dg_L;
        g_stats.accepted.fetch_add(1, std::memory_order_relaxed);
        g_stats.relaxed.fetch_add(1, std::memory_order_relaxed);
        return true;
    }
    return false;
}
}  // namespace strata::luckyspec_dg
// ======================= End LuckySpec DriftGuard Verifier =======================
'''


def apply_all(repo: Path, echoroute_hdr: Path) -> None:
    # 1. Copy combined echoroute_strata.cuh (contains both strata::echoroute and strata::luckyspec)
    dst_hdr = repo / "engine/src/kernels/cuda/echoroute_strata.cuh"
    shutil.copy2(echoroute_hdr, dst_hdr)
    print(f"[COPY OK]    {echoroute_hdr.name} -> {dst_hdr}")

    # 2. Declare pure C++ host wrappers in engine/include/strata/kernels/native_router.hpp
    nr_hpp = repo / "engine/include/strata/kernels/native_router.hpp"
    patch_file(
        nr_hpp,
        """void native_route_resident(const float* logits, int32_t* ids, float* weights, const int32_t* res_layer, int n_tok, float margin,
                           int rank_lo, int rank_hi, unsigned long long* stats, void* stream);
}""",
        """void native_route_resident(const float* logits, int32_t* ids, float* weights, const int32_t* res_layer, int n_tok, float margin,
                           int rank_lo, int rank_hi, unsigned long long* stats, void* stream);
#ifdef STRATA_Q4_OPT
int mtp_active_topk(int default_k);
void native_router_topk_logits_kd(const float* logits, int32_t* ids, float* weights, int n_tok, int kd, void* stream);
bool echoroute_active_for_layer(int layer, int n_layers, int ne, int k, int n_tok);
bool echoroute_is_enabled();
void echoroute_route_256x8(const float* logits, int32_t* ids, float* weights, int layer, int n_tok, bool self_commit, void* stream);
void echoroute_commit_all(const int32_t* d_commit, void* stream);
void echoroute_reset_state(void* stream);
void echoroute_dump_diagnostics();
bool luckyspec_is_active();
void luckyspec_maybe_prune_window(int32_t* ids, float* weights, int layer, int n_layers, int ne, int k, int n_tok, void* stream);
#endif
}""",
        "native_router.hpp declarations",
    )

    # 3. Implement LDCA + EchoRoute + LuckySpec wrappers in engine/src/kernels/cuda/native_router.cu
    nr_cu = repo / "engine/src/kernels/cuda/native_router.cu"
    patch_file(
        nr_cu,
        '#include "strata/kernels/native_router.hpp"',
        '#include "strata/kernels/native_router.hpp"\n#ifdef STRATA_Q4_OPT\n#include "echoroute_strata.cuh"\n#endif',
        "native_router.cu include echoroute_strata.cuh",
    )
    patch_file(
        nr_cu,
        """    route_resident_k<<<(unsigned) n_tok, 32, 0, static_cast<cudaStream_t>(stream)>>>(
        logits, ids, weights, res_layer, n_tok, margin, rank_lo, rank_hi, stats);
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
}""",
        """    route_resident_k<<<(unsigned) n_tok, 32, 0, static_cast<cudaStream_t>(stream)>>>(
        logits, ids, weights, res_layer, n_tok, margin, rank_lo, rank_hi, stats);
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
#ifdef STRATA_Q4_OPT
int mtp_active_topk(int default_k) {
    static const int cached = [] {
        const char* v = std::getenv("STRATA_MTP_TOPK");
        if (!v || !v[0]) return 0;
        int k = std::atoi(v);
        return (k >= 1 && k <= 8) ? k : 0;
    }();
    return (cached > 0 && cached < default_k) ? cached : default_k;
}

void native_router_topk_logits_kd(const float* logits, int32_t* ids, float* weights, int n_tok, int kd, void* stream) {
    if (kd == 8) { native_router_topk_logits(logits, ids, weights, n_tok, stream); return; }
    const unsigned blocks = (unsigned) ((n_tok + 7) / 8);
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    switch (kd) {
        case 1: route_topk_logits<256, 1><<<blocks, dim3(32, 8), 0, cs>>>(logits, ids, weights, n_tok); break;
        case 2: route_topk_logits<256, 2><<<blocks, dim3(32, 8), 0, cs>>>(logits, ids, weights, n_tok); break;
        case 3: route_topk_logits<256, 3><<<blocks, dim3(32, 8), 0, cs>>>(logits, ids, weights, n_tok); break;
        case 4: route_topk_logits<256, 4><<<blocks, dim3(32, 8), 0, cs>>>(logits, ids, weights, n_tok); break;
        case 5: route_topk_logits<256, 5><<<blocks, dim3(32, 8), 0, cs>>>(logits, ids, weights, n_tok); break;
        case 6: route_topk_logits<256, 6><<<blocks, dim3(32, 8), 0, cs>>>(logits, ids, weights, n_tok); break;
        case 7: route_topk_logits<256, 7><<<blocks, dim3(32, 8), 0, cs>>>(logits, ids, weights, n_tok); break;
        default: route_topk_logits<256, 8><<<blocks, dim3(32, 8), 0, cs>>>(logits, ids, weights, n_tok); break;
    }
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}

bool echoroute_active_for_layer(int layer, int n_layers, int ne, int k, int n_tok) {
    static const bool reg = [] { std::atexit(strata::echoroute::dump_diagnostics); return true; }();
    (void) reg;
    return strata::echoroute::active_for_layer(layer, n_layers, ne, k, n_tok);
}
bool echoroute_is_enabled() {
    static const bool reg = [] { std::atexit(strata::echoroute::dump_diagnostics); return true; }();
    (void) reg;
    return strata::echoroute::is_enabled();
}
void echoroute_route_256x8(const float* logits, int32_t* ids, float* weights, int layer, int n_tok, bool self_commit, void* stream) {
    strata::echoroute::route_256x8(logits, ids, weights, layer, n_tok, self_commit, static_cast<cudaStream_t>(stream));
}
void echoroute_commit_all(const int32_t* d_commit, void* stream) {
    strata::echoroute::commit_all(d_commit, static_cast<cudaStream_t>(stream));
}
void echoroute_reset_state(void* stream) {
    strata::echoroute::reset_state(static_cast<cudaStream_t>(stream));
}
void echoroute_dump_diagnostics() {
    strata::echoroute::dump_diagnostics();
}
bool luckyspec_is_active() {
    return strata::luckyspec::is_active();
}
void luckyspec_maybe_prune_window(int32_t* ids, float* weights, int layer, int n_layers, int ne, int k, int n_tok, void* stream) {
    strata::luckyspec::maybe_prune_window(ids, weights, layer, n_layers, ne, k, n_tok, static_cast<cudaStream_t>(stream));
}
#endif
}""",
        "native_router.cu wrappers",
    )

    # 4. Zero-waste `-1` pruned-expert skip in resident_plan_kernel (verify_kernels.cu)
    vk_cu = repo / "engine/src/kernels/cuda/verify_kernels.cu"
    patch_file(
        vk_cu,
        """        slot = (eid >= 0 && eid < n_expert) ? res[eid] : -1;
        if constexpr (!AllowPartial) {
            if (slot < 0) atomicOr(&s_bad, 1);
        }""",
        """        slot = (eid >= 0 && eid < n_expert) ? res[eid] : -1;
        if constexpr (!AllowPartial) {
            if (eid >= 0 && slot < 0) atomicOr(&s_bad, 1);
        }""",
        "verify_kernels.cu resident_plan skip -1 bad check",
    )
    patch_file(
        vk_cu,
        """    if (tid < n) {
        for (int j = 0; j < n; ++j) {
            if (s_ids[j] == eid) {""",
        """    if (tid < n && eid >= 0) {
        for (int j = 0; j < n; ++j) {
            if (s_ids[j] == eid) {""",
        "verify_kernels.cu resident_plan skip -1 group count",
    )
    patch_file(
        vk_cu,
        """    if (tid < n && (!AllowPartial || slot >= 0)) {""",
        """    if (tid < n && eid >= 0 && (!AllowPartial || slot >= 0)) {""",
        "verify_kernels.cu resident_plan skip -1 scatter",
    )
    patch_file(
        vk_cu,
        """        const int final_entries = AllowPartial ? entries : n;""",
        """        const int final_entries = entries;""",
        "verify_kernels.cu resident_plan exact final_entries",
    )

    # 5. Skip w == 0.0f in native_moe.cu combine & combine_k10_vec4 (prevents 0 * uninit NaN)
    nm_cu = repo / "engine/src/kernels/cuda/native_moe.cu"
    patch_file(
        nm_cu,
        """    float p0 = parts[col];
    if (ZADD) p0 = 0.0f + p0;
    float sum = p0 * weights[0];
    for (int expert = 1; expert < k; ++expert) {
        float p = parts[int64_t(expert) * n_embd + col];
        if (ZADD) p = 0.0f + p;
        sum += p * weights[expert];
    }""",
        """    const float w0 = weights[0];
    float sum = 0.0f;
    if (w0 != 0.0f) {
        float p0 = parts[col];
        if (ZADD) p0 = 0.0f + p0;
        sum = p0 * w0;
    }
    for (int expert = 1; expert < k; ++expert) {
        const float w = weights[expert];
        if (w != 0.0f) {
            float p = parts[int64_t(expert) * n_embd + col];
            if (ZADD) p = 0.0f + p;
            sum += p * w;
        }
    }""",
        "native_moe.cu combine w!=0 guard",
    )
    patch_file(
        nm_cu,
        """    const float w0 = __ldg(weights + 0);
    const float4 p0 = parts4[c4];
    float4 sum = make_float4(p0.x * w0, p0.y * w0, p0.z * w0, p0.w * w0);
#pragma unroll
    for (int expert = 1; expert < KU; ++expert) {
        const float w = __ldg(weights + expert);
        const float4 p = parts4[int64_t(expert) * n4 + c4];
        // the documented contract spelled out: the first product rounded, then one FMA per expert in order. Left to the
        // compiler's contraction, a build may fuse a different product (gfx1151: the float4 kernel then differed from the
        // scalar one, native_multi_parity)
        sum.x = fmaf(p.x, w, sum.x);
        sum.y = fmaf(p.y, w, sum.y);
        sum.z = fmaf(p.z, w, sum.z);
        sum.w = fmaf(p.w, w, sum.w);
    }""",
        """    const float w0 = __ldg(weights + 0);
    float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (w0 != 0.0f) {
        const float4 p0 = parts4[c4];
        sum = make_float4(p0.x * w0, p0.y * w0, p0.z * w0, p0.w * w0);
    }
#pragma unroll
    for (int expert = 1; expert < KU; ++expert) {
        const float w = __ldg(weights + expert);
        if (w != 0.0f) {
            const float4 p = parts4[int64_t(expert) * n4 + c4];
            sum.x = fmaf(p.x, w, sum.x);
            sum.y = fmaf(p.y, w, sum.y);
            sum.z = fmaf(p.z, w, sum.z);
            sum.w = fmaf(p.w, w, sum.w);
        }
    }""",
        "native_moe.cu combine_k10_vec4 w!=0 guard",
    )

    # 6. Wire STRATA_MTP_TOPK (LDCA) in engine/src/core/mtp.cpp
    mtp_cpp = repo / "engine/src/core/mtp.cpp"
    patch_file(
        mtp_cpp,
        """#ifdef STRATA_Q4_OPT   // qwen4-opt: the q4_lite 256 x 8 router, one launch for the window (T >= 1)
        else if (native_router_enabled() && strata::core::q4_router_fast(g.n_expert, K)) {
            bf16_gemv_fp32_mmvf_multi(mixed_, N, bf16("mlp.gate.weight"), logits_, g.n_expert, (int) N, (int) g.n_expert, T, cs);
            native_router_topk_logits(logits_, ids_, w_, T, cs);
        }
#endif""",
        """#ifdef STRATA_Q4_OPT   // qwen4-opt: 256x8 router + LDCA STRATA_MTP_TOPK=Kd
        else if (native_router_enabled() && strata::core::q4_router_fast(g.n_expert, K)) {
            bf16_gemv_fp32_mmvf_multi(mixed_, N, bf16("mlp.gate.weight"), logits_, g.n_expert, (int) N, (int) g.n_expert, T, cs);
            native_router_topk_logits_kd(logits_, ids_, w_, T, mtp_active_topk((int) K), cs);
        }
#endif""",
        "mtp.cpp LDCA router top-Kd",
    )
    patch_file(
        mtp_cpp,
        r"""        g_mp.stamp(9, cs);
        if (native_experts_) {
            moe_group_resident(ids_, (int) (T * K), (int) K, experts_, (int64_t) expert_layout_.bytes, grp_ptr_,
                               grp_start_, grp_counts_, hit_dst_, hit_slot_, cs);
            native_quantize_q8_1(mixed_, hit_xq_, (int) N, T, cs);
            native_expert_grouped(expert_layout_, grp_ptr_, grp_start_, grp_counts_, hit_dst_, hit_slot_,
                                  (int64_t) T * K, (int64_t) T * K, hit_xq_, hit_scratch_, parts_, cs);
        } else {
            moe_group_resident(ids_, (int) (T * K), (int) K, experts_, (int64_t) strata::kernels::cpu::BLOB, grp_ptr_,
                               grp_start_, grp_counts_, hit_dst_, hit_slot_, cs);
            quantize_q8_0_scaled(mixed_, hit_xq_, hit_xs_, (int64_t) T * N, cs);
            moe_grouped_s2(grp_ptr_, grp_start_, grp_counts_, hit_dst_, hit_slot_, (int64_t) T * K, (int64_t) T * K, hit_xq_,
                           hit_xs_, hit_scratch_, parts_, cs);
        }
        g_mp.stamp(10, cs);
        if (branch_on) {
            if (cudaStreamWaitEvent(cs, sh_join_, 0) != cudaSuccess) { err = "mtp: the shared expert's join"; return false; }
        } else {
            shared_rows();
        }
        g_mp.stamp(11, cs);
        static const bool no_multi_gr = [] {   // #783 PR-g: STRATA_NO_MULTI_GR=1 keeps the per-token GR calls
            const char* v = std::getenv("STRATA_NO_MULTI_GR");
            return v != nullptr && v[0] != '\0' && v[0] != '0';
        }();
        for (int t = 0; t < T; ++t) {
            if (!(T > 1 && native_moe_combine_enabled())) {
                if (native_moe_combine_enabled())
                    native_moe_combine(parts_ + (size_t) t * K * N, w_ + t * K, shared_ + t * N, y_ + t * N, N, K, cs);
                else
                    moe_combine(parts_ + (size_t) t * K * N, w_ + t * K, shared_ + t * N, y_ + t * N, N, K, cs);
            }
            if (!fuse_head_gr && no_multi_gr)
                gr_write(R_ + (size_t) t * HC * N, y_ + t * N, inj2_ + t * HC, gs, R_ + (size_t) t * HC * N, cs);
        }
        if (T > 1 && native_moe_combine_enabled())
            native_moe_combine_multi(parts_, w_, shared_, y_, N, K, T, cs);""",
        r"""        g_mp.stamp(9, cs);
#ifdef STRATA_Q4_OPT
        const int64_t K_eff = (native_router_enabled() && strata::core::q4_router_fast(g.n_expert, K))
                                  ? (int64_t) mtp_active_topk((int) K) : K;
#else
        const int64_t K_eff = K;
#endif
        if (native_experts_) {
            moe_group_resident(ids_, (int) (T * K_eff), (int) K_eff, experts_, (int64_t) expert_layout_.bytes, grp_ptr_,
                               grp_start_, grp_counts_, hit_dst_, hit_slot_, cs);
            native_quantize_q8_1(mixed_, hit_xq_, (int) N, T, cs);
            native_expert_grouped(expert_layout_, grp_ptr_, grp_start_, grp_counts_, hit_dst_, hit_slot_,
                                  (int64_t) T * K_eff, (int64_t) T * K_eff, hit_xq_, hit_scratch_, parts_, cs);
        } else {
            moe_group_resident(ids_, (int) (T * K_eff), (int) K_eff, experts_, (int64_t) strata::kernels::cpu::BLOB, grp_ptr_,
                               grp_start_, grp_counts_, hit_dst_, hit_slot_, cs);
            quantize_q8_0_scaled(mixed_, hit_xq_, hit_xs_, (int64_t) T * N, cs);
            moe_grouped_s2(grp_ptr_, grp_start_, grp_counts_, hit_dst_, hit_slot_, (int64_t) T * K_eff, (int64_t) T * K_eff, hit_xq_,
                           hit_xs_, hit_scratch_, parts_, cs);
        }
        g_mp.stamp(10, cs);
        if (branch_on) {
            if (cudaStreamWaitEvent(cs, sh_join_, 0) != cudaSuccess) { err = "mtp: the shared expert's join"; return false; }
        } else {
            shared_rows();
        }
        g_mp.stamp(11, cs);
        static const bool no_multi_gr = [] {   // #783 PR-g: STRATA_NO_MULTI_GR=1 keeps the per-token GR calls
            const char* v = std::getenv("STRATA_NO_MULTI_GR");
            return v != nullptr && v[0] != '\0' && v[0] != '0';
        }();
        for (int t = 0; t < T; ++t) {
            if (!(T > 1 && native_moe_combine_enabled())) {
                if (native_moe_combine_enabled())
                    native_moe_combine(parts_ + (size_t) t * K_eff * N, w_ + t * K_eff, shared_ + t * N, y_ + t * N, N, K_eff, cs);
                else
                    moe_combine(parts_ + (size_t) t * K_eff * N, w_ + t * K_eff, shared_ + t * N, y_ + t * N, N, K_eff, cs);
            }
            if (!fuse_head_gr && no_multi_gr)
                gr_write(R_ + (size_t) t * HC * N, y_ + t * N, inj2_ + t * HC, gs, R_ + (size_t) t * HC * N, cs);
        }
        if (T > 1 && native_moe_combine_enabled())
            native_moe_combine_multi(parts_, w_, shared_, y_, N, K_eff, T, cs);""",
        "mtp.cpp LDCA grouped MoE + combine K_eff",
    )

    # 7. Wire EchoRoute + LuckySpec (standalone or stacked!) into engine/src/core/verify.cpp
    ver_cpp = repo / "engine/src/core/verify.cpp"
    patch_file(
        ver_cpp,
        """#ifdef STRATA_Q4_OPT
                if (NE == 256) {   // qwen4-opt: top-8 on the logits; with every expert resident the plan rides in the same launch
                    if (ar_on() && K == 8 && n <= 8 && !rs_on_ && hits_.d_res != nullptr && route_and_plan_256x8_supported()) {
                        route_and_plan_256x8(logits_ + tb * NE, ids_ + tb * K, w_ + tb * K, n,
                                             hits_.d_res + l * g.n_expert, hits_.cache_base, slot_off_d_,
                                             (long long) hits_.blob, plan_ + (size_t) grp * (size_t) (plan_i32_ + 16),
                                             (long long) max_t_ * K, cs, m_plan_err_);
                        plan_fused = true;
                    } else {
                        native_router_topk_logits(logits_ + tb * NE, ids_ + tb * K, w_ + tb * K, n, cs);
                    }
                } else
#endif""",
        """#ifdef STRATA_Q4_OPT
                if (NE == 256) {   // qwen4-opt + EchoRoute + LuckySpec (orthogonal stacking, zero overhead when off)
                    const bool er_on = !batch_rec_ && echoroute_active_for_layer((int) l, (int) g.n_layers, (int) NE, (int) K, n);
                    const bool ls_on = !batch_rec_ && luckyspec_is_active() && n > 1 && n <= 16;
                    if (er_on || ls_on) {
                        if (er_on) {
                            const char* er_env = std::getenv("STRATA_ECHOROUTE");
                            if (er_env && std::strcmp(er_env, "calib") == 0) {
                                echoroute_route_256x8(logits_ + tb * NE, ids_ + tb * K, w_ + tb * K, (int) l, n, self_commit, cs);
                                native_router_topk_logits(logits_ + tb * NE, ids_ + tb * K, w_ + tb * K, n, cs);
                            } else {
                                echoroute_route_256x8(logits_ + tb * NE, ids_ + tb * K, w_ + tb * K, (int) l, n, self_commit, cs);
                            }
                        } else {
                            native_router_topk_logits(logits_ + tb * NE, ids_ + tb * K, w_ + tb * K, n, cs);
                        }
                        if (ls_on) {
                            luckyspec_maybe_prune_window(ids_ + tb * K, w_ + tb * K, (int) l, (int) g.n_layers, (int) NE, (int) K, n, cs);
                        }
                    } else if (ar_on() && K == 8 && n <= 8 && !rs_on_ && hits_.d_res != nullptr && route_and_plan_256x8_supported()) {
                        route_and_plan_256x8(logits_ + tb * NE, ids_ + tb * K, w_ + tb * K, n,
                                             hits_.d_res + l * g.n_expert, hits_.cache_base, slot_off_d_,
                                             (long long) hits_.blob, plan_ + (size_t) grp * (size_t) (plan_i32_ + 16),
                                             (long long) max_t_ * K, cs, m_plan_err_);
                        plan_fused = true;
                    } else {
                        native_router_topk_logits(logits_ + tb * NE, ids_ + tb * K, w_ + tb * K, n, cs);
                    }
                } else
#endif""",
        "verify.cpp EchoRoute + LuckySpec router hook",
    )
    patch_file(
        ver_cpp,
        """    try {
        copy_i32_from_mapped(commit_, m_commit_, 2 + MT, cs_);""",
        """    try {
        copy_i32_from_mapped(commit_, m_commit_, 2 + MT, cs_);
#ifdef STRATA_Q4_OPT
        if (echoroute_is_enabled()) echoroute_commit_all(commit_, cs_);
#endif""",
        "verify.cpp EchoRoute commit/rollback hook",
    )

    # 8. Auto-reset EchoRoute state on Prefill pos0 == 0
    pf_cpp = repo / "engine/src/prefill/prefill.cpp"
    patch_file(
        pf_cpp,
        '#include "strata/prefill/prefill.hpp"',
        '#include "strata/prefill/prefill.hpp"\n#ifdef STRATA_Q4_OPT\n#include "strata/kernels/native_router.hpp"\n#endif',
        "prefill.cpp include native_router.hpp",
    )
    patch_file(
        pf_cpp,
        "bool Prefill::run_impl(const int64_t* tokens, int64_t n, int64_t pos0, std::string& err) {",
        """bool Prefill::run_impl(const int64_t* tokens, int64_t n, int64_t pos0, std::string& err) {
#ifdef STRATA_Q4_OPT
    if (pos0 == 0 && impl_ && strata::kernels::echoroute_is_enabled()) {
        strata::kernels::echoroute_reset_state(impl_->cs);
    }
#endif""",
        "prefill.cpp auto-reset EchoRoute state on pos0==0",
    )

    # 9. Wire LuckySpec DriftGuard verifier into engine/src/program/generate.cpp
    gen_cpp = repo / "engine/src/program/generate.cpp"
    patch_file(
        gen_cpp,
        "namespace {\nnamespace nib = strata::core::nibble;",
        DRIFTGUARD_HELPER + "\nnamespace {\nnamespace nib = strata::core::nibble;",
        "generate.cpp DriftGuard helper definitions",
    )
    patch_file(
        gen_cpp,
        "            int64_t draft_offered = 0, draft_accepted = 0;",
        "            int64_t draft_offered = 0, draft_accepted = 0;\n            float ls_dg_L = 0.0f; int ls_dg_consec = 0; std::vector<float> ls_dg_logits;",
        "generate.cpp per-request DriftGuard ledger reset",
    )
    patch_file(
        gen_cpp,
        """                int a = merged ? T - 1 : 0;   // a merged window commits every row, as the prompt windows do
                while (a < T - 1 && window[(size_t) a + 1] == outv[(size_t) a]) ++a;""",
        """                int a = merged ? T - 1 : 0;   // a merged window commits every row, as the prompt windows do
                const auto& ls_dg = strata::luckyspec_dg::cfg();
                if (!ls_dg.on || merged) {
                    while (a < T - 1 && window[(size_t) a + 1] == outv[(size_t) a]) ++a;
                } else {
                    const int ls_nv = (int) ver.vocab();
                    while (a < T - 1) {
                        const int32_t d_tok = (int32_t) window[(size_t) a + 1];
                        const int32_t t_tok = outv[(size_t) a];
                        if (d_tok == t_tok) {
                            ls_dg_consec = 0;
                            ls_dg_L *= ls_dg.gamma;
                            strata::luckyspec_dg::g_stats.accepted.fetch_add(1, std::memory_order_relaxed);
                            ++a;
                            if (std::find(o.eos_ids.begin(), o.eos_ids.end(), (int64_t) t_tok) != o.eos_ids.end()) break;
                            continue;
                        }
                        if ((int) ls_dg_logits.size() != ls_nv) ls_dg_logits.resize((size_t) ls_nv);
                        if (ver.copy_logits(a, ls_dg_logits.data()) &&
                            strata::luckyspec_dg::eval_mismatch(ls_dg_logits.data(), ls_nv, t_tok, d_tok, o.eos_ids, ls_dg_L, ls_dg_consec)) {
                            outv[(size_t) a] = d_tok;
                            ++a;
                            continue;
                        }
                        ls_dg_consec = 0;
                        ls_dg_L *= ls_dg.gamma;
                        break;
                    }
                    if (a == T - 1) {
                        ls_dg_consec = 0;
                        ls_dg_L *= ls_dg.gamma;
                    }
                }""",
        "generate.cpp DriftGuard 5-gate acceptance hook",
    )

    # 10. Zero-waste `-1` pruned-expert skip in host/CPU planner (engine/src/core/expert_source.cpp)
    es_cpp = repo / "engine/src/core/expert_source.cpp"
    patch_file(
        es_cpp,
        """    for (int64_t i = 0; i < k; ++i) {
        const int64_t e = ids[i];
        if (e < 0 || e >= d.n_expert) {""",
        """    for (int64_t i = 0; i < k; ++i) {
        const int64_t e = ids[i];
        if (e == -1) {
            std::memset(out + (size_t) i * (size_t) n_embd, 0, (size_t) n_embd * sizeof(float));
            continue;
        }
        if (e < 0 || e >= d.n_expert) {""",
        "expert_source.cpp single-tok skip -1",
    )
    patch_file(
        es_cpp,
        """        bool skip_d[kMaxWindowEntries];
        for (int q = 0; q < nd; ++q) skip_d[q] = false;""",
        """        bool skip_d[kMaxWindowEntries];
        for (int q = 0; q < nd; ++q) skip_d[q] = (ids[distinct[q]] == -1);""",
        "expert_source.cpp window plan skip_d -1",
    )
    patch_file(
        es_cpp,
        """        for (int64_t i = 0; i < n; ++i) {
            const int32_t e = ids[i];
            kind[i] = (e >= 0 && e < d.n_expert && d.host_res != nullptr &&
                       d.host_res[(size_t) d.layers * (size_t) d.n_expert + (size_t) e] >= 0) ? 0
                    : (e >= 0 && e < d.n_expert && d.peer != nullptr && d.peer->has(d.layers, e)) ? 2 : -1;
        }""",
        """        for (int64_t i = 0; i < n; ++i) {
            const int32_t e = ids[i];
            kind[i] = (e == -1) ? -2
                    : (e >= 0 && e < d.n_expert && d.host_res != nullptr &&
                       d.host_res[(size_t) d.layers * (size_t) d.n_expert + (size_t) e] >= 0) ? 0
                    : (e >= 0 && e < d.n_expert && d.peer != nullptr && d.peer->has(d.layers, e)) ? 2 : -1;
        }""",
        "expert_source.cpp window fallback kind=-2 for -1",
    )
    patch_file(
        es_cpp,
        """            if (first_pass && kind[i] == -1 && e >= 0 && e < d.n_expert && !take(e, 0)) continue;   // being read: a later batch
            if (e < 0 || e >= d.n_expert) {""",
        """            if (first_pass && kind[i] == -1 && e >= 0 && e < d.n_expert && !take(e, 0)) continue;   // being read: a later batch
            if (e == -1) {
                std::memset(row, 0, (size_t) H * sizeof(float));
                ++d.tail_skipped;
                continue;
            }
            if (e < 0 || e >= d.n_expert) {""",
        "expert_source.cpp window CPU loop skip -1",
    )

    # 11. Multi-shard support in terminal/tools/qwen4_split_gguf.py
    split_py = repo / "terminal/tools/qwen4_split_gguf.py"
    patch_file(
        split_py,
        """    ap.add_argument("--gguf", required=True, help="the model's shard 1")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    src = Path(a.gguf)
    r = gguf.GGUFReader(str(src))""",
        """    ap.add_argument("--gguf", required=True, nargs="+", help="one or more model shards (shard 1 first)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    srcs = [Path(p) for p in a.gguf]
    readers = [gguf.GGUFReader(str(p)) for p in srcs]
    r = readers[0]""",
        "qwen4_split_gguf.py multi-shard CLI",
    )
    patch_file(
        split_py,
        "    for t in r.tensors:",
        "    all_tensors = [t for rr in readers for t in rr.tensors]\n    for t in all_tensors:",
        "qwen4_split_gguf.py iterate all shards",
    )
    print("[ALL PATCHES APPLIED CLEANLY]")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Usage: patch_strata_q4.py <strata_repo_dir> <echoroute_strata.cuh>")
        sys.exit(1)
    apply_all(Path(sys.argv[1]), Path(sys.argv[2]))
