#!/usr/bin/env python3
"""
patch_strata_ztrain.py - Clean, idempotent Zero-Training Wave 2 patcher for Niko1221/Strata (q4_lite SM89).

Implements Paper 2's 100% Zero-Training Stack (strictly non-overlapping with Paper 1):
  1. EchoRoute v2 (echoroute_v2_strata.cuh):
     - Single-CTA Fused route_and_plan_256x8 (eliminates -3.2 tok/s unfused penalty)
     - EchoRoute-Res (VRAM-residency-aware causal echo + protected tail residency bias)
     - Bounded MaxDecay (W_cap) + EchoRoute-Ada (strictly causal margin gate)
     - GDN/QSA depth-adaptive layer policy (is_qsa_layer + sigma_40)
     - Prefill-Seeded Echo (prefill.cpp trailing-16-token warmup)
     - Causal Batch-Shared EchoRoute-Res (--batch-mtp B=4/8)
  2. 100% Bit-Exact Lossless Zero-Train Draft Stack:
     - Dynamic-d2t (STRATA_DYN_D2T=2048: 30K static + 2K prompt & rolling online OOV hot-insertion)
     - MoE-Survival Stopping (STRATA_MOE_SURVIVAL=theta: cumulative prod(p_j) stopping in MTP + window_rule)
     - LDCA STRATA_MTP_TOPK=Kd + -1 zero-copy/zero-compute expert skip (GPU + CPU/PCIe)
  3. Paper 1 LuckySpec CoPrune hook preserved strictly for apples-to-apples comparison.
"""
import shutil
import sys
from pathlib import Path


def patch_once(path: Path, anchor: str, replacement: str, marker: str, label: str) -> None:
    txt = path.read_text(encoding="utf-8")
    if marker in txt:
        print(f"[SKIP] {label} already patched in {path.name}")
        return
    if anchor not in txt:
        raise RuntimeError(f"[FAIL] Anchor not found for {label} in {path}:\n{anchor[:200]}")
    if txt.count(anchor) != 1:
        raise RuntimeError(f"[FAIL] Anchor appeared {txt.count(anchor)} times for {label} in {path}")
    path.write_text(txt.replace(anchor, replacement, 1), encoding="utf-8")
    print(f"[OK]   Patched {label} in {path.name}")


def main() -> None:
    if len(sys.argv) < 3:
        print("Usage: patch_strata_ztrain.py <strata_repo_dir> <echoroute_v2_strata.cuh>")
        sys.exit(1)

    repo = Path(sys.argv[1]).resolve()
    cuh_src = Path(sys.argv[2]).resolve()
    cuh_dst = repo / "engine/src/kernels/cuda/echoroute_v2_strata.cuh"
    shutil.copy2(cuh_src, cuh_dst)
    print(f"[OK]   Copied {cuh_src.name} -> {cuh_dst}")

    # 1. native_router.hpp
    nr_hpp = repo / "engine/include/strata/kernels/native_router.hpp"
    patch_once(
        nr_hpp,
        """void native_route_resident(const float* logits, int32_t* ids, float* weights, const int32_t* res_layer, int n_tok, float margin,
                           int rank_lo, int rank_hi, unsigned long long* stats, void* stream);
}""",
        """void native_route_resident(const float* logits, int32_t* ids, float* weights, const int32_t* res_layer, int n_tok, float margin,
                           int rank_lo, int rank_hi, unsigned long long* stats, void* stream);
#ifdef STRATA_Q4_OPT
int mtp_active_topk(int default_k);
void native_router_topk_logits_kd(const float* logits, int32_t* ids, float* weights, int n_tok, int kd, void* stream);
bool echoroute_active_for_layer(int layer, int n_layers, int ne, int k, int n_tok, bool is_batch = false);
bool echoroute_is_enabled();
bool echoroute_fuse_plan_enabled();
void echoroute_register_residency(const int32_t* d_res_base, int stride);
void echoroute_route_256x8_v2(const float* logits, int32_t* ids, float* weights,
                              int layer, int n_layers, int is_qsa, int n_tok, bool self_commit, bool is_batch,
                              const int32_t* res_layer, const uint8_t* cache_base, const unsigned long long* slot_off,
                              long long blob, int32_t* pl, long long capx, volatile uint32_t* plan_err,
                              bool fuse_plan, void* stream);
void echoroute_seed_from_prefill(const int32_t* pf_ids, int layer, int n_layers, int n_tok, void* stream);
void echoroute_commit_all(const int32_t* d_commit, void* stream);
void echoroute_reset_state(void* stream);
void echoroute_dump_diagnostics();
bool luckyspec_is_active();
void luckyspec_maybe_prune_window(int32_t* ids, float* weights, int layer, int n_layers, int ne, int k, int n_tok, void* stream);
#endif
}""",
        "echoroute_route_256x8_v2",
        "native_router.hpp declarations",
    )

    # 2. native_router.cu
    nr_cu = repo / "engine/src/kernels/cuda/native_router.cu"
    patch_once(
        nr_cu,
        '#include "strata/kernels/native_router.hpp"\n#include <cuda_runtime.h>',
        '#include "strata/kernels/native_router.hpp"\n#ifdef STRATA_Q4_OPT\n#include "echoroute_v2_strata.cuh"\n#endif\n#include <cuda_runtime.h>',
        "echoroute_v2_strata.cuh",
        "native_router.cu include",
    )
    patch_once(
        nr_cu,
        """    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
}""",
        """    const auto error = cudaGetLastError();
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

bool echoroute_active_for_layer(int layer, int n_layers, int ne, int k, int n_tok, bool is_batch) {
    static const bool reg = [] { std::atexit(strata::echoroute::dump_diagnostics); return true; }();
    (void) reg;
    return strata::echoroute::active_for_layer(layer, n_layers, ne, k, n_tok, is_batch);
}
bool echoroute_is_enabled() {
    static const bool reg = [] { std::atexit(strata::echoroute::dump_diagnostics); return true; }();
    (void) reg;
    return strata::echoroute::is_enabled();
}
bool echoroute_fuse_plan_enabled() {
    return strata::echoroute::fuse_plan_enabled();
}
void echoroute_register_residency(const int32_t* d_res_base, int stride) {
    strata::echoroute::register_residency_table(d_res_base, stride);
}
void echoroute_route_256x8_v2(const float* logits, int32_t* ids, float* weights,
                              int layer, int n_layers, int is_qsa, int n_tok, bool self_commit, bool is_batch,
                              const int32_t* res_layer, const uint8_t* cache_base, const unsigned long long* slot_off,
                              long long blob, int32_t* pl, long long capx, volatile uint32_t* plan_err,
                              bool fuse_plan, void* stream) {
    strata::echoroute::route_256x8_v2(
        logits, ids, weights, layer, n_layers, is_qsa, n_tok, self_commit, is_batch,
        res_layer, cache_base, slot_off, blob, pl, capx, plan_err, fuse_plan, static_cast<cudaStream_t>(stream));
}
void echoroute_seed_from_prefill(const int32_t* pf_ids, int layer, int n_layers, int n_tok, void* stream) {
    strata::echoroute::seed_from_prefill(pf_ids, layer, n_layers, n_tok, static_cast<cudaStream_t>(stream));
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
        "echoroute_route_256x8_v2",
        "native_router.cu wrappers",
    )

    # 3. verify.cpp - Single-CTA fused EchoRoute v2 + Residency + GDN/QSA + Batch + LuckySpec hook + commit_all
    ver_cpp = repo / "engine/src/core/verify.cpp"
    patch_once(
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
                if (NE == 256) {   // qwen4-opt + EchoRoute v2 (Single-CTA Fused / Res / Ada / GDN-QSA / Batch) + LuckySpec
                    if (hits_.d_res != nullptr) echoroute_register_residency(hits_.d_res, (int) g.n_expert);
                    const bool er_on = echoroute_active_for_layer((int) l, (int) g.n_layers, (int) NE, (int) K, n, batch_rec_);
                    const bool ls_on = !batch_rec_ && luckyspec_is_active() && n > 1 && n <= 16;
                    const int32_t* res_l = (hits_.d_res != nullptr) ? (hits_.d_res + l * g.n_expert) : nullptr;
                    if (er_on || ls_on) {
                        if (er_on) {
                            const char* er_env = std::getenv("STRATA_ECHOROUTE");
                            const bool is_calib = (er_env && std::strcmp(er_env, "calib") == 0);
                            const bool can_fuse = !is_calib && !ls_on && !batch_rec_ && ar_on() && K == 8 && n <= 8 && !rs_on_ &&
                                                  res_l != nullptr && route_and_plan_256x8_supported() && echoroute_fuse_plan_enabled();
                            echoroute_route_256x8_v2(
                                logits_ + tb * NE, ids_ + tb * K, w_ + tb * K,
                                (int) l, (int) g.n_layers, is_qsa_layer(g, l) ? 1 : 0, n, self_commit, batch_rec_,
                                res_l, hits_.cache_base, slot_off_d_, (long long) hits_.blob,
                                can_fuse ? (plan_ + (size_t) grp * (size_t) (plan_i32_ + 16)) : nullptr,
                                (long long) max_t_ * K, m_plan_err_, can_fuse, cs);
                            if (is_calib) {
                                native_router_topk_logits(logits_ + tb * NE, ids_ + tb * K, w_ + tb * K, n, cs);
                            } else if (can_fuse) {
                                plan_fused = true;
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
        "echoroute_route_256x8_v2",
        "verify.cpp EchoRoute v2 Single-CTA router hook",
    )
    patch_once(
        ver_cpp,
        """        copy_i32_from_mapped(commit_, m_commit_, 2 + MT, cs_);
        int64_t qsa_index = 0, gdn_index = 0;""",
        """        copy_i32_from_mapped(commit_, m_commit_, 2 + MT, cs_);
#ifdef STRATA_Q4_OPT
        if (echoroute_is_enabled()) echoroute_commit_all(commit_, cs_);
#endif
        int64_t qsa_index = 0, gdn_index = 0;""",
        "echoroute_commit_all(commit_, cs_);",
        "verify.cpp capture_commit EchoRoute rollback",
    )
    patch_once(
        ver_cpp,
        """bool Verifier::run(int T, const int32_t* tokens, int64_t pos0, PoolMultiFn pool, void* user, int32_t* out,
                   std::string& err) {
    const bool measure = spec_measure_;""",
        """bool Verifier::run(int T, const int32_t* tokens, int64_t pos0, PoolMultiFn pool, void* user, int32_t* out,
                   std::string& err) {
#ifdef STRATA_Q4_OPT
    if (pos0 == 0 && strata::kernels::echoroute_is_enabled()) strata::kernels::echoroute_reset_state(cs_);
#endif
    const bool measure = spec_measure_;""",
        "if (pos0 == 0 && strata::kernels::echoroute_is_enabled()) strata::kernels::echoroute_reset_state(cs_);",
        "verify.cpp Verifier::run pos0==0 reset",
    )

    # 4. prefill.cpp - reset_state on pos0==0 + Prefill-Seeded Echo right after route()
    pf_cpp = repo / "engine/src/prefill/prefill.cpp"
    patch_once(
        pf_cpp,
        '#include "strata/prefill/prefill.hpp"',
        '#include "strata/prefill/prefill.hpp"\n#ifdef STRATA_Q4_OPT\n#include "strata/kernels/native_router.hpp"\n#endif',
        "strata/kernels/native_router.hpp",
        "prefill.cpp include",
    )
    patch_once(
        pf_cpp,
        """bool Prefill::run_impl(const int64_t* tokens, int64_t n, int64_t pos0, std::string& err) {
    err.clear();""",
        """bool Prefill::run_impl(const int64_t* tokens, int64_t n, int64_t pos0, std::string& err) {
#ifdef STRATA_Q4_OPT
    if (pos0 == 0 && impl_ && strata::kernels::echoroute_is_enabled()) {
        strata::kernels::echoroute_reset_state(impl_->cs);
    }
#endif
    err.clear();""",
        "echoroute_reset_state(impl_->cs);",
        "prefill.cpp reset_state",
    )
    patch_once(
        pf_cpp,
        "                    route(m.logits, m.ids, m.w, T, m.g->n_expert, m.cs);",
        """                    route(m.logits, m.ids, m.w, T, m.g->n_expert, m.cs);
#ifdef STRATA_Q4_OPT
                    if (m.g->n_expert == 256 && strata::kernels::echoroute_is_enabled()) {
                        strata::kernels::echoroute_seed_from_prefill(m.ids, (int) l, (int) m.g->n_layers, (int) T, m.cs);
                    }
#endif""",
        "echoroute_seed_from_prefill(",
        "prefill.cpp Prefill-Seeded Echo hook",
    )

    # 5. -1 zero-copy/zero-compute expert skip (verify_kernels.cu, elementwise.cu, native_moe.cu, expert_source.cpp)
    ew_cu = repo / "engine/src/kernels/cuda/elementwise.cu"
    patch_once(
        ew_cu,
        "        if (d_res == nullptr || id < 0 || id >= n_expert || d_res[id] < 0) any_miss = 1;",
        "        if (id != -1 && (d_res == nullptr || id < 0 || id >= n_expert || d_res[id] < 0)) any_miss = 1;",
        "if (id != -1 && (d_res == nullptr",
        "elementwise.cu doorbell_publish_res_kernel skip -1",
    )
    vk_cu = repo / "engine/src/kernels/cuda/verify_kernels.cu"
    patch_once(
        vk_cu,
        """        if constexpr (!AllowPartial) {
            if (slot < 0) atomicOr(&s_bad, 1);
        }""",
        """        if constexpr (!AllowPartial) {
            if (eid >= 0 && slot < 0) atomicOr(&s_bad, 1);
        }""",
        "if (eid >= 0 && slot < 0) atomicOr(&s_bad, 1);",
        "verify_kernels.cu skip -1 s_bad",
    )
    patch_once(
        vk_cu,
        """    if (tid < n) {
        for (int j = 0; j < n; ++j) {""",
        """    if (tid < n && eid >= 0) {
        for (int j = 0; j < n; ++j) {""",
        "if (tid < n && eid >= 0) {",
        "verify_kernels.cu skip -1 dedup",
    )
    patch_once(
        vk_cu,
        """    if (tid < n && (!AllowPartial || slot >= 0)) {
        const int fj_warp = first_j >> 5;""",
        """    if (tid < n && eid >= 0 && (!AllowPartial || slot >= 0)) {
        const int fj_warp = first_j >> 5;""",
        "if (tid < n && eid >= 0 && (!AllowPartial || slot >= 0)) {",
        "verify_kernels.cu skip -1 dst/tok",
    )
    patch_once(
        vk_cu,
        "        const int final_entries = AllowPartial ? entries : n;",
        "        const int final_entries = entries;",
        "const int final_entries = entries;",
        "verify_kernels.cu final_entries",
    )
    patch_once(
        vk_cu,
        """    if (__any_sync(0xffffffffu, lane < n && slot < 0)) {
        if (lane == 0) {
            if (skip != nullptr) *skip = 0;
            else {
                pl[0] = 0; pl[1] = 0; pl[2] = 0;
                if (plan_err != nullptr) { *plan_err = 1; __threadfence_system(); }
            }
        }
        return;
    }
    int32_t* counts = pl;
    int32_t* start = pl + 4;
    int32_t* dst = start + capx + 1;
    int32_t* tok = dst + capx;
    const long long ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
    unsigned long long* ptr = (unsigned long long*) (pl + ptr_off);
    int32_t* start2 = pl + ptr_off + 4 * capx;

    // Fast path for T == 1 (n == k): all k top experts of one token are strictly distinct!
    if (n == k) {
        if (lane < n) {
            ptr[lane] = (unsigned long long) (cache_base + (slot_off ? (size_t) slot_off[slot] : (size_t) slot * (size_t) blob));
            start[lane] = lane;
            dst[lane] = lane;
            tok[lane] = 0;
        }
        if (lane == 0) {
            start[n] = n;
            start2[0] = n;
            counts[0] = n;
            counts[1] = n;
            counts[2] = 0;
            if (skip != nullptr) { __threadfence(); *skip = ring; }
        }
        return;
    }

    // T == 2..4 (n <= 32): single-cycle Ampere __match_any_sync grouping, zero shared memory, zero barriers!
    const unsigned active = (n == 32) ? 0xffffffffu : ((1u << n) - 1u);
    const unsigned match = __match_any_sync(0xffffffffu, eid) & active;
    const int first_j = (lane < n) ? (__ffs(match) - 1) : lane;
    const bool is_first = (lane < n) && (first_j == lane);
    const int rank_in_group = (lane < n) ? __popc(match & ((1u << lane) - 1u)) : 0;
    const int my_cnt = is_first ? __popc(match) : 0;
    const int my_pack = (my_cnt << 16) | (is_first ? 1 : 0);
    int pref = my_pack;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const int up = __shfl_up_sync(0xffffffffu, pref, d);
        if (lane >= d) pref += up;
    }
    const int excl = pref - my_pack;
    const int fj_tot = __shfl_sync(0xffffffffu, excl, first_j);
    if (is_first) {
        const int grp_idx = excl & 0xffff;
        const int ent_start = excl >> 16;
        ptr[grp_idx] = (unsigned long long) (cache_base + (slot_off ? (size_t) slot_off[slot] : (size_t) slot * (size_t) blob));
        start[grp_idx] = ent_start;
    }
    if (lane < n) {
        const int out_idx = (fj_tot >> 16) + rank_in_group;
        dst[out_idx] = lane;
        tok[out_idx] = lane / k;
    }
    const int groups = __shfl_sync(0xffffffffu, pref, 31) & 0xffff;
    if (lane == 0) {
        start[groups] = n;
        start2[0] = n;
        counts[0] = groups;
        counts[1] = n;
        counts[2] = 0;
        if (skip != nullptr) { __threadfence(); *skip = ring; }
    }""",
        """    if (__any_sync(0xffffffffu, lane < n && eid >= 0 && slot < 0)) {
        if (lane == 0) {
            if (skip != nullptr) *skip = 0;
            else {
                pl[0] = 0; pl[1] = 0; pl[2] = 0;
                if (plan_err != nullptr) { *plan_err = 1; __threadfence_system(); }
            }
        }
        return;
    }
    int32_t* counts = pl;
    int32_t* start = pl + 4;
    int32_t* dst = start + capx + 1;
    int32_t* tok = dst + capx;
    const long long ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
    unsigned long long* ptr = (unsigned long long*) (pl + ptr_off);
    int32_t* start2 = pl + ptr_off + 4 * capx;

    // Fast path for T == 1 (n == k) with no pruned entries
    if (n == k && !__any_sync(0xffffffffu, lane < n && eid < 0)) {
        if (lane < n) {
            ptr[lane] = (unsigned long long) (cache_base + (slot_off ? (size_t) slot_off[slot] : (size_t) slot * (size_t) blob));
            start[lane] = lane;
            dst[lane] = lane;
            tok[lane] = 0;
        }
        if (lane == 0) {
            start[n] = n;
            start2[0] = n;
            counts[0] = n;
            counts[1] = n;
            counts[2] = 0;
            if (skip != nullptr) { __threadfence(); *skip = ring; }
        }
        return;
    }

    // T == 1..4 (n <= 32, supports pruned eid == -1): single-cycle Ampere __match_any_sync grouping
    const bool valid = (lane < n && eid >= 0);
    const unsigned active = __ballot_sync(0xffffffffu, valid);
    const unsigned match = __match_any_sync(0xffffffffu, eid) & active;
    const int first_j = valid ? (__ffs(match) - 1) : lane;
    const bool is_first = valid && (first_j == lane);
    const int rank_in_group = valid ? __popc(match & ((1u << lane) - 1u)) : 0;
    const int my_cnt = is_first ? __popc(match) : 0;
    const int my_pack = (my_cnt << 16) | (is_first ? 1 : 0);
    int pref = my_pack;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const int up = __shfl_up_sync(0xffffffffu, pref, d);
        if (lane >= d) pref += up;
    }
    const int excl = pref - my_pack;
    const int fj_tot = __shfl_sync(0xffffffffu, excl, first_j);
    if (is_first) {
        const int grp_idx = excl & 0xffff;
        const int ent_start = excl >> 16;
        ptr[grp_idx] = (unsigned long long) (cache_base + (slot_off ? (size_t) slot_off[slot] : (size_t) slot * (size_t) blob));
        start[grp_idx] = ent_start;
    }
    if (valid) {
        const int out_idx = (fj_tot >> 16) + rank_in_group;
        dst[out_idx] = lane;
        tok[out_idx] = lane / k;
    }
    const int tot_pack = __shfl_sync(0xffffffffu, pref, 31);
    const int groups = tot_pack & 0xffff;
    const int n_kept = tot_pack >> 16;
    if (lane == 0) {
        start[groups] = n_kept;
        start2[0] = n_kept;
        counts[0] = groups;
        counts[1] = n_kept;
        counts[2] = 0;
        if (skip != nullptr) { __threadfence(); *skip = ring; }
    }""",
        "const unsigned active = __ballot_sync(0xffffffffu, valid);",
        "verify_kernels.cu resident_plan_warp_kernel -1 skip",
    )

    nm_cu = repo / "engine/src/kernels/cuda/native_moe.cu"
    patch_once(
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
        "if (w0 != 0.0f)",
        "native_moe.cu combine zero-skip",
    )
    patch_once(
        nm_cu,
        """    const float4 p0 = parts4[c4];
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
        """    float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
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
        "if (w != 0.0f) {\n            const float4 p = parts4",
        "native_moe.cu combine_k10_vec4 zero-skip",
    )

    es_cpp = repo / "engine/src/core/expert_source.cpp"
    patch_once(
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
        "if (e == -1) {\n            std::memset(out + (size_t) i",
        "expert_source.cpp single -1 skip",
    )
    patch_once(
        es_cpp,
        "        for (int q = 0; q < nd; ++q) skip_d[q] = false;",
        "        for (int q = 0; q < nd; ++q) skip_d[q] = (ids[distinct[q]] == -1);",
        "skip_d[q] = (ids[distinct[q]] == -1);",
        "expert_source.cpp multi skip_d",
    )
    patch_once(
        es_cpp,
        """            kind[i] = (e >= 0 && e < d.n_expert && d.host_res != nullptr &&
                       d.host_res[(size_t) d.layers * (size_t) d.n_expert + (size_t) e] >= 0) ? 0""",
        """            kind[i] = (e == -1) ? -2
                    : (e >= 0 && e < d.n_expert && d.host_res != nullptr &&
                       d.host_res[(size_t) d.layers * (size_t) d.n_expert + (size_t) e] >= 0) ? 0""",
        "kind[i] = (e == -1) ? -2",
        "expert_source.cpp multi kind -2",
    )
    patch_once(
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
        "if (e == -1) {\n                std::memset(row, 0",
        "expert_source.cpp multi row zero",
    )

    # 6. window_rule.hpp - MoE-Survival cumulative probability stopping (STRATA_MOE_SURVIVAL=theta)
    wr_hpp = repo / "engine/include/strata/spec/window_rule.hpp"
    patch_once(
        wr_hpp,
        """inline int choose_window(const WindowRuleIn& in) {
    int T = in.start;
    if (cost_window_applies(in.use_mtp, in.spec_cost, in.df2_active, in.first_window)) {
        T = std::clamp(in.chain_rows, 1, in.cap);
    } else if (in.draft_on && in.spec_min_p > 0.0 && in.dprob != nullptr) {
        T = 1;
        while (T < in.cap && in.dprob[T - 1] >= (float) in.spec_min_p) ++T;
    }""",
        """inline double moe_survival_threshold() {
    static const double v = [] {
        const char* e = std::getenv("STRATA_MOE_SURVIVAL");
        return (e && e[0]) ? std::atof(e) : 0.0;
    }();
    return v;
}

inline int choose_window(const WindowRuleIn& in) {
    int T = in.start;
    const double surv_thr = moe_survival_threshold();
    if (cost_window_applies(in.use_mtp, in.spec_cost, in.df2_active, in.first_window)) {
        T = std::clamp(in.chain_rows, 1, in.cap);
    } else if (in.draft_on && !in.df2_active && surv_thr > 0.0 && in.dprob != nullptr) {
        T = 1;
        double surv = 1.0;
        while (T < in.cap && (surv *= (double) in.dprob[T - 1]) >= surv_thr) ++T;
    } else if (in.draft_on && in.spec_min_p > 0.0 && in.dprob != nullptr) {
        T = 1;
        while (T < in.cap && in.dprob[T - 1] >= (float) in.spec_min_p) ++T;
    }""",
        "moe_survival_threshold()",
        "window_rule.hpp MoE-Survival Stopping",
    )

    # 7. mtp.hpp + mtp.cpp - Dynamic-d2t (30K static + 2K prompt & rolling online OOV) + MoE-Survival + LDCA Kd
    mtp_hpp = repo / "engine/include/strata/core/mtp.hpp"
    patch_once(
        mtp_hpp,
        """    bool idle(std::string& err) {
        if (cs_ && cudaStreamSynchronize(cs_) != cudaSuccess) { err = "mtp: its stream failed"; return false; }
        return true;
    }""",
        """    bool idle(std::string& err) {
        if (cs_ && cudaStreamSynchronize(cs_) != cudaSuccess) { err = "mtp: its stream failed"; return false; }
        return true;
    }
    // Dynamic-d2t (STRATA_DYN_D2T=K): 0-train prompt + rolling online OOV hot-insertion into tail slots of dhead_/dvocab_
    void dyn_vocab_reset_and_seed(const int64_t* prompt_ids, int64_t n);
    void dyn_vocab_observe(int32_t tok);""",
        "dyn_vocab_reset_and_seed",
        "mtp.hpp Dynamic-d2t public methods",
    )
    patch_once(
        mtp_hpp,
        """    std::map<std::vector<uintptr_t>, cudaGraphExec_t> bm_graphs_;
    std::map<std::vector<uintptr_t>, uint64_t> bm_used_;
    uint64_t bm_tick_ = 0;
};""",
        """    std::map<std::vector<uintptr_t>, cudaGraphExec_t> bm_graphs_;
    std::map<std::vector<uintptr_t>, uint64_t> bm_used_;
    uint64_t bm_tick_ = 0;

    // Dynamic-d2t state (0 B when STRATA_DYN_D2T=0)
    int64_t dyn_slots_ = 0;
    int64_t dyn_static_ = 0;
    int64_t dyn_cursor_ = 0;
    bool dyn_ready_ = false;
    std::vector<int32_t> dyn_tok2slot_;
    std::vector<uint8_t> dyn_in_buf_;
    std::vector<uint8_t> dyn_out_buf_;
    std::vector<float> dyn_f32_buf_;
    uint64_t dyn_ins_prompt_ = 0;
    uint64_t dyn_ins_online_ = 0;
    uint64_t dyn_reqs_ = 0;
    void dyn_vocab_init_if_needed();
    void dyn_vocab_insert_batch(const std::vector<int32_t>& oov_toks, bool is_prompt);
};""",
        "dyn_tok2slot_",
        "mtp.hpp Dynamic-d2t state fields",
    )

    mtp_cpp = repo / "engine/src/core/mtp.cpp"
    # LDCA STRATA_MTP_TOPK=Kd
    patch_once(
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
        "native_router_topk_logits_kd",
        "mtp.cpp LDCA Kd router",
    )
    patch_once(
        mtp_cpp,
        """        g_mp.stamp(9, cs);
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
        }""",
        """        g_mp.stamp(9, cs);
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
        }""",
        "const int64_t K_eff =",
        "mtp.cpp LDCA Kd grouped expert",
    )
    patch_once(
        mtp_cpp,
        """                if (native_moe_combine_enabled())
                    native_moe_combine(parts_ + (size_t) t * K * N, w_ + t * K, shared_ + t * N, y_ + t * N, N, K, cs);
                else
                    moe_combine(parts_ + (size_t) t * K * N, w_ + t * K, shared_ + t * N, y_ + t * N, N, K, cs);
            }
            if (!fuse_head_gr && no_multi_gr)
                gr_write(R_ + (size_t) t * HC * N, y_ + t * N, inj2_ + t * HC, gs, R_ + (size_t) t * HC * N, cs);
        }
        if (T > 1 && native_moe_combine_enabled())
            native_moe_combine_multi(parts_, w_, shared_, y_, N, K, T, cs);""",
        """                if (native_moe_combine_enabled())
                    native_moe_combine(parts_ + (size_t) t * K_eff * N, w_ + t * K_eff, shared_ + t * N, y_ + t * N, N, K_eff, cs);
                else
                    moe_combine(parts_ + (size_t) t * K_eff * N, w_ + t * K_eff, shared_ + t * N, y_ + t * N, N, K_eff, cs);
            }
            if (!fuse_head_gr && no_multi_gr)
                gr_write(R_ + (size_t) t * HC * N, y_ + t * N, inj2_ + t * HC, gs, R_ + (size_t) t * HC * N, cs);
        }
        if (T > 1 && native_moe_combine_enabled())
            native_moe_combine_multi(parts_, w_, shared_, y_, N, K_eff, T, cs);""",
        "native_moe_combine_multi(parts_, w_, shared_, y_, N, K_eff, T, cs);",
        "mtp.cpp LDCA Kd combine",
    )

    # MoE-Survival Stopping inside MtpDrafter::draft()
    patch_once(
        mtp_cpp,
        """    int n = 0;
    if (min_p <= 0.0f && !chain_rule_ && max_steps > 0) {""",
        """    static const float moe_surv_thr = [] {
        const char* e = std::getenv("STRATA_MOE_SURVIVAL");
        return (e && e[0]) ? std::strtof(e, nullptr) : 0.0f;
    }();
    int n = 0;
    if (min_p <= 0.0f && moe_surv_thr <= 0.0f && !chain_rule_ && max_steps > 0) {""",
        "moe_surv_thr",
        "mtp.cpp MoE-Survival gate check",
    )
    patch_once(
        mtp_cpp,
        """        float pj = ((volatile float*) h_prob_)[0];
        if (probs) probs[0] = pj;
        n = 1;
        for (int j = 1; j < max_steps && (chain_rule_ ? chain_rule_(j - 1, pj) : pj >= min_p); ++j) {""",
        """        float pj = ((volatile float*) h_prob_)[0];
        if (probs) probs[0] = pj;
        float surv = pj;
        n = 1;
        auto keep_going = [&](int step_done, float p_cur) -> bool {
            if (chain_rule_) return chain_rule_(step_done, p_cur);
            if (moe_surv_thr > 0.0f) return surv >= moe_surv_thr;
            return p_cur >= min_p;
        };
        for (int j = 1; j < max_steps && keep_going(j - 1, pj); ++j) {""",
        "auto keep_going =",
        "mtp.cpp MoE-Survival loop condition",
    )
    patch_once(
        mtp_cpp,
        """            pj = ((volatile float*) h_prob_)[j];
            if (probs) probs[j] = pj;
            ++n;""",
        """            pj = ((volatile float*) h_prob_)[j];
            if (probs) probs[j] = pj;
            surv *= pj;
            ++n;""",
        "surv *= pj;",
        "mtp.cpp MoE-Survival update",
    )

    # Dynamic-d2t implementation at end of mtp.cpp
    patch_once(
        mtp_cpp,
        """bool MtpDrafter::make_q4_head(std::string& err) {""",
        """static int dyn_d2t_env() {
    static const int v = [] {
        const char* e = std::getenv("STRATA_DYN_D2T");
        return (e && e[0]) ? std::atoi(e) : 0;
    }();
    return v;
}

void MtpDrafter::dyn_vocab_init_if_needed() {
    if (dyn_ready_) return;
    dyn_ready_ = true;
    const int req_slots = dyn_d2t_env();
    if (req_slots <= 0 || !owns_draft_head_ || dhead_ == nullptr || dvocab_ == nullptr || head_ == nullptr || g_ == nullptr) return;
    if (n_dvocab_ <= req_slots + 1024 || dvocab_host_.size() != (size_t) n_dvocab_) return;
#ifdef STRATA_MTP_Q4
    const bool ok_fmt = (dhead_type_ == GGML_Q4_0) || (dhead_plain_ && dhead_type_ == head_->type());
#else
    const bool ok_fmt = (dhead_plain_ && dhead_type_ == head_->type());
#endif
    if (!ok_fmt) {
        std::fprintf(stderr, "strata dyn-d2t: unsupported dhead format (type=%d plain=%d), disabled\\n", dhead_type_, (int) dhead_plain_);
        return;
    }
    dyn_slots_ = req_slots;
    dyn_static_ = n_dvocab_ - dyn_slots_;
    dyn_cursor_ = 0;
    dyn_tok2slot_.assign((size_t) n_vocab_, -1);
    for (int64_t i = 0; i < n_dvocab_; ++i) {
        const int32_t tid = dvocab_host_[(size_t) i];
        if (tid >= 0 && tid < n_vocab_) dyn_tok2slot_[(size_t) tid] = (int32_t) i;
    }
    std::fprintf(stderr, "strata dyn-d2t: ENABLED static=%lld dynamic=%lld total=%lld dhead_type=%d\\n",
                 (long long) dyn_static_, (long long) dyn_slots_, (long long) n_dvocab_, dhead_type_);
}

void MtpDrafter::dyn_vocab_insert_batch(const std::vector<int32_t>& oov_toks, bool is_prompt) {
    if (oov_toks.empty() || dyn_slots_ <= 0) return;
    const OnDevice on_device(device_);
    const int64_t N = g_->n_embd;
    const size_t in_row = head_->row_bytes();
    const bool is_q4 = (dhead_type_ == GGML_Q4_0 && head_->type() != GGML_Q4_0);
    const size_t out_row = is_q4 ? ((size_t) (N / 32) * 18) : in_row;
    const uint8_t* h_base = (const uint8_t*) head_->weights();
    if (h_base == nullptr) return;

    if (dyn_in_buf_.size() < in_row) dyn_in_buf_.resize(in_row);
    if (dyn_out_buf_.size() < out_row) dyn_out_buf_.resize(out_row);
    if (dyn_f32_buf_.size() < (size_t) N) dyn_f32_buf_.resize((size_t) N);

    for (int32_t tid : oov_toks) {
        if (tid < 0 || tid >= n_vocab_) continue;
        if (dyn_tok2slot_[(size_t) tid] >= 0) continue;
        const int64_t slot = dyn_static_ + dyn_cursor_;
        dyn_cursor_ = (dyn_cursor_ + 1) % dyn_slots_;
        const int32_t prev_tid = dvocab_host_[(size_t) slot];
        if (prev_tid >= 0 && prev_tid < n_vocab_ && dyn_tok2slot_[(size_t) prev_tid] == (int32_t) slot) {
            dyn_tok2slot_[(size_t) prev_tid] = -1;
        }
        dvocab_host_[(size_t) slot] = tid;
        dyn_tok2slot_[(size_t) tid] = (int32_t) slot;

        if (!is_q4) {
            cudaMemcpyAsync(dhead_ + (size_t) slot * out_row, h_base + (size_t) tid * in_row, in_row, cudaMemcpyDeviceToDevice, cs_);
        } else {
#ifdef STRATA_MTP_Q4
            if (cudaMemcpy(dyn_in_buf_.data(), h_base + (size_t) tid * in_row, in_row, cudaMemcpyDeviceToHost) == cudaSuccess) {
                if (mtp_to_float(head_->type(), dyn_in_buf_.data(), dyn_f32_buf_.data(), N)) {
                    mtp_quant_q4_0(dyn_f32_buf_.data(), dyn_out_buf_.data(), N);
                    cudaMemcpyAsync(dhead_ + (size_t) slot * out_row, dyn_out_buf_.data(), out_row, cudaMemcpyHostToDevice, cs_);
                }
            }
#endif
        }
        cudaMemcpyAsync(dvocab_ + slot, &dvocab_host_[(size_t) slot], sizeof(int32_t), cudaMemcpyHostToDevice, cs_);
        if (is_prompt) ++dyn_ins_prompt_;
        else ++dyn_ins_online_;
    }
}

void MtpDrafter::dyn_vocab_reset_and_seed(const int64_t* prompt_ids, int64_t n) {
    dyn_vocab_init_if_needed();
    if (dyn_slots_ <= 0 || prompt_ids == nullptr || n <= 0) return;
    ++dyn_reqs_;
    std::vector<int32_t> oov;
    oov.reserve(256);
    for (int64_t i = 0; i < n; ++i) {
        const int64_t id = prompt_ids[i];
        if (id >= 0 && id < n_vocab_ && dyn_tok2slot_[(size_t) id] < 0) {
            oov.push_back((int32_t) id);
            if ((int64_t) oov.size() >= dyn_slots_) break;
        }
    }
    if (!oov.empty()) {
        dyn_vocab_insert_batch(oov, true);
        cudaStreamSynchronize(cs_);
    }
}

void MtpDrafter::dyn_vocab_observe(int32_t tok) {
    if (dyn_slots_ <= 0 || tok < 0 || tok >= n_vocab_) return;
    if (dyn_tok2slot_[(size_t) tok] >= 0) return;
    std::vector<int32_t> one(1, tok);
    dyn_vocab_insert_batch(one, false);
}

bool MtpDrafter::make_q4_head(std::string& err) {""",
        "MtpDrafter::dyn_vocab_reset_and_seed",
        "mtp.cpp Dynamic-d2t implementation",
    )
    # Log Dynamic-d2t stats in destructor
    patch_once(
        mtp_cpp,
        "    if (owns_draft_head_ && dhead_) {",
        """    if (dyn_slots_ > 0 && dyn_reqs_ > 0) {
        std::fprintf(stderr, "[Dynamic-d2t] reqs=%llu prompt_inserts=%llu online_inserts=%llu slots=%lld\\n",
                     (unsigned long long) dyn_reqs_, (unsigned long long) dyn_ins_prompt_,
                     (unsigned long long) dyn_ins_online_, (long long) dyn_slots_);
        std::fflush(stderr);
    }
    if (owns_draft_head_ && dhead_) {""",
        "[Dynamic-d2t] reqs=",
        "mtp.cpp Dynamic-d2t diagnostics",
    )

    # 8. generate.cpp - Wire Dynamic-d2t seed at request start & online observe on committed tokens in --serve
    gen_cpp = repo / "engine/src/program/generate.cpp"
    patch_once(
        gen_cpp,
        """            const int64_t rounds_at_start = rounds;
            for (int64_t i = 0; i < p; ++i) consumed.push_back((int32_t) ids[(size_t) i]);""",
        """            const int64_t rounds_at_start = rounds;
            for (int64_t i = 0; i < p; ++i) consumed.push_back((int32_t) ids[(size_t) i]);
            if (use_mtp) mtp.dyn_vocab_reset_and_seed(ids.data(), p);""",
        "mtp.dyn_vocab_reset_and_seed(ids.data(), p);",
        "generate.cpp Dynamic-d2t prompt seed",
    )
    patch_once(
        gen_cpp,
        """                int a = merged ? T - 1 : 0;   // a merged window commits every row, as the prompt windows do
                while (a < T - 1 && window[(size_t) a + 1] == outv[(size_t) a]) ++a;""",
        """                int a = merged ? T - 1 : 0;   // a merged window commits every row, as the prompt windows do
                while (a < T - 1 && window[(size_t) a + 1] == outv[(size_t) a]) ++a;
                if (use_mtp && !merged) {
                    for (int di = 0; di <= a; ++di) mtp.dyn_vocab_observe(outv[(size_t) di]);
                }""",
        "mtp.dyn_vocab_observe(outv[(size_t) di]);",
        "generate.cpp Dynamic-d2t online observe",
    )

    # 9. qwen4_split_gguf.py multi-shard support (idempotent)
    sp_py = repo / "terminal/tools/qwen4_split_gguf.py"
    if sp_py.exists():
        txt = sp_py.read_text(encoding="utf-8")
        if 'nargs="+"' not in txt and 'ap.add_argument("--gguf", required=True, help="the model\'s shard 1")' in txt:
            patch_once(
                sp_py,
                '''    ap.add_argument("--gguf", required=True, help="the model's shard 1")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    src = Path(a.gguf)
    r = gguf.GGUFReader(str(src))''',
                '''    ap.add_argument("--gguf", required=True, nargs="+", help="one or more model shards (shard 1 first)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    srcs = [Path(p) for p in a.gguf]
    readers = [gguf.GGUFReader(str(p)) for p in srcs]
    r = readers[0]''',
                'nargs="+"',
                "qwen4_split_gguf.py nargs",
            )
            patch_once(
                sp_py,
                "    for t in r.tensors:",
                "    all_tensors = [t for rr in readers for t in rr.tensors]\n    for t in all_tensors:",
                "all_tensors =",
                "qwen4_split_gguf.py all_tensors",
            )

    print("=== ALL ZERO-TRAINING WAVE 2 PATCHES APPLIED CLEANLY ===")


if __name__ == "__main__":
    main()
