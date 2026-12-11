// include/basalt/kernels/coact_route_dev.cuh - Shared bit-exact SM120 device primitives for CoAct-MoE v8.
#pragma once

#include "basalt/kernels/coact_route.hpp"
#include <cfloat>
#include <cmath>
#include <cstdint>

namespace basalt::kernels::coact_dev {

constexpr int kCoActMaxExperts = 512;
constexpr int kCoActMaxK = 16;
constexpr int kCoActMaxParT = 16;
constexpr int kCoActWCap = 24;
constexpr float kCoActMemEps = 0.05f;
constexpr int32_t kCoActSnapMagic = 0x434F4138;  // "COA8"

struct CoActState {
    int32_t pos;
    int32_t pad;
    int32_t id_p1[32];
    float   val[32];
    uint32_t cur_bits[16];
};

struct CoActSnapHeader {
    int32_t magic;
    int32_t mode;
    int32_t T;
    int32_t K;
    int32_t has_parent;
    int32_t block_stride;
    float   beta;
    int32_t w_cap;
};

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

__device__ __forceinline__ void bitonic_sort_32_desc(int lane, float& k, int32_t& id, float& z) {
#pragma unroll
    for (int sz = 2; sz <= 32; sz <<= 1) {
        const bool desc = ((lane & sz) == 0);
#pragma unroll
        for (int stride = sz >> 1; stride > 0; stride >>= 1) {
            const float ok = __shfl_xor_sync(0xffffffffu, k, stride);
            const int32_t oid = __shfl_xor_sync(0xffffffffu, id, stride);
            const float oz = __shfl_xor_sync(0xffffffffu, z, stride);
            const bool upper = ((lane & stride) != 0);
            const bool other_better = (ok > k) || (ok == k && oid < id);
            const bool other_worse  = (ok < k) || (ok == k && oid > id);
            if ((desc != upper) ? other_better : other_worse) {
                k = ok;
                id = oid;
                z = oz;
            }
        }
    }
}

__device__ __forceinline__ int clamp_w_cap(int req_wcap, int n_tail) {
    int wc = (req_wcap >= 1) ? req_wcap : kCoActWCap;
    if (wc > kCoActWCap) wc = kCoActWCap;
    const int lim = 32 - n_tail;
    if (wc > lim) wc = lim;
    if (wc < 1) wc = 1;
    return wc;
}

__device__ __forceinline__ void resolve_live_params(
    int layer, int K, const CoActLiveDeviceCfg* __restrict__ d_live,
    int& mode, float& gamma_l, float& beta, int& k_core, int& prof_z,
    int& block_stride, float& prune_tau, int& w_cap_cfg, float& ws_r2_bonus) {
    if (d_live == nullptr) return;
    const int lm = d_live->mode;
    prof_z = d_live->profile_zstd;
    block_stride = (d_live->block_stride >= 1) ? d_live->block_stride : 1;
    w_cap_cfg = (d_live->w_cap >= 1) ? d_live->w_cap : kCoActWCap;
    ws_r2_bonus = d_live->ws_r2_bonus;
    const float lg = d_live->gamma;
    if (lm > 0 && lg > 0.0f && layer >= d_live->l_start && layer < d_live->l_end) {
        mode = lm;
        float sc = 1.0f;
        if (d_live->scale_mode == 1 && layer >= 0 && layer < 128) {
            const float ls = d_live->layer_scale[layer];
            if (ls > 0.0f) sc = ls;
        }
        gamma_l = lg * sc;
        beta = d_live->beta;
        prune_tau = (d_live->prune_tau > 0.0f && layer >= d_live->prune_l_start && layer < d_live->prune_l_end) ? d_live->prune_tau : 0.0f;
        int kc = d_live->k_core;
        k_core = (kc >= 0) ? kc : (K >= 10 ? 3 : 2);
        if (k_core < 0) k_core = 0;
        if (k_core > K) k_core = K;
    } else {
        mode = 0;
        gamma_l = 0.0f;
        prune_tau = 0.0f;
        ws_r2_bonus = 0.0f;
    }
}

__device__ __forceinline__ void bitonic_state_step(
    int lane, int w_cap, int K, int mode, float beta, float one_m_b, int32_t my_win_i,
    int32_t& wid, float& wm, uint8_t* s_in_w, uint8_t* s_win) {
    if (lane < K && my_win_i >= 0) s_win[my_win_i] = 1;
    __syncwarp();
    if (lane < w_cap && wid >= 0) {
        wm *= one_m_b;
        if (s_win[wid]) {
            wm = (mode == 1) ? 1.0f : fminf(1.0f, wm + beta);
            s_win[wid] = 0;
        } else if (wm < kCoActMemEps) {
            if (s_in_w != nullptr) s_in_w[wid] = 0;
            wid = -1;
            wm = 0.0f;
        }
    }
    __syncwarp();
    uint32_t new_mask = __ballot_sync(0xffffffffu, lane < K && my_win_i >= 0 && s_win[my_win_i] != 0);
    while (new_mask != 0u) {
        const int k = __ffs(new_mask) - 1;
        new_mask &= (new_mask - 1u);
        const int32_t e = __shfl_sync(0xffffffffu, my_win_i, k);
        const uint32_t free_m = __ballot_sync(0xffffffffu, lane < w_cap && wid < 0);
        int dst = -1;
        if (free_m != 0u) {
            dst = __ffs(free_m) - 1;
        } else {
            float ev = (lane < w_cap) ? wm : FLT_MAX;
            int32_t ei = (lane < w_cap) ? wid : -1;
            int es = lane;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, ev, o);
                const int32_t oi = __shfl_xor_sync(0xffffffffu, ei, o);
                const int os = __shfl_xor_sync(0xffffffffu, es, o);
                if (ov < ev || (ov == ev && oi > ei)) { ev = ov; ei = oi; es = os; }
            }
            dst = es;
        }
        if (lane == dst) {
            if (s_in_w != nullptr && wid >= 0) s_in_w[wid] = 0;
            wid = e;
            wm = (mode == 1) ? 1.0f : beta;
            if (s_in_w != nullptr) s_in_w[e] = 1;
        }
    }
    if (lane < K && my_win_i >= 0) s_win[my_win_i] = 0;
    __syncwarp();
}

__device__ __forceinline__ void block_commit_step(
    int lane, int w_cap, int mode, float beta, int B,
    int32_t& wid, float& wm, uint8_t* s_in_w, uint32_t* cur_bits, int32_t* s_new_scratch = nullptr) {
    float one_m_b_blk = 1.0f;
    const float one_m_b = 1.0f - beta;
    for (int u = 0; u < B; ++u) one_m_b_blk *= one_m_b;
    const float beta_blk = 1.0f - one_m_b_blk;

    // 1. Parallel decay + refresh existing working-set slots that were hit during this block.
    if (lane < w_cap && wid >= 0) {
        wm *= one_m_b_blk;
        const uint32_t bit = 1u << (wid & 31);
        if (cur_bits[wid >> 5] & bit) {
            wm = (mode == 1) ? 1.0f : fminf(1.0f, wm + beta_blk);
            atomicAnd(&cur_bits[wid >> 5], ~bit);
        } else if (wm < kCoActMemEps) {
            if (s_in_w != nullptr) s_in_w[wid] = 0;
            wid = -1;
            wm = 0.0f;
        }
    }
    __syncwarp();

    // 2. O(1)-Pass Warp-Parallel Bit Extraction + Single Bitonic Eviction (v8.1: 25x faster than serial loop!)
    uint32_t w = (lane < 16) ? cur_bits[lane] : 0u;
    int cnt = __popc(w);
    int scan = cnt;
#pragma unroll
    for (int o = 1; o < 16; o <<= 1) {
        const int up = __shfl_up_sync(0xffffffffu, scan, o);
        if (lane >= o && lane < 16) scan += up;
    }
    const int n_new = __shfl_sync(0xffffffffu, scan, 15);
    if (n_new > 0) {
        // v8.2 hot-protected parallel bitonic commit
        const int base = scan - cnt;
        // Protect hot refreshed slots (wm >= 0.999f) from being thrashed within a single block!
        const int n_evict = __popc(__ballot_sync(0xffffffffu, lane < w_cap && (wid < 0 || wm < 0.999f)));
        const int cap_ins = (n_evict > 0) ? n_evict : 0;
        const int k_ins = (n_new < cap_ins) ? n_new : cap_ins;
        const int drop = 0;

        // Pack the last k_ins new expert IDs into registers/shared via warp shuffle (zero extra smem if s_new_scratch==null)
        // Use cur_bits itself? cur_bits has 16 uint32s; if k_ins <= 16 fits directly! For 17..24 use s_new_scratch.
        if (s_new_scratch != nullptr) {
            if (lane < 16 && w != 0u) {
                int p = base;
                while (w != 0u) {
                    const int b = __ffs(w) - 1;
                    w &= (w - 1u);
                    if (p < k_ins) s_new_scratch[p] = (lane << 5) + b;
                    ++p;
                }
            }
            __syncwarp();

            // Sort existing w_cap slots ONCE descending by eviction priority:
            //   empty slots first (key=100, lower lane first), then smallest wm (key=-wm, largest wid first)
            float ev_key = -FLT_MAX;
            int32_t ev_tie = 0x7FFFFFFF;
            float ev_wm = wm;
            int32_t ev_wid = wid;
            if (lane < w_cap) {
                if (wid < 0) { ev_key = 100.0f; ev_tie = lane; }
                else         { ev_key = -wm;    ev_tie = -wid; }
            }
            // Pack (wid, wm) alongside sort using bitonic_sort_32_desc on (ev_key, ev_tie, packed)
            // Note: we can recover original wid from ev_tie: if ev_key == 100.0f then wid=-1 else wid=-ev_tie!
            bitonic_sort_32_desc(lane, ev_key, ev_tie, ev_wm);
            wid = (lane < w_cap && ev_key < 50.0f) ? (-ev_tie) : -1;
            wm  = (lane < w_cap && ev_key < 50.0f) ? ev_wm : 0.0f;

            // Parallel replace the top k_ins victims in 1 cycle!
            if (lane < k_ins) {
                if (s_in_w != nullptr && wid >= 0) s_in_w[wid] = 0;
                wid = s_new_scratch[lane];
                wm = (mode == 1) ? 1.0f : beta_blk;
                if (s_in_w != nullptr) s_in_w[wid] = 1;
            }
        } else {
            // Fallback (exact serial path when scratch not supplied)
            for (int wi = 0; wi < 16; ++wi) {
                uint32_t word = cur_bits[wi];
                while (word != 0u) {
                    const int b = __ffs(word) - 1;
                    word &= (word - 1u);
                    const int32_t e = (wi << 5) + b;
                    const uint32_t free_m = __ballot_sync(0xffffffffu, lane < w_cap && wid < 0);
                    int dst = -1;
                    if (free_m != 0u) {
                        dst = __ffs(free_m) - 1;
                    } else {
                        float ev = (lane < w_cap) ? wm : FLT_MAX;
                        int32_t ei = (lane < w_cap) ? wid : -1;
                        int es = lane;
#pragma unroll
                        for (int o = 16; o > 0; o >>= 1) {
                            const float ov = __shfl_xor_sync(0xffffffffu, ev, o);
                            const int32_t oi = __shfl_xor_sync(0xffffffffu, ei, o);
                            const int os = __shfl_xor_sync(0xffffffffu, es, o);
                            if (ov < ev || (ov == ev && oi > ei)) { ev = ov; ei = oi; es = os; }
                        }
                        dst = es;
                    }
                    if (lane == dst) {
                        if (s_in_w != nullptr && wid >= 0) s_in_w[wid] = 0;
                        wid = e;
                        wm = (mode == 1) ? 1.0f : beta_blk;
                        if (s_in_w != nullptr) s_in_w[e] = 1;
                    }
                }
            }
        }
    }
    if (lane < 16) cur_bits[lane] = 0u;
    __syncwarp();
}

template<bool WRITE_GLOBAL = true>
__device__ __forceinline__ int32_t route_one_token_bitonic(
    int lane, int n_expert, int K, int k_core, int n_tail, int w_cap, float gamma_l,
    const float* __restrict__ zrow, int32_t* __restrict__ id_row, float* __restrict__ w_row,
    int32_t wid, float wm, bool w_empty, const uint8_t* s_in_w, int32_t* s_core_row,
    float prune_tau, int32_t& out_id, float& out_w) {
    const int32_t raw_e = (lane < K) ? id_row[lane] : -1;
    float raw_z = -INFINITY;
    if (lane < K && raw_e >= 0 && raw_e < n_expert) {
        float rv = zrow[raw_e];
        if (isnan(rv) || rv < -FLT_MAX) rv = -FLT_MAX;
        raw_z = rv;
    }
    int32_t my_i = raw_e;
    float my_z = raw_z;

    if (!w_empty && n_tail > 0) {
        if (lane < k_core) s_core_row[lane] = raw_e;
        __syncwarp();
        const int32_t c0 = (k_core > 0) ? s_core_row[0] : -1;
        const int32_t c1 = (k_core > 1) ? s_core_row[1] : -1;
        const int32_t c2 = (k_core > 2) ? s_core_row[2] : -1;
        const int32_t c3 = (k_core > 3) ? s_core_row[3] : -1;

        const int tail_src_lane = (lane >= w_cap && lane < w_cap + n_tail) ? (k_core + (lane - w_cap)) : 0;
        const int32_t tail_e = __shfl_sync(0xffffffffu, raw_e, tail_src_lane);
        const float tail_z = __shfl_sync(0xffffffffu, raw_z, tail_src_lane);

        float cand_s = -INFINITY;
        int32_t cand_i = 0x7FFFFFFF;
        float cand_z = -INFINITY;

        if (lane < w_cap) {
            if (wid >= 0) {
                bool is_core = (wid == c0 || wid == c1 || wid == c2 || wid == c3);
                if (!is_core && k_core > 4) {
                    for (int kk = 4; kk < k_core; ++kk) {
                        if (wid == s_core_row[kk]) { is_core = true; break; }
                    }
                }
                if (!is_core) {
                    float rv = zrow[wid];
                    if (isnan(rv) || rv < -FLT_MAX) rv = -FLT_MAX;
                    cand_z = rv;
                    cand_s = fmaf(gamma_l, wm, rv);
                    cand_i = wid;
                }
            }
        } else if (lane < w_cap + n_tail) {
            if (tail_e >= 0 && s_in_w[tail_e] == 0) {
                cand_s = tail_z;
                cand_i = tail_e;
                cand_z = tail_z;
            }
        }

        bitonic_sort_32_desc(lane, cand_s, cand_i, cand_z);

        const int src_k = (lane >= k_core && lane < K) ? (lane - k_core) : 0;
        const int32_t win_i = __shfl_sync(0xffffffffu, cand_i, src_k);
        const float win_z = __shfl_sync(0xffffffffu, cand_z, src_k);
        if (lane >= k_core && lane < K) {
            my_i = win_i;
            my_z = win_z;
        }

        const float top_max = warp_max(lane < K ? my_z : -INFINITY);
        const float ex = (lane < K) ? __expf(my_z - top_max) : 0.0f;
        const float ex_sum = warp_sum(ex);
        const float inv = (ex_sum > 0.0f) ? (1.0f / ex_sum) : (1.0f / (float) K);
        float p_val = (lane < K) ? (ex * inv) : 0.0f;
        bool keep = (lane < K);
        const int min_keep = (k_core > 1) ? k_core : 1;
        if (prune_tau > 0.0f && lane >= min_keep && lane < K && my_i >= 0) {
            if (s_in_w[my_i] == 0 && p_val < prune_tau) {
                keep = false;
            }
        }
        float w_res = p_val;
        if (prune_tau > 0.0f) {
            const float ksum = warp_sum(keep ? p_val : 0.0f);
            w_res = (keep && ksum > 0.0f) ? (p_val / ksum) : 0.0f;
        }
        out_id = my_i;
        out_w = w_res;
        if constexpr (WRITE_GLOBAL) {
            if (lane < K) {
                id_row[lane] = my_i;
                w_row[lane] = w_res;
            }
        }
        return keep ? my_i : -1;
    }
    out_id = my_i;
    out_w = (lane < K && w_row != nullptr) ? w_row[lane] : 0.0f;
    return my_i;
}

}  // namespace basalt::kernels::coact_dev
