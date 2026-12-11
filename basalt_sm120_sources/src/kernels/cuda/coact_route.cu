// src/kernels/cuda/coact_route.cu - CoAct-MoE v8: Block-Causal Parallel Bitonic SM120 Router & Commit.
#include "basalt/kernels/coact_route.hpp"
#include "basalt/kernels/coact_route_dev.cuh"
#include "basalt/kernels/pdl.hpp"
#include "basalt/log.hpp"

#include <cuda_runtime.h>

#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>
#include <sstream>
#include <string>

namespace basalt::kernels {
namespace {

using namespace coact_dev;
constexpr int kCoActMaxProfileLayers = 128;

__device__ float g_zstd_sum[kCoActMaxProfileLayers];
__device__ unsigned long long g_zstd_cnt[kCoActMaxProfileLayers];

// =================================================================================================
// KERNEL 1 (HERO): CoAct-Block v8 Parallel Zero-Scan Bitonic SM120 PDL Router (standalone fallback)
// =================================================================================================
__global__ void __launch_bounds__(512, 1)
coact_route_block_v6_kernel(const float* __restrict__ logits, int ld, int T, int n_expert, int K,
                            int32_t* __restrict__ ids, float* __restrict__ wgt,
                            float* __restrict__ m_in, float* __restrict__ m_snap,
                            int mode_arg, float gamma_arg, float beta_arg, int k_core_arg,
                            int in_place, int layer, const CoActLiveDeviceCfg* __restrict__ d_live,
                            int prof_z_arg, int block_stride_arg, float prune_tau_arg, int w_cap_arg) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nthreads = blockDim.x;

    int mode = mode_arg;
    float gamma_l = gamma_arg;
    float beta = beta_arg;
    int k_core = k_core_arg;
    int prof_z = prof_z_arg;
    int B = (block_stride_arg >= 1) ? block_stride_arg : 1;
    float prune_tau = prune_tau_arg;
    int w_cap_cfg = (w_cap_arg >= 1) ? w_cap_arg : kCoActWCap;
    float ws_r2_bonus = 0.0f;
    resolve_live_params(layer, K, d_live, mode, gamma_l, beta, k_core, prof_z, B, prune_tau, w_cap_cfg, ws_r2_bonus);

    const bool do_route = (mode > 0 && gamma_l > 0.0f && m_in != nullptr);
    if (!do_route && prof_z == 0) {
        pdl_wait();
        pdl_launch_dependents();
        return;
    }

    __shared__ uint8_t s_in_w[kCoActMaxExperts];
    __shared__ uint8_t s_win[kCoActMaxExperts];
    __shared__ int32_t s_wid[32];
    __shared__ float   s_wm[32];
    __shared__ uint32_t s_cur_bits[16];
    __shared__ int32_t s_pos0;
    __shared__ int32_t s_w_empty;
    __shared__ int32_t s_core_ids[kCoActMaxParT][kCoActMaxK];
    __shared__ int32_t s_out_ids[kCoActMaxParT * kCoActMaxK];
    __shared__ float   s_std_tok[kCoActMaxParT];

    const int n_tail = K - k_core;
    const int w_cap = clamp_w_cap(w_cap_cfg, n_tail);

    if (do_route) {
        auto* iw4 = reinterpret_cast<uint32_t*>(s_in_w);
        auto* wn4 = reinterpret_cast<uint32_t*>(s_win);
        for (int i = tid; i < 128; i += nthreads) {
            iw4[i] = 0u;
            if (B == 1) wn4[i] = 0u;
        }
        const auto* st = reinterpret_cast<const CoActState*>(m_in);
        if (tid < 32) {
            const int32_t w_i = (tid < w_cap) ? (st->id_p1[tid] - 1) : -1;
            const float w_v = (tid < w_cap) ? st->val[tid] : 0.0f;
            s_wid[tid] = w_i;
            s_wm[tid] = w_v;
            if (tid < 16) s_cur_bits[tid] = st->cur_bits[tid];
            if (tid == 0) s_pos0 = st->pos;
        }
        __syncthreads();
        if (tid < w_cap && s_wid[tid] >= 0) s_in_w[s_wid[tid]] = 1;
        if (warp == 0) {
            const bool emp = (__ballot_sync(0xffffffffu, lane < w_cap && s_wid[lane] >= 0) == 0u);
            if (lane == 0) s_w_empty = emp ? 1 : 0;
        }
    }
    __syncthreads();

    pdl_wait();
    pdl_launch_dependents();

    if (prof_z != 0 && warp < T && layer >= 0 && layer < kCoActMaxProfileLayers && n_expert > 1) {
        const float* row = logits + (size_t) warp * (size_t) ld;
        float s1 = 0.0f, s2 = 0.0f;
        for (int e = lane; e < n_expert; e += 32) {
            const float v = row[e];
            if (!isnan(v) && isfinite(v)) { s1 += v; s2 += v * v; }
        }
        s1 = warp_sum(s1);
        s2 = warp_sum(s2);
        if (lane == 0) {
            const float mean = s1 / (float) n_expert;
            const float var = fmaxf(0.0f, s2 / (float) n_expert - mean * mean);
            s_std_tok[warp] = sqrtf(var);
        }
        __syncthreads();
        if (tid == 0) {
            float stot = 0.0f;
            for (int t = 0; t < T; ++t) stot += s_std_tok[t];
            atomicAdd(&g_zstd_sum[layer], stot);
            atomicAdd(&g_zstd_cnt[layer], (unsigned long long) T);
        }
        if (!do_route) return;
    }

    if (B > 1) {
        const int pos0 = s_pos0;
        const int blk_lo = pos0 / B;
        const int blk_hi = (pos0 + T - 1) / B;
        const int my_blk = (pos0 + warp) / B;

        for (int blk = blk_lo; blk <= blk_hi; ++blk) {
            if (warp < T && my_blk == blk) {
                const int32_t wid = (lane < w_cap) ? s_wid[lane] : -1;
                const float   wm  = (lane < w_cap) ? s_wm[lane]  : 0.0f;
                int32_t oid = -1; float ow = 0.0f;
                const int32_t my_i = route_one_token_bitonic<true>(
                    lane, n_expert, K, k_core, n_tail, w_cap, gamma_l,
                    logits + (size_t) warp * (size_t) ld,
                    ids + (size_t) warp * (size_t) K,
                    wgt + (size_t) warp * (size_t) K,
                    wid, wm, (s_w_empty != 0), s_in_w, s_core_ids[warp], prune_tau, oid, ow);
                if (m_snap != nullptr && lane < K) s_out_ids[warp * K + lane] = my_i;
                if ((blk < blk_hi || in_place != 0) && lane < K && my_i >= 0) {
                    atomicOr(&s_cur_bits[my_i >> 5], 1u << (my_i & 31));
                }
            }
            const bool need_commit = (blk < blk_hi) || (in_place != 0 && ((pos0 + T) % B == 0));
            if (need_commit) {
                __syncthreads();
                if (warp == 0) {
                    int32_t wid = (lane < w_cap) ? s_wid[lane] : -1;
                    float   wm  = (lane < w_cap) ? s_wm[lane]  : 0.0f;
                    block_commit_step(lane, w_cap, mode, beta, B, wid, wm, s_in_w, s_cur_bits, &s_core_ids[0][0]);
                    if (lane < w_cap) { s_wid[lane] = wid; s_wm[lane] = wm; }
                    const bool emp = (__ballot_sync(0xffffffffu, lane < w_cap && wid >= 0) == 0u);
                    if (lane == 0) s_w_empty = emp ? 1 : 0;
                }
                __syncthreads();
            }
        }

        if (m_snap != nullptr) {
            __syncthreads();
            if (tid == 0) {
                auto* hdr = reinterpret_cast<CoActSnapHeader*>(m_snap);
                hdr->magic = kCoActSnapMagic;
                hdr->mode = mode;
                hdr->T = T;
                hdr->K = K;
                hdr->has_parent = 0;
                hdr->block_stride = B;
                hdr->beta = beta;
                hdr->w_cap = w_cap;
            }
            int32_t* snap_ids = reinterpret_cast<int32_t*>(m_snap) + (sizeof(CoActSnapHeader) / sizeof(int32_t));
            const int tot = T * K;
            for (int j = tid; j < tot; j += nthreads) snap_ids[j] = s_out_ids[j];
        }

        if (in_place != 0) {
            __syncthreads();
            auto* st = reinterpret_cast<CoActState*>(m_in);
            if (tid < 32) {
                st->id_p1[tid] = (tid < w_cap) ? (s_wid[tid] + 1) : 0;
                st->val[tid]   = (tid < w_cap) ? s_wm[tid] : 0.0f;
                if (tid < 16) st->cur_bits[tid] = s_cur_bits[tid];
                if (tid == 0) st->pos = pos0 + T;
            }
        }
        return;
    }

    if (warp != 0) return;

    int32_t wid = (lane < w_cap) ? s_wid[lane] : -1;
    float   wm  = (lane < w_cap) ? s_wm[lane]  : 0.0f;
    const float one_m_b = 1.0f - beta;

    for (int t = 0; t < T; ++t) {
        const bool w_empty = (__ballot_sync(0xffffffffu, lane < w_cap && wid >= 0) == 0u);
        int32_t oid = -1; float ow = 0.0f;
        const int32_t my_i = route_one_token_bitonic<true>(
            lane, n_expert, K, k_core, n_tail, w_cap, gamma_l,
            logits + (size_t) t * (size_t) ld,
            ids + (size_t) t * (size_t) K,
            wgt + (size_t) t * (size_t) K,
            wid, wm, w_empty, s_in_w, s_core_ids[0], prune_tau, oid, ow);
        if (m_snap != nullptr && lane < K) s_out_ids[t * K + lane] = my_i;
        if (t + 1 < T || in_place != 0) {
            bitonic_state_step(lane, w_cap, K, mode, beta, one_m_b, my_i, wid, wm, s_in_w, s_win);
        }
    }

    if (m_snap != nullptr) {
        __syncwarp();
        if (lane == 0) {
            auto* hdr = reinterpret_cast<CoActSnapHeader*>(m_snap);
            hdr->magic = kCoActSnapMagic;
            hdr->mode = mode;
            hdr->T = T;
            hdr->K = K;
            hdr->has_parent = 0;
            hdr->block_stride = 1;
            hdr->beta = beta;
            hdr->w_cap = w_cap;
        }
        int32_t* snap_ids = reinterpret_cast<int32_t*>(m_snap) + (sizeof(CoActSnapHeader) / sizeof(int32_t));
        const int tot = T * K;
        for (int j = lane; j < tot; j += 32) snap_ids[j] = s_out_ids[j];
    }

    if (in_place != 0 && m_in != nullptr) {
        auto* st = reinterpret_cast<CoActState*>(m_in);
        st->id_p1[lane] = (lane < w_cap) ? (wid + 1) : 0;
        st->val[lane]   = (lane < w_cap) ? wm : 0.0f;
        if (lane == 0) st->pos = s_pos0 + T;
    }
}

__global__ void __launch_bounds__(32, 1)
coact_route_tree_v6_kernel(const float* __restrict__ logits, int ld, int T, int n_expert, int K,
                           int32_t* __restrict__ ids, float* __restrict__ wgt,
                           float* __restrict__ m_in, float* __restrict__ m_snap,
                           int mode_arg, float gamma_arg, float beta_arg, int k_core_arg,
                           const int32_t* __restrict__ parent, int layer,
                           const CoActLiveDeviceCfg* __restrict__ d_live, int prof_z_arg, float prune_tau_arg, int w_cap_arg) {
    const int lane = threadIdx.x;
    int mode = mode_arg;
    float gamma_l = gamma_arg;
    float beta = beta_arg;
    int k_core = k_core_arg;
    int prof_z = prof_z_arg;
    int B_unused = 1;
    float prune_tau = prune_tau_arg;
    int w_cap_cfg = (w_cap_arg >= 1) ? w_cap_arg : kCoActWCap;
    float ws_r2_bonus = 0.0f;
    resolve_live_params(layer, K, d_live, mode, gamma_l, beta, k_core, prof_z, B_unused, prune_tau, w_cap_cfg, ws_r2_bonus);

    const bool do_route = (mode > 0 && gamma_l > 0.0f && m_in != nullptr);
    pdl_wait();
    pdl_launch_dependents();
    if (!do_route) return;

    __shared__ uint8_t s_in_w[kCoActMaxExperts];
    __shared__ uint8_t s_win[kCoActMaxExperts];
    __shared__ int32_t s_core_ids[kCoActMaxK];
    __shared__ int32_t s_tree_wid[kCoActMaxParT][32];
    __shared__ float   s_tree_wm[kCoActMaxParT][32];

    const int n_tail = K - k_core;
    const int w_cap = clamp_w_cap(w_cap_cfg, n_tail);
    const float one_m_b = 1.0f - beta;

    auto* iw4 = reinterpret_cast<uint32_t*>(s_in_w);
    auto* wn4 = reinterpret_cast<uint32_t*>(s_win);
#pragma unroll
    for (int i = 0; i < 4; ++i) { iw4[lane + 32 * i] = 0u; wn4[lane + 32 * i] = 0u; }

    const auto* st0 = reinterpret_cast<const CoActState*>(m_in);
    const int32_t root_wid = (lane < w_cap) ? (st0->id_p1[lane] - 1) : -1;
    const float   root_wm  = (lane < w_cap) ? st0->val[lane] : 0.0f;

    int32_t* snap_ids = (m_snap != nullptr) ? (reinterpret_cast<int32_t*>(m_snap) + (sizeof(CoActSnapHeader) / sizeof(int32_t))) : nullptr;
    int32_t* snap_par = (snap_ids != nullptr) ? (snap_ids + T * K) : nullptr;
    if (m_snap != nullptr && lane == 0) {
        auto* hdr = reinterpret_cast<CoActSnapHeader*>(m_snap);
        hdr->magic = kCoActSnapMagic;
        hdr->mode = mode;
        hdr->T = T;
        hdr->K = K;
        hdr->has_parent = 1;
        hdr->block_stride = 1;
        hdr->beta = beta;
        hdr->w_cap = w_cap;
    }

    for (int t = 0; t < T; ++t) {
        const int p = (parent != nullptr) ? parent[t] : (t - 1);
        if (snap_par != nullptr && lane == 0) snap_par[t] = p;
        int32_t wid = (p >= 0 && p < t) ? s_tree_wid[p][lane] : root_wid;
        float   wm  = (p >= 0 && p < t) ? s_tree_wm[p][lane]  : root_wm;
        if (lane < w_cap && wid >= 0) s_in_w[wid] = 1;
        __syncwarp();
        const bool w_empty = (__ballot_sync(0xffffffffu, lane < w_cap && wid >= 0) == 0u);
        int32_t oid = -1; float ow = 0.0f;
        const int32_t my_i = route_one_token_bitonic<true>(
            lane, n_expert, K, k_core, n_tail, w_cap, gamma_l,
            logits + (size_t) t * (size_t) ld,
            ids + (size_t) t * (size_t) K,
            wgt + (size_t) t * (size_t) K,
            wid, wm, w_empty, s_in_w, s_core_ids, prune_tau, oid, ow);
        if (snap_ids != nullptr && lane < K) snap_ids[t * K + lane] = my_i;
        bitonic_state_step(lane, w_cap, K, mode, beta, one_m_b, my_i, wid, wm, s_in_w, s_win);
        if (t < kCoActMaxParT) { s_tree_wid[t][lane] = wid; s_tree_wm[t][lane] = wm; }
        if (lane < w_cap && wid >= 0) s_in_w[wid] = 0;
        __syncwarp();
    }
}

template<int ITEMS>
__global__ void __launch_bounds__(32)
coact_pre_raw_topk_kernel(const float* __restrict__ logits, int ld, int T, int n_expert, int K,
                          int32_t* __restrict__ ids, float* __restrict__ wgt) {
    const int t = blockIdx.x;
    if (t >= T) return;
    const int lane = threadIdx.x;
    const float* zrow = logits + (size_t) t * (size_t) ld;
    float v[ITEMS];
    int32_t id[ITEMS];
#pragma unroll
    for (int i = 0; i < ITEMS; ++i) {
        const int e = lane + 32 * i;
        id[i] = e;
        if (e < n_expert) {
            float val = zrow[e];
            if (isnan(val) || val < -FLT_MAX) val = -FLT_MAX;
            v[i] = val;
        } else {
            v[i] = -INFINITY;
        }
    }
    int32_t my_i = -1;
    float my_z = -INFINITY;
    for (int k = 0; k < K; ++k) {
        float bv = -INFINITY;
        int32_t bi = 0x7FFFFFFF;
#pragma unroll
        for (int i = 0; i < ITEMS; ++i) {
            if (v[i] > bv || (v[i] == bv && id[i] < bi)) { bv = v[i]; bi = id[i]; }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == k) { my_i = bi; my_z = bv; }
#pragma unroll
        for (int i = 0; i < ITEMS; ++i) if (id[i] == bi) v[i] = -INFINITY;
    }
    const float tmax = warp_max(lane < K ? my_z : -INFINITY);
    const float ex = (lane < K) ? __expf(my_z - tmax) : 0.0f;
    const float esum = warp_sum(ex);
    const float inv = (esum > 0.0f) ? (1.0f / esum) : (1.0f / (float) K);
    if (lane < K) {
        ids[t * K + lane] = my_i;
        wgt[t * K + lane] = ex * inv;
    }
}

__global__ void __launch_bounds__(32, 1)
coact_commit_layers_kernel(float* __restrict__ m_state, const float* __restrict__ m_snap,
                           int n_layers, int n_expert, int max_t,
                           const int32_t* __restrict__ slot_dev, int slot_host,
                           const CoActLiveDeviceCfg* __restrict__ d_live) {
    if (d_live != nullptr && (d_live->mode <= 0 || d_live->gamma <= 0.0f)) return;
    const int l = blockIdx.x;
    if (l >= n_layers) return;
    const int slot = (slot_dev != nullptr) ? *slot_dev : slot_host;
    if (slot < 0 || slot >= max_t) return;

    const float* layer_snap = m_snap + (size_t) l * (size_t) max_t * (size_t) n_expert;
    const auto* hdr = reinterpret_cast<const CoActSnapHeader*>(layer_snap);
    if (hdr->magic != kCoActSnapMagic || slot >= hdr->T) return;

    const int lane = threadIdx.x;
    __shared__ uint8_t s_win[kCoActMaxExperts];
    __shared__ uint32_t s_cur_bits[16];
    __shared__ int32_t s_new_buf[32];
    __shared__ int32_t s_path[kCoActMaxParT];
    __shared__ int s_path_len;

    const int B = hdr->block_stride;
    const int w_cap = (hdr->w_cap >= 1 && hdr->w_cap <= kCoActWCap) ? hdr->w_cap : kCoActWCap;
    if (B == 1) {
        auto* wn4 = reinterpret_cast<uint32_t*>(s_win);
#pragma unroll
        for (int i = 0; i < 4; ++i) wn4[lane + 32 * i] = 0u;
    }

    const int32_t* snap_ids = reinterpret_cast<const int32_t*>(layer_snap) + (sizeof(CoActSnapHeader) / sizeof(int32_t));
    if (lane == 0) {
        if (hdr->has_parent == 0) {
            const int len = slot + 1;
            for (int u = 0; u < len; ++u) s_path[u] = u;
            s_path_len = len;
        } else {
            const int32_t* snap_par = snap_ids + hdr->T * hdr->K;
            int32_t rev[kCoActMaxParT];
            int len = 0;
            int cur = slot;
            while (cur >= 0 && cur < hdr->T && len < kCoActMaxParT) {
                rev[len++] = cur;
                cur = snap_par[cur];
            }
            for (int u = 0; u < len; ++u) s_path[u] = rev[len - 1 - u];
            s_path_len = len;
        }
    }

    auto* st = reinterpret_cast<CoActState*>(m_state + (size_t) l * (size_t) n_expert);
    int32_t wid = (lane < w_cap) ? (st->id_p1[lane] - 1) : -1;
    float wm    = (lane < w_cap) ? st->val[lane] : 0.0f;
    if (lane < 16) s_cur_bits[lane] = st->cur_bits[lane];
    int pos = st->pos;
    __syncwarp();

    const int len = s_path_len;
    const int K = hdr->K;
    const int mode = hdr->mode;
    const float beta = hdr->beta;
    const float one_m_b = 1.0f - beta;

    if (B == 1) {
        for (int u = 0; u < len; ++u) {
            const int32_t my_win = (lane < K) ? snap_ids[(size_t) s_path[u] * (size_t) K + lane] : -1;
            bitonic_state_step(lane, w_cap, K, mode, beta, one_m_b, my_win, wid, wm, nullptr, s_win);
        }
        pos += len;
    } else {
        for (int u = 0; u < len; ++u) {
            const int32_t my_win = (lane < K) ? snap_ids[(size_t) s_path[u] * (size_t) K + lane] : -1;
            if (lane < K && my_win >= 0) atomicOr(&s_cur_bits[my_win >> 5], 1u << (my_win & 31));
            __syncwarp();
            pos += 1;
            if ((pos % B) == 0) {
                block_commit_step(lane, w_cap, mode, beta, B, wid, wm, nullptr, s_cur_bits, s_new_buf);
            }
        }
    }

    st->id_p1[lane] = (lane < w_cap) ? (wid + 1) : 0;
    st->val[lane]   = (lane < w_cap) ? wm : 0.0f;
    if (lane < 16) st->cur_bits[lane] = s_cur_bits[lane];
    if (lane == 0) st->pos = pos;
}

__global__ void __launch_bounds__(32)
coact_profile_zstd_warp_kernel(const float* __restrict__ logits, int ld, int T, int n_expert, int layer) {
    if (layer < 0 || layer >= kCoActMaxProfileLayers || n_expert <= 1) return;
    const int lane = threadIdx.x;
    float std_sum = 0.0f;
    for (int t = 0; t < T; ++t) {
        const float* row = logits + (size_t) t * (size_t) ld;
        float s1 = 0.0f, s2 = 0.0f;
        for (int e = lane; e < n_expert; e += 32) {
            const float v = row[e];
            if (!isnan(v) && isfinite(v)) { s1 += v; s2 += v * v; }
        }
        s1 = warp_sum(s1);
        s2 = warp_sum(s2);
        if (lane == 0) {
            const float mean = s1 / (float) n_expert;
            const float var = fmaxf(0.0f, s2 / (float) n_expert - mean * mean);
            std_sum += sqrtf(var);
        }
    }
    if (lane == 0) {
        atomicAdd(&g_zstd_sum[layer], std_sum);
        atomicAdd(&g_zstd_cnt[layer], (unsigned long long) T);
    }
}

void reset_zstd_profile_gpu() {
    float zf[kCoActMaxProfileLayers] = {};
    unsigned long long zc[kCoActMaxProfileLayers] = {};
    (void) cudaMemcpyToSymbol(g_zstd_sum, zf, sizeof(zf));
    (void) cudaMemcpyToSymbol(g_zstd_cnt, zc, sizeof(zc));
}

void dump_zstd_profile_atexit() {
    const char* out_p = std::getenv("BASALT_COACT_ZSTD_OUT");
    coact_dump_zstd_to_file((out_p && out_p[0] != '\0') ? out_p : nullptr);
}

void check_coact(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt coact", "%s: %s", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

struct LiveCfgState {
    std::mutex mu;
    bool initialized = false;
    bool enabled = false;
    std::string path;
    std::string last_body;
    CoActLiveDeviceCfg* h_cfg = nullptr;
    CoActLiveDeviceCfg* d_cfg = nullptr;
};

LiveCfgState& live_state() {
    static LiveCfgState st;
    return st;
}

void init_live_state_locked(LiveCfgState& st) {
    if (st.initialized) return;
    st.initialized = true;
    const char* p = std::getenv("BASALT_COACT_LIVE_CFG");
    if (p == nullptr || p[0] == '\0') {
        st.enabled = false;
        return;
    }
    st.enabled = true;
    st.path = p;
    cudaStreamCaptureMode mode_swap = cudaStreamCaptureModeRelaxed;
    const bool swapped = (cudaThreadExchangeStreamCaptureMode(&mode_swap) == cudaSuccess);
    cudaError_t e = cudaHostAlloc(&st.h_cfg, sizeof(CoActLiveDeviceCfg), cudaHostAllocMapped);
    if (e == cudaSuccess) e = cudaHostGetDevicePointer(&st.d_cfg, st.h_cfg, 0);
    if (swapped) (void) cudaThreadExchangeStreamCaptureMode(&mode_swap);
    if (e != cudaSuccess) {
        basalt::log::error("basalt coact", "cudaHostAlloc/GetDevicePointer live cfg failed: %s", cudaGetErrorString(e));
        std::exit(1);
    }
    const CoActConfig& def = coact_config();
    st.h_cfg->mode = def.mode;
    st.h_cfg->k_core = def.k_core;
    st.h_cfg->l_start = def.l_start;
    st.h_cfg->l_end = def.l_end;
    st.h_cfg->scale_mode = def.scale_mode;
    st.h_cfg->profile_zstd = def.profile_zstd;
    st.h_cfg->block_stride = def.block_stride;
    st.h_cfg->gamma = def.gamma;
    st.h_cfg->beta = def.beta;
    st.h_cfg->prune_tau = def.prune_tau;
    st.h_cfg->prune_l_start = def.prune_l_start;
    st.h_cfg->prune_l_end = def.prune_l_end;
    for (int i = 0; i < 128; ++i) st.h_cfg->layer_scale[i] = def.layer_scale[i];
    basalt::log::info("basalt coact", "BASALT_COACT_LIVE_CFG active (v6 Block-Causal Bitonic): %s", st.path.c_str());
}

void parse_scales_csv(const char* e, float* out, int& n_out) {
    const char* p = e;
    int idx = 0;
    while (*p != '\0' && idx < 128) {
        char* endp = nullptr;
        const float v = std::strtof(p, &endp);
        if (endp == p) break;
        out[idx++] = v;
        p = endp;
        while (*p == ',' || *p == ' ' || *p == ';') ++p;
    }
    n_out = idx;
}

}  // namespace

void coact_dump_zstd_to_file(const char* out_path) {
    (void) cudaDeviceSynchronize();
    float h_sum[kCoActMaxProfileLayers] = {};
    unsigned long long h_cnt[kCoActMaxProfileLayers] = {};
    if (cudaMemcpyFromSymbol(h_sum, g_zstd_sum, sizeof(h_sum)) != cudaSuccess) return;
    if (cudaMemcpyFromSymbol(h_cnt, g_zstd_cnt, sizeof(h_cnt)) != cudaSuccess) return;
    int max_l = -1;
    for (int l = 0; l < kCoActMaxProfileLayers; ++l) {
        if (h_cnt[l] > 0) max_l = l;
    }
    if (max_l < 0) return;
    std::string csv;
    double mean_all = 0.0;
    int n_act = 0;
    char buf[32];
    for (int l = 0; l <= max_l; ++l) {
        const float sd = (h_cnt[l] > 0) ? (h_sum[l] / (float) h_cnt[l]) : 1.0f;
        if (h_cnt[l] > 0) { mean_all += (double) sd; ++n_act; }
        if (l > 0) csv.push_back(',');
        std::snprintf(buf, sizeof(buf), "%.4f", (double) sd);
        csv += buf;
    }
    const double mean_v = n_act > 0 ? mean_all / (double) n_act : 0.0;
    basalt::log::info("basalt coact", "z_raw per-layer std (%d layers, mean=%.4f): %s",
                      max_l + 1, mean_v, csv.c_str());
    if (out_path != nullptr && out_path[0] != '\0') {
        const std::string tmp_p = std::string(out_path) + ".tmp";
        std::ofstream ofs(tmp_p);
        if (ofs) {
            ofs << "n_layers=" << (max_l + 1) << "\n";
            ofs << "mean=" << mean_v << "\n";
            ofs << "csv=" << csv << "\n";
            ofs.close();
            std::rename(tmp_p.c_str(), out_path);
        }
    }
}

const CoActConfig& coact_config() {
    static const CoActConfig cfg = [] {
        CoActConfig c;
        for (int i = 0; i < 128; ++i) c.layer_scale[i] = 1.0f;
        if (const char* e = std::getenv("BASALT_COACT_MODE"); e && e[0] != '\0') {
            const std::string s(e);
            if (s == "max_decay" || s == "1") { c.mode = 1; c.beta = 0.25f; }
            else if (s == "ema" || s == "2")  { c.mode = 2; c.beta = 0.35f; }
            else if (s == "off" || s == "0")  { c.mode = 0; }
        }
        if (const char* e = std::getenv("BASALT_COACT_GAMMA"); e && e[0] != '\0') c.gamma = std::strtof(e, nullptr);
        if (const char* e = std::getenv("BASALT_COACT_BETA"); e && e[0] != '\0') c.beta = std::strtof(e, nullptr);
        if (const char* e = std::getenv("BASALT_COACT_KCORE"); e && e[0] != '\0') c.k_core = std::atoi(e);
        if (const char* e = std::getenv("BASALT_COACT_LSTART"); e && e[0] != '\0') c.l_start = std::atoi(e);
        if (const char* e = std::getenv("BASALT_COACT_LEND"); e && e[0] != '\0') c.l_end = std::atoi(e);
        if (const char* e = std::getenv("BASALT_COACT_SCALE_MODE"); e && e[0] != '\0') c.scale_mode = std::atoi(e);
        if (const char* e = std::getenv("BASALT_COACT_PROFILE_ZSTD"); e && e[0] != '\0') c.profile_zstd = std::atoi(e);
        if (const char* e = std::getenv("BASALT_COACT_BLOCK_STRIDE"); e && e[0] != '\0') c.block_stride = std::max(1, std::atoi(e));
        if (const char* e = std::getenv("BASALT_COACT_WCAP"); e && e[0] != '\0') c.w_cap = std::max(1, std::min(24, std::atoi(e)));
        if (const char* e = std::getenv("BASALT_COACT_PRUNE_TAU"); e && e[0] != '\0') c.prune_tau = std::strtof(e, nullptr);
        if (const char* e = std::getenv("BASALT_COACT_PRUNE_LSTART"); e && e[0] != '\0') c.prune_l_start = std::atoi(e);
        if (const char* e = std::getenv("BASALT_COACT_PRUNE_LEND"); e && e[0] != '\0') c.prune_l_end = std::atoi(e);
        if (const char* e = std::getenv("BASALT_COACT_WS_R2_BONUS"); e && e[0] != '\0') c.ws_r2_bonus = std::strtof(e, nullptr);
        if (const char* e = std::getenv("BASALT_COACT_LAYER_SCALES"); e && e[0] != '\0') {
            parse_scales_csv(e, c.layer_scale, c.n_layer_scales);
            if (c.n_layer_scales > 0 && std::getenv("BASALT_COACT_SCALE_MODE") == nullptr) c.scale_mode = 1;
        }
        if (c.profile_zstd != 0) {
            static std::once_flag once;
            std::call_once(once, [] { std::atexit(dump_zstd_profile_atexit); });
        }
        if (c.active()) {
            basalt::log::info("basalt coact",
                              "CoAct-MoE v8 ON (static): mode=%s gamma=%.4f beta=%.4f kc=%d B=%d wcap=%d layers=[%d,%d) sm=%d ptau=%.3f[%d,%d) wsb=%.3f",
                              c.mode == 1 ? "max_decay" : "ema", (double) c.gamma, (double) c.beta,
                              c.k_core, c.block_stride, c.w_cap, c.l_start, c.l_end, c.scale_mode,
                              (double) c.prune_tau, c.prune_l_start, c.prune_l_end, (double) c.ws_r2_bonus);
        }
        return c;
    }();
    return cfg;
}

bool coact_live_enabled() {
    auto& st = live_state();
    std::lock_guard<std::mutex> lock(st.mu);
    init_live_state_locked(st);
    return st.enabled;
}

const CoActLiveDeviceCfg* coact_live_device_cfg() {
    auto& st = live_state();
    std::lock_guard<std::mutex> lock(st.mu);
    init_live_state_locked(st);
    return st.enabled ? st.d_cfg : nullptr;
}

void coact_refresh_live_config() {
    auto& st = live_state();
    std::lock_guard<std::mutex> lock(st.mu);
    init_live_state_locked(st);
    if (!st.enabled) return;

    std::ifstream f(st.path);
    if (!f) return;
    std::string body((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    if (body == st.last_body) return;
    st.last_body = body;

    CoActLiveDeviceCfg next{};
    next.mode = 0;
    next.k_core = -1;
    next.l_start = 0;
    next.l_end = 9999;
    next.scale_mode = 0;
    next.profile_zstd = 0;
    next.block_stride = 1;
    next.w_cap = 24;
    next.gamma = 0.0f;
    next.beta = 0.25f;
    next.prune_tau = 0.0f;
    next.prune_l_start = 1;
    next.prune_l_end = 47;
    next.ws_r2_bonus = 0.0f;
    for (int i = 0; i < 128; ++i) next.layer_scale[i] = 1.0f;

    int n_scales = 0;
    bool reset_z = false;
    std::string dump_z_path;

    std::istringstream iss(body);
    std::string line;
    while (std::getline(iss, line)) {
        while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) line.pop_back();
        const auto eq = line.find('=');
        if (eq == std::string::npos) continue;
        const std::string k = line.substr(0, eq), v = line.substr(eq + 1);
        if (k == "mode") {
            if (v == "max_decay" || v == "1") { next.mode = 1; next.beta = 0.25f; }
            else if (v == "ema" || v == "2")  { next.mode = 2; next.beta = 0.35f; }
            else next.mode = 0;
        } else if (k == "gamma") next.gamma = std::strtof(v.c_str(), nullptr);
        else if (k == "beta") next.beta = std::strtof(v.c_str(), nullptr);
        else if (k == "k_core") next.k_core = std::atoi(v.c_str());
        else if (k == "l_start") next.l_start = std::atoi(v.c_str());
        else if (k == "l_end") next.l_end = std::atoi(v.c_str());
        else if (k == "scale_mode") next.scale_mode = std::atoi(v.c_str());
        else if (k == "profile_zstd") next.profile_zstd = std::atoi(v.c_str());
        else if (k == "block_stride") next.block_stride = std::max(1, std::atoi(v.c_str()));
        else if (k == "w_cap") next.w_cap = std::max(1, std::min(24, std::atoi(v.c_str())));
        else if (k == "prune_tau") next.prune_tau = std::strtof(v.c_str(), nullptr);
        else if (k == "prune_l_start") next.prune_l_start = std::atoi(v.c_str());
        else if (k == "prune_l_end") next.prune_l_end = std::atoi(v.c_str());
        else if (k == "ws_r2_bonus") next.ws_r2_bonus = std::strtof(v.c_str(), nullptr);
        else if (k == "layer_scales" && !v.empty()) parse_scales_csv(v.c_str(), next.layer_scale, n_scales);
        else if (k == "reset_zstd") reset_z = (std::atoi(v.c_str()) != 0);
        else if (k == "dump_zstd") dump_z_path = v;
    }

    if (!dump_z_path.empty()) coact_dump_zstd_to_file(dump_z_path.c_str());
    if (reset_z) { (void) cudaDeviceSynchronize(); reset_zstd_profile_gpu(); }

    *st.h_cfg = next;
    basalt::log::info("basalt coact",
                      "live cfg applied (v8): mode=%d gamma=%.4f beta=%.4f kc=%d B=%d wcap=%d layers=[%d,%d) ptau=%.3f[%d,%d) wsb=%.3f",
                      next.mode, (double) next.gamma, (double) next.beta, next.k_core, next.block_stride, next.w_cap,
                      next.l_start, next.l_end, (double) next.prune_tau, next.prune_l_start, next.prune_l_end, (double) next.ws_r2_bonus);
}

void coact_pre_raw_topk(const float* logits, int ld, int T, int n_expert, int K,
                        int32_t* ids, float* wgt, void* stream) {
    const cudaStream_t cs = (cudaStream_t) stream;
    if (n_expert <= 64)       coact_pre_raw_topk_kernel<2><<<(unsigned) T, 32, 0, cs>>>(logits, ld, T, n_expert, K, ids, wgt);
    else if (n_expert <= 128) coact_pre_raw_topk_kernel<4><<<(unsigned) T, 32, 0, cs>>>(logits, ld, T, n_expert, K, ids, wgt);
    else if (n_expert <= 256) coact_pre_raw_topk_kernel<8><<<(unsigned) T, 32, 0, cs>>>(logits, ld, T, n_expert, K, ids, wgt);
    else                      coact_pre_raw_topk_kernel<16><<<(unsigned) T, 32, 0, cs>>>(logits, ld, T, n_expert, K, ids, wgt);
    check_coact("coact_pre_raw_topk");
}

void coact_route_causal(const float* logits, int ld, int T, int n_expert, int K,
                        int32_t* ids, float* wgt, float* m_in, float* m_snap,
                        int mode, float gamma_l, float beta, int k_core,
                        bool in_place, const int32_t* parent, void* stream,
                        int layer, const CoActLiveDeviceCfg* d_live, int profile_zstd, int block_stride) {
    if (T <= 0 || n_expert <= 0 || n_expert > kCoActMaxExperts || K <= 0 || K > kCoActMaxK) {
        basalt::log::error("basalt coact", "coact_route_causal: invalid E=%d K=%d", n_expert, K);
        std::exit(1);
    }
    const cudaStream_t cs = (cudaStream_t) stream;
    const CoActConfig& cc = coact_config();
    const int bs = (block_stride >= 1) ? block_stride : cc.block_stride;
    const float ptau = cc.prune_tau_for(layer);
    const int wcap = cc.w_cap;
    if (parent != nullptr) {
        launch_pdl(coact_route_tree_v6_kernel, dim3(1), dim3(32), 0, cs,
                   logits, ld, T, n_expert, K, ids, wgt, m_in, m_snap,
                   mode, gamma_l, beta, k_core, parent, layer, d_live, profile_zstd, ptau, wcap);
        check_coact("coact_route_tree_v6");
        return;
    }
    if (T <= kCoActMaxParT) {
        launch_pdl(coact_route_block_v6_kernel, dim3(1), dim3(32 * T), 0, cs,
                   logits, ld, T, n_expert, K, ids, wgt, m_in, m_snap,
                   mode, gamma_l, beta, k_core, in_place ? 1 : 0, layer, d_live, profile_zstd, bs, ptau, wcap);
        check_coact("coact_route_block_v6");
        return;
    }
    for (int t0 = 0; t0 < T; t0 += kCoActMaxParT) {
        const int n = (T - t0 < kCoActMaxParT) ? (T - t0) : kCoActMaxParT;
        launch_pdl(coact_route_block_v6_kernel, dim3(1), dim3(32 * n), 0, cs,
                   logits + (size_t) t0 * (size_t) ld, ld, n, n_expert, K,
                   ids + (size_t) t0 * (size_t) K, wgt + (size_t) t0 * (size_t) K,
                   m_in, nullptr, mode, gamma_l, beta, k_core, in_place ? 1 : 0, layer, d_live, profile_zstd, bs, ptau, wcap);
    }
    check_coact("coact_route_block_v6_chunk");
}

void coact_commit_layers(float* m_state, const float* m_snap, int n_layers, int n_expert,
                         int max_t, const int32_t* slot_dev, int slot_host, void* stream,
                         const CoActLiveDeviceCfg* d_live) {
    if (n_layers <= 0 || n_expert <= 0 || max_t <= 0) return;
    coact_commit_layers_kernel<<<(unsigned) n_layers, 32, 0, (cudaStream_t) stream>>>(
        m_state, m_snap, n_layers, n_expert, max_t, slot_dev, slot_host, d_live);
    check_coact("coact_commit_layers");
}

void coact_profile_zstd(const float* logits, int ld, int T, int n_expert, int layer, void* stream) {
    if (T <= 0 || n_expert <= 1 || layer < 0 || layer >= kCoActMaxProfileLayers) return;
    coact_profile_zstd_warp_kernel<<<1, 32, 0, (cudaStream_t) stream>>>(logits, ld, T, n_expert, layer);
    check_coact("coact_profile_zstd");
}

}  // namespace basalt::kernels
