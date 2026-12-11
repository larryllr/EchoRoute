// src/models/qwen4exp/kernels/verify_kernels.cu - see include/basalt/models/qwen4exp/kernels/verify_kernels.hpp.
//
// The per-token arithmetic of every kernel here is transcribed from its single-token original (fused_gdn.cu,
// elementwise.cu) with the same operation order, so a verify window reproduces plain decode bit for bit.
#include "basalt/core/device_copy.hpp"
#include "basalt/models/qwen4exp/kernels/verify_kernels.hpp"
#include "basalt/kernels/gdn_commit.cuh"
#include "basalt/kernels/wait_abort.hpp"
#include "basalt/kernels/dp4a.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/coact_route_dev.cuh"
#include "basalt/core/draft_cum.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include "basalt/log.hpp"

namespace basalt::kernels {
using gdn_dev::CommitPre;
using gdn_dev::commit_pre_load;
using gdn_dev::commit_pre_run;
using gdn_dev::commit_layers_body;
using gdn_dev::gdn_conv_commit_n;
namespace {

constexpr int S = 128;          // GDN state size
constexpr int RG = 4;
constexpr int RPG = S / RG;

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { basalt::log::error("basalt", "%s: %s", what, cudaGetErrorString(e)); std::exit(1); }
}

__global__ void __launch_bounds__(S) gdn_conv_l2_multi_kernel(const float* __restrict__ hist,
                                                              const float* __restrict__ qkv,
                                                              const float* __restrict__ w, float* __restrict__ h,
                                                              int C, int qk_heads, float eps, int t_begin) {
    pdl_wait();
    __shared__ float part[S / 32];
    const int t = t_begin + blockIdx.y;
    const int c = blockIdx.x * S + threadIdx.x;
    // the window of token t: [hist0, hist1, hist2, x_0, ..., x_t], its last four entries
    float win[3];
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int src = t + j;          // index into [hist(3) | x...]
        win[j] = src < 3 ? hist[c * 3 + src] : qkv[(size_t) (src - 3) * C + c];
    }
    const float v0 = win[0], v1 = win[1], v2 = win[2], x = qkv[(size_t) t * C + c];
    float sum = v0 * w[c * 4] + v1 * w[c * 4 + 1] + v2 * w[c * 4 + 2] + x * w[c * 4 + 3];
    float y = sum / (1.0f + __expf(-sum));
    if ((int) blockIdx.x < qk_heads) {
        float sq = y * y;
        for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
        if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = sq;
        __syncthreads();
        const float ss = part[0] + part[1] + part[2] + part[3];
        y *= rsqrtf(ss + eps);
    }
    h[(size_t) t * C + c] = y;
}

// gdn_conv_l2_multi_kernel over a segmented window: row t = blockIdx.y reads its own segment's history and rows
__global__ void __launch_bounds__(S) gdn_conv_l2_seg_kernel(const SegRow* __restrict__ rows, size_t hist_off,
                                                            const float* __restrict__ qkv, const float* __restrict__ w,
                                                            float* __restrict__ h, int C, int qk_heads, float eps) {
    pdl_wait();
    __shared__ float part[S / 32];
    const int t = blockIdx.y;
    const SegRow r = rows[t];
    const float* hist = r.gdn + hist_off;
    const int c = blockIdx.x * S + threadIdx.x;
    float win[3];
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int src = r.j + j;
        win[j] = src < 3 ? hist[c * 3 + src] : qkv[(size_t) (r.row0 + src - 3) * C + c];
    }
    const float v0 = win[0], v1 = win[1], v2 = win[2], x = qkv[(size_t) t * C + c];
    float sum = v0 * w[c * 4] + v1 * w[c * 4 + 1] + v2 * w[c * 4 + 2] + x * w[c * 4 + 3];
    float y = sum / (1.0f + __expf(-sum));
    if ((int) blockIdx.x < qk_heads) {
        float sq = y * y;
        for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
        if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = sq;
        __syncthreads();
        const float ss = part[0] + part[1] + part[2] + part[3];
        y *= rsqrtf(ss + eps);
    }
    h[(size_t) t * C + c] = y;
}



template <int MAX_T = kVerifyMaxT>
__global__ void __launch_bounds__(64) gdn_ab_multi_kernel(const float* __restrict__ x, const uint16_t* __restrict__ wa,
                                                          const uint16_t* __restrict__ wb,
                                                          const float* __restrict__ dt,
                                                          const float* __restrict__ ssm_a, float* __restrict__ gate,
                                                          float* __restrict__ beta, int n, int h_v, int T) {
    pdl_wait();
    const int row = blockIdx.x * 2 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (row >= 2 * h_v) return;
    const bool is_beta = row >= h_v;
    const int r = is_beta ? row - h_v : row;
    const uint4* w4 = reinterpret_cast<const uint4*>((is_beta ? wb : wa) + (size_t) r * n);
    float acc[MAX_T];
#pragma unroll
    for (int t = 0; t < MAX_T; ++t) acc[t] = 0.0f;
    for (int j = lane; j < n / 8; j += 32) {
        const uint4 wv = __ldg(w4 + j);
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (t >= T) break;
            const float* xt = x + (size_t) t * n;
            const float4 xa = *reinterpret_cast<const float4*>(xt + j * 8);
            const float4 xb = *reinterpret_cast<const float4*>(xt + j * 8 + 4);
            float a = acc[t];
            a = fmaf(__uint_as_float(wv.x << 16), xa.x, a); a = fmaf(__uint_as_float(wv.x & 0xffff0000u), xa.y, a);
            a = fmaf(__uint_as_float(wv.y << 16), xa.z, a); a = fmaf(__uint_as_float(wv.y & 0xffff0000u), xa.w, a);
            a = fmaf(__uint_as_float(wv.z << 16), xb.x, a); a = fmaf(__uint_as_float(wv.z & 0xffff0000u), xb.y, a);
            a = fmaf(__uint_as_float(wv.w << 16), xb.z, a); a = fmaf(__uint_as_float(wv.w & 0xffff0000u), xb.w, a);
            acc[t] = a;
        }
    }
#pragma unroll
    for (int t = 0; t < MAX_T; ++t) {
        if (t >= T) break;
        float a = acc[t];
        for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
        if (lane != 0) continue;
        if (is_beta) {
            beta[(size_t) t * h_v + r] = 1.0f / (1.0f + __expf(-a));
        } else {
            const float v = a + dt[r];
            const float sp = v > 20.0f ? v : log1pf(__expf(v));
            gate[(size_t) t * h_v + r] = sp * ssm_a[r];
        }
    }
}

// gdn_ab_multi_kernel for rows of exactly 32 * NJ uint4: every weight load issued before the sums and the token loop
// unrolled, so a warp waits for memory once instead of once per step.  The same sums in the same order: the same bits.
template <int MAX_T, int NJ>
__global__ void __launch_bounds__(64) gdn_ab_multi_unrolled_kernel(const float* __restrict__ x, const uint16_t* __restrict__ wa,
                                                                   const uint16_t* __restrict__ wb,
                                                                   const float* __restrict__ dt,
                                                                   const float* __restrict__ ssm_a, float* __restrict__ gate,
                                                                   float* __restrict__ beta, int n, int h_v, int T) {
    const int row = blockIdx.x * 2 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    const bool valid = row < 2 * h_v;
    const bool is_beta = row >= h_v;
    const int r = is_beta ? row - h_v : row;
    const uint4* w4 = reinterpret_cast<const uint4*>((is_beta ? wb : wa) + (size_t) (valid ? r : 0) * n);
    uint4 wv[NJ];
#pragma unroll
    for (int q = 0; q < NJ; ++q) wv[q] = __ldg(w4 + lane + 32 * q);
    pdl_wait();   // the weights above are constant; x is the previous kernel's
    if (!valid) return;
    float acc[MAX_T];
#pragma unroll
    for (int t = 0; t < MAX_T; ++t) acc[t] = 0.0f;
#pragma unroll
    for (int q = 0; q < NJ; ++q) {
        const int j = lane + 32 * q;
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (t < T) {
                const float* xt = x + (size_t) t * n;
                const float4 xa = *reinterpret_cast<const float4*>(xt + j * 8);
                const float4 xb = *reinterpret_cast<const float4*>(xt + j * 8 + 4);
                float a = acc[t];
                a = fmaf(__uint_as_float(wv[q].x << 16), xa.x, a); a = fmaf(__uint_as_float(wv[q].x & 0xffff0000u), xa.y, a);
                a = fmaf(__uint_as_float(wv[q].y << 16), xa.z, a); a = fmaf(__uint_as_float(wv[q].y & 0xffff0000u), xa.w, a);
                a = fmaf(__uint_as_float(wv[q].z << 16), xb.x, a); a = fmaf(__uint_as_float(wv[q].z & 0xffff0000u), xb.y, a);
                a = fmaf(__uint_as_float(wv[q].w << 16), xb.z, a); a = fmaf(__uint_as_float(wv[q].w & 0xffff0000u), xb.w, a);
                acc[t] = a;
            }
        }
    }
#pragma unroll
    for (int t = 0; t < MAX_T; ++t) {
        if (t >= T) break;
        float a = acc[t];
        for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
        if (lane != 0) continue;
        if (is_beta) {
            beta[(size_t) t * h_v + r] = 1.0f / (1.0f + __expf(-a));
        } else {
            const float v = a + dt[r];
            const float sp = v > 20.0f ? v : log1pf(__expf(v));
            gate[(size_t) t * h_v + r] = sp * ssm_a[r];
        }
    }
}

// State-only commit kernel: each head's 128 independent state columns are split across 4 blocks of 32 columns
// (48 * 4 = 192 blocks of 128 threads across all SMs, vs 48 blocks of 512 threads), with no sq/o/norm/z/y work.
__device__ __forceinline__ void gdn_step_commit_block(float* __restrict__ state, const float* __restrict__ hbuf,
                                                      int C, const float* __restrict__ gate,
                                                      const float* __restrict__ beta, int h_k, int h_v,
                                                      const int32_t* __restrict__ n_keep, int head, int cblk) {
    const int n = *n_keep;
    if (n <= 0) return;
    __shared__ float sk[S];
    __shared__ float red[RG][32];
    const int col_local = threadIdx.x;
    const int col = cblk * 32 + col_local;
    const int rg = threadIdx.y;
    const int tid = rg * 32 + col_local;    // 0 .. 127
    const int qh = head % h_k;
    const int qk = S * h_k;
    float s[RPG];
    float* base = state + ((size_t) (rg * RPG) * h_v + head) * S + col;
    const size_t row_stride = (size_t) h_v * S;
#pragma unroll
    for (int r = 0; r < RPG; ++r) s[r] = base[r * row_stride];
    for (int t = 0; t < n; ++t) {
        const float* ht = hbuf + (size_t) t * C;
        __syncthreads();
        sk[tid] = ht[qk + qh * S + tid];
        __syncthreads();
        const float g = __expf(gate[(size_t) t * h_v + head]);
        float kv = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) kv = fmaf(s[r], sk[rg * RPG + r], kv);
        red[rg][col_local] = kv;
        __syncthreads();
        const float kv_col = red[0][col_local] + red[1][col_local] + red[2][col_local] + red[3][col_local];
        const float delta = (ht[2 * qk + head * S + col] - g * kv_col) * beta[(size_t) t * h_v + head];
#pragma unroll
        for (int r = 0; r < RPG; ++r) s[r] = fmaf(g, s[r], sk[rg * RPG + r] * delta);
    }
#pragma unroll
    for (int r = 0; r < RPG; ++r) base[r * row_stride] = s[r];
}

__global__ void __launch_bounds__(32 * RG) gdn_step_commit_kernel(float* __restrict__ state,
                                                                  const float* __restrict__ hbuf, int C,
                                                                  const float* __restrict__ gate,
                                                                  const float* __restrict__ beta,
                                                                  int h_k, int h_v,
                                                                  const int32_t* __restrict__ n_keep) {
    gdn_step_commit_block(state, hbuf, C, gate, beta, h_k, h_v, n_keep, blockIdx.x, blockIdx.y);
}


// ---- the commit's items claimed from a device counter: the commit kernel and the finisher share them.
// A counter set is four words on four lines: claim, done, started (the epoch whose begin kernel ran), pre (the epoch
// whose indexer and PLE commits have completed).
constexpr int kCtlWords = 32;
__device__ __forceinline__ uint32_t* ctl_word(CommitCtl* c, int set, int which) {
    return c->w + (size_t) (set * 4 + which) * kCtlWords;
}
__device__ __forceinline__ uint32_t ld_acquire(const uint32_t* p) {
    uint32_t v;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}
__device__ __forceinline__ void st_release(uint32_t* p, uint32_t v) {
    asm volatile("st.release.gpu.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ unsigned long long globaltimer() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}
// Block-wide wait until *p == want, bounded (wait_abort.hpp): a commit that never ran sets the abort word and the
// wait falls through instead of hanging.
constexpr unsigned long long kFinisherBoundNs = 2000000000ull;
__device__ __forceinline__ void spin_until_eq(const uint32_t* p, uint32_t want, unsigned long long* abort, int what) {
    if (threadIdx.x == 0 && threadIdx.y == 0) {
        const unsigned long long t0 = globaltimer();
        while (ld_acquire(p) != want) {
            __nanosleep(64);
            const unsigned long long el = globaltimer() - t0;
            if (el > kWaitPollNs &&
                wait_give_up(abort, el, kFinisherBoundNs, wait_abort_code_of(kWaitCommitFinisher, (unsigned) what, 0u, blockIdx.x)))
                break;
        }
    }
    __syncthreads();
}

// Items claimed one counter step ahead of the loads, which are one item ahead of the run: the next item's loads and the
// claim after it are in flight while this item computes.  Finished items are added to `done` four at a time (one fence
// per batch) and at the end.
__device__ __forceinline__ void commit_drain(const GdnCommitLayers& a, int n, int conv_blocks, uint32_t* claim,
                                             uint32_t* done) {
    const int per_state = a.h_v * (S / 32), per_layer = per_state + conv_blocks, total = per_layer * a.n_layers;
    __shared__ uint32_t s_c[2];
    const bool lead = threadIdx.x == 0 && threadIdx.y == 0;
    if (lead) {
        s_c[0] = atomicAdd(claim, 1u);
        s_c[1] = atomicAdd(claim, 1u);
    }
    __syncthreads();
    int i = (int) s_c[0], in = (int) s_c[1];
    __syncthreads();
    CommitPre<kVerifyMaxT> cur, nxt;
    bool cur_state = i < total && i % per_layer < per_state;
    if (cur_state) commit_pre_load(a, per_layer, n, i, cur);
    int unpub = 0;
    while (i < total) {
        uint32_t nn = 0;
        if (lead) nn = atomicAdd(claim, 1u);
        const bool next_state = in < total && in % per_layer < per_state;
        if (next_state) commit_pre_load(a, per_layer, n, in, nxt);
        if (cur_state) {
            commit_pre_run(a, per_layer, n, i, cur);
        } else {
            const int l = i / per_layer, j = i - l * per_layer;
            gdn_conv_commit_n(a.state + (size_t) l * a.state_stride + (size_t) S * a.h_v * S,
                              a.qkv + (size_t) l * a.h_stride, a.C, n,
                              (j - per_state) * 32 * RG + threadIdx.y * 32 + threadIdx.x);
        }
        const bool flush = ++unpub == 4;
        if (flush) __syncthreads();
        if (lead) {
            if (flush) {
                __threadfence();
                atomicAdd(done, 4u);
            }
            s_c[0] = nn;
        }
        if (flush) unpub = 0;
        __syncthreads();
        i = in;
        in = (int) s_c[0];
        cur_state = next_state;
        if (next_state) cur = nxt;
    }
    if (unpub > 0) {
        __syncthreads();
        if (lead) {
            __threadfence();
            atomicAdd(done, (uint32_t) unpub);
        }
    }
}

// The epoch's counters are reset here, before anything of the epoch is claimed; `started` publishes the epoch, and the
// host word `begun` tells the host that the device side knows it.
__global__ void gdn_commit_begin_kernel(CommitCtl* ctl, const int32_t* __restrict__ epoch_src,
                                        volatile uint32_t* begun) {
    const uint32_t e = (uint32_t) *(const volatile int32_t*) epoch_src;
    *ctl_word(ctl, (int) (e & 1u), 0) = 0;
    *ctl_word(ctl, (int) (e & 1u), 1) = 0;
    ctl->w[kCtlWords * 8] = e;
    ctl->w[kCtlWords * 10] = 0;   // the lazy layers' claims (gdn_commit_lazy)
    __threadfence();
    st_release(ctl_word(ctl, (int) (e & 1u), 2), e);
    *begun = e;
}

__global__ void __launch_bounds__(32 * RG) gdn_commit_layers_dyn_kernel(GdnCommitLayers a, int conv_blocks,
                                                                       CommitCtl* ctl) {
    const uint32_t e = ctl->w[kCtlWords * 8];
    const int set = (int) (e & 1u);
    if (blockIdx.x == 0 && threadIdx.x == 0 && threadIdx.y == 0) st_release(ctl_word(ctl, set, 3), e);
    commit_drain(a, min(*a.n_keep, kVerifyMaxT), conv_blocks, ctl_word(ctl, set, 0), ctl_word(ctl, set, 1));
}

// The first node of a window: when the newest epoch has not been finished by a finisher yet, claims what the commit
// kernel has not and returns once every item of the epoch is done and its indexer and PLE commits have completed; the
// epoch is then marked finished.  The host has seen the epoch's begin kernel run before it launches the window.
__global__ void __launch_bounds__(32 * RG) gdn_commit_finish_kernel(GdnCommitLayers a, int conv_blocks, CommitCtl* ctl,
                                                                     unsigned long long* abort) {
    __shared__ uint32_t s_e, s_f;
    if (threadIdx.x == 0 && threadIdx.y == 0) {
        s_e = ld_acquire(ctl->w + (size_t) kCtlWords * 8);
        s_f = ld_acquire(ctl->w + (size_t) kCtlWords * 9);
    }
    __syncthreads();
    const uint32_t e = s_e;
    if (e == s_f) return;
    const int set = (int) (e & 1u);
    spin_until_eq(ctl_word(ctl, set, 2), e, abort, 1);
    const int n = min(__ldcg(a.n_keep), kVerifyMaxT);
    commit_drain(a, n, conv_blocks, ctl_word(ctl, set, 0), ctl_word(ctl, set, 1));
    const int total = (a.h_v * (S / 32) + conv_blocks) * a.n_layers;
    spin_until_eq(ctl_word(ctl, set, 1), (uint32_t) total, abort, 2);
    spin_until_eq(ctl_word(ctl, set, 3), e, abort, 3);
    if (blockIdx.x == 0 && threadIdx.x == 0 && threadIdx.y == 0) {
        __threadfence();
        st_release(ctl->w + (size_t) kCtlWords * 9, e);
    }
}


// The lazy layers' items (layer-major), claimed from the epoch's lazy counter (line 10, reset by the begin kernel): every
// item of the first `must_layers`, then more while *stop != stop_value.  A block claims only after that check, and
// commits every item it claims.
constexpr int kLazyPfBlocks = 32;          // the blocks that read ahead into L2
constexpr uint64_t kLazyPfStep = 128 << 10;  // bytes a block requests before it looks at the stop word again
__global__ void __launch_bounds__(32 * RG) gdn_commit_lazy_kernel(GdnCommitLayers a, int conv_blocks, CommitCtl* ctl,
                                                                  int must_layers, const uint32_t* stop,
                                                                  uint32_t stop_value, GdnLazyPf pf) {
    const int per_state = a.h_v * (S / 32), per_layer = per_state + conv_blocks, total = per_layer * a.n_layers;
    const int must = per_layer * must_layers;
    uint32_t* const claim = ctl->w + (size_t) kCtlWords * 10;
    __shared__ int s_i;
    const bool lead = threadIdx.x == 0 && threadIdx.y == 0;
    const int n = min(__ldcg(a.n_keep), kVerifyMaxT);
    for (;;) {
        if (lead) {
            const int c = (int) min(__ldcg(claim), (uint32_t) total);
            const bool more = c < must || (stop != nullptr && ld_acquire(stop) != stop_value);
            s_i = c < total && more ? (int) atomicAdd(claim, 1u) : total;
        }
        __syncthreads();
        const int i = s_i;
        __syncthreads();
        if (i >= total) break;
        const int l = i / per_layer, j = i - l * per_layer;
        if (j < per_state) {
            CommitPre<kVerifyMaxT> p;
            commit_pre_load(a, per_layer, n, i, p);
            commit_pre_run(a, per_layer, n, i, p);
        } else {
            gdn_conv_commit_n(a.state + (size_t) l * a.state_stride + (size_t) S * a.h_v * S,
                              a.qkv + (size_t) l * a.h_stride, a.C, n,
                              (j - per_state) * 32 * RG + threadIdx.y * 32 + threadIdx.x);
        }
    }
    // the next layer's weights into L2 while the combine waits for the pool (only when the layer has entries off CUDA0)
    if (stop == nullptr || pf.n[0] == 0 || (int) blockIdx.x >= kLazyPfBlocks) return;
    if (threadIdx.y == 0) {
        bool off = false;
        for (int i = threadIdx.x; i < pf.n_ids; i += 32) {
            const int id = __ldcg(pf.ids + i);
            off |= id >= 0 && id < pf.n_expert && __ldcg(pf.ptab + id) == 0ull;
        }
        off = __any_sync(0xffffffffu, off);
        if (threadIdx.x == 0) s_i = off ? 1 : 0;
    }
    __syncthreads();
    if (s_i == 0 || !lead) return;
    // the combine marks its wait: the ring with bit 31 (the CPU pool) or bit 30 (only the peers' rows)
    auto tier_wait = [&](uint32_t w) { return w == (stop_value | 0x80000000u) || w == (stop_value | 0x40000000u); };
    uint32_t v;
    while (!tier_wait(v = ld_acquire(stop)) && v != stop_value) __nanosleep(256);
    if (!tier_wait(v)) return;
    // step k of every block covers [k * blocks + b, +1) * step of the ranges laid end to end; after its requests a block
    // reads the step's last word (it lands once that part is in L2), then looks at the stop word again
    uint64_t total_b = 0;
    for (int r = 0; r < kLazyPfRanges; ++r) total_b += pf.n[r];
    uint32_t acc = 0;
    for (uint64_t o0 = (uint64_t) blockIdx.x * kLazyPfStep; o0 < total_b; o0 += (uint64_t) kLazyPfBlocks * kLazyPfStep) {
        const uint64_t o1 = min(o0 + kLazyPfStep, total_b);
        const char* last = nullptr;
        for (uint64_t o = o0; o < o1;) {
            int r = 0;
            uint64_t ro = o;
            while (r < kLazyPfRanges - 1 && ro >= pf.n[r]) { ro -= pf.n[r]; ++r; }
            const uint64_t take = min(min(o1 - o, pf.n[r] - ro), (uint64_t) 32768);
            const char* src = (const char*) pf.p[r] + ro;
            if (take >= 16) {
                asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(src), "r"((unsigned) (take & ~15ull)) : "memory");
                last = src + (take & ~15ull) - 16;
            }
            o += take;
        }
        if (last != nullptr) {
            const uint4 w = __ldcg((const uint4*) last);
            acc ^= w.x ^ w.y ^ w.z ^ w.w;
        }
        if (!tier_wait(ld_acquire(stop))) break;
    }
    if (acc == 0x9e3779b9u) ctl->w[(size_t) kCtlWords * 10 + 1] = acc;   // keeps the reads (never in practice)
}

// the same over a segmented window: blockIdx.y = the window row whose segment it commits (only a segment's first row)
__global__ void __launch_bounds__(32 * RG) gdn_commit_layers_seg_kernel(GdnCommitSeg s, int conv_blocks) {
    const SegRow r = s.rows[blockIdx.y];
    const int n = min(r.n_keep, kVerifyMaxT);
    if (r.j != 0 || n <= 0) return;
    GdnCommitLayers a;
    a.state = r.gdn + s.state_off;
    a.h = s.h + (size_t) r.row0 * s.C; a.qkv = s.qkv + (size_t) r.row0 * s.C;
    a.gate = s.gate + (size_t) r.row0 * s.h_v; a.beta = s.beta + (size_t) r.row0 * s.h_v;
    a.state_stride = s.state_stride; a.h_stride = s.h_stride; a.gb_stride = s.gb_stride;
    a.C = s.C; a.h_k = s.h_k; a.h_v = s.h_v; a.n_layers = s.n_layers;
    commit_layers_body<kVerifyMaxT>(a, n, conv_blocks);
}

// n tokens from `state` (written back when `write`)
__device__ __forceinline__ void gdn_step_norm_body(float* __restrict__ state, const float* __restrict__ hbuf, int C,
                                                   const float* __restrict__ gate, const float* __restrict__ beta,
                                                   const float* __restrict__ z, const float* __restrict__ gamma,
                                                   float eps, float* __restrict__ y, int h_k, int h_v, int n,
                                                   bool write, int t_out_begin) {
    __shared__ float sk[S], sq[S];
    __shared__ float red[RG][S];
    __shared__ float wsum[S * RG / 32];
    const int head = blockIdx.x;
    const int col = threadIdx.x;
    const int rg = threadIdx.y;
    const int tid = rg * S + col;
    const int qh = head % h_k;
    const int qk = S * h_k;             // q at [0, qk), k at [qk, 2qk), v at [2qk, ...)
    const int value_dim = S * h_v;
    float s[RPG];
    float* base = state + ((size_t) (rg * RPG) * h_v + head) * S + col;
    const size_t row_stride = (size_t) h_v * S;
#pragma unroll
    for (int r = 0; r < RPG; ++r) s[r] = base[r * row_stride];
    for (int t = 0; t < n; ++t) {
        const float* ht = hbuf + (size_t) t * C;
        const bool need_out = (t >= t_out_begin);
        __syncthreads();                // the previous token is done with sk/sq/red/wsum
        if (tid < S) {
            sk[tid] = ht[qk + qh * S + tid];
            if (need_out) sq[tid] = ht[qh * S + tid];
        }
        __syncthreads();
        const float g = __expf(gate[(size_t) t * h_v + head]);
        float kv = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) kv = fmaf(s[r], sk[rg * RPG + r], kv);
        red[rg][col] = kv;
        __syncthreads();
        const float kv_col = red[0][col] + red[1][col] + red[2][col] + red[3][col];
        const float delta = (ht[2 * qk + head * S + col] - g * kv_col) * beta[(size_t) t * h_v + head];
        if (!need_out) {
#pragma unroll
            for (int r = 0; r < RPG; ++r) s[r] = fmaf(g, s[r], sk[rg * RPG + r] * delta);
            continue;
        }
        float o = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) {
            s[r] = fmaf(g, s[r], sk[rg * RPG + r] * delta);
            o = fmaf(s[r], sq[rg * RPG + r], o);
        }
        __syncthreads();
        red[rg][col] = o;
        __syncthreads();
        float oc = 0.0f, sq_part = 0.0f;
        if (rg == 0) {
            oc = (red[0][col] + red[1][col] + red[2][col] + red[3][col]) * rsqrtf((float) S);
            sq_part = oc * oc;
        }
        for (int o2 = 16; o2 > 0; o2 >>= 1) sq_part += __shfl_xor_sync(0xffffffffu, sq_part, o2);
        if ((tid & 31) == 0) wsum[tid >> 5] = sq_part;
        __syncthreads();
        if (rg == 0) {
            const float ss = wsum[0] + wsum[1] + wsum[2] + wsum[3];
            const float scale = rsqrtf(ss / (float) S + eps);
            const float zz = z[(size_t) t * value_dim + head * S + col];
            y[(size_t) t * value_dim + head * S + col] = oc * scale * gamma[col] * (1.0f / (1.0f + __expf(-zz)));
        }
    }
    if (write && n > 0) {
#pragma unroll
        for (int r = 0; r < RPG; ++r) base[r * row_stride] = s[r];
    }
}

__global__ void __launch_bounds__(S * RG) gdn_step_norm_multi_kernel(float* __restrict__ state,
                                                                     const float* __restrict__ hbuf, int C,
                                                                     const float* __restrict__ gate,
                                                                     const float* __restrict__ beta,
                                                                     const float* __restrict__ z,
                                                                     const float* __restrict__ gamma, float eps,
                                                                     float* __restrict__ y, int h_k, int h_v, int T,
                                                                     const int32_t* __restrict__ n_keep, int t_out_begin) {
    pdl_wait();
    gdn_step_norm_body(state, hbuf, C, gate, beta, z, gamma, eps, y, h_k, h_v, n_keep ? *n_keep : T, n_keep != nullptr,
                       t_out_begin);
}

// the verify form over a segmented window: block row y is a segment's first row; the state is only read
__global__ void __launch_bounds__(S * RG) gdn_step_norm_seg_kernel(const SegRow* __restrict__ rows, size_t state_off,
                                                                   const float* __restrict__ hbuf, int C,
                                                                   const float* __restrict__ gate,
                                                                   const float* __restrict__ beta,
                                                                   const float* __restrict__ z,
                                                                   const float* __restrict__ gamma, float eps,
                                                                   float* __restrict__ y, int h_k, int h_v) {
    pdl_wait();
    const SegRow r = rows[blockIdx.y];
    if (r.j != 0) return;
    const size_t vd = (size_t) S * h_v;
    gdn_step_norm_body(r.gdn + state_off, hbuf + (size_t) r.row0 * C, C, gate + (size_t) r.row0 * h_v,
                       beta + (size_t) r.row0 * h_v, z + r.row0 * vd, gamma, eps, y + r.row0 * vd, h_k, h_v, r.n, false, 0);
}

__global__ void embedding_gather_dev_kernel(const uint8_t* __restrict__ codes, const float* __restrict__ scales,
                                            const float* __restrict__ offsets, const int32_t* __restrict__ tokens,
                                            int64_t n, int code_bits, int code_bias, int group_elems,
                                            unsigned long long row_codes, unsigned long long row_groups,
                                            float* __restrict__ out) {
    const int t = blockIdx.y;
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const unsigned long long token = (unsigned long long) tokens[t];
    const uint8_t* c = codes + token * row_codes;
    const float* sc = scales + token * row_groups;
    const float* of = offsets ? offsets + token * row_groups : nullptr;
    const int per_byte = 8 / code_bits;
    const unsigned mask = (1u << code_bits) - 1u;
    const int code = (c[i / per_byte] >> ((i % per_byte) * code_bits)) & mask;
    const int64_t group = i / group_elems;
    const float product = __fmul_rn((float) (code + code_bias), sc[group]);
    out[(size_t) t * n + i] = __fadd_rn(product, of ? of[group] : 0.0f);
}

__global__ void broadcast_streams_kernel(const float* __restrict__ x, float* __restrict__ R, int64_t n, int hc) {
    const int t = blockIdx.y;
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * hc) return;
    R[(size_t) t * n * hc + i] = x[(size_t) t * n + i % n];
}

__global__ void copy_indexed_kernel(float* __restrict__ dst, const float* __restrict__ src, int64_t stride,
                                    const int32_t* __restrict__ index, int64_t n) {
    const int idx = *index;
    if (idx < 0) return;
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x)
        dst[i] = src[(size_t) idx * stride + i];
}

// dir 0: work row t <- slot's array.  dir 1: slot's array <- work row (row0 + n_keep - 1), segment first rows only.
__global__ void ple_hist_seg_kernel(float* __restrict__ work, float* const* __restrict__ slots,
                                    const SegRow* __restrict__ rows, int64_t n, int dir) {
    const int t = blockIdx.y;
    const SegRow r = rows[t];
    float* slot = slots[r.slot];
    const float* src = nullptr;
    float* dst = nullptr;
    if (dir == 0) {
        src = slot;
        dst = work + (size_t) t * n;
    } else {
        if (r.j != 0 || r.n_keep <= 0) return;
        src = work + (size_t) (r.row0 + r.n_keep - 1) * n;
        dst = slot;
    }
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x)
        dst[i] = src[i];
}

__global__ void fetch_blobs_kernel(const unsigned long long* __restrict__ src, const int32_t* __restrict__ n,
                                   uint4* __restrict__ dst, long long per) {
    const long long total = (long long) *n * per;
    for (long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x; i < total;
         i += (long long) gridDim.x * blockDim.x) {
        const long long k = i / per, off = i - k * per;
        dst[i] = ((const uint4*) src[k])[off];
    }
}

__global__ void rebase_ptrs_kernel(unsigned long long* ptr, const int32_t* n, unsigned long long base, long long bytes) {
    const int k = threadIdx.x;
    if (k < *n) ptr[k] = base + (unsigned long long) k * (unsigned long long) bytes;
}

__global__ void add_streams_broadcast_kernel(const float* __restrict__ h, const float* __restrict__ e,
                                             float* __restrict__ R, int64_t n, int hc) {
    const int t = blockIdx.y;
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * hc) return;
    R[(size_t) t * n * hc + i] = h[(size_t) t * n * hc + i] + e[(size_t) t * n + i % n];
}

__global__ void ident_hits_kernel(const int32_t* __restrict__ ids, int n, int32_t* __restrict__ slot,
                                  int32_t* __restrict__ dst, int32_t* __restrict__ count) {
    const int i = threadIdx.x;
    if (i < n) { slot[i] = ids[i]; dst[i] = i; }
    if (i == 0) *count = n;
}

// E = the widest element the row size divides into (16, 4 or 1 bytes): a Q6_K head row of 2560 values is 2100 bytes
template<typename E>
__global__ void gather_rows_kernel(const E* __restrict__ src, long long row_e, const int32_t* __restrict__ ids,
                                   long long n, E* __restrict__ dst) {
    const long long total = n * row_e;
    for (long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (long long) gridDim.x * blockDim.x) {
        const long long r = i / row_e, o = i - r * row_e;
        dst[i] = src[(long long) ids[r] * row_e + o];
    }
}

__global__ void map_ids_kernel(int32_t* ids, const int32_t* __restrict__ table, int n) {
    const int i = threadIdx.x;
    if (i < n) ids[i] = table[ids[i]];
}

__global__ void row_top_prob_kernel(const float* __restrict__ logits, int n_vocab, const int32_t* __restrict__ ids,
                                    float* __restrict__ probs) {
    __shared__ float part[32];
    const int t = blockIdx.x;
    const float* l = logits + (size_t) t * n_vocab;
    const float m = l[ids[t]];
    float s = 0.0f;
    for (int i = threadIdx.x; i < n_vocab; i += blockDim.x) s += __expf(l[i] - m);
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = s;
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot = 0.0f;
        for (int w = 0; w < (int) (blockDim.x >> 5); ++w) tot += part[w];
        probs[t] = 1.0f / tot;
    }
}

__global__ void dense_steps_kernel(const int32_t* __restrict__ cells, int n, int32_t* __restrict__ steps) {
    const int i = threadIdx.x;
    if (i >= n) return;
    const int c = cells[i];
    steps[i * 4 + 0] = c;
    steps[i * 4 + 1] = c + 1;
    steps[i * 4 + 2] = (c + 1) / 4;
    steps[i * 4 + 3] = c + 1;
}

}  // namespace

void fetch_blobs(const unsigned long long* src, const int32_t* n, uint8_t* dst, int64_t blob_bytes, int cap, void* stream) {
    if (cap <= 0) return;
    if (blob_bytes % 16 != 0) { basalt::log::error("basalt", "fetch_blobs: blob size must be a multiple of 16"); std::exit(1); }
    fetch_blobs_kernel<<<48 * 8, 256, 0, (cudaStream_t) stream>>>(src, n, (uint4*) dst, (long long) (blob_bytes / 16));
    check("fetch_blobs");
}

void rebase_ptrs(unsigned long long* ptr, const int32_t* n, uint8_t* base, int64_t blob_bytes, void* stream) {
    rebase_ptrs_kernel<<<1, 128, 0, (cudaStream_t) stream>>>(ptr, n, (unsigned long long) base, (long long) blob_bytes);
    check("rebase_ptrs");
}

void add_streams_broadcast(const float* h, const float* e, float* R, int64_t n_embd, int hc, int n_tok, void* stream) {
    add_streams_broadcast_kernel<<<dim3((unsigned) ((n_embd * hc + 255) / 256), (unsigned) n_tok), 256, 0,
                                   (cudaStream_t) stream>>>(h, e, R, n_embd, hc);
    check("add_streams_broadcast");
}

void ident_hits(const int32_t* ids, int n, int32_t* slot, int32_t* dst, int32_t* count, void* stream) {
    if (n < 1 || n > 1024) { basalt::log::error("basalt", "ident_hits: n out of range"); std::exit(1); }
    ident_hits_kernel<<<1, 1024, 0, (cudaStream_t) stream>>>(ids, n, slot, dst, count);
    check("ident_hits");
}

void gather_rows(const uint8_t* src, int64_t row_bytes, const int32_t* ids, int64_t n, uint8_t* dst, void* stream) {
    cudaStream_t s = (cudaStream_t) stream;
    if (row_bytes % 16 == 0)
        gather_rows_kernel<<<48 * 8, 256, 0, s>>>((const uint4*) src, row_bytes / 16, ids, n, (uint4*) dst);
    else if (row_bytes % 4 == 0)
        gather_rows_kernel<<<48 * 8, 256, 0, s>>>((const uint32_t*) src, row_bytes / 4, ids, n, (uint32_t*) dst);
    else
        gather_rows_kernel<<<48 * 8, 256, 0, s>>>(src, row_bytes, ids, n, dst);
    check("gather_rows");
}

void map_ids(int32_t* ids, const int32_t* table, int n, void* stream) {
    map_ids_kernel<<<1, 64, 0, (cudaStream_t) stream>>>(ids, table, n);
    check("map_ids");
}

void row_top_prob(const float* logits, int n_rows, int n_vocab, const int32_t* ids, float* probs, void* stream) {
    row_top_prob_kernel<<<n_rows, 1024, 0, (cudaStream_t) stream>>>(logits, n_vocab, ids, probs);
    check("row_top_prob");
}

namespace {
__global__ void mtp_take_row_kernel(float* R, long long rs, float* inj, long long is, float* mixed, long long ms,
                                    const int32_t* __restrict__ row_dev) {
    const int row = *row_dev;
    if (row <= 0) return;
    const long long total = rs + is + ms;
    for (long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (long long) gridDim.x * blockDim.x) {
        if (i < rs) R[i] = R[(long long) row * rs + i];
        else if (i < rs + is) inj[i - rs] = inj[(long long) row * is + (i - rs)];
        else mixed[i - rs - is] = mixed[(long long) row * ms + (i - rs - is)];
    }
}
}  // namespace

void mtp_take_row(float* R, int64_t R_stride, float* inj, int64_t inj_stride, float* mixed, int64_t mixed_stride,
                  const int32_t* row_dev, void* stream) {
    const long long total = (long long) (R_stride + inj_stride + mixed_stride);
    const unsigned blocks = (unsigned) ((total + 255) / 256 < 64 ? (total + 255) / 256 : 64);
    mtp_take_row_kernel<<<blocks, 256, 0, (cudaStream_t) stream>>>(R, (long long) R_stride, inj, (long long) inj_stride,
                                                                   mixed, (long long) mixed_stride, row_dev);
    check("mtp_take_row");
}

#if defined(CUDART_VERSION) && CUDART_VERSION >= 12040
namespace {
struct CondHandles { unsigned long long h[16]; };
__global__ void mtp_draft_cond_kernel(CondHandles hs, int n, const float* __restrict__ probs,
                                      const int32_t* __restrict__ row, const int32_t* __restrict__ th_bits,
                                      const float* hist, int j, int calib) {
    const float p = probs[*row];
    const bool cal = calib != 0;
    // the same products, in the same order, as draft_keep on the host
    float c = 1.0f;
    for (int i = 0; i < j; ++i) c = c * basalt::core::draft_cum_acc(((const volatile float*) hist)[i], cal);
    c = c * basalt::core::draft_cum_acc(p, cal);
    const bool keep = c >= __int_as_float(*th_bits);
    cudaGraphSetConditional((cudaGraphConditionalHandle) hs.h[0], keep ? 1u : 0u);
    for (int k = 1; k < n; ++k) cudaGraphSetConditional((cudaGraphConditionalHandle) hs.h[k], 0u);
}
}  // namespace

bool mtp_draft_cond(const unsigned long long* h, int n, const float* probs, const int32_t* row,
                    const int32_t* th_bits, void* stream, const float* hist, int j, bool calib) {
    if (n < 1 || n > 16) { basalt::log::error("basalt", "mtp_draft_cond: n out of range"); std::exit(1); }
    CondHandles hs{};
    for (int k = 0; k < n; ++k) hs.h[k] = h[k];
    mtp_draft_cond_kernel<<<1, 1, 0, (cudaStream_t) stream>>>(hs, n, probs, row, th_bits, hist, j, calib ? 1 : 0);
    check("mtp_draft_cond");
    return true;
}
#else
bool mtp_draft_cond(const unsigned long long*, int, const float*, const int32_t*, const int32_t*, void*, const float*,
                    int, bool) { return false; }
#endif

namespace {
struct MtpStageArgs {
    MtpStageSeg s[6];
    int ns;
    float4* fdst;
    const volatile float4* fsrc;
    long long n4;
};
__global__ void mtp_stage_kernel(MtpStageArgs a) {
    if ((int) blockIdx.x < a.ns) {
        const MtpStageSeg g = a.s[blockIdx.x];
        for (int i = threadIdx.x; i < g.n; i += blockDim.x) g.dst[i] = ((const volatile int32_t*) g.src)[i];
        return;
    }
    const int nb = (int) gridDim.x - a.ns;
    for (long long i = (long long) (blockIdx.x - a.ns) * blockDim.x + threadIdx.x; i < a.n4;
         i += (long long) nb * blockDim.x) {
        const float4 v = const_cast<const float4*>(a.fsrc)[i];
        a.fdst[i] = v;
    }
}
}  // namespace

void mtp_stage(const MtpStageSeg* segs, int n_segs, float* f_dst, const float* f_src, int64_t n_f, void* stream) {
    if (n_segs < 0 || n_segs > 6 || n_f % 4 != 0 || ((uintptr_t) f_dst | (uintptr_t) f_src) % 16 != 0) {
        basalt::log::error("basalt", "mtp_stage: bad arguments");
        std::exit(1);
    }
    MtpStageArgs a{};
    for (int i = 0; i < n_segs; ++i) a.s[i] = segs[i];
    a.ns = n_segs;
    a.fdst = (float4*) f_dst;
    a.fsrc = (const volatile float4*) f_src;
    a.n4 = n_f / 4;
    const int fb = n_f > 0 ? (int) std::min<long long>((a.n4 + 255) / 256, 30) : 0;
    mtp_stage_kernel<<<n_segs + fb, 256, 0, (cudaStream_t) stream>>>(a);
    check("mtp_stage");
}

namespace {
struct StepEndCond { unsigned long long h[16]; };
__global__ void mtp_step_end_kernel(const int32_t* __restrict__ ids, const int32_t* __restrict__ row_dev,
                                    int32_t* __restrict__ tok_dst, int32_t* out, int j, const float* probs, float* out_p,
                                    StepEndCond hs, int n, const int32_t* __restrict__ th_bits,
                                    const float* hist, int calib) {
    const int row = *row_dev;
    const int32_t tok = ids[row];
    const float p = probs[row];
    *tok_dst = tok;
    ((volatile float*) out_p)[j] = p;
    __threadfence_system();
    ((volatile int32_t*) out)[j] = tok;
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12040
    if (n <= 0) return;
    const bool cal = calib != 0;
    // the same products, in the same order, as draft_keep on the host
    float c = 1.0f;
    for (int i = 0; i < j; ++i) c = c * basalt::core::draft_cum_acc(((const volatile float*) hist)[i], cal);
    c = c * basalt::core::draft_cum_acc(p, cal);
    const bool keep = c >= __int_as_float(*th_bits);
    cudaGraphSetConditional((cudaGraphConditionalHandle) hs.h[0], keep ? 1u : 0u);
    for (int k = 1; k < n; ++k) cudaGraphSetConditional((cudaGraphConditionalHandle) hs.h[k], 0u);
#endif
}
}  // namespace

bool mtp_step_end(const int32_t* ids, const int32_t* row_dev, int32_t* tok_dst, int32_t* out, int j, const float* probs,
                  float* out_p, const unsigned long long* h, int n, const int32_t* th_bits,
                  const float* hist, void* stream, bool calib) {
#if !(defined(CUDART_VERSION) && CUDART_VERSION >= 12040)
    if (n > 0) return false;
#endif
    if (n > 16) { basalt::log::error("basalt", "mtp_step_end: n out of range"); std::exit(1); }
    StepEndCond hs{};
    for (int k = 0; k < n; ++k) hs.h[k] = h[k];
    mtp_step_end_kernel<<<1, 1, 0, (cudaStream_t) stream>>>(ids, row_dev, tok_dst, out, j, probs, out_p, hs, n, th_bits,
                                                            hist, calib ? 1 : 0);
    check("mtp_step_end");
    return true;
}

namespace {
__global__ void window_ids_kernel(int32_t* steps, int window, int32_t* ids, long long stride) {
    const int q = blockIdx.y;
    int32_t* st = steps + q * 4;
    const int n_kv = st[1];
    const int start = n_kv > window ? n_kv - window : 0;
    const int width = n_kv - start;
    for (int j = blockIdx.x * blockDim.x + threadIdx.x; j < width; j += gridDim.x * blockDim.x)
        ids[q * stride + j] = start + j;
    __syncthreads();
    if (blockIdx.x == 0 && threadIdx.x == 0) st[3] = width;
}
}  // namespace

void window_ids(int32_t* steps, int n, int window, int32_t* ids, int64_t ids_stride, void* stream) {
    window_ids_kernel<<<dim3(8, (unsigned) n), 256, 0, (cudaStream_t) stream>>>(steps, window, ids, (long long) ids_stride);
    check("window_ids");
}

void dense_steps(const int32_t* cells, int n, int32_t* steps, void* stream) {
    dense_steps_kernel<<<1, 64, 0, (cudaStream_t) stream>>>(cells, n, steps);
    check("dense_steps");
}

void gdn_conv_l2_multi(const float* history, const float* qkv, const float* conv_w, float* h, int channels,
                       int qk_heads, float eps, int n_tok, void* stream, int t_begin) {
    if (!history || !qkv || !conv_w || !h || channels % S != 0 || n_tok < 1 || n_tok > kVerifyMaxT) {
        basalt::log::error("basalt", "gdn_conv_l2_multi: invalid arguments");
        std::exit(1);
    }
    launch_pdl(gdn_conv_l2_multi_kernel, dim3((unsigned) (channels / S), (unsigned) n_tok), dim3(S), 0,
               (cudaStream_t) stream, history, qkv, conv_w, h, channels, qk_heads, eps, t_begin);
    check("gdn_conv_l2_multi");
}

void gdn_conv_l2_seg(const SegRow* rows, size_t hist_off, const float* qkv, const float* conv_w, float* h, int channels,
                     int qk_heads, float eps, int n_rows, void* stream) {
    if (!rows || !qkv || !conv_w || !h || channels % S != 0 || n_rows < 1) {
        basalt::log::error("basalt", "gdn_conv_l2_seg: invalid arguments");
        std::exit(1);
    }
    launch_pdl(gdn_conv_l2_seg_kernel, dim3((unsigned) (channels / S), (unsigned) n_rows), dim3(S), 0,
               (cudaStream_t) stream, rows, hist_off, qkv, conv_w, h, channels, qk_heads, eps);
    check("gdn_conv_l2_seg");
}

void gdn_step_norm_seg(const SegRow* rows, size_t state_off, const float* h, int conv_channels, const float* gate,
                       const float* beta, const float* z, const float* gamma, float eps, float* y, int h_k, int h_v,
                       int n_rows, void* stream) {
    if (!rows || !h || !gate || !beta || !z || !gamma || !y || h_k <= 0 || h_v % h_k || n_rows < 1) {
        basalt::log::error("basalt", "gdn_step_norm_seg: invalid arguments");
        std::exit(1);
    }
    launch_pdl(gdn_step_norm_seg_kernel, dim3((unsigned) h_v, (unsigned) n_rows), dim3(S, RG), 0, (cudaStream_t) stream,
               rows, state_off, h, conv_channels, gate, beta, z, gamma, eps, y, h_k, h_v);
    check("gdn_step_norm_seg");
}

void gdn_commit_layers_seg(const GdnCommitSeg& a, void* stream, int blocks) {
    if (a.n_layers <= 0 || a.n_rows <= 0) return;
    const int conv_blocks = (a.C + 32 * RG - 1) / (32 * RG);
    gdn_commit_layers_seg_kernel<<<dim3((unsigned) (blocks > 0 ? blocks : 1), (unsigned) a.n_rows), dim3(32, RG), 0,
                                   (cudaStream_t) stream>>>(a, conv_blocks);
    check("gdn_commit_layers_seg");
}

void gdn_commit_begin(CommitCtl* ctl, const int32_t* epoch, uint32_t* begun, void* stream) {
    gdn_commit_begin_kernel<<<1, 1, 0, (cudaStream_t) stream>>>(ctl, epoch, begun);
    check("gdn_commit_begin");
}

void gdn_commit_layers_dyn(const GdnCommitLayers& a, CommitCtl* ctl, void* stream, int blocks) {
    if (a.n_layers <= 0) return;
    const int conv_blocks = (a.C + 32 * RG - 1) / (32 * RG);
    gdn_commit_layers_dyn_kernel<<<(unsigned) (blocks > 0 ? blocks : 1), dim3(32, RG), 0, (cudaStream_t) stream>>>(
        a, conv_blocks, ctl);
    check("gdn_commit_layers_dyn");
}

void gdn_commit_finish(const GdnCommitLayers& a, CommitCtl* ctl, void* stream, int blocks) {
    if (a.n_layers <= 0) return;
    const int conv_blocks = (a.C + 32 * RG - 1) / (32 * RG);
    gdn_commit_finish_kernel<<<(unsigned) (blocks > 0 ? blocks : 1), dim3(32, RG), 0, (cudaStream_t) stream>>>(
        a, conv_blocks, ctl, wait_abort_device_word());
    check("gdn_commit_finish");
}


void gdn_commit_lazy(const GdnCommitLayers& a, CommitCtl* ctl, int must_layers, const uint32_t* stop,
                     uint32_t stop_value, void* stream, int blocks, const GdnLazyPf* pf) {
    if (a.n_layers <= 0) return;
    const int conv_blocks = (a.C + 32 * RG - 1) / (32 * RG);
    gdn_commit_lazy_kernel<<<(unsigned) (blocks > 0 ? blocks : 1), dim3(32, RG), 0, (cudaStream_t) stream>>>(
        a, conv_blocks, ctl, must_layers, stop, stop_value, pf != nullptr ? *pf : GdnLazyPf{});
    check("gdn_commit_lazy");
}

bool gdn_commit_lazy_none(CommitCtl* ctl) {
    const uint32_t none = 0x40000000u;
    return basalt::core::device_copy(ctl->w + (size_t) kCtlWords * 10, &none, 4, cudaMemcpyHostToDevice) == cudaSuccess;
}


void gdn_ab_multi(const float* x, const uint16_t* w_alpha, const uint16_t* w_beta, const float* dt, const float* ssm_a,
                  float* gate, float* beta, int n_embd, int h_v, int n_tok, void* stream) {
    if (n_embd % 8 != 0 || n_tok < 1 || n_tok > kVerifyMaxT) {
        basalt::log::error("basalt", "gdn_ab_multi: invalid arguments");
        std::exit(1);
    }
    const unsigned blocks = (unsigned) ((2 * h_v + 1) / 2);
    if (n_embd == 32 * 8 * 10) {   // rows of 2560 take the unrolled kernel (the same bits)
        if (n_tok <= 4)
            launch_pdl(gdn_ab_multi_unrolled_kernel<4, 10>, dim3(blocks), dim3(64), 0, (cudaStream_t) stream,
                       x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok);
        else if (n_tok <= 6)
            launch_pdl(gdn_ab_multi_unrolled_kernel<6, 10>, dim3(blocks), dim3(64), 0, (cudaStream_t) stream,
                       x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok);
        else if (n_tok <= 8)
            launch_pdl(gdn_ab_multi_unrolled_kernel<8, 10>, dim3(blocks), dim3(64), 0, (cudaStream_t) stream,
                       x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok);
        else
            launch_pdl(gdn_ab_multi_unrolled_kernel<kVerifyMaxT, 10>, dim3(blocks), dim3(64), 0, (cudaStream_t) stream,
                       x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok);
    } else if (n_tok <= 4) {
        launch_pdl(gdn_ab_multi_kernel<4>, dim3(blocks), dim3(64), 0, (cudaStream_t) stream,
                   x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok);
    } else {
        launch_pdl(gdn_ab_multi_kernel<kVerifyMaxT>, dim3(blocks), dim3(64), 0, (cudaStream_t) stream,
                   x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok);
    }
    check("gdn_ab_multi");
}

void gdn_step_norm_multi(float* state, const float* h, int conv_channels, const float* gate, const float* beta,
                         const float* z, const float* gamma, float eps, float* y, int h_k, int h_v, int n_tok,
                         const int32_t* n_keep, void* stream, int t_out_begin) {
    if (!state || !h || !gate || !beta || !z || !gamma || !y || h_k <= 0 || h_v % h_k || n_tok < 1 ||
        n_tok > kVerifyMaxT) {
        basalt::log::error("basalt", "gdn_step_norm_multi: invalid arguments");
        std::exit(1);
    }
    if (n_keep != nullptr && t_out_begin >= n_tok) {
        gdn_step_commit_kernel<<<dim3((unsigned) h_v, 4u), dim3(32, RG), 0, (cudaStream_t) stream>>>(
            state, h, conv_channels, gate, beta, h_k, h_v, n_keep);
    } else {
        launch_pdl(gdn_step_norm_multi_kernel, dim3((unsigned) h_v), dim3(S, RG), 0, (cudaStream_t) stream,
                   state, h, conv_channels, gate, beta, z, gamma, eps, y, h_k, h_v, n_tok, n_keep, t_out_begin);
    }
    check("gdn_step_norm_multi");
}

namespace {
// one thread per window entry: up to kVerifyMaxT tokens x 10 routed experts (80), so 128 (a smaller table drops the last entries of a long window)
constexpr int kResidentPlanMax = 256;
static_assert(kVerifyMaxT * 10 <= kResidentPlanMax, "resident_plan: one thread per entry");
__global__ void __launch_bounds__(kResidentPlanMax) resident_plan_kernel(const int32_t* __restrict__ ids, int n, int k, const int32_t* __restrict__ res,
                                     int n_expert, const uint8_t* cache_base, const unsigned long long* slot_off,
                                     long long blob, int32_t* __restrict__ pl, long long capx, uint32_t* skip,
                                     uint32_t ring, volatile uint32_t* plan_err, float* __restrict__ weights,
                                     int layer_idx, int n_layers, RoutePruneParams prune,
                                     const RoutePruneParams* __restrict__ d_prune,
                                     unsigned long long* __restrict__ d_prof) {
    __shared__ int32_t s_ids[kResidentPlanMax];
    __shared__ unsigned long long s_ptr[kResidentPlanMax];
    __shared__ int32_t s_first[kResidentPlanMax];
    __shared__ int32_t s_cnt[kResidentPlanMax];
    __shared__ int32_t s_gstart[kResidentPlanMax];
    __shared__ float s_w[kResidentPlanMax];
    __shared__ float s_wn[kResidentPlanMax];
    __shared__ float s_u[kResidentPlanMax];
    __shared__ int32_t s_ufirst[kResidentPlanMax];
    __shared__ int32_t s_core[kResidentPlanMax];
    __shared__ int32_t s_keep[kResidentPlanMax];
    __shared__ float s_rank_u[kResidentPlanMax];
    __shared__ int s_m_cut;
    __shared__ RoutePruneParams s_cfg;
    __shared__ int s_bad;
    const int tid = threadIdx.x;
    if (tid == 0) {
        s_bad = 0;
        s_m_cut = 0;
        s_cfg = d_prune != nullptr ? *d_prune : prune;
    }
    __syncthreads();
    pdl_wait();

    int pmode = s_cfg.mode;
    const int k_min = s_cfg.k_min;
    const float w_min = s_cfg.w_min;
    const int budget_b = s_cfg.budget_b;
    const int prof_on = s_cfg.profile;
    const int k_anchor = s_cfg.k_anchor;
    const int pos_decay = s_cfg.pos_decay > 0 ? s_cfg.pos_decay : 2;
    if (pmode > 0 && (weights == nullptr || (pmode == 10 && n <= k) ||
                      layer_idx < s_cfg.protect_head ||
                      (n_layers > 0 && layer_idx >= n_layers - s_cfg.protect_tail))) {
        pmode = 0;
    }

    int32_t eid = -1;
    if (tid < n) {
        eid = ids[tid];
        s_ids[tid] = eid;
        const int32_t slot = (eid >= 0 && eid < n_expert) ? res[eid] : -1;
        if (slot < 0) {
            atomicOr(&s_bad, 1);
        } else {
            s_ptr[tid] = (unsigned long long) (cache_base + (slot_off ? (size_t) slot_off[slot] : (size_t) slot * (size_t) blob));
        }
        const float w_in = (weights != nullptr) ? weights[tid] : 1.0f;
        if (pmode > 0 && weights != nullptr) s_w[tid] = w_in;
        s_keep[tid] = (w_in > 0.0f) ? 1 : 0;
        s_core[tid] = 1;
        s_ufirst[tid] = 0;
        s_u[tid] = -1.0f;
    } else {
        s_keep[tid] = 0;
        s_core[tid] = 0;
        s_ufirst[tid] = 0;
        s_u[tid] = -1.0f;
    }
    __syncthreads();
    if (s_bad) {
        if (tid == 0 && skip != nullptr) *skip = 0;
        if (tid == 0 && skip == nullptr) {   // no host plan to fall back on: an empty plan, and the host is told
            pl[0] = 0; pl[1] = 0; pl[2] = 0;
            if (plan_err != nullptr) { *plan_err = 1; __threadfence_system(); }
        }
        return;
    }

    if (prof_on != 0 && tid < n) {
        int raw_first = 1;
        for (int j = 0; j < tid; ++j) {
            if (s_ids[j] == eid) { raw_first = 0; break; }
        }
        s_ufirst[tid] = raw_first;
    }

    const bool run_moespec = (pmode == 6 && weights != nullptr && k > 1 && budget_b >= 1);
    const bool run_mode10  = (pmode == 10 && weights != nullptr && k > 1 && n > k);
    const bool run_core_prune = (pmode > 0 && pmode != 6 && pmode != 10 && weights != nullptr && k > 1 && k_min >= 1 && k_min < k);

    if (run_moespec || run_mode10 || run_core_prune) {
        const int tok_i = tid / k;
        const int base = tok_i * k;
        int rank_in_tok = 0;
        float tok_sum = 0.0f;
        int k_tok = k_min;
        if (pmode == 9 && k_anchor > k_min) {
            const int dec = k_anchor - tok_i * pos_decay;
            k_tok = dec > k_min ? dec : k_min;
            if (k_tok > k) k_tok = k;
        }
        if (tid < n) {
            const float wt = s_w[tid];
            for (int j = 0; j < k; ++j) {
                const float wj = s_w[base + j];
                tok_sum += wj;
                if (wj > wt || (wj == wt && base + j < tid)) ++rank_in_tok;
            }
            s_core[tid] = (rank_in_tok < k_tok) ? 1 : 0;
            s_wn[tid] = (tok_sum > 0.0f) ? (wt / tok_sum) : 0.0f;
        }
        __syncthreads();

        if (run_mode10) {
            // Mode 10: SurvMass-Knapsack (Survival-Weighted Mass-Target Water-Filling + U-Depth + Anti-Starvation + Free-Reuse Closure)
            float u_surv = 0.0f;
            int raw_first = 0;
            if (tid < n) {
                raw_first = 1;
                for (int j = 0; j < n; ++j) {
                    if (s_ids[j] == eid) {
                        if (j < tid) raw_first = 0;
                        const int tj = j / k;
                        const float lt = (tj < 16) ? s_cfg.tok_w[tj] : s_cfg.tok_w[15];
                        u_surv += lt * s_wn[j];
                    }
                }
                s_ufirst[tid] = raw_first;
                s_u[tid] = raw_first ? u_surv : -1.0f;
            }
            __syncthreads();
            int u_rank = 0;
            if (tid < n) {
                for (int j = 0; j < n; ++j) {
                    if (s_ufirst[j]) {
                        const float uj = s_u[j];
                        if (uj > u_surv || (uj == u_surv && s_ids[j] < eid)) ++u_rank;
                    }
                }
                if (raw_first) s_rank_u[u_rank] = u_surv;
            }
            __syncthreads();
            const int T_tok = n / k;
            if (tid == 0) {
                int n_uniq = 0;
                for (int j = 0; j < n; ++j) n_uniq += s_ufirst[j];
                float lam_tot = 0.0f;
                for (int t = 0; t < T_tok; ++t) lam_tot += (t < 16) ? s_cfg.tok_w[t] : s_cfg.tok_w[15];
                const int d_tail = (n_layers > 0) ? (n_layers - 1 - layer_idx) : 999;
                const int d_edge = layer_idx < d_tail ? layer_idx : d_tail;
                const float edge_w = 1.0f / (1.0f + 0.35f * (float) d_edge);
                const float theta_l = s_cfg.theta_mid + (s_cfg.theta_edge - s_cfg.theta_mid) * edge_w;
                const float target = theta_l * lam_tot;
                float acc = 0.0f;
                int m = 0;
                const int b_lim = (budget_b > 0 && budget_b < n_uniq) ? budget_b : n_uniq;
                for (int r = 0; r < b_lim; ++r) {
                    acc += s_rank_u[r];
                    m = r + 1;
                    if (acc >= target) break;
                }
                s_m_cut = m > 0 ? m : 1;
            }
            __syncthreads();
            // Parallel O(1) anti-starvation floor + water-fill selection (zero powf, zero serial while-loop!)
            if (tid < n) {
                const float lt = (tok_i < 16) ? s_cfg.tok_w[tok_i] : s_cfg.tok_w[15];
                int k_hi = (int) (s_cfg.tau_anchor * (float) k + 0.5f);
                if (k_hi < 1) k_hi = 1;
                if (k_hi >= k) k_hi = k - 1;
                int k_lo = (int) (s_cfg.tau_min * (float) k + 0.5f);
                if (k_lo < 1) k_lo = 1;
                if (k_lo > k_hi) k_lo = k_hi;
                const int k_floor = k_lo + (int) ((float) (k_hi - k_lo) * lt + 0.5f);
                int keep = (u_rank < s_m_cut || rank_in_tok < k_floor) ? 1 : 0;
                if (s_cfg.anchor_exact != 0 && tok_i == 0) keep = 1;
                s_keep[tid] = keep;
            }
            __syncthreads();
            // Free-reuse closure: admit every occurrence of any kept/core/anchor-exact expert at 0 marginal HBM cost
            if (tid < n) {
                int kept_e = s_keep[tid];
                if (!kept_e) {
                    for (int j = 0; j < n; ++j) {
                        if (s_keep[j] && s_ids[j] == eid) { kept_e = 1; break; }
                    }
                }
                s_core[tid] = kept_e;
            }
            __syncthreads();
            if (tid < n) s_keep[tid] = s_core[tid];
        } else if (run_moespec) {
            // Mode 6: MoE-Spec (arXiv:2602.16052) fair baseline — global top-B distinct experts by window utility U(e),
            // without per-token k_min floor or core-anchored free reuse.
            float win_util = 0.0f;
            if (tid < n) {
                int raw_first = 1;
                for (int j = 0; j < n; ++j) {
                    if (s_ids[j] == eid) {
                        if (j < tid) raw_first = 0;
                        win_util += s_wn[j];
                    }
                }
                s_ufirst[tid] = raw_first;
                s_u[tid] = raw_first ? win_util : -1.0f;
            }
            __syncthreads();
            if (tid < n) {
                int u_rank = 0;
                for (int j = 0; j < n; ++j) {
                    if (s_ufirst[j]) {
                        const float uj = s_u[j];
                        if (uj > win_util || (uj == win_util && s_ids[j] < eid)) ++u_rank;
                    }
                }
                s_keep[tid] = (u_rank < budget_b) ? 1 : 0;
            }
        } else if (pmode == 9) {
            // Mode 9: V4 Position-Aware Anchor-Protected Progressive Coalesced Window Pruning (+ optional budget_b cap).
            // Anchor token (t=0) keeps k_anchor experts; speculative tokens decay toward k_min while freely reusing
            // every expert already loaded by any core slot (zero extra HBM bytes!).
            float win_util = 0.0f;
            int core_freq = 0;
            if (tid < n) {
                int raw_first = 1;
                for (int j = 0; j < n; ++j) {
                    if (s_ids[j] == eid) {
                        if (j < tid) raw_first = 0;
                        core_freq += s_core[j];
                        win_util += s_wn[j];
                    }
                }
                s_ufirst[tid] = raw_first;
                // Core-anchored experts get +1000 priority so budget_b never evicts anchor/core experts
                s_u[tid] = raw_first ? (win_util + (core_freq >= 1 ? 1000.0f : 0.0f)) : -1.0f;
            }
            __syncthreads();
            if (tid < n) {
                int keep = (s_core[tid] != 0 || core_freq >= 1) ? 1 : 0;
                if (!keep && win_util >= w_min) {
                    if (budget_b > 0) {
                        int u_rank = 0;
                        const float my_u = win_util;
                        for (int j = 0; j < n; ++j) {
                            if (s_ufirst[j]) {
                                const float uj = s_u[j];
                                if (uj > my_u || (uj == my_u && s_ids[j] < eid)) ++u_rank;
                            }
                        }
                        keep = (u_rank < budget_b) ? 1 : 0;
                    } else {
                        keep = 1;
                    }
                }
                s_keep[tid] = keep;
            }
        } else {
            if (tid < n) {
                const float wt = s_w[tid];
                int keep = (rank_in_tok < k_tok) ? 1 : 0;
                if (!keep && pmode >= 2) {
                    int win_freq = 0, core_freq = 0;
                    float win_util = 0.0f;
                    for (int j = 0; j < n; ++j) {
                        if (s_ids[j] == eid) {
                            ++win_freq;
                            core_freq += s_core[j];
                            win_util += s_wn[j];
                        }
                    }
                    if (pmode == 2) keep = (win_freq >= 2 || wt >= w_min * tok_sum) ? 1 : 0;
                    else if (pmode == 3) keep = ((win_freq >= 2 && rank_in_tok < k_min + 2) || wt >= w_min * tok_sum) ? 1 : 0;
                    else if (pmode == 4) keep = (core_freq >= 1 || wt >= w_min * tok_sum) ? 1 : 0;
                    else if (pmode == 8) keep = (win_util >= w_min) ? 1 : 0;  // ablation: Mode-5 without core-anchored free reuse
                    else keep = (core_freq >= 1 || win_util >= w_min) ? 1 : 0; // mode 5 & 7: HBM-optimal U(e) + free core reuse
                }
                s_keep[tid] = keep;
            }
        }
        __syncthreads();
        if (tid < n) {
            if (pmode == 7) {
                // Ablation: Mode-5 without L1 weight renormalization
                weights[tid] = s_keep[tid] ? s_w[tid] : 0.0f;
            } else {
                float kept_sum = 0.0f;
                for (int j = 0; j < k; ++j) {
                    if (s_keep[base + j]) kept_sum += s_w[base + j];
                }
                weights[tid] = (s_keep[tid] && kept_sum > 0.0f) ? (s_w[tid] * (tok_sum / kept_sum)) : 0.0f;
            }
        }
        __syncthreads();
    } else if (prof_on != 0) {
        __syncthreads();
    }

    int first_j = tid;
    int rank_in_group = 0;
    int count_same = 0;
    const bool active = (tid < n) && (s_keep[tid] != 0);
    if (active) {
        for (int j = 0; j < n; ++j) {
            if (s_keep[j] && s_ids[j] == eid) {
                if (j < first_j) first_j = j;
                if (j < tid) ++rank_in_group;
                ++count_same;
            }
        }
        const bool is_first = (first_j == tid);
        s_first[tid] = is_first ? 1 : 0;
        s_cnt[tid] = is_first ? count_same : 0;
    } else if (tid < n) {
        s_first[tid] = 0;
        s_cnt[tid] = 0;
    }
    __syncthreads();

    int32_t* counts = pl;
    int32_t* start = pl + 4;
    int32_t* dst = start + capx + 1;
    int32_t* tok = dst + capx;
    const long long ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
    unsigned long long* ptr = (unsigned long long*) (pl + ptr_off);
    int32_t* start2 = pl + ptr_off + 4 * capx;

    if (active && first_j == tid) {
        int grp_idx = 0;
        int ent_start = 0;
        for (int j = 0; j < tid; ++j) {
            grp_idx += s_first[j];
            ent_start += s_cnt[j];
        }
        ptr[grp_idx] = s_ptr[tid];
        start[grp_idx] = ent_start;
        s_gstart[tid] = ent_start;
    }
    __syncthreads();

    if (active) {
        const int out_idx = s_gstart[first_j] + rank_in_group;
        dst[out_idx] = tid;
        tok[out_idx] = tid / k;
    }
    if (tid == 0) {
        int groups = 0;
        int n_active = 0;
        for (int j = 0; j < n; ++j) {
            groups += s_first[j];
            n_active += s_cnt[j];
        }
        start[groups] = n_active;
        start2[0] = n_active;
        counts[0] = groups;
        counts[1] = n_active;
        counts[2] = 0;
        if (prof_on != 0 && d_prof != nullptr && layer_idx >= 0) {
            int raw_uniq = 0;
            for (int j = 0; j < n; ++j) raw_uniq += s_ufirst[j];
            unsigned long long* lp = d_prof + (size_t) layer_idx * 5;
            atomicAdd(lp + 0, (unsigned long long) raw_uniq);
            atomicAdd(lp + 1, (unsigned long long) groups);
            atomicAdd(lp + 2, (unsigned long long) n);
            atomicAdd(lp + 3, (unsigned long long) n_active);
            atomicAdd(lp + 4, 1ull);
        }
        if (skip != nullptr) {
            __threadfence();
            *skip = ring;
        }
    }
}


__global__ void __launch_bounds__(kResidentPlanMax) coact_resident_plan_v8_kernel(
    const int32_t* __restrict__ ids, int n, int k, const int32_t* __restrict__ res,
    int n_expert, const uint8_t* cache_base, const unsigned long long* slot_off,
    long long blob, int32_t* __restrict__ pl, long long capx, uint32_t* skip,
    uint32_t ring, volatile uint32_t* plan_err, float* __restrict__ weights,
    int layer_idx, int n_layers, RoutePruneParams prune,
    const RoutePruneParams* __restrict__ d_prune,
    unsigned long long* __restrict__ d_prof,
    CoActPlanArgs ca) {
    using namespace coact_dev;
    __shared__ int32_t s_ids[kResidentPlanMax];
    __shared__ unsigned long long s_ptr[kResidentPlanMax];
    __shared__ int32_t s_first[kResidentPlanMax];
    __shared__ int32_t s_cnt[kResidentPlanMax];
    __shared__ int32_t s_gstart[kResidentPlanMax];
    __shared__ float s_w[kResidentPlanMax];
    __shared__ float s_wn[kResidentPlanMax];
    __shared__ float s_u[kResidentPlanMax];
    __shared__ int32_t s_ufirst[kResidentPlanMax];
    __shared__ int32_t s_core[kResidentPlanMax];
    __shared__ int32_t s_keep[kResidentPlanMax];
    __shared__ float s_rank_u[kResidentPlanMax];
    __shared__ int s_m_cut;
    __shared__ RoutePruneParams s_cfg;
    __shared__ int s_bad;

    // CoAct shared state (3.4 KB total -> fits easily in 228 KB SM120 shared mem!)
    __shared__ uint8_t  s_in_w[kCoActMaxExperts];
    __shared__ uint8_t  s_win[kCoActMaxExperts];
    __shared__ int32_t  s_wid[32];
    __shared__ float    s_wm[32];
    __shared__ uint32_t s_cur_bits[16];
    __shared__ int32_t  s_pos0;
    __shared__ int32_t  s_w_empty;
    __shared__ int32_t  s_core_ids[kCoActMaxParT][kCoActMaxK];
    __shared__ int32_t  s_out_ids[kResidentPlanMax];

    __shared__ int   s_ca_mode;
    __shared__ float s_ca_gamma;
    __shared__ float s_ca_beta;
    __shared__ int   s_ca_kcore;
    __shared__ int   s_ca_B;
    __shared__ float s_ca_ptau;
    __shared__ int   s_ca_wcap;
    __shared__ float s_ca_wsb;
    __shared__ int   s_ca_do;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    // PHASE 0 (BEFORE pdl_wait): resolve configs & load CoActState in parallel while hc_fused_read finishes!
    if (tid == 0) {
        s_bad = 0;
        s_m_cut = 0;
        s_cfg = d_prune != nullptr ? *d_prune : prune;
        int mode = ca.mode;
        float gamma_l = ca.gamma_l;
        float beta = ca.beta;
        int k_core = ca.k_core;
        int prof_z = 0;
        int B = (ca.block_stride >= 1) ? ca.block_stride : 1;
        float ptau = ca.prune_tau;
        int wcap_cfg = (ca.w_cap >= 1) ? ca.w_cap : kCoActWCap;
        float wsb = ca.ws_r2_bonus;
        resolve_live_params(layer_idx, k, ca.d_live, mode, gamma_l, beta, k_core, prof_z, B, ptau, wcap_cfg, wsb);
        const int n_tail = k - k_core;
        const int w_cap = clamp_w_cap(wcap_cfg, n_tail);
        s_ca_mode = mode;
        s_ca_gamma = gamma_l;
        s_ca_beta = beta;
        s_ca_kcore = k_core;
        s_ca_B = B;
        s_ca_ptau = ptau;
        s_ca_wcap = w_cap;
        s_ca_wsb = wsb;
        s_ca_do = (mode > 0 && gamma_l > 0.0f && ca.m_in != nullptr && ca.logits != nullptr) ? 1 : 0;
    }
    __syncthreads();

    const bool do_ca = (s_ca_do != 0);
    const int ca_B = s_ca_B;
    const int ca_wcap = s_ca_wcap;
    if (do_ca) {
        auto* iw4 = reinterpret_cast<uint32_t*>(s_in_w);
        auto* wn4 = reinterpret_cast<uint32_t*>(s_win);
        if (tid < 128) iw4[tid] = 0u;
        if (ca_B == 1 && tid >= 128) wn4[tid - 128] = 0u;
        const auto* st = reinterpret_cast<const CoActState*>(ca.m_in);
        if (tid < 32) {
            const int32_t w_i = (tid < ca_wcap) ? (st->id_p1[tid] - 1) : -1;
            const float w_v = (tid < ca_wcap) ? st->val[tid] : 0.0f;
            s_wid[tid] = w_i;
            s_wm[tid] = w_v;
            if (tid < 16) s_cur_bits[tid] = st->cur_bits[tid];
            if (tid == 0) s_pos0 = st->pos;
        }
        __syncthreads();
        if (tid < ca_wcap && s_wid[tid] >= 0) s_in_w[s_wid[tid]] = 1;
        if (warp == 0) {
            const bool emp = (__ballot_sync(0xffffffffu, lane < ca_wcap && s_wid[lane] >= 0) == 0u);
            if (lane == 0) s_w_empty = emp ? 1 : 0;
        }
    }
    __syncthreads();

    // Wait ONCE for hc_fused_read!
    pdl_wait();

    // PHASE 1: In-Shared-Memory CoAct Bitonic Routing (ZERO extra kernel launch, ZERO global ids/wgt round-trip!)
    if (do_ca) {
        const int T = ca.T;
        const int k_core = s_ca_kcore;
        const int n_tail = k - k_core;
        const float gamma_l = s_ca_gamma;
        const float beta = s_ca_beta;
        const int mode = s_ca_mode;
        const float ptau = s_ca_ptau;
        if (ca_B > 1) {
            const int pos0 = s_pos0;
            const int blk_lo = pos0 / ca_B;
            const int blk_hi = (pos0 + T - 1) / ca_B;
            for (int blk = blk_lo; blk <= blk_hi; ++blk) {
                for (int tok = warp; tok < T; tok += 8) {
                    if ((pos0 + tok) / ca_B == blk) {
                        const int32_t wid = (lane < ca_wcap) ? s_wid[lane] : -1;
                        const float   wm  = (lane < ca_wcap) ? s_wm[lane]  : 0.0f;
                        int32_t oid = -1;
                        float ow = 0.0f;
                        const int32_t my_i = route_one_token_bitonic<false>(
                            lane, n_expert, k, k_core, n_tail, ca_wcap, gamma_l,
                            ca.logits + (size_t) tok * (size_t) ca.ld,
                            const_cast<int32_t*>(ids) + (size_t) tok * (size_t) k,
                            weights ? (weights + (size_t) tok * (size_t) k) : nullptr,
                            wid, wm, (s_w_empty != 0), s_in_w, s_core_ids[tok], ptau, oid, ow);
                        if (lane < k) {
                            s_ids[tok * k + lane] = oid;
                            s_w[tok * k + lane] = ow;
                            s_out_ids[tok * k + lane] = my_i;
                        }
                        if (blk < blk_hi && lane < k && my_i >= 0) {
                            atomicOr(&s_cur_bits[my_i >> 5], 1u << (my_i & 31));
                        }
                    }
                }
                if (blk < blk_hi) {
                    __syncthreads();
                    if (warp == 0) {
                        int32_t wid = (lane < ca_wcap) ? s_wid[lane] : -1;
                        float   wm  = (lane < ca_wcap) ? s_wm[lane]  : 0.0f;
                        block_commit_step(lane, ca_wcap, mode, beta, ca_B, wid, wm, s_in_w, s_cur_bits, &s_core_ids[0][0]);
                        if (lane < ca_wcap) { s_wid[lane] = wid; s_wm[lane] = wm; }
                        const bool emp = (__ballot_sync(0xffffffffu, lane < ca_wcap && wid >= 0) == 0u);
                        if (lane == 0) s_w_empty = emp ? 1 : 0;
                    }
                    __syncthreads();
                }
            }
        } else {
            if (warp == 0) {
                int32_t wid = (lane < ca_wcap) ? s_wid[lane] : -1;
                float   wm  = (lane < ca_wcap) ? s_wm[lane]  : 0.0f;
                const float one_m_b = 1.0f - beta;
                for (int t = 0; t < T; ++t) {
                    const bool w_empty = (__ballot_sync(0xffffffffu, lane < ca_wcap && wid >= 0) == 0u);
                    int32_t oid = -1;
                    float ow = 0.0f;
                    const int32_t my_i = route_one_token_bitonic<false>(
                        lane, n_expert, k, k_core, n_tail, ca_wcap, gamma_l,
                        ca.logits + (size_t) t * (size_t) ca.ld,
                        const_cast<int32_t*>(ids) + (size_t) t * (size_t) k,
                        weights ? (weights + (size_t) t * (size_t) k) : nullptr,
                        wid, wm, w_empty, s_in_w, s_core_ids[0], ptau, oid, ow);
                    if (lane < k) {
                        s_ids[t * k + lane] = oid;
                        s_w[t * k + lane] = ow;
                        s_out_ids[t * k + lane] = my_i;
                    }
                    if (t + 1 < T) {
                        bitonic_state_step(lane, ca_wcap, k, mode, beta, one_m_b, my_i, wid, wm, s_in_w, s_win);
                    }
                }
            }
        }
        __syncthreads();
    } else {
        if (tid < n) {
            s_ids[tid] = ids[tid];
            s_w[tid] = (weights != nullptr) ? weights[tid] : 1.0f;
        }
        __syncthreads();
    }

    // PHASE 2: Resident Plan + Paper 1 CoSpec Window Compaction (directly on s_ids[], s_w[], s_in_w[]!)
    int pmode = s_cfg.mode;
    const int k_min = s_cfg.k_min;
    const float w_min = s_cfg.w_min;
    const int budget_b = s_cfg.budget_b;
    const int prof_on = s_cfg.profile;
    const int k_anchor = s_cfg.k_anchor;
    const int pos_decay = s_cfg.pos_decay > 0 ? s_cfg.pos_decay : 2;
    const float ws_bonus = do_ca ? s_ca_wsb : 0.0f;
    if (pmode > 0 && (weights == nullptr || (pmode == 10 && n <= k) ||
                      layer_idx < s_cfg.protect_head ||
                      (n_layers > 0 && layer_idx >= n_layers - s_cfg.protect_tail))) {
        pmode = 0;
    }

    int32_t eid = -1;
    if (tid < n) {
        eid = s_ids[tid];
        const int32_t slot = (eid >= 0 && eid < n_expert) ? res[eid] : -1;
        if (slot < 0) {
            atomicOr(&s_bad, 1);
        } else {
            s_ptr[tid] = (unsigned long long) (cache_base + (slot_off ? (size_t) slot_off[slot] : (size_t) slot * (size_t) blob));
        }
        const float w_in = s_w[tid];
        s_keep[tid] = (w_in > 0.0f) ? 1 : 0;
        s_core[tid] = 1;
        s_ufirst[tid] = 0;
        s_u[tid] = -1.0f;
    } else {
        s_keep[tid] = 0;
        s_core[tid] = 0;
        s_ufirst[tid] = 0;
        s_u[tid] = -1.0f;
    }
    __syncthreads();
    if (s_bad) {
        if (tid == 0 && skip != nullptr) *skip = 0;
        if (tid == 0 && skip == nullptr) {
            pl[0] = 0; pl[1] = 0; pl[2] = 0;
            if (plan_err != nullptr) { *plan_err = 1; __threadfence_system(); }
        }
        return;
    }

    if (prof_on != 0 && tid < n) {
        int raw_first = 1;
        for (int j = 0; j < tid; ++j) {
            if (s_ids[j] == eid) { raw_first = 0; break; }
        }
        s_ufirst[tid] = raw_first;
    }

    const bool run_moespec = (pmode == 6 && weights != nullptr && k > 1 && budget_b >= 1);
    const bool run_mode10  = (pmode == 10 && weights != nullptr && k > 1 && n > k);
    const bool run_core_prune = (pmode > 0 && pmode != 6 && pmode != 10 && weights != nullptr && k > 1 && k_min >= 1 && k_min < k);

    if (run_moespec || run_mode10 || run_core_prune) {
        const int tok_i = tid / k;
        const int base = tok_i * k;
        int rank_in_tok = 0;
        float tok_sum = 0.0f;
        int k_tok = k_min;
        if (pmode == 9 && k_anchor > k_min) {
            const int dec = k_anchor - tok_i * pos_decay;
            k_tok = dec > k_min ? dec : k_min;
            if (k_tok > k) k_tok = k;
        }
        if (tid < n) {
            const float wt = s_w[tid];
            for (int j = 0; j < k; ++j) {
                const float wj = s_w[base + j];
                tok_sum += wj;
                if (wj > wt || (wj == wt && base + j < tid)) ++rank_in_tok;
            }
            s_core[tid] = (wt > 0.0f && rank_in_tok < k_tok) ? 1 : 0;
            s_wn[tid] = (tok_sum > 0.0f) ? (wt / tok_sum) : 0.0f;
        }
        __syncthreads();

        if (run_mode10) {
            float u_surv = 0.0f;
            int raw_first = 0;
            if (tid < n) {
                raw_first = 1;
                for (int j = 0; j < n; ++j) {
                    if (s_ids[j] == eid) {
                        if (j < tid) raw_first = 0;
                        const int tj = j / k;
                        const float lt = (tj < 16) ? s_cfg.tok_w[tj] : s_cfg.tok_w[15];
                        u_surv += lt * s_wn[j];
                    }
                }
                if (ws_bonus > 0.0f && eid >= 0 && s_in_w[eid]) u_surv += ws_bonus;
                s_ufirst[tid] = raw_first;
                s_u[tid] = raw_first ? u_surv : -1.0f;
            }
            __syncthreads();
            int u_rank = 0;
            if (tid < n) {
                for (int j = 0; j < n; ++j) {
                    if (s_ufirst[j]) {
                        const float uj = s_u[j];
                        if (uj > u_surv || (uj == u_surv && s_ids[j] < eid)) ++u_rank;
                    }
                }
                if (raw_first) s_rank_u[u_rank] = u_surv;
            }
            __syncthreads();
            const int T_tok = n / k;
            if (tid == 0) {
                int n_uniq = 0;
                for (int j = 0; j < n; ++j) n_uniq += s_ufirst[j];
                float lam_tot = 0.0f;
                for (int t = 0; t < T_tok; ++t) lam_tot += (t < 16) ? s_cfg.tok_w[t] : s_cfg.tok_w[15];
                const int d_tail = (n_layers > 0) ? (n_layers - 1 - layer_idx) : 999;
                const int d_edge = layer_idx < d_tail ? layer_idx : d_tail;
                const float edge_w = 1.0f / (1.0f + 0.35f * (float) d_edge);
                const float theta_l = s_cfg.theta_mid + (s_cfg.theta_edge - s_cfg.theta_mid) * edge_w;
                const float target = theta_l * lam_tot;
                float acc = 0.0f;
                int m = 0;
                const int b_lim = (budget_b > 0 && budget_b < n_uniq) ? budget_b : n_uniq;
                for (int r = 0; r < b_lim; ++r) {
                    acc += s_rank_u[r];
                    m = r + 1;
                    if (acc >= target) break;
                }
                s_m_cut = m > 0 ? m : 1;
            }
            __syncthreads();
            if (tid < n) {
                const float lt = (tok_i < 16) ? s_cfg.tok_w[tok_i] : s_cfg.tok_w[15];
                int k_hi = (int) (s_cfg.tau_anchor * (float) k + 0.5f);
                if (k_hi < 1) k_hi = 1;
                if (k_hi >= k) k_hi = k - 1;
                int k_lo = (int) (s_cfg.tau_min * (float) k + 0.5f);
                if (k_lo < 1) k_lo = 1;
                if (k_lo > k_hi) k_lo = k_hi;
                const int k_floor = k_lo + (int) ((float) (k_hi - k_lo) * lt + 0.5f);
                int keep = (s_w[tid] > 0.0f && (u_rank < s_m_cut || rank_in_tok < k_floor)) ? 1 : 0;
                if (s_cfg.anchor_exact != 0 && tok_i == 0 && s_w[tid] > 0.0f) keep = 1;
                s_keep[tid] = keep;
            }
            __syncthreads();
            if (tid < n) {
                int kept_e = s_keep[tid];
                if (!kept_e && s_w[tid] > 0.0f) {
                    for (int j = 0; j < n; ++j) {
                        if (s_keep[j] && s_ids[j] == eid) { kept_e = 1; break; }
                    }
                }
                s_core[tid] = kept_e;
            }
            __syncthreads();
            if (tid < n) s_keep[tid] = s_core[tid];
        } else if (run_moespec) {
            float win_util = 0.0f;
            if (tid < n) {
                int raw_first = 1;
                for (int j = 0; j < n; ++j) {
                    if (s_ids[j] == eid) {
                        if (j < tid) raw_first = 0;
                        win_util += s_wn[j];
                    }
                }
                if (ws_bonus > 0.0f && eid >= 0 && s_in_w[eid]) win_util += ws_bonus;
                s_ufirst[tid] = raw_first;
                s_u[tid] = raw_first ? win_util : -1.0f;
            }
            __syncthreads();
            if (tid < n) {
                int u_rank = 0;
                for (int j = 0; j < n; ++j) {
                    if (s_ufirst[j]) {
                        const float uj = s_u[j];
                        if (uj > win_util || (uj == win_util && s_ids[j] < eid)) ++u_rank;
                    }
                }
                s_keep[tid] = (s_w[tid] > 0.0f && u_rank < budget_b) ? 1 : 0;
            }
        } else if (pmode == 9) {
            float win_util = 0.0f;
            int core_freq = 0;
            if (tid < n) {
                int raw_first = 1;
                for (int j = 0; j < n; ++j) {
                    if (s_ids[j] == eid) {
                        if (j < tid) raw_first = 0;
                        core_freq += s_core[j];
                        win_util += s_wn[j];
                    }
                }
                const float eff_u = win_util + ((ws_bonus > 0.0f && eid >= 0 && s_in_w[eid]) ? ws_bonus : 0.0f);
                s_ufirst[tid] = raw_first;
                s_u[tid] = raw_first ? (eff_u + (core_freq >= 1 ? 1000.0f : 0.0f)) : -1.0f;
                win_util = eff_u;
            }
            __syncthreads();
            if (tid < n) {
                int keep = (s_w[tid] > 0.0f && (s_core[tid] != 0 || core_freq >= 1)) ? 1 : 0;
                if (!keep && s_w[tid] > 0.0f && win_util >= w_min) {
                    if (budget_b > 0) {
                        int u_rank = 0;
                        const float my_u = win_util;
                        for (int j = 0; j < n; ++j) {
                            if (s_ufirst[j]) {
                                const float uj = s_u[j];
                                if (uj > my_u || (uj == my_u && s_ids[j] < eid)) ++u_rank;
                            }
                        }
                        keep = (u_rank < budget_b) ? 1 : 0;
                    } else {
                        keep = 1;
                    }
                }
                s_keep[tid] = keep;
            }
        } else {
            if (tid < n) {
                const float wt = s_w[tid];
                int keep = (wt > 0.0f && rank_in_tok < k_tok) ? 1 : 0;
                if (!keep && wt > 0.0f && pmode >= 2) {
                    int win_freq = 0, core_freq = 0;
                    float win_util = 0.0f;
                    for (int j = 0; j < n; ++j) {
                        if (s_ids[j] == eid) {
                            ++win_freq;
                            core_freq += s_core[j];
                            win_util += s_wn[j];
                        }
                    }
                    if (ws_bonus > 0.0f && eid >= 0 && s_in_w[eid]) win_util += ws_bonus;
                    if (pmode == 2) keep = (win_freq >= 2 || wt >= w_min * tok_sum) ? 1 : 0;
                    else if (pmode == 3) keep = ((win_freq >= 2 && rank_in_tok < k_min + 2) || wt >= w_min * tok_sum) ? 1 : 0;
                    else if (pmode == 4) keep = (core_freq >= 1 || wt >= w_min * tok_sum) ? 1 : 0;
                    else if (pmode == 8) keep = (win_util >= w_min) ? 1 : 0;
                    else keep = (core_freq >= 1 || win_util >= w_min) ? 1 : 0;
                }
                s_keep[tid] = keep;
            }
        }
        __syncthreads();
        if (tid < n) {
            if (pmode == 7) {
                weights[tid] = s_keep[tid] ? s_w[tid] : 0.0f;
            } else {
                float kept_sum = 0.0f;
                for (int j = 0; j < k; ++j) {
                    if (s_keep[base + j]) kept_sum += s_w[base + j];
                }
                weights[tid] = (s_keep[tid] && kept_sum > 0.0f) ? (s_w[tid] * (tok_sum / kept_sum)) : 0.0f;
            }
        }
        __syncthreads();
    } else {
        if (do_ca && tid < n && weights != nullptr) {
            weights[tid] = s_w[tid];
        }
        if (prof_on != 0 || do_ca) __syncthreads();
    }

    int first_j = tid;
    int rank_in_group = 0;
    int count_same = 0;
    const bool active = (tid < n) && (s_keep[tid] != 0);
    if (active) {
        for (int j = 0; j < n; ++j) {
            if (s_keep[j] && s_ids[j] == eid) {
                if (j < first_j) first_j = j;
                if (j < tid) ++rank_in_group;
                ++count_same;
            }
        }
        const bool is_first = (first_j == tid);
        s_first[tid] = is_first ? 1 : 0;
        s_cnt[tid] = is_first ? count_same : 0;
    } else if (tid < n) {
        s_first[tid] = 0;
        s_cnt[tid] = 0;
    }
    __syncthreads();

    int32_t* counts = pl;
    int32_t* start = pl + 4;
    int32_t* dst = start + capx + 1;
    int32_t* tok = dst + capx;
    const long long ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
    unsigned long long* ptr = (unsigned long long*) (pl + ptr_off);
    int32_t* start2 = pl + ptr_off + 4 * capx;

    if (active && first_j == tid) {
        int grp_idx = 0;
        int ent_start = 0;
        for (int j = 0; j < tid; ++j) {
            grp_idx += s_first[j];
            ent_start += s_cnt[j];
        }
        ptr[grp_idx] = s_ptr[tid];
        start[grp_idx] = ent_start;
        s_gstart[tid] = ent_start;
    }
    __syncthreads();

    if (active) {
        const int out_idx = s_gstart[first_j] + rank_in_group;
        dst[out_idx] = tid;
        tok[out_idx] = tid / k;
    }
    if (tid == 0) {
        int groups = 0;
        int n_active = 0;
        for (int j = 0; j < n; ++j) {
            groups += s_first[j];
            n_active += s_cnt[j];
        }
        start[groups] = n_active;
        start2[0] = n_active;
        counts[0] = groups;
        counts[1] = n_active;
        counts[2] = 0;
        if (prof_on != 0 && d_prof != nullptr && layer_idx >= 0) {
            int raw_uniq = 0;
            for (int j = 0; j < n; ++j) raw_uniq += s_ufirst[j];
            unsigned long long* lp = d_prof + (size_t) layer_idx * 5;
            atomicAdd(lp + 0, (unsigned long long) raw_uniq);
            atomicAdd(lp + 1, (unsigned long long) groups);
            atomicAdd(lp + 2, (unsigned long long) n);
            atomicAdd(lp + 3, (unsigned long long) n_active);
            atomicAdd(lp + 4, 1ull);
        }
        if (skip != nullptr) {
            __threadfence();
            *skip = ring;
        }
    }
    __syncthreads();
    pdl_launch_dependents();

    // PHASE 3 (overlapped via PDL with downstream launch): write lightweight m_snap for commit!
    if (do_ca && ca.m_snap != nullptr) {
        if (tid == 0) {
            auto* hdr = reinterpret_cast<CoActSnapHeader*>(ca.m_snap);
            hdr->magic = kCoActSnapMagic;
            hdr->mode = s_ca_mode;
            hdr->T = ca.T;
            hdr->K = k;
            hdr->has_parent = 0;
            hdr->block_stride = ca_B;
            hdr->beta = s_ca_beta;
            hdr->w_cap = ca_wcap;
        }
        int32_t* snap_ids = reinterpret_cast<int32_t*>(ca.m_snap) + (sizeof(CoActSnapHeader) / sizeof(int32_t));
        if (tid < n) snap_ids[tid] = s_out_ids[tid];
    }
}

__global__ void drift_probe_logits_kernel(const float* __restrict__ logits, int n_vocab,
                                          const int32_t* __restrict__ query, const int32_t* __restrict__ pick,
                                          float* __restrict__ out) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int32_t q_id = query[row];
    const int32_t p_id = pick[row];
    // Fast path (~80% of rows): exact draft match never queries drift_info -> skip full vocab scan!
    if (q_id == p_id) {
        if (tid == 0) {
            out[4 * row + 0] = 1.0f;
            out[4 * row + 1] = 1.0f;
            out[4 * row + 2] = 0.0f;
            out[4 * row + 3] = 100.0f;
        }
        return;
    }
    const float* lg = logits + (size_t) row * (size_t) n_vocab;
    const int n4 = n_vocab >> 2;
    const float4* lg4 = (const float4*) lg;
    float mx1 = -1e30f;
    float mx2 = -1e30f;
    int id1 = -1;
    auto push_top2 = [&](float v, int idx) {
        if (v > mx1) { mx2 = mx1; mx1 = v; id1 = idx; }
        else if (v > mx2 && idx != id1) { mx2 = v; }
    };
    for (int i = tid; i < n4; i += blockDim.x) {
        const float4 v = lg4[i];
        const int base = i << 2;
        push_top2(v.x, base + 0);
        push_top2(v.y, base + 1);
        push_top2(v.z, base + 2);
        push_top2(v.w, base + 3);
    }
    for (int i = (n4 << 2) + tid; i < n_vocab; i += blockDim.x) push_top2(lg[i], i);

    __shared__ float s_buf[32];
    __shared__ float s_buf2[32];
    __shared__ int s_id1[32];
    __shared__ int s_cnt[32];
    const int n_warps = blockDim.x >> 5;
    for (int o = 16; o > 0; o >>= 1) {
        const float om1 = __shfl_xor_sync(0xffffffffu, mx1, o);
        const int oi1 = __shfl_xor_sync(0xffffffffu, id1, o);
        const float om2 = __shfl_xor_sync(0xffffffffu, mx2, o);
        if (oi1 == id1) {
            if (om2 > mx2) mx2 = om2;
        } else if (om1 > mx1) {
            const float cand = mx1 > om2 ? mx1 : om2;
            mx2 = cand;
            mx1 = om1;
            id1 = oi1;
        } else {
            if (om1 > mx2) mx2 = om1;
        }
    }
    if ((tid & 31) == 0) {
        s_buf[tid >> 5] = mx1;
        s_buf2[tid >> 5] = mx2;
        s_id1[tid >> 5] = id1;
    }
    __syncthreads();
    if (tid == 0) {
        float m1 = s_buf[0], m2 = s_buf2[0];
        int best_id = s_id1[0];
        for (int w = 1; w < n_warps; ++w) {
            const float wm1 = s_buf[w], wm2 = s_buf2[w];
            const int wi1 = s_id1[w];
            if (wi1 == best_id) {
                if (wm2 > m2) m2 = wm2;
            } else if (wm1 > m1) {
                const float cand = m1 > wm2 ? m1 : wm2;
                m2 = cand;
                m1 = wm1;
                best_id = wi1;
            } else {
                if (wm1 > m2) m2 = wm1;
            }
        }
        s_buf[0] = m1;
        s_buf2[0] = m1 - m2;
    }
    __syncthreads();
    // Bonus-slot certification fast path (q_id < 0): only margin_12 is needed!
    if (q_id < 0) {
        if (tid == 0) {
            out[4 * row + 0] = 0.0f;
            out[4 * row + 1] = 0.0f;
            out[4 * row + 2] = 0.0f;
            out[4 * row + 3] = s_buf2[0];
        }
        return;
    }
    const float l_max = s_buf[0];
    const float l_q = (q_id >= 0 && q_id < n_vocab) ? lg[q_id] : -1e30f;
    const float l_p = (p_id >= 0 && p_id < n_vocab) ? lg[p_id] : l_max;
    const float cut = l_max - 30.0f;
    float z = 0.0f;
    int rk = 0;
    for (int i = tid; i < n4; i += blockDim.x) {
        const float4 v = lg4[i];
        const int base = i << 2;
        if (v.x > cut) z += __expf(v.x - l_max);
        if (v.y > cut) z += __expf(v.y - l_max);
        if (v.z > cut) z += __expf(v.z - l_max);
        if (v.w > cut) z += __expf(v.w - l_max);
        if (v.x > l_q || (v.x == l_q && base + 0 < q_id)) ++rk;
        if (v.y > l_q || (v.y == l_q && base + 1 < q_id)) ++rk;
        if (v.z > l_q || (v.z == l_q && base + 2 < q_id)) ++rk;
        if (v.w > l_q || (v.w == l_q && base + 3 < q_id)) ++rk;
    }
    for (int i = (n4 << 2) + tid; i < n_vocab; i += blockDim.x) {
        const float v = lg[i];
        if (v > cut) z += __expf(v - l_max);
        if (v > l_q || (v == l_q && i < q_id)) ++rk;
    }
    for (int o = 16; o > 0; o >>= 1) {
        z += __shfl_xor_sync(0xffffffffu, z, o);
        rk += __shfl_xor_sync(0xffffffffu, rk, o);
    }
    if ((tid & 31) == 0) {
        s_buf[tid >> 5] = z;
        s_cnt[tid >> 5] = rk;
    }
    __syncthreads();
    if (tid == 0) {
        float ztot = 0.0f;
        int rtot = 0;
        for (int w = 0; w < n_warps; ++w) { ztot += s_buf[w]; rtot += s_cnt[w]; }
        out[4 * row + 0] = (l_q > cut && ztot > 0.0f) ? (__expf(l_q - l_max) / ztot) : 0.0f;
        out[4 * row + 1] = (l_p > cut && ztot > 0.0f) ? (__expf(l_p - l_max) / ztot) : 0.0f;
        out[4 * row + 2] = (float) rtot;
        out[4 * row + 3] = s_buf2[0];
    }
}
__global__ void wait_flag_ge_or_kernel(const volatile uint32_t* flag, uint32_t value, const volatile uint32_t* skip) {
    if (*skip == value) return;
    while (*flag < value) spin_pause();
    __threadfence_system();
}
__global__ void copy_i32_unless_kernel(int32_t* __restrict__ dst, const volatile int32_t* src, int n,
                                       const uint32_t* skip, uint32_t value) {
    if (*skip == value) return;
    for (int i = threadIdx.x; i < n; i += blockDim.x) dst[i] = src[i];
}
__global__ void copy_or_zero_kernel(float4* __restrict__ dst, const volatile float4* src, long long n4,
                                    const uint32_t* skip, uint32_t value) {
    const bool zero = *skip == value;
    for (long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += (long long) gridDim.x * blockDim.x)
        dst[i] = zero ? make_float4(0.f, 0.f, 0.f, 0.f) : const_cast<const float4*>(src)[i];
}
}  // namespace

void resident_plan(const int32_t* ids, int n_entries, int k, const int32_t* res_layer, int n_expert,
                   const uint8_t* cache_base, const unsigned long long* slot_off, long long blob, int32_t* plan,
                   long long capx, uint32_t* skip, uint32_t ring, void* stream, uint32_t* plan_err,
                   float* weights, int layer_idx, int n_layers, RoutePruneParams prune,
                   const RoutePruneParams* d_prune, unsigned long long* d_prof) {
    launch_pdl(resident_plan_kernel, dim3(1), dim3(kResidentPlanMax), 0, (cudaStream_t) stream, ids, n_entries, k,
               res_layer, n_expert, cache_base, slot_off, blob, plan, capx, skip, ring, plan_err, weights,
               layer_idx, n_layers, prune, d_prune, d_prof);
    check("resident_plan");
}
void coact_resident_plan(const int32_t* ids, int n_entries, int k, const int32_t* res_layer, int n_expert,
                         const uint8_t* cache_base, const unsigned long long* slot_off, long long blob, int32_t* plan,
                         long long capx, uint32_t* skip, uint32_t ring, void* stream, uint32_t* plan_err,
                         float* weights, int layer_idx, int n_layers, RoutePruneParams prune,
                         const RoutePruneParams* d_prune, unsigned long long* d_prof, CoActPlanArgs coact) {
    launch_pdl(coact_resident_plan_v8_kernel, dim3(1), dim3(kResidentPlanMax), 0, (cudaStream_t) stream,
               ids, n_entries, k, res_layer, n_expert, cache_base, slot_off, blob, plan, capx, skip, ring,
               plan_err, weights, layer_idx, n_layers, prune, d_prune, d_prof, coact);
    check("coact_resident_plan");
}
void drift_probe_logits(const float* logits, int n_rows, int n_vocab, const int32_t* query,
                        const int32_t* pick, float* out, void* stream) {
    if (n_rows <= 0 || n_vocab <= 0) return;
    drift_probe_logits_kernel<<<(unsigned) n_rows, 1024, 0, (cudaStream_t) stream>>>(logits, n_vocab, query, pick, out);
    check("drift_probe_logits");
}
void wait_flag_ge_or(const uint32_t* flag, uint32_t value, const uint32_t* skip, void* stream) {
    wait_flag_ge_or_kernel<<<1, 1, 0, (cudaStream_t) stream>>>(flag, value, skip);
    check("wait_flag_ge_or");
}
void copy_i32_from_mapped_unless(int32_t* dst, const int32_t* src, long long n, const uint32_t* skip, uint32_t value,
                                 void* stream) {
    if (n <= 0) return;
    copy_i32_unless_kernel<<<1, 128, 0, (cudaStream_t) stream>>>(dst, (const volatile int32_t*) src, (int) n, skip, value);
    check("copy_i32_from_mapped_unless");
}
void copy_or_zero_from_mapped(float* dst, const float* src, long long n, const uint32_t* skip, uint32_t value,
                              void* stream) {
    if (n <= 0) return;
    const long long n4 = n / 4;
    const int blocks = (int) ((n4 + 255) / 256 < 64 ? (n4 + 255) / 256 : 64);
    copy_or_zero_kernel<<<blocks, 256, 0, (cudaStream_t) stream>>>((float4*) dst, (const volatile float4*) src, n4, skip,
                                                                    value);
    check("copy_or_zero_from_mapped");
}

namespace {
__global__ void word_copy_list_kernel(WordCopyList l) {
    const WordCopy e = l.e[blockIdx.x];
    for (int i = threadIdx.x; i < e.n; i += blockDim.x) e.dst[i] = e.src[i];
}
}  // namespace

void word_copy_list(const WordCopyList& l, void* stream) {
    if (l.n <= 0) return;
    word_copy_list_kernel<<<l.n, 128, 0, (cudaStream_t) stream>>>(l);
    check("word_copy_list");
}

void embedding_gather_dev(const uint8_t* codes, const float* scales, const float* offsets, const int32_t* tokens,
                          int n_tok, int64_t n, int code_bits, int code_bias, int group_elems, uint64_t row_codes,
                          uint64_t row_groups, float* out, void* stream) {
    embedding_gather_dev_kernel<<<dim3((unsigned) ((n + 255) / 256), (unsigned) n_tok), 256, 0,
                                  (cudaStream_t) stream>>>(codes, scales, offsets, tokens, n, code_bits, code_bias,
                                                           group_elems, row_codes, row_groups, out);
    check("embedding_gather_dev");
}

void broadcast_streams(const float* x, float* R, int64_t n_embd, int hc, int n_tok, void* stream) {
    broadcast_streams_kernel<<<dim3((unsigned) ((n_embd * hc + 255) / 256), (unsigned) n_tok), 256, 0,
                               (cudaStream_t) stream>>>(x, R, n_embd, hc);
    check("broadcast_streams");
}

void copy_indexed(float* dst, const float* src, int64_t stride, const int32_t* index, int64_t n, void* stream) {
    const unsigned blocks = (unsigned) ((n + 255) / 256 < 64 ? (n + 255) / 256 : 64);
    copy_indexed_kernel<<<blocks, 256, 0, (cudaStream_t) stream>>>(dst, src, stride, index, n);
    check("copy_indexed");
}

void ple_hist_gather(float* work, float* const* slots, const SegRow* rows, int64_t n, int n_rows, void* stream) {
    const unsigned blocks = (unsigned) ((n + 255) / 256 < 64 ? (n + 255) / 256 : 64);
    ple_hist_seg_kernel<<<dim3(blocks, (unsigned) n_rows), 256, 0, (cudaStream_t) stream>>>(work, slots, rows, n, 0);
    check("ple_hist_gather");
}

void ple_hist_scatter(float* const* slots, const float* work, const SegRow* rows, int64_t n, int n_rows, void* stream) {
    const unsigned blocks = (unsigned) ((n + 255) / 256 < 64 ? (n + 255) / 256 : 64);
    ple_hist_seg_kernel<<<dim3(blocks, (unsigned) n_rows), 256, 0, (cudaStream_t) stream>>>((float*) work, slots, rows, n, 1);
    check("ple_hist_scatter");
}

// a GPU timestamp (ns, %globaltimer) into buf[i] - the verify window's stage profiler
namespace { __global__ void gpu_stamp_kernel(unsigned long long* buf, int i) {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    buf[i] = t;
} }
void gpu_stamp(unsigned long long* buf, int i, void* stream) {
    gpu_stamp_kernel<<<1, 1, 0, (cudaStream_t) stream>>>(buf, i);
}

}  // namespace basalt::kernels
