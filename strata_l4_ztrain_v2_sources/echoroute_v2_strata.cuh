#pragma once
// echoroute_v2_strata.cuh - Zero-Training EchoRoute v2 (Strictly Causal Working-Set + Residency + Margin-Gated
// + GDN/QSA + Prefill-Seeded + Single-CTA Fused Plan) + Orthogonal Paper 1 LuckySpec CoPrune Baseline
// for Strata (q4_lite, NE=256, K=8, 40L, SM89).
//
// 100% CUDA-Graph safe (ScopedCaptureRelax init stream), zero register spill, zero host sync.
// Env configuration:
//   STRATA_ECHOROUTE=off|calib|gamma0|balanced|fast|fast_prune|v2_bal|v2_res|v2_res_fast
//   STRATA_ECHOROUTE_SIGMA=/path/to/sigma_40.txt
//   STRATA_ECHOROUTE_STATS=1
//   STRATA_ECHOROUTE_GAMMA=<float>        (temporal working-set echo scale, multiplied by sigma[l])
//   STRATA_ECHOROUTE_ALPHA=<float>        (decay factor per token)
//   STRATA_ECHOROUTE_KCORE=<int>          (unbiased core ranks [0, k_core), default 2)
//   STRATA_ECHOROUTE_TAU=<float>          (causal tail-prune threshold on normalized weight, default 0.0)
//   STRATA_ECHOROUTE_RES=<float>          (tail-only VRAM-residency bonus scale * sigma[l]; >0 enables res-gating)
//   STRATA_ECHOROUTE_RES_GATE=0|1         (1: only VRAM-resident experts enter echo memory s_u[e])
//   STRATA_ECHOROUTE_MAXDECAY=0|1         (1: bounded MaxDecay W_cap instead of unbounded EMA)
//   STRATA_ECHOROUTE_WCAP=<int>           (support cap for MaxDecay, default 24)
//   STRATA_ECHOROUTE_MARGIN=<float>       (EchoRoute-Ada causal margin gate * sigma[l]; 0 = off)
//   STRATA_ECHOROUTE_GDNQSA=0|1           (1: QSA/late conservative, early/GDN stronger)
//   STRATA_ECHOROUTE_PREFILL_SEED=0|1     (1: seed d_state from trailing 16 prefill tokens)
//   STRATA_ECHOROUTE_FUSE_PLAN=0|1        (1: Single-CTA fused route_and_plan_256x8 when all-resident, default 1)
//   STRATA_ECHOROUTE_BATCH=0|1            (1: enable causal batch-shared EchoRoute-Res in --batch-mtp)

#include <cuda_runtime.h>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>

namespace strata::echoroute {

struct ScopedCaptureRelax {
    cudaStreamCaptureMode saved = cudaStreamCaptureModeRelaxed;
    ScopedCaptureRelax() { cudaThreadExchangeStreamCaptureMode(&saved); }
    ~ScopedCaptureRelax() { cudaThreadExchangeStreamCaptureMode(&saved); }
};

inline bool alloc_and_zero_relaxed(void** ptr, size_t bytes) {
    ScopedCaptureRelax guard;
    if (cudaMalloc(ptr, bytes) != cudaSuccess) { *ptr = nullptr; return false; }
    cudaStream_t s = nullptr;
    if (cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking) != cudaSuccess) return false;
    bool ok = (cudaMemsetAsync(*ptr, 0, bytes, s) == cudaSuccess) && (cudaStreamSynchronize(s) == cudaSuccess);
    cudaStreamDestroy(s);
    return ok;
}

inline bool copy_h2d_relaxed(void* dst, const void* src, size_t bytes) {
    ScopedCaptureRelax guard;
    cudaStream_t s = nullptr;
    if (cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking) != cudaSuccess) return false;
    bool ok = (cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, s) == cudaSuccess) && (cudaStreamSynchronize(s) == cudaSuccess);
    cudaStreamDestroy(s);
    return ok;
}

constexpr int kMaxLayers = 48;
constexpr int kNE = 256;
constexpr int kK = 8;
constexpr int kMaxWin = 16;

enum class Mode : int {
    Off = 0,
    Calib = 1,
    Gamma0 = 2,
    Balanced = 3,
    Fast = 4,
    FastPrune = 5,
    V2Bal = 6,
    V2Res = 7,
    V2ResFast = 8,
    RoutePrior15 = 9,
};

struct Config {
    Mode mode = Mode::Off;
    float gamma = 0.0f;
    float alpha = 0.70f;
    int k_core = 2;
    float prune_tau = 0.0f;
    float g_res = 0.0f;
    int res_gate = 0;
    int max_decay = 0;
    int w_cap = 24;
    float ada_margin = 0.0f;
    int gdn_qsa = 0;
    int prefill_seed = 0;
    int fuse_plan = 1;
    int batch_on = 0;
    bool stats = false;
    int n_layers = 40;
    std::string sigma_path;
};

struct Runtime {
    bool initialized = false;
    Config cfg;
    float h_sigma[kMaxLayers];
    float* d_sigma = nullptr;        // [kMaxLayers]
    float* d_state = nullptr;        // [kMaxLayers * kNE]
    float* d_hist = nullptr;         // [kMaxLayers * kMaxWin * kNE]
    double* d_calib = nullptr;       // [kMaxLayers * 3]
    unsigned long long* d_freq = nullptr;  // [kMaxLayers * kNE] empirical Zipf top-8 counts during calib
    // [kMaxWin+1][6] = (windows, sum_U, kept_pairs, tot_pairs, res_hits, total_nonpruned)
    unsigned long long* d_stats = nullptr;
    std::string freq_path;
    // Track per-layer residency pointer lazily captured from Verifier for prefill seeding
    const int32_t* d_res_base = nullptr;
    int res_stride = kNE;
};

inline Runtime& rt() {
    static Runtime r;
    return r;
}

inline void init_if_needed(int n_layers = 40) {
    Runtime& r = rt();
    if (r.initialized) return;
    r.initialized = true;
    r.cfg.n_layers = n_layers;
    for (int l = 0; l < kMaxLayers; ++l) r.h_sigma[l] = 0.65f;

    const char* env = std::getenv("STRATA_ECHOROUTE");
    if (!env || !env[0] || std::strcmp(env, "off") == 0 || std::strcmp(env, "0") == 0) {
        r.cfg.mode = Mode::Off;
        return;
    }
    if (std::strcmp(env, "calib") == 0) {
        r.cfg.mode = Mode::Calib;
        r.cfg.gamma = 0.0f;
        r.cfg.fuse_plan = 0;
    } else if (std::strcmp(env, "gamma0") == 0) {
        r.cfg.mode = Mode::Gamma0;
        r.cfg.gamma = 0.0f;
        r.cfg.alpha = 0.70f;
        r.cfg.k_core = 2;
        r.cfg.fuse_plan = 1;
    } else if (std::strcmp(env, "balanced") == 0) {
        r.cfg.mode = Mode::Balanced;
        r.cfg.gamma = 0.35f;
        r.cfg.alpha = 0.70f;
        r.cfg.k_core = 2;
        r.cfg.fuse_plan = 1;
    } else if (std::strcmp(env, "fast") == 0) {
        r.cfg.mode = Mode::Fast;
        r.cfg.gamma = 0.60f;
        r.cfg.alpha = 0.75f;
        r.cfg.k_core = 2;
        r.cfg.fuse_plan = 1;
    } else if (std::strcmp(env, "fast_prune") == 0) {
        r.cfg.mode = Mode::FastPrune;
        r.cfg.gamma = 0.60f;
        r.cfg.alpha = 0.75f;
        r.cfg.k_core = 2;
        r.cfg.prune_tau = 0.045f;
        r.cfg.fuse_plan = 1;
    } else if (std::strcmp(env, "v2_bal") == 0) {
        // EchoRoute v2 (Full VRAM / General): Bounded MaxDecay W24 + Causal Margin Gate + GDN/QSA + Prefill-Seed + Single-CTA
        r.cfg.mode = Mode::V2Bal;
        r.cfg.gamma = 0.75f;
        r.cfg.alpha = 0.75f;
        r.cfg.k_core = 2;
        r.cfg.g_res = 0.35f;
        r.cfg.res_gate = 1;
        r.cfg.max_decay = 1;
        r.cfg.w_cap = 24;
        r.cfg.ada_margin = 1.10f;
        r.cfg.gdn_qsa = 1;
        r.cfg.prefill_seed = 1;
        r.cfg.fuse_plan = 1;
    } else if (std::strcmp(env, "v2_res") == 0) {
        // EchoRoute v2-Res (Offload-Optimized Zero-Pruning): Strong protected tail residency + Bounded MaxDecay + Ada Margin + GDN/QSA
        r.cfg.mode = Mode::V2Res;
        r.cfg.gamma = 0.75f;
        r.cfg.alpha = 0.75f;
        r.cfg.k_core = 2;
        r.cfg.g_res = 1.25f;
        r.cfg.res_gate = 1;
        r.cfg.max_decay = 1;
        r.cfg.w_cap = 24;
        r.cfg.ada_margin = 1.45f;
        r.cfg.gdn_qsa = 1;
        r.cfg.prefill_seed = 1;
        r.cfg.fuse_plan = 1;
    } else if (std::strcmp(env, "v2_res_fast") == 0) {
        // EchoRoute v2-Res-Fast: Adds gentle causal tail pruning on GDN layers only
        r.cfg.mode = Mode::V2ResFast;
        r.cfg.gamma = 0.90f;
        r.cfg.alpha = 0.75f;
        r.cfg.k_core = 2;
        r.cfg.prune_tau = 0.055f;
        r.cfg.g_res = 1.40f;
        r.cfg.res_gate = 1;
        r.cfg.max_decay = 1;
        r.cfg.w_cap = 20;
        r.cfg.ada_margin = 1.65f;
        r.cfg.gdn_qsa = 1;
        r.cfg.prefill_seed = 1;
        r.cfg.fuse_plan = 1;
    } else if (std::strcmp(env, "route_prior_15") == 0) {
        // Faithful 256x8 port of upstream Strata #4402 route_prior.cu (STRATA_ROUTE_PRIOR=1.5):
        // Raw +1.5f logit bonus to all VRAM-resident experts across ALL 40 layers, all 8 ranks (k_core=0),
        // no sigma scaling, no causal margin gate, no GDN/QSA protection, unbiased raw-logit softmax weights.
        r.cfg.mode = Mode::RoutePrior15;
        r.cfg.gamma = 0.0f;
        r.cfg.alpha = 0.0f;
        r.cfg.k_core = 0;
        r.cfg.g_res = -1.5f;  // negative sentinel => raw unscaled +1.5f bonus (exact route_prior.cu formula)
        r.cfg.res_gate = 0;
        r.cfg.max_decay = 0;
        r.cfg.ada_margin = 0.0f;
        r.cfg.gdn_qsa = 0;
        r.cfg.prefill_seed = 0;
        r.cfg.fuse_plan = 0;
    } else {
        r.cfg.mode = Mode::Off;
        return;
    }

    if (const char* v = std::getenv("STRATA_ECHOROUTE_GAMMA"); v && v[0]) r.cfg.gamma = std::strtof(v, nullptr);
    if (const char* v = std::getenv("STRATA_ECHOROUTE_ALPHA"); v && v[0]) r.cfg.alpha = std::strtof(v, nullptr);
    if (const char* v = std::getenv("STRATA_ECHOROUTE_KCORE"); v && v[0]) r.cfg.k_core = std::atoi(v);
    if (const char* v = std::getenv("STRATA_ECHOROUTE_TAU"); v && v[0]) r.cfg.prune_tau = std::strtof(v, nullptr);
    if (const char* v = std::getenv("STRATA_ECHOROUTE_RES"); v && v[0]) r.cfg.g_res = std::strtof(v, nullptr);
    if (const char* v = std::getenv("STRATA_ECHOROUTE_RES_GATE"); v && v[0]) r.cfg.res_gate = std::atoi(v);
    if (const char* v = std::getenv("STRATA_ECHOROUTE_MAXDECAY"); v && v[0]) r.cfg.max_decay = std::atoi(v);
    if (const char* v = std::getenv("STRATA_ECHOROUTE_WCAP"); v && v[0]) r.cfg.w_cap = std::atoi(v);
    if (const char* v = std::getenv("STRATA_ECHOROUTE_MARGIN"); v && v[0]) r.cfg.ada_margin = std::strtof(v, nullptr);
    if (const char* v = std::getenv("STRATA_ECHOROUTE_GDNQSA"); v && v[0]) r.cfg.gdn_qsa = std::atoi(v);
    if (const char* v = std::getenv("STRATA_ECHOROUTE_PREFILL_SEED"); v && v[0]) r.cfg.prefill_seed = std::atoi(v);
    if (const char* v = std::getenv("STRATA_ECHOROUTE_FUSE_PLAN"); v && v[0]) r.cfg.fuse_plan = std::atoi(v);
    if (const char* v = std::getenv("STRATA_ECHOROUTE_BATCH"); v && v[0]) r.cfg.batch_on = std::atoi(v);
    if (const char* v = std::getenv("STRATA_ECHOROUTE_STATS"); v && v[0] && v[0] != '0') r.cfg.stats = true;
    if (const char* v = std::getenv("STRATA_ECHOROUTE_FREQ_OUT"); v && v[0]) r.freq_path = v;

    if (const char* v = std::getenv("STRATA_ECHOROUTE_SIGMA"); v && v[0]) {
        r.cfg.sigma_path = v;
        if (r.cfg.mode != Mode::Calib) {
            std::ifstream ifs(v);
            int idx = 0;
            float val = 0.0f;
            while (ifs && idx < kMaxLayers && (ifs >> val)) {
                if (std::isfinite(val) && val > 1e-4f) r.h_sigma[idx] = val;
                ++idx;
            }
            if (idx > 0) {
                std::fprintf(stderr, "strata echoroute: loaded %d per-layer sigma values from %s\n", idx, v);
            }
        }
    }

    bool ok = true;
    ok = ok && alloc_and_zero_relaxed((void**) &r.d_sigma, sizeof(float) * kMaxLayers);
    ok = ok && alloc_and_zero_relaxed((void**) &r.d_state, sizeof(float) * kMaxLayers * kNE);
    ok = ok && alloc_and_zero_relaxed((void**) &r.d_hist, sizeof(float) * kMaxLayers * kMaxWin * kNE);
    ok = ok && alloc_and_zero_relaxed((void**) &r.d_calib, sizeof(double) * kMaxLayers * 3);
    ok = ok && alloc_and_zero_relaxed((void**) &r.d_freq, sizeof(unsigned long long) * kMaxLayers * kNE);
    ok = ok && alloc_and_zero_relaxed((void**) &r.d_stats, sizeof(unsigned long long) * (kMaxWin + 1) * 6);
    ok = ok && copy_h2d_relaxed(r.d_sigma, r.h_sigma, sizeof(float) * kMaxLayers);

    if (!ok) {
        std::fprintf(stderr, "strata echoroute: FATAL failed to allocate device buffers during init!\n");
        r.cfg.mode = Mode::Off;
        return;
    }

    std::fprintf(stderr,
                 "strata echoroute v2: ACTIVE mode=%s gamma=%.3f alpha=%.3f k_core=%d tau=%.4f g_res=%.3f res_gate=%d "
                 "maxdecay=%d w_cap=%d margin=%.3f gdn_qsa=%d pf_seed=%d fuse=%d batch=%d stats=%d layers=%d\n",
                 env, r.cfg.gamma, r.cfg.alpha, r.cfg.k_core, r.cfg.prune_tau, r.cfg.g_res, r.cfg.res_gate,
                 r.cfg.max_decay, r.cfg.w_cap, r.cfg.ada_margin, r.cfg.gdn_qsa, r.cfg.prefill_seed,
                 r.cfg.fuse_plan, r.cfg.batch_on, (int) r.cfg.stats, r.cfg.n_layers);
}

inline bool active_for_layer(int layer, int n_layers, int ne, int k, int n_tok, bool is_batch = false) {
    init_if_needed(n_layers);
    const Runtime& r = rt();
    if (r.cfg.mode == Mode::Off) return false;
    if (is_batch && !r.cfg.batch_on) return false;
    if (ne != kNE || k != kK || n_tok < 1) return false;
    if (!is_batch && n_tok > kMaxWin) return false;
    if (is_batch && n_tok > 64) return false;
    if (r.cfg.mode == Mode::Calib || r.cfg.mode == Mode::RoutePrior15) return (layer >= 0 && layer < kMaxLayers);
    return (layer >= 1 && layer < n_layers - 1);
}

inline bool is_enabled() {
    init_if_needed(40);
    return rt().cfg.mode != Mode::Off;
}

inline bool fuse_plan_enabled() {
    init_if_needed(40);
    const Runtime& r = rt();
    return r.cfg.mode != Mode::Off && r.cfg.mode != Mode::Calib && r.cfg.fuse_plan != 0;
}

inline void register_residency_table(const int32_t* d_res_base, int stride) {
    Runtime& r = rt();
    if (d_res_base != nullptr) {
        r.d_res_base = d_res_base;
        r.res_stride = stride;
    }
}

inline void reset_state(cudaStream_t stream) {
    Runtime& r = rt();
    if (!r.initialized || r.cfg.mode == Mode::Off || !r.d_state) return;
    cudaMemsetAsync(r.d_state, 0, sizeof(float) * kMaxLayers * kNE, stream);
}

__device__ __forceinline__ void warp_argmax_pair(float& val, int& idx) {
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, val, mask, 32);
        const int oi = __shfl_xor_sync(0xffffffffu, idx, mask, 32);
        if (ov > val || (ov == val && oi < idx)) {
            val = ov;
            idx = oi;
        }
    }
}

__global__ void k_echoroute_calib(
    const float* __restrict__ logits, int layer, int n_tok,
    double* __restrict__ d_calib, unsigned long long* __restrict__ d_freq
) {
    __shared__ float s_l[kNE];
    __shared__ uint8_t s_used[kNE];
    const int lane = threadIdx.x;
    double sx = 0.0, sx2 = 0.0;
    for (int t = 0; t < n_tok; ++t) {
        const float* lg = logits + (size_t) t * kNE;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int e = lane + i * 32;
            float v = lg[e];
            if (isfinite(v)) {
                sx += (double) v;
                sx2 += (double) v * (double) v;
                s_l[e] = v;
            } else {
                s_l[e] = -FLT_MAX;
            }
            s_used[e] = 0u;
        }
        __syncwarp();
        // Also record exact empirical top-8 routing frequencies for 0-train Zipf expert-profile.bin
        if (d_freq != nullptr) {
            for (int r = 0; r < kK; ++r) {
                float bv = -INFINITY;
                int bi = 0;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int e = lane + i * 32;
                    if (!s_used[e] && s_l[e] > bv) { bv = s_l[e]; bi = e; }
                }
                warp_argmax_pair(bv, bi);
                if (lane == 0) {
                    s_used[bi] = 1u;
                    atomicAdd(d_freq + (size_t) layer * kNE + bi, 1ull);
                }
                __syncwarp();
            }
        }
    }
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) {
        sx += __shfl_xor_sync(0xffffffffu, sx, m, 32);
        sx2 += __shfl_xor_sync(0xffffffffu, sx2, m, 32);
    }
    if (lane == 0) {
        d_calib[layer * 3 + 0] += sx;
        d_calib[layer * 3 + 1] += sx2;
        d_calib[layer * 3 + 2] += (double) (n_tok * kNE);
    }
}

// Prefill-Seeded Echo: seeds d_state[layer] from the last min(n_tok, 16) routed prompt tokens (~1.5 us).
__launch_bounds__(32, 8)
__global__ void k_echoroute_seed_prefill(
    const int32_t* __restrict__ pf_ids,
    const int32_t* __restrict__ res_layer,
    float* __restrict__ d_state,
    int layer,
    int n_tok,
    float alpha,
    int max_decay,
    int w_cap,
    int res_gate
) {
    __shared__ float s_u[kNE];
    const int lane = threadIdx.x;
    float* layer_state = d_state + (size_t) layer * kNE;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int e = lane + i * 32;
        s_u[e] = layer_state[e];
    }
    const int t0 = (n_tok > 16) ? (n_tok - 16) : 0;
    const float one_m_a = 1.0f - alpha;
    for (int t = t0; t < n_tok; ++t) {
        const int32_t* row = pf_ids + (size_t) t * kK;
        int32_t sel[kK];
#pragma unroll
        for (int r = 0; r < kK; ++r) sel[r] = row[r];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int e = lane + i * 32;
            bool hit = false;
#pragma unroll
            for (int r = 0; r < kK; ++r) {
                if (sel[r] == e) hit = true;
            }
            if (res_gate && res_layer != nullptr && res_layer[e] < 0) hit = false;
            float u = s_u[e];
            if (max_decay) {
                u = hit ? 1.0f : (u * alpha);
                if (u < 0.05f) u = 0.0f;
            } else {
                u = alpha * u + (hit ? one_m_a : 0.0f);
            }
            s_u[e] = u;
        }
    }
    // Enforce W_cap if MaxDecay
    if (max_decay && w_cap > 0 && w_cap < kNE) {
        int nz = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) nz += (s_u[lane + i * 32] > 0.0f) ? 1 : 0;
#pragma unroll
        for (int m = 16; m > 0; m >>= 1) nz += __shfl_xor_sync(0xffffffffu, nz, m, 32);
        while (nz > w_cap) {
            // Evict lowest positive entry (highest ID breaks ties)
            float mv = 1e9f;
            int mi = -1;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int e = lane + i * 32;
                const float v = s_u[e];
                if (v > 0.0f && (v < mv || (v == mv && e > mi))) { mv = v; mi = e; }
            }
            // Warp argmin
#pragma unroll
            for (int m = 16; m > 0; m >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, mv, m, 32);
                const int oi = __shfl_xor_sync(0xffffffffu, mi, m, 32);
                if (ov < mv || (ov == mv && oi > mi)) { mv = ov; mi = oi; }
            }
            if (mi < 0) break;
            if (lane == 0) s_u[mi] = 0.0f;
            __syncwarp();
            --nz;
        }
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int e = lane + i * 32;
        layer_state[e] = s_u[e];
    }
}

// Single-warp zero-spill __shared__ SRAM EchoRoute v2 kernel for NE=256, K=8.
// Supports optional Single-CTA fused Strata resident plan output (when fuse_plan != 0 && n_tok <= 8).
__launch_bounds__(32, 8)
__global__ void k_echoroute_256x8_v2(
    const float* __restrict__ logits,
    int32_t* __restrict__ ids,
    float* __restrict__ weights,
    const float* __restrict__ d_sigma,
    float* __restrict__ d_state,
    float* __restrict__ d_hist,
    unsigned long long* __restrict__ d_stats,
    const int32_t* __restrict__ res_layer,
    const uint8_t* __restrict__ cache_base,
    const unsigned long long* __restrict__ slot_off,
    long long blob,
    int32_t* __restrict__ pl,
    long long capx,
    volatile uint32_t* __restrict__ plan_err,
    int layer,
    int n_tok,
    float gamma,
    float alpha,
    int k_core,
    float prune_tau,
    float g_res,
    int res_gate,
    int max_decay,
    int w_cap,
    float ada_margin,
    int self_commit,
    int record_hist,
    int fuse_plan,
    int collect_stats
) {
    __shared__ float s_l[kNE];
    __shared__ float s_u[kNE];
    __shared__ uint8_t s_used[kNE];
    __shared__ uint8_t s_res[kNE];
    __shared__ int32_t s_ids[64];
    __shared__ int32_t s_first[kNE];
    __shared__ int32_t s_cnt[64];
    __shared__ int32_t s_grp_idx[64];
    __shared__ int32_t s_grp_start[64];

    const int lane = threadIdx.x;
    const float sig = d_sigma[layer];
    const float g_sig = gamma * sig;
    const float g_res_sig = (g_res < 0.0f) ? (-g_res) : (g_res * sig);
    const float margin_lim = ada_margin * sig;
    float* layer_state = d_state + (size_t) layer * kNE;
    float* layer_hist = d_hist + (size_t) layer * (size_t) kMaxWin * kNE;

    // Load committed state and static residency mask into SRAM once per layer
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int e = lane + i * 32;
        s_u[e] = layer_state[e];
        s_res[e] = (res_layer == nullptr || res_layer[e] >= 0) ? 1u : 0u;
    }

    uint32_t win_mask = 0u;
    int kept_total = 0;
    int res_hits_total = 0;

    for (int t = 0; t < n_tok; ++t) {
        const float* lg = logits + (size_t) t * kNE;
        int32_t* out_id = ids + (size_t) t * kK;
        float* out_w = weights + (size_t) t * kK;

#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int e = lane + i * 32;
            float v = lg[e];
            if (__isnanf(v)) v = -FLT_MAX;
            s_l[e] = v;
            s_used[e] = 0u;
        }
        __syncwarp();

        int sel_ids[kK];
        float sel_logits[kK];

        // Phase 1: Core ranks [0, k_core) strictly unbiased raw argmax
        for (int r = 0; r < k_core; ++r) {
            float bv = -INFINITY;
            int bi = 0;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int e = lane + i * 32;
                if (!s_used[e]) {
                    const float v = s_l[e];
                    if (v > bv) { bv = v; bi = e; }
                }
            }
            warp_argmax_pair(bv, bi);
            sel_ids[r] = bi;
            sel_logits[r] = s_l[bi];
            if (lane == 0) s_used[bi] = 1u;
            __syncwarp();
        }

        // Phase 2: Tail ranks [k_core, kK) with causal echo + residency + causal margin gate (EchoRoute-Ada)
        const bool bias_on = (g_sig > 0.0f) || (g_res_sig > 0.0f && res_layer != nullptr);
        for (int r = k_core; r < kK; ++r) {
            float bv = -INFINITY;
            int bi = 0;
            float rv = -INFINITY;
            int ri = 0;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int e = lane + i * 32;
                if (!s_used[e]) {
                    const float raw_l = s_l[e];
                    if (raw_l > rv) { rv = raw_l; ri = e; }
                    float sc = raw_l;
                    if (bias_on) {
                        if (g_sig > 0.0f) sc += g_sig * s_u[e];
                        if (g_res_sig > 0.0f && s_res[e]) sc += g_res_sig;
                    }
                    if (sc > bv) { bv = sc; bi = e; }
                }
            }
            warp_argmax_pair(bv, bi);
            if (ada_margin > 0.0f && bias_on) {
                warp_argmax_pair(rv, ri);
                // Strictly causal margin gate: never swap if raw logit drops more than ada_margin * sigma[l]
                if (bi != ri && (rv - s_l[bi]) > margin_lim) {
                    bi = ri;
                }
            }
            sel_ids[r] = bi;
            sel_logits[r] = s_l[bi];
            if (lane == 0) s_used[bi] = 1u;
            __syncwarp();
        }

        // Unbiased softmax over selected experts (always raw logits!)
        float max_l = sel_logits[0];
#pragma unroll
        for (int r = 1; r < kK; ++r) max_l = fmaxf(max_l, sel_logits[r]);

        float w_raw[kK];
        float w_sum = 0.0f;
#pragma unroll
        for (int r = 0; r < kK; ++r) {
            w_raw[r] = expf(sel_logits[r] - max_l);
            w_sum += w_raw[r];
        }
        float inv_s = 1.0f / fmaxf(w_sum, 6.103515625e-5f);

        // Optional strictly causal tail pruning (protects core ranks and echo-hit experts!)
        int kept_t = kK;
        if (prune_tau > 0.0f) {
            float keep_sum = 0.0f;
            kept_t = 0;
#pragma unroll
            for (int r = 0; r < kK; ++r) {
                const float wn = w_raw[r] * inv_s;
                const int eid = sel_ids[r];
                const bool protected_slot = (r < k_core) || (s_u[eid] > 0.0f);
                if (!protected_slot && wn < prune_tau) {
                    sel_ids[r] = -1;
                    w_raw[r] = 0.0f;
                } else {
                    keep_sum += w_raw[r];
                    ++kept_t;
                }
            }
            inv_s = 1.0f / fmaxf(keep_sum, 6.103515625e-5f);
        }

        if (lane < kK) {
            out_id[lane] = sel_ids[lane];
            out_w[lane] = w_raw[lane] * inv_s;
            if (fuse_plan && n_tok <= 8) s_ids[t * kK + lane] = sel_ids[lane];
        }
        kept_total += kept_t;
        if (collect_stats) {
            int rh = 0;
#pragma unroll
            for (int r = 0; r < kK; ++r) {
                if (sel_ids[r] >= 0 && s_res[sel_ids[r]]) ++rh;
            }
            res_hits_total += rh;
        }

        // Strictly causal state update (EMA or Bounded MaxDecay W_cap; optional res_gate)
        const float one_m_a = 1.0f - alpha;
        int nz_cnt = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int e = lane + i * 32;
            bool hit = false;
#pragma unroll
            for (int r = 0; r < kK; ++r) {
                if (sel_ids[r] == e && w_raw[r] > 0.0f) hit = true;
            }
            if (hit) win_mask |= (1u << i);
            const bool mem_hit = hit && (!res_gate || s_res[e] != 0u);
            float u_next;
            if (max_decay) {
                u_next = mem_hit ? 1.0f : (alpha * s_u[e]);
                if (u_next < 0.05f) u_next = 0.0f;
                if (u_next > 0.0f) ++nz_cnt;
            } else {
                u_next = alpha * s_u[e] + (mem_hit ? one_m_a : 0.0f);
            }
            s_u[e] = u_next;
        }
        __syncwarp();

        // Enforce strict W_cap support bound for MaxDecay (deterministic lowest-ID kept on tie)
        if (max_decay && w_cap > 0 && w_cap < kNE) {
#pragma unroll
            for (int m = 16; m > 0; m >>= 1) nz_cnt += __shfl_xor_sync(0xffffffffu, nz_cnt, m, 32);
            while (nz_cnt > w_cap) {
                float mv = 1e9f;
                int mi = -1;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int e = lane + i * 32;
                    const float v = s_u[e];
                    if (v > 0.0f && (v < mv || (v == mv && e > mi))) { mv = v; mi = e; }
                }
#pragma unroll
                for (int m = 16; m > 0; m >>= 1) {
                    const float ov = __shfl_xor_sync(0xffffffffu, mv, m, 32);
                    const int oi = __shfl_xor_sync(0xffffffffu, mi, m, 32);
                    if (ov < mv || (ov == mv && oi > mi)) { mv = ov; mi = oi; }
                }
                if (mi < 0) break;
                if (lane == 0) s_u[mi] = 0.0f;
                __syncwarp();
                --nz_cnt;
            }
        }

        if (record_hist && t < kMaxWin) {
            float* hist_t = layer_hist + (size_t) t * kNE;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int e = lane + i * 32;
                hist_t[e] = s_u[e];
            }
        }
        __syncwarp();
    }

    if (self_commit) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int e = lane + i * 32;
            layer_state[e] = s_u[e];
        }
    }

    // Single-CTA Fused Resident Plan (when all-resident ar_on() && n_tok <= 8)
    if (fuse_plan && n_tok <= 8 && pl != nullptr && res_layer != nullptr) {
        const int n = n_tok * kK;
#pragma unroll
        for (int i = 0; i < 8; ++i) s_first[lane + i * 32] = 64;
        if (lane < 32) { s_cnt[lane] = 0; s_cnt[lane + 32] = 0; }
        __syncwarp();

        bool bad = false;
        for (int j = lane; j < n; j += 32) {
            const int32_t eid = s_ids[j];
            if (eid >= 0) {
                if (eid >= kNE || res_layer[eid] < 0) bad = true;
                else atomicMin(&s_first[eid], j);
            }
        }
        if (__any_sync(0xffffffffu, bad)) {
            if (lane == 0) {
                pl[0] = 0; pl[1] = 0; pl[2] = 0;
                if (plan_err != nullptr) { *plan_err = 1; __threadfence_system(); }
            }
        } else {
            __syncwarp();
            if (lane == 0) {
                int32_t* counts = pl;
                int32_t* start = pl + 4;
                int32_t* dst = start + capx + 1;
                int32_t* tok = dst + capx;
                const long long ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
                unsigned long long* ptr = (unsigned long long*) (pl + ptr_off);
                int32_t* start2 = pl + ptr_off + 4 * capx;

                for (int j = 0; j < n; ++j) {
                    const int32_t eid = s_ids[j];
                    if (eid >= 0) ++s_cnt[s_first[eid]];
                }
                int n_grp = 0;
                int ent_pos = 0;
                for (int j = 0; j < n; ++j) {
                    const int32_t eid = s_ids[j];
                    if (eid >= 0 && s_first[eid] == j) {
                        const int32_t slot = res_layer[eid];
                        ptr[n_grp] = (unsigned long long) (cache_base + (slot_off ? (size_t) slot_off[slot] : (size_t) slot * (size_t) blob));
                        start[n_grp] = ent_pos;
                        s_grp_idx[j] = n_grp;
                        s_grp_start[j] = ent_pos;
                        ent_pos += s_cnt[j];
                        s_cnt[j] = 0;  // reuse as write cursor
                        ++n_grp;
                    }
                }
                for (int j = 0; j < n; ++j) {
                    const int32_t eid = s_ids[j];
                    if (eid >= 0) {
                        const int f = s_first[eid];
                        const int out_idx = s_grp_start[f] + (s_cnt[f]++);
                        dst[out_idx] = j;
                        tok[out_idx] = j >> 3;
                    }
                }
                start[n_grp] = ent_pos;
                start2[0] = ent_pos;
                counts[0] = n_grp;
                counts[1] = ent_pos;
                counts[2] = 0;
            }
        }
    }

    if (collect_stats && d_stats != nullptr) {
        int u_cnt = __popc(win_mask);
#pragma unroll
        for (int m = 16; m > 0; m >>= 1) u_cnt += __shfl_xor_sync(0xffffffffu, u_cnt, m, 32);
        if (lane == 0) {
            const int b = (n_tok <= kMaxWin) ? n_tok : kMaxWin;
            atomicAdd(d_stats + b * 6 + 0, 1ull);
            atomicAdd(d_stats + b * 6 + 1, (unsigned long long) u_cnt);
            atomicAdd(d_stats + b * 6 + 2, (unsigned long long) kept_total);
            atomicAdd(d_stats + b * 6 + 3, (unsigned long long) (n_tok * kK));
            atomicAdd(d_stats + b * 6 + 4, (unsigned long long) res_hits_total);
            atomicAdd(d_stats + b * 6 + 5, (unsigned long long) kept_total);
        }
    }
}

__global__ void k_echoroute_commit_all(
    const int32_t* __restrict__ d_commit,
    float* __restrict__ d_state,
    const float* __restrict__ d_hist,
    int n_layers
) {
    const int l = blockIdx.x;
    const int e = threadIdx.x;
    if (l <= 0 || l >= n_layers - 1 || e >= kNE) return;
    const int idx = d_commit[1];
    if (idx < 0 || idx >= kMaxWin) return;
    d_state[(size_t) l * kNE + e] = d_hist[((size_t) l * kMaxWin + (size_t) idx) * kNE + e];
}

inline void route_256x8_v2(
    const float* logits, int32_t* ids, float* weights,
    int layer, int n_layers, int is_qsa, int n_tok, bool self_commit, bool is_batch,
    const int32_t* res_layer, const uint8_t* cache_base, const unsigned long long* slot_off,
    long long blob, int32_t* pl, long long capx, volatile uint32_t* plan_err,
    bool fuse_plan, cudaStream_t stream
) {
    Runtime& r = rt();
    init_if_needed(n_layers);
    if (r.cfg.mode == Mode::Calib) {
        k_echoroute_calib<<<1, 32, 0, stream>>>(logits, layer, n_tok, r.d_calib, r.d_freq);
        return;
    }

    // GDN / QSA depth-adaptive layer policy
    float eff_gamma = r.cfg.gamma;
    float eff_g_res = r.cfg.g_res;
    int eff_k_core = r.cfg.k_core;
    float eff_tau = r.cfg.prune_tau;
    float eff_margin = r.cfg.ada_margin;
    if (r.cfg.gdn_qsa) {
        if (is_qsa || layer >= n_layers - 4) {
            eff_k_core = (eff_k_core < 3) ? 3 : eff_k_core;
            eff_gamma *= 0.50f;
            eff_g_res *= 0.50f;
            eff_tau = 0.0f;
        } else if (layer < 12) {
            if (eff_k_core >= 2) eff_k_core = 1;
            eff_gamma *= 1.15f;
        }
    }

    k_echoroute_256x8_v2<<<1, 32, 0, stream>>>(
        logits, ids, weights, r.d_sigma, r.d_state, r.d_hist,
        r.cfg.stats ? r.d_stats : nullptr,
        res_layer, cache_base, slot_off, blob, pl, capx, plan_err,
        layer, n_tok, eff_gamma, r.cfg.alpha, eff_k_core, eff_tau,
        eff_g_res, r.cfg.res_gate, r.cfg.max_decay, r.cfg.w_cap, eff_margin,
        (self_commit || is_batch) ? 1 : 0,
        (!is_batch) ? 1 : 0,
        (fuse_plan && !is_batch && n_tok <= 8 && pl != nullptr && res_layer != nullptr) ? 1 : 0,
        r.cfg.stats ? 1 : 0
    );
}

inline void seed_from_prefill(const int32_t* pf_ids, int layer, int n_layers, int n_tok, cudaStream_t stream) {
    Runtime& r = rt();
    if (!r.initialized || r.cfg.mode == Mode::Off || r.cfg.mode == Mode::Calib || !r.cfg.prefill_seed) return;
    if (layer <= 0 || layer >= n_layers - 1 || n_tok <= 0 || !r.d_state) return;
    const int32_t* res_l = (r.d_res_base != nullptr) ? (r.d_res_base + (size_t) layer * (size_t) r.res_stride) : nullptr;
    k_echoroute_seed_prefill<<<1, 32, 0, stream>>>(
        pf_ids, res_l, r.d_state, layer, n_tok, r.cfg.alpha, r.cfg.max_decay, r.cfg.w_cap, r.cfg.res_gate
    );
}

inline void commit_all(const int32_t* d_commit, cudaStream_t stream) {
    Runtime& r = rt();
    if (!r.initialized || r.cfg.mode == Mode::Off || r.cfg.mode == Mode::Calib) return;
    k_echoroute_commit_all<<<(unsigned) r.cfg.n_layers, kNE, 0, stream>>>(
        d_commit, r.d_state, r.d_hist, r.cfg.n_layers
    );
}

inline void dump_diagnostics() {
    Runtime& r = rt();
    if (!r.initialized || r.cfg.mode == Mode::Off) return;
    cudaDeviceSynchronize();
    if (r.cfg.mode == Mode::Calib && r.d_calib != nullptr) {
        double h_cal[kMaxLayers * 3];
        if (cudaMemcpy(h_cal, r.d_calib, sizeof(h_cal), cudaMemcpyDeviceToHost) == cudaSuccess) {
            std::ofstream ofs;
            if (!r.cfg.sigma_path.empty()) ofs.open(r.cfg.sigma_path);
            std::fprintf(stderr, "=== STRATA_ECHOROUTE_CALIB_SIGMA ===\n");
            for (int l = 0; l < r.cfg.n_layers; ++l) {
                const double sx = h_cal[l * 3 + 0];
                const double sx2 = h_cal[l * 3 + 1];
                const double cnt = h_cal[l * 3 + 2];
                double sig = 0.65;
                if (cnt > 1.0) {
                    const double mean = sx / cnt;
                    const double var = sx2 / cnt - mean * mean;
                    sig = std::sqrt(var > 1e-8 ? var : 1e-8);
                }
                std::fprintf(stderr, "L%02d sigma=%.6f (n=%.0f)\n", l, sig, cnt);
                if (ofs) ofs << sig << "\n";
            }
            if (ofs) ofs.close();
        }
        if (r.d_freq != nullptr && !r.freq_path.empty()) {
            unsigned long long h_freq[kMaxLayers * kNE];
            if (cudaMemcpy(h_freq, r.d_freq, sizeof(h_freq), cudaMemcpyDeviceToHost) == cudaSuccess) {
                std::ofstream fofs(r.freq_path);
                if (fofs) {
                    for (int l = 0; l < r.cfg.n_layers; ++l) {
                        for (int e = 0; e < kNE; ++e) {
                            fofs << l << " " << e << " " << h_freq[l * kNE + e] << "\n";
                        }
                    }
                    fofs.close();
                    std::fprintf(stderr, "strata echoroute: saved empirical Zipf routing frequencies to %s\n", r.freq_path.c_str());
                }
            }
        }
    }
    if (r.cfg.stats && r.d_stats != nullptr) {
        unsigned long long h_st[(kMaxWin + 1) * 6];
        if (cudaMemcpy(h_st, r.d_stats, sizeof(h_st), cudaMemcpyDeviceToHost) == cudaSuccess) {
            std::fprintf(stderr, "=== STRATA_ECHOROUTE_STATS ===\n");
            for (int b = 1; b <= kMaxWin; ++b) {
                const unsigned long long win = h_st[b * 6 + 0];
                if (win == 0) continue;
                const double avg_u = (double) h_st[b * 6 + 1] / (double) win;
                const double kept_pct = h_st[b * 6 + 3] > 0
                    ? 100.0 * (double) h_st[b * 6 + 2] / (double) h_st[b * 6 + 3] : 100.0;
                const double res_pct = h_st[b * 6 + 5] > 0
                    ? 100.0 * (double) h_st[b * 6 + 4] / (double) h_st[b * 6 + 5] : 100.0;
                std::fprintf(stderr, "T=%d: windows=%llu avg_U=%.3f kept_pairs=%.2f%% res_hit=%.2f%%\n",
                             b, win, avg_u, kept_pct, res_pct);
            }
        }
    }
    std::fflush(stderr);
}

}  // namespace strata::echoroute

// ========================= Paper 1 LuckySpec CoPrune Reference (for apples-to-apples comparison) =========================
namespace strata::luckyspec {

constexpr int kMaxExp = 256;
constexpr int kMaxT = 16;
constexpr int kMaxK = 8;

struct PruneCfg {
    int mode = 0;           // 0=off, 5=CoPrune, 6=MoE-Spec
    int k_min = 3;
    float w_min = 0.18f;
    int budget_B = 14;
    int protect_head = 1;
    int protect_tail = 1;
    int profile = 0;
};

struct PruneStats {
    unsigned long long* d_acc = nullptr;  // [6]
    bool init = false;
};

inline PruneStats& pstats() {
    static PruneStats s;
    return s;
}

inline void dump_prune_stats() {
    PruneStats& s = pstats();
    if (!s.init || !s.d_acc) return;
    unsigned long long h[6] = {0};
    cudaDeviceSynchronize();
    if (cudaMemcpy(h, s.d_acc, sizeof(h), cudaMemcpyDeviceToHost) == cudaSuccess && h[0] > 0) {
        const double c = (double) h[0];
        const double raw_u = (double) h[1] / c;
        const double kept_u = (double) h[2] / c;
        const double raw_e = (double) h[3] / c;
        const double kept_e = (double) h[4] / c;
        const double starv_pct = h[3] > 0 ? 100.0 * (double) h[5] / (double) (h[3] / kMaxK) : 0.0;
        std::fprintf(stderr,
            "[LuckySpec-MoE] calls=%llu raw_uniq=%.2f kept_uniq=%.2f (%.1f%%) raw_ent=%.2f kept_ent=%.2f starved_pct=%.3f%%\n",
            h[0], raw_u, kept_u, raw_u > 0 ? 100.0 * kept_u / raw_u : 100.0, raw_e, kept_e, starv_pct);
        std::fflush(stderr);
    }
}

inline const PruneCfg& prune_cfg() {
    static const PruneCfg c = [] {
        PruneCfg x;
        if (const char* m = std::getenv("LUCKSPEC_MODE")) {
            const std::string s(m);
            if (s == "luckyspec_prune" || s == "prune") {
                x.mode = 5; x.k_min = 3; x.w_min = 0.18f; x.protect_head = 1; x.protect_tail = 1;
            } else if (s == "luckyspec_full" || s == "full") {
                x.mode = 5; x.k_min = 2; x.w_min = 0.22f; x.protect_head = 1; x.protect_tail = 1;
            } else if (s == "luckyspec_full_d55" || s == "full_d55") {
                x.mode = 5; x.k_min = 2; x.w_min = 0.24f; x.protect_head = 1; x.protect_tail = 1;
            }
        }
        if (const char* e = std::getenv("LUCKSPEC_PRUNE"))     x.mode = std::atoi(e);
        if (const char* e = std::getenv("LUCKSPEC_KMIN"))      x.k_min = std::atoi(e);
        if (const char* e = std::getenv("LUCKSPEC_WMIN"))      x.w_min = std::strtof(e, nullptr);
        if (const char* e = std::getenv("LUCKSPEC_BUDGET_B"))  x.budget_B = std::atoi(e);
        if (const char* e = std::getenv("LUCKSPEC_PROTECT"))   { int p = std::atoi(e); x.protect_head = p; x.protect_tail = p; }
        if (const char* e = std::getenv("LUCKSPEC_PROFILE"))   x.profile = std::atoi(e);
        if (x.profile && !pstats().init) {
            pstats().init = true;
            if (strata::echoroute::alloc_and_zero_relaxed((void**) &pstats().d_acc, sizeof(unsigned long long) * 6)) {
                std::atexit(dump_prune_stats);
            } else {
                pstats().d_acc = nullptr;
            }
        }
        return x;
    }();
    return c;
}

inline bool is_active() {
    const PruneCfg& c = prune_cfg();
    return (c.mode == 5 || c.mode == 6 || c.profile != 0);
}

__global__ void k_luckyspec_prune_window(
    int32_t* __restrict__ ids, float* __restrict__ weights,
    int n_tok, int k, int n_expert,
    int mode, int k_min, float w_min, int budget_B,
    unsigned long long* __restrict__ d_acc
) {
    if (threadIdx.x != 0) return;
    if (n_tok < 2 || n_tok > kMaxT || k < 1 || k > kMaxK || n_expert > kMaxExp) return;
    int32_t loc_id[kMaxT * kMaxK];
    float   loc_w[kMaxT * kMaxK];
    float   wnorm[kMaxT * kMaxK];
    int     rank[kMaxT * kMaxK];
    float   S_tok[kMaxT];
    float   U_exp[kMaxExp];
    uint8_t is_core[kMaxExp];
    uint8_t seen_raw[kMaxExp];
    uint8_t keep_exp[kMaxExp];
    for (int e = 0; e < n_expert; ++e) { U_exp[e] = 0.0f; is_core[e] = 0; seen_raw[e] = 0; keep_exp[e] = 0; }

    int raw_uniq = 0, raw_ent = 0;
    for (int t = 0; t < n_tok; ++t) {
        float s = 0.0f;
        for (int j = 0; j < k; ++j) {
            const int idx = t * k + j;
            loc_id[idx] = ids[idx];
            loc_w[idx]  = weights[idx];
            if (loc_id[idx] >= 0 && loc_id[idx] < n_expert && loc_w[idx] > 0.0f) {
                s += loc_w[idx];
                ++raw_ent;
                if (!seen_raw[loc_id[idx]]) { seen_raw[loc_id[idx]] = 1; ++raw_uniq; }
            }
        }
        S_tok[t] = s;
        const float inv_s = (s > 1e-12f) ? (1.0f / s) : 0.0f;
        for (int j = 0; j < k; ++j) {
            const int idx = t * k + j;
            wnorm[idx] = (loc_id[idx] >= 0 && loc_w[idx] > 0.0f) ? (loc_w[idx] * inv_s) : 0.0f;
        }
        for (int j = 0; j < k; ++j) {
            const int idx = t * k + j;
            int r = 0;
            const float wj = loc_w[idx];
            for (int j2 = 0; j2 < k; ++j2) {
                if (j2 == j) continue;
                const float w2 = loc_w[t * k + j2];
                if (w2 > wj || (w2 == wj && j2 < j)) ++r;
            }
            rank[idx] = r;
            const int e = loc_id[idx];
            if (e >= 0 && e < n_expert && loc_w[idx] > 0.0f) {
                U_exp[e] += wnorm[idx];
                if (r < k_min) is_core[e] = 1;
            }
        }
    }
    if (mode == 5) {
        for (int e = 0; e < n_expert; ++e) {
            if (!seen_raw[e]) continue;
            if (is_core[e] || U_exp[e] >= w_min) keep_exp[e] = 1;
        }
    } else if (mode == 6) {
        int picked = 0;
        while (picked < budget_B) {
            int best_e = -1;
            float best_u = -1.0f;
            for (int e = 0; e < n_expert; ++e) {
                if (!seen_raw[e] || keep_exp[e]) continue;
                if (U_exp[e] > best_u) { best_u = U_exp[e]; best_e = e; }
            }
            if (best_e < 0) break;
            keep_exp[best_e] = 1;
            ++picked;
        }
    } else {
        for (int e = 0; e < n_expert; ++e) keep_exp[e] = seen_raw[e];
    }

    int kept_uniq = 0, kept_ent = 0, starved = 0;
    uint8_t seen_kept[kMaxExp];
    for (int e = 0; e < n_expert; ++e) seen_kept[e] = 0;
    for (int t = 0; t < n_tok; ++t) {
        float kept_sum = 0.0f;
        int n_kept_t = 0;
        for (int j = 0; j < k; ++j) {
            const int idx = t * k + j;
            const int e = loc_id[idx];
            const bool keep = (e >= 0 && e < n_expert && loc_w[idx] > 0.0f && keep_exp[e]);
            if (keep) { kept_sum += loc_w[idx]; ++n_kept_t; }
            else { loc_id[idx] = -1; loc_w[idx] = 0.0f; }
        }
        if (n_kept_t == 0) {
            ++starved;
            int best_j = 0;
            for (int j = 1; j < k; ++j) if (rank[t * k + j] < rank[t * k + best_j]) best_j = j;
            loc_id[t * k + best_j] = ids[t * k + best_j];
            loc_w[t * k + best_j] = S_tok[t];
            kept_sum = S_tok[t];
            n_kept_t = 1;
        }
        const float scale = (kept_sum > 1e-12f && S_tok[t] > 1e-12f) ? (S_tok[t] / kept_sum) : 1.0f;
        for (int j = 0; j < k; ++j) {
            const int idx = t * k + j;
            if (loc_id[idx] >= 0) {
                ids[idx] = loc_id[idx];
                weights[idx] = loc_w[idx] * scale;
                ++kept_ent;
                if (!seen_kept[loc_id[idx]]) { seen_kept[loc_id[idx]] = 1; ++kept_uniq; }
            } else {
                ids[idx] = -1;
                weights[idx] = 0.0f;
            }
        }
    }
    if (d_acc != nullptr) {
        atomicAdd(d_acc + 0, 1ull);
        atomicAdd(d_acc + 1, (unsigned long long) raw_uniq);
        atomicAdd(d_acc + 2, (unsigned long long) kept_uniq);
        atomicAdd(d_acc + 3, (unsigned long long) raw_ent);
        atomicAdd(d_acc + 4, (unsigned long long) kept_ent);
        atomicAdd(d_acc + 5, (unsigned long long) starved);
    }
}

inline void maybe_prune_window(
    int32_t* ids, float* weights, int layer, int n_layers, int ne, int k, int n_tok, cudaStream_t stream
) {
    const PruneCfg& c = prune_cfg();
    if (c.mode == 0 && c.profile == 0) return;
    if (n_tok < 2 || n_tok > kMaxT || k < 1 || k > kMaxK || ne > kMaxExp) return;
    const bool protected_layer = (layer < c.protect_head || layer >= n_layers - c.protect_tail);
    const int eff_mode = protected_layer ? 0 : c.mode;
    if (eff_mode == 0 && c.profile == 0) return;
    k_luckyspec_prune_window<<<1, 1, 0, stream>>>(
        ids, weights, n_tok, k, ne, eff_mode, c.k_min, c.w_min, c.budget_B,
        c.profile ? pstats().d_acc : nullptr
    );
}

}  // namespace strata::luckyspec
