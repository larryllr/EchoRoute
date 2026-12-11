#pragma once
// echoroute_strata.cuh - Zero-spill __shared__ SRAM EchoRoute for Strata (q4_lite, NE=256, K=8, 40L)
//
// 100% CUDA-Graph safe:
//   - echoroute_route_256x8(...) runs inside Verifier::record_window (1 warp/layer, 3 KB __shared__,
//     zero register spill, zero host sync, snapshots per-token post-EMA state into d_hist[l][t][0..255],
//     and commits directly to d_state[l] when self_commit=true).
//   - echoroute_commit_all(d_commit, stream) runs ONCE inside Verifier::capture_commit (40 blocks x 256
//     threads, ~1.5 us total), restoring exact causal state d_state[l] = d_hist[l][d_commit[1]] (n_keep-1).
//   - Protected layers (layer 0 and layer n_layers-1) are NEVER modified (falls through to stock router).
//   - Env configuration:
//       STRATA_ECHOROUTE=off|gamma0|balanced|fast|fast_prune|calib
//       STRATA_ECHOROUTE_SIGMA=/path/to/sigma_40.txt
//       STRATA_ECHOROUTE_STATS=1
//       STRATA_ECHOROUTE_GAMMA=<float>   (override gamma)
//       STRATA_ECHOROUTE_ALPHA=<float>   (override EMA alpha)
//       STRATA_ECHOROUTE_KCORE=<int>     (override protected core ranks, default 2)
//       STRATA_ECHOROUTE_TAU=<float>     (override tail-prune threshold, default 0.0)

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
};

struct Config {
    Mode mode = Mode::Off;
    float gamma = 0.0f;
    float alpha = 0.70f;
    int k_core = 2;
    float prune_tau = 0.0f;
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
    // Calibration accumulators: [kMaxLayers * 3] = (sum_x, sum_x2, count)
    double* d_calib = nullptr;
    // Stats per bucket b in 0..kMaxWin: [kMaxWin+1][4] = (windows, sum_U, kept_pairs, tot_pairs)
    unsigned long long* d_stats = nullptr;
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
    } else if (std::strcmp(env, "gamma0") == 0) {
        r.cfg.mode = Mode::Gamma0;
        r.cfg.gamma = 0.0f;
        r.cfg.alpha = 0.70f;
        r.cfg.k_core = 2;
    } else if (std::strcmp(env, "balanced") == 0) {
        r.cfg.mode = Mode::Balanced;
        r.cfg.gamma = 0.35f;
        r.cfg.alpha = 0.70f;
        r.cfg.k_core = 2;
    } else if (std::strcmp(env, "fast") == 0) {
        r.cfg.mode = Mode::Fast;
        r.cfg.gamma = 0.60f;
        r.cfg.alpha = 0.75f;
        r.cfg.k_core = 2;
    } else if (std::strcmp(env, "fast_prune") == 0) {
        r.cfg.mode = Mode::FastPrune;
        r.cfg.gamma = 0.60f;
        r.cfg.alpha = 0.75f;
        r.cfg.k_core = 2;
        r.cfg.prune_tau = 0.045f;
    } else {
        r.cfg.mode = Mode::Off;
        return;
    }

    if (const char* v = std::getenv("STRATA_ECHOROUTE_GAMMA"); v && v[0]) r.cfg.gamma = std::strtof(v, nullptr);
    if (const char* v = std::getenv("STRATA_ECHOROUTE_ALPHA"); v && v[0]) r.cfg.alpha = std::strtof(v, nullptr);
    if (const char* v = std::getenv("STRATA_ECHOROUTE_KCORE"); v && v[0]) r.cfg.k_core = std::atoi(v);
    if (const char* v = std::getenv("STRATA_ECHOROUTE_TAU"); v && v[0]) r.cfg.prune_tau = std::strtof(v, nullptr);
    if (const char* v = std::getenv("STRATA_ECHOROUTE_STATS"); v && v[0] && v[0] != '0') r.cfg.stats = true;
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
    ok = ok && alloc_and_zero_relaxed((void**) &r.d_stats, sizeof(unsigned long long) * (kMaxWin + 1) * 4);
    ok = ok && copy_h2d_relaxed(r.d_sigma, r.h_sigma, sizeof(float) * kMaxLayers);

    if (!ok) {
        std::fprintf(stderr, "strata echoroute: FATAL failed to allocate device buffers during init!\n");
        r.cfg.mode = Mode::Off;
        return;
    }

    std::fprintf(stderr,
                 "strata echoroute: ACTIVE mode=%s gamma=%.3f alpha=%.3f k_core=%d prune_tau=%.4f stats=%d layers=%d\n",
                 env, r.cfg.gamma, r.cfg.alpha, r.cfg.k_core, r.cfg.prune_tau, (int) r.cfg.stats, r.cfg.n_layers);
}

inline bool active_for_layer(int layer, int n_layers, int ne, int k, int n_tok) {
    init_if_needed(n_layers);
    const Runtime& r = rt();
    if (r.cfg.mode == Mode::Off) return false;
    if (ne != kNE || k != kK || n_tok < 1 || n_tok > kMaxWin) return false;
    if (r.cfg.mode == Mode::Calib) return (layer >= 0 && layer < kMaxLayers);
    // Protect first and last trunk layers (0 and L-1)
    return (layer >= 1 && layer < n_layers - 1);
}

inline bool is_enabled() {
    init_if_needed(40);
    return rt().cfg.mode != Mode::Off;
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

__device__ __forceinline__ float warp_sum_f32(float v) {
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) v += __shfl_xor_sync(0xffffffffu, v, mask, 32);
    return v;
}

__global__ void k_echoroute_calib(
    const float* __restrict__ logits, int layer, int n_tok, double* __restrict__ d_calib
) {
    const int lane = threadIdx.x;
    double sx = 0.0, sx2 = 0.0;
    for (int t = 0; t < n_tok; ++t) {
        const float* lg = logits + (size_t) t * kNE;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            float v = lg[lane + i * 32];
            if (isfinite(v)) {
                sx += (double) v;
                sx2 += (double) v * (double) v;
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

// Single-warp zero-spill __shared__ SRAM EchoRoute kernel for NE=256, K=8.
__launch_bounds__(32, 8)
__global__ void k_echoroute_256x8(
    const float* __restrict__ logits,
    int32_t* __restrict__ ids,
    float* __restrict__ weights,
    const float* __restrict__ d_sigma,
    float* __restrict__ d_state,
    float* __restrict__ d_hist,
    unsigned long long* __restrict__ d_stats,
    int layer,
    int n_tok,
    float gamma,
    float alpha,
    int k_core,
    float prune_tau,
    int self_commit,
    int collect_stats
) {
    __shared__ float s_l[kNE];
    __shared__ float s_u[kNE];
    __shared__ float s_score[kNE];

    const int lane = threadIdx.x;
    const float g_sig = gamma * d_sigma[layer];
    float* layer_state = d_state + (size_t) layer * kNE;
    float* layer_hist = d_hist + (size_t) layer * (size_t) kMaxWin * kNE;

    // Load committed EMA state into SRAM
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int e = lane + i * 32;
        s_u[e] = layer_state[e];
    }

    uint32_t win_mask = 0u;  // lane tracks experts lane + 32*i in bits 0..7
    int kept_total = 0;

    for (int t = 0; t < n_tok; ++t) {
        const float* lg = logits + (size_t) t * kNE;
        int32_t* out_id = ids + (size_t) t * kK;
        float* out_w = weights + (size_t) t * kK;

        // Load logits and compute biased selection score into SRAM
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int e = lane + i * 32;
            float v = lg[e];
            if (__isnanf(v)) v = -FLT_MAX;
            s_l[e] = v;
            s_score[e] = v;
        }
        __syncwarp();

        int sel_ids[kK];
        float sel_logits[kK];

        // Phase 1: Core ranks [0, k_core) strictly unbiased
        for (int r = 0; r < k_core; ++r) {
            float bv = -INFINITY;
            int bi = 0;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int e = lane + i * 32;
                const float v = s_score[e];
                if (v > bv) { bv = v; bi = e; }
            }
            warp_argmax_pair(bv, bi);
            sel_ids[r] = bi;
            sel_logits[r] = s_l[bi];
            if (lane == 0) s_score[bi] = -INFINITY;
            __syncwarp();
        }

        // Phase 2: Add causal EchoRoute bonus for non-core ranks [k_core, kK)
        if (g_sig > 0.0f) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int e = lane + i * 32;
                if (s_score[e] > -1e30f) {
                    s_score[e] = s_l[e] + g_sig * s_u[e];
                }
            }
            __syncwarp();
        }

        for (int r = k_core; r < kK; ++r) {
            float bv = -INFINITY;
            int bi = 0;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int e = lane + i * 32;
                const float v = s_score[e];
                if (v > bv) { bv = v; bi = e; }
            }
            warp_argmax_pair(bv, bi);
            sel_ids[r] = bi;
            sel_logits[r] = s_l[bi];
            if (lane == 0) s_score[bi] = -INFINITY;
            __syncwarp();
        }

        // Compute unbiased softmax weights over selected experts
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

        // Optional tail pruning (duplicate core-0 sentinel with w=0.0f)
        int kept_t = kK;
        if (prune_tau > 0.0f) {
            float keep_sum = 0.0f;
            kept_t = 0;
#pragma unroll
            for (int r = 0; r < kK; ++r) {
                const float wn = w_raw[r] * inv_s;
                if (r >= k_core && wn < prune_tau) {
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
        }
        kept_total += kept_t;

        // Causal EMA update: s_u <- alpha * s_u + (1 - alpha) * 1_{e in active_selected}
        const float one_m_a = 1.0f - alpha;
        float* hist_t = layer_hist + (size_t) t * kNE;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int e = lane + i * 32;
            bool hit = false;
#pragma unroll
            for (int r = 0; r < kK; ++r) {
                if (sel_ids[r] == e && w_raw[r] > 0.0f) hit = true;
            }
            if (hit) win_mask |= (1u << i);
            const float u_next = alpha * s_u[e] + (hit ? one_m_a : 0.0f);
            s_u[e] = u_next;
            hist_t[e] = u_next;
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

    if (collect_stats && d_stats != nullptr) {
        int u_cnt = __popc(win_mask);
#pragma unroll
        for (int m = 16; m > 0; m >>= 1) u_cnt += __shfl_xor_sync(0xffffffffu, u_cnt, m, 32);
        if (lane == 0) {
            const int b = (n_tok <= kMaxWin) ? n_tok : kMaxWin;
            atomicAdd(d_stats + b * 4 + 0, 1ull);
            atomicAdd(d_stats + b * 4 + 1, (unsigned long long) u_cnt);
            atomicAdd(d_stats + b * 4 + 2, (unsigned long long) kept_total);
            atomicAdd(d_stats + b * 4 + 3, (unsigned long long) (n_tok * kK));
        }
    }
}

// Single-launch CUDA-Graph-safe rollback/commit kernel across all 40 layers (~1.5 us).
// Reads d_commit[1] = (n_keep - 1) written by Strata's copy_i32_from_mapped(commit_, m_commit_, ...).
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

inline void route_256x8(
    const float* logits, int32_t* ids, float* weights,
    int layer, int n_tok, bool self_commit, cudaStream_t stream
) {
    Runtime& r = rt();
    if (r.cfg.mode == Mode::Calib) {
        k_echoroute_calib<<<1, 32, 0, stream>>>(logits, layer, n_tok, r.d_calib);
        return;
    }
    k_echoroute_256x8<<<1, 32, 0, stream>>>(
        logits, ids, weights, r.d_sigma, r.d_state, r.d_hist,
        r.cfg.stats ? r.d_stats : nullptr,
        layer, n_tok, r.cfg.gamma, r.cfg.alpha, r.cfg.k_core, r.cfg.prune_tau,
        self_commit ? 1 : 0, r.cfg.stats ? 1 : 0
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
    if (r.cfg.mode == Mode::Calib && r.d_calib) {
        double h_cal[kMaxLayers * 3];
        cudaMemcpy(h_cal, r.d_calib, sizeof(h_cal), cudaMemcpyDeviceToHost);
        std::ofstream ofs;
        if (!r.cfg.sigma_path.empty()) ofs.open(r.cfg.sigma_path, std::ios::trunc);
        float smin = 1e9f, smax = 0.0f, ssum = 0.0f;
        int cnt = 0;
        for (int l = 0; l < r.cfg.n_layers; ++l) {
            double n = h_cal[l * 3 + 2];
            float sig = 0.65f;
            if (n > 1.0) {
                double mean = h_cal[l * 3 + 0] / n;
                double var = (h_cal[l * 3 + 1] / n) - mean * mean;
                sig = (float) std::sqrt(var > 1e-8 ? var : 1e-8);
            }
            if (ofs) ofs << sig << "\n";
            smin = std::min(smin, sig);
            smax = std::max(smax, sig);
            ssum += sig;
            ++cnt;
        }
        std::fprintf(stderr, "strata echoroute calib: %d layers sigma min=%.4f mean=%.4f max=%.4f -> %s\n",
                     cnt, smin, ssum / std::max(cnt, 1), smax, r.cfg.sigma_path.c_str());
    }
    if (r.cfg.stats && r.d_stats) {
        unsigned long long h_st[(kMaxWin + 1) * 4];
        cudaMemcpy(h_st, r.d_stats, sizeof(h_st), cudaMemcpyDeviceToHost);
        std::fprintf(stderr, "[ECHOROUTE_STATS_BEGIN]\n");
        for (int b = 1; b <= kMaxWin; ++b) {
            unsigned long long w = h_st[b * 4 + 0];
            if (w == 0) continue;
            double avg_u = (double) h_st[b * 4 + 1] / (double) w;
            double kept_pct = 100.0 * (double) h_st[b * 4 + 2] / (double) std::max(1ull, h_st[b * 4 + 3]);
            std::fprintf(stderr, "  T=%d: windows=%llu avg_U=%.3f kept_pairs=%.2f%%\n", b, w, avg_u, kept_pct);
        }
        std::fprintf(stderr, "[ECHOROUTE_STATS_END]\n");
    }
}

}  // namespace strata::echoroute

// ============================================================================
// LuckySpec Window-Aware Expert Pruning (CoPrune Mode 5 + MoE-Spec Mode 6)
// Bit-exact CUDA-Graph-safe port from Paper 1 (luckyspec_llama_cpp_sm89.patch)
// Stacks orthogonally on top of stock router OR EchoRoute in Strata q4_lite!
// ============================================================================
namespace strata::luckyspec {

struct PruneCfg {
    int   mode         = 0;     // 0=off, 5=CoPrune, 6=MoE-Spec(trunc, B)
    int   k_min        = 3;
    float w_min        = 0.18f;
    int   protect_head = 2;
    int   protect_tail = 2;
    int   budget_b     = 16;
    int   n_layers     = 40;
    int   profile      = 0;
};

struct ProfAccum {
    unsigned long long n_calls;
    unsigned long long raw_uniq_sum;
    unsigned long long kept_uniq_sum;
    unsigned long long raw_entries_sum;
    unsigned long long kept_entries_sum;
    unsigned long long starved_tokens;
    unsigned long long total_tokens;
};

inline ProfAccum*& prof_dev() {
    static ProfAccum* p = nullptr;
    return p;
}

inline void dump_moe_profile() {
    ProfAccum* d = prof_dev();
    if (!d) return;
    ProfAccum h{};
    if (cudaMemcpy(&h, d, sizeof(h), cudaMemcpyDeviceToHost) == cudaSuccess && h.n_calls > 0) {
        const double inv = 1.0 / (double) h.n_calls;
        const double ru  = (double) h.raw_uniq_sum * inv;
        const double ku  = (double) h.kept_uniq_sum * inv;
        const double re  = (double) h.raw_entries_sum * inv;
        const double ke  = (double) h.kept_entries_sum * inv;
        const double st  = h.total_tokens > 0 ? 100.0 * (double) h.starved_tokens / (double) h.total_tokens : 0.0;
        std::fprintf(stderr,
            "[LuckySpec-MoE] calls=%llu raw_uniq=%.2f kept_uniq=%.2f (%.1f%%) raw_ent=%.2f kept_ent=%.2f starved_pct=%.3f\n",
            h.n_calls, ru, ku, ru > 0.0 ? 100.0 * ku / ru : 100.0, re, ke, st);
        std::fflush(stderr);
    }
}

inline const PruneCfg& prune_cfg() {
    static const PruneCfg cfg = [] {
        PruneCfg c;
        if (const char* m = std::getenv("LUCKSPEC_MODE")) {
            const std::string s(m);
            if (s == "luckyspec_prune" || s == "prune") {
                c.mode = 5; c.k_min = 3; c.w_min = 0.18f; c.protect_head = 2; c.protect_tail = 2;
            } else if (s == "luckyspec_full" || s == "full") {
                c.mode = 5; c.k_min = 2; c.w_min = 0.20f; c.protect_head = 1; c.protect_tail = 1;
            } else if (s == "luckyspec_full_d55" || s == "full_d55") {
                c.mode = 5; c.k_min = 2; c.w_min = 0.23f; c.protect_head = 1; c.protect_tail = 1;
            } else if (s == "moespec_b16") {
                c.mode = 6; c.budget_b = 16; c.protect_head = 0; c.protect_tail = 0;
            } else if (s == "moespec_b14") {
                c.mode = 6; c.budget_b = 14; c.protect_head = 0; c.protect_tail = 0;
            } else if (s == "moespec_b10") {
                c.mode = 6; c.budget_b = 10; c.protect_head = 0; c.protect_tail = 0;
            }
        }
        if (const char* e = std::getenv("LUCKSPEC_PRUNE"))    c.mode = std::atoi(e);
        if (const char* e = std::getenv("LUCKSPEC_KMIN"))     c.k_min = std::atoi(e);
        if (const char* e = std::getenv("LUCKSPEC_WMIN"))     c.w_min = std::strtof(e, nullptr);
        if (const char* e = std::getenv("LUCKSPEC_PROTECT"))  { c.protect_head = std::atoi(e); c.protect_tail = c.protect_head; }
        if (const char* e = std::getenv("LUCKSPEC_BUDGET_B")) c.budget_b = std::atoi(e);
        if (const char* e = std::getenv("LUCKSPEC_NLAYERS"))  c.n_layers = std::atoi(e);
        if (const char* e = std::getenv("LUCKSPEC_PROFILE"))  c.profile = std::atoi(e);
        if (c.profile && !prof_dev()) {
            if (strata::echoroute::alloc_and_zero_relaxed((void**) &prof_dev(), sizeof(ProfAccum))) {
                std::atexit(dump_moe_profile);
            }
        }
        if (c.mode > 0 || c.profile > 0) {
            std::fprintf(stderr,
                "[LuckySpec-MoE] init mode=%d k_min=%d w_min=%.3f protect=%d/%d B=%d n_layers=%d profile=%d\n",
                c.mode, c.k_min, (double) c.w_min, c.protect_head, c.protect_tail, c.budget_b, c.n_layers, c.profile);
            std::fflush(stderr);
        }
        return c;
    }();
    return cfg;
}

inline bool is_active() {
    const auto& c = prune_cfg();
    return (c.mode > 0 || c.profile > 0);
}

// Single-CTA 256-thread CUDA-Graph-safe window pruner for Strata contiguous [n_rows, K] ids & weights.
__global__ void k_luckyspec_window_prune(
    int32_t* __restrict__ ids_d,
    float*   __restrict__ weights_d,
    const int n_rows,
    const int n_experts,
    const int k_used,
    const int mode,
    const int k_min,
    const float w_min,
    const int budget_b,
    const int is_protected,
    ProfAccum* prof
) {
    __shared__ int32_t s_ids[256];
    __shared__ float   s_w[256];
    __shared__ float   s_wnorm[256];
    __shared__ float   s_sum[16];
    __shared__ float   s_util[512];
    __shared__ int     s_freq[512];
    __shared__ uint8_t s_core[512];
    __shared__ uint8_t s_keep[512];
    __shared__ int     s_raw_u;
    __shared__ int     s_kept_u;
    __shared__ int     s_kept_ent;
    __shared__ int     s_starved;

    const int tid = threadIdx.x;
    const int n_entries = n_rows * k_used;

    for (int e = tid; e < n_experts; e += blockDim.x) {
        s_util[e] = 0.0f; s_freq[e] = 0; s_core[e] = 0; s_keep[e] = 0;
    }
    if (tid == 0) { s_raw_u = 0; s_kept_u = 0; s_kept_ent = 0; s_starved = 0; }
    __syncthreads();

    if (tid < n_entries) {
        s_ids[tid] = ids_d[tid];
        s_w[tid]   = weights_d[tid];
    }
    __syncthreads();

    if (tid < n_rows) {
        float st = 0.0f;
        for (int j = 0; j < k_used; ++j) {
            float w = s_w[tid * k_used + j];
            if (w > 0.0f) st += w;
        }
        s_sum[tid] = st;
        const float inv = st > 1e-12f ? (1.0f / st) : 0.0f;
        for (int j = 0; j < k_used; ++j) s_wnorm[tid * k_used + j] = s_w[tid * k_used + j] * inv;
    }
    __syncthreads();

    if (tid == 0) {
        for (int idx = 0; idx < n_entries; ++idx) {
            const int j = idx % k_used;
            const int e = s_ids[idx];
            if (e >= 0 && e < n_experts && s_w[idx] > 0.0f) {
                if (s_freq[e] == 0) s_raw_u++;
                s_freq[e] += 1;
                s_util[e] += s_wnorm[idx];
                if (j < k_min) s_core[e] = 1;
            }
        }
        if (mode == 0 || is_protected) {
            for (int e = 0; e < n_experts; ++e) if (s_freq[e] > 0) { s_keep[e] = 1; s_kept_u++; }
        } else if (mode == 5) {
            for (int e = 0; e < n_experts; ++e) {
                if (s_freq[e] > 0 && (s_core[e] || s_util[e] >= w_min)) { s_keep[e] = 1; s_kept_u++; }
            }
        } else if (mode == 6) {
            int active[256];
            int n_act = 0;
            for (int e = 0; e < n_experts; ++e) if (s_freq[e] > 0) active[n_act++] = e;
            const int limit = budget_b < n_act ? budget_b : n_act;
            for (int pick = 0; pick < limit; ++pick) {
                int best_pos = pick;
                for (int q = pick + 1; q < n_act; ++q) {
                    const int ea = active[q], eb = active[best_pos];
                    if (s_freq[ea] > s_freq[eb] ||
                        (s_freq[ea] == s_freq[eb] && (s_util[ea] > s_util[eb] || (s_util[ea] == s_util[eb] && ea < eb)))) {
                        best_pos = q;
                    }
                }
                const int tmp = active[pick]; active[pick] = active[best_pos]; active[best_pos] = tmp;
                s_keep[active[pick]] = 1;
                s_kept_u++;
            }
        }
    }
    __syncthreads();

    if (mode > 0 && !is_protected) {
        if (tid < n_rows) {
            const int base = tid * k_used;
            float kept_sum = 0.0f;
            int kept_cnt = 0;
            for (int j = 0; j < k_used; ++j) {
                const int e = s_ids[base + j];
                if (e >= 0 && e < n_experts && s_w[base + j] > 0.0f && s_keep[e]) {
                    kept_sum += s_w[base + j];
                    kept_cnt++;
                }
            }
            if (kept_cnt == 0) atomicAdd(&s_starved, 1);
            const float rescale = (kept_sum > 1e-12f) ? (s_sum[tid] / kept_sum) : 0.0f;
            for (int j = 0; j < k_used; ++j) {
                const int e = s_ids[base + j];
                if (e >= 0 && e < n_experts && s_w[base + j] > 0.0f && s_keep[e]) {
                    weights_d[base + j] = s_w[base + j] * rescale;
                } else {
                    ids_d[base + j] = -1;
                    weights_d[base + j] = 0.0f;
                }
            }
            atomicAdd(&s_kept_ent, kept_cnt);
        }
    } else if (tid == 0) {
        s_kept_ent = n_entries;
    }
    __syncthreads();

    if (prof && tid == 0) {
        atomicAdd(&prof->n_calls, 1ULL);
        atomicAdd(&prof->raw_uniq_sum, (unsigned long long) s_raw_u);
        atomicAdd(&prof->kept_uniq_sum, (unsigned long long) s_kept_u);
        atomicAdd(&prof->raw_entries_sum, (unsigned long long) n_entries);
        atomicAdd(&prof->kept_entries_sum, (unsigned long long) s_kept_ent);
        atomicAdd(&prof->starved_tokens, (unsigned long long) s_starved);
        atomicAdd(&prof->total_tokens, (unsigned long long) n_rows);
    }
}

inline void maybe_prune_window(
    int32_t* ids, float* weights, int layer, int n_layers, int n_experts, int k_used, int n_rows, cudaStream_t stream
) {
    const auto& c = prune_cfg();
    if ((c.mode <= 0 && c.profile <= 0) || n_rows <= 1 || n_rows > 16 || n_experts > 512 || k_used > 16) return;
    const int is_prot = (layer >= 0 && (layer < c.protect_head || layer >= n_layers - c.protect_tail)) ? 1 : 0;
    k_luckyspec_window_prune<<<1, 256, 0, stream>>>(
        ids, weights, n_rows, n_experts, k_used,
        c.mode, c.k_min, c.w_min, c.budget_b, is_prot,
        c.profile ? prof_dev() : nullptr
    );
}

}  // namespace strata::luckyspec
