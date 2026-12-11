// include/basalt/kernels/coact_route.hpp - CoAct-MoE v8 strictly causal working-set router & fused plan.
#pragma once

#include <cstdint>

namespace basalt::kernels {

/// Device-readable (cudaHostAllocMapped) hot-reloadable CoAct-MoE config for zero-reload CUDA-Graph sweeps.
struct CoActLiveDeviceCfg {
    int32_t mode = 0;            // 0 = off, 1 = max_decay, 2 = ema
    int32_t k_core = -1;         // -1 = auto (2 for K<=8, 3 for K>=10)
    int32_t l_start = 0;         // inclusive start layer
    int32_t l_end = 9999;        // exclusive end layer
    int32_t scale_mode = 0;      // 0 = raw gamma, 1 = gamma * layer_scale[layer]
    int32_t profile_zstd = 0;    // 1 = collect per-layer z_raw std
    int32_t block_stride = 1;    // 1 = token-causal (v5), 4/8 = Block-Causal CoAct-Block (v6 parallel!)
    int32_t w_cap = 24;          // working-set capacity in [1, 24] (v8: tight causal working set!)
    float gamma = 0.0f;          // working-set boost (or dimensionless gamma_tilde)
    float beta = 0.25f;          // working-set decay rate
    float prune_tau = 0.0f;      // CoAct-Prune cold singleton threshold (0=off, >=1.0=drop all cold non-core!)
    int32_t prune_l_start = 1;   // protect head layers
    int32_t prune_l_end = 47;    // protect tail layers
    float ws_r2_bonus = 0.0f;    // v8: working-set priority bonus inside fused CoAct x Paper 1 route2
    float layer_scale[128] = {}; // static per-layer scale sigma_l
};

struct CoActConfig {
    int mode = 0;                // 0 = off, 1 = max_decay, 2 = ema
    float gamma = 0.0f;          // working-set boost (or dimensionless gamma_tilde if scale_mode == 1)
    float beta = 0.25f;          // working-set decay rate
    int k_core = -1;             // protected raw top-k_core experts (-1 = auto: 2 for K<=8, 3 for K>=10)
    int l_start = 0;             // inclusive start layer
    int l_end = 9999;            // exclusive end layer
    int scale_mode = 0;          // 0 = uniform raw gamma, 1 = static per-layer sigma_l * gamma
    int profile_zstd = 0;        // 1 = collect & print per-layer z_raw std
    int block_stride = 1;        // 1 = token-causal, 4/8 = Block-Causal CoAct-Block (parallel O(T/B) depth!)
    int w_cap = 24;              // v8: working-set capacity in [1, 24]
    float prune_tau = 0.0f;      // CoAct-Prune cold singleton weight threshold (0=off)
    int prune_l_start = 1;       // inclusive start layer for CoAct-Prune
    int prune_l_end = 47;        // exclusive end layer for CoAct-Prune
    float ws_r2_bonus = 0.0f;    // v8: working-set bonus inside fused CoAct x Paper 1 route2
    int n_layer_scales = 0;
    float layer_scale[128] = {}; // static per-layer scale sigma_l (never per-token std!)

    bool active() const { return mode > 0 && gamma > 0.0f; }
    bool active_at(int layer) const { return active() && layer >= l_start && layer < l_end; }
    int resolve_kcore(int K) const {
        int kc = (k_core >= 0) ? k_core : (K >= 10 ? 3 : 2);
        if (kc < 0) kc = 0;
        if (kc > K) kc = K;
        return kc;
    }
    float prune_tau_for(int layer) const { return (prune_tau > 0.0f && layer >= prune_l_start && layer < prune_l_end) ? prune_tau : 0.0f; }
    float gamma_for(int layer) const {
        if (scale_mode == 1 && layer >= 0 && layer < n_layer_scales && layer_scale[layer] > 0.0f) {
            return gamma * layer_scale[layer];
        }
        return gamma;
    }
};

const CoActConfig& coact_config();
bool coact_live_enabled();
const CoActLiveDeviceCfg* coact_live_device_cfg();
void coact_refresh_live_config();

inline bool coact_launch_needed(int layer) {
    const CoActConfig& cc = coact_config();
    return coact_live_enabled() || cc.active_at(layer) || cc.profile_zstd != 0;
}

void coact_route_causal(const float* logits, int ld, int T, int n_expert, int K,
                        int32_t* ids, float* wgt, float* m_in, float* m_snap,
                        int mode, float gamma_l, float beta, int k_core,
                        bool in_place, const int32_t* parent, void* stream,
                        int layer = 0, const CoActLiveDeviceCfg* d_live = nullptr, int profile_zstd = 0,
                        int block_stride = 0);

void coact_commit_layers(float* m_state, const float* m_snap, int n_layers, int n_expert,
                         int max_t, const int32_t* slot_dev, int slot_host, void* stream,
                         const CoActLiveDeviceCfg* d_live = nullptr);

void coact_profile_zstd(const float* logits, int ld, int T, int n_expert, int layer, void* stream);

void coact_pre_raw_topk(const float* logits, int ld, int T, int n_expert, int K,
                        int32_t* ids, float* wgt, void* stream);

void coact_dump_zstd_to_file(const char* out_path);

}  // namespace basalt::kernels
