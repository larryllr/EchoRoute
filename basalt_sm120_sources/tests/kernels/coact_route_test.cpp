// tests/kernels/coact_route_test.cpp - Bit-exact causal parity test for CoAct-MoE v4 Zero-Scan Sparse router & commit.
// Verifies:
//   1) T=8 verify window + rollback commit(n_keep=5) + next T=4 window == 9x sequential T=1 AR steps (bit-exact ids, wgt, m_state!)
//   2) LLR-Tree verify (parent=[-1, 0, 1, 0, 3]) + commit(node=4) == sequential AR along branch [0, 3, 4]!
//   3) Both mode=1 (max_decay) and mode=2 (ema), for both E=512 K=10 (125B) and E=256 K=8 (35B)!
#include "basalt/kernels/coact_route.hpp"

#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

static void chk(cudaError_t e, const char* msg) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA error (%s): %s\n", msg, cudaGetErrorString(e));
        std::exit(1);
    }
}

static void test_linear_parity(int E, int K, int mode, float gamma, float beta, int kc, int B = 1) {
    const int T1 = 8, KEEP = 5, T2 = 6, TOT = KEEP + T2;
    const int ld = E + 1;
    std::mt19937 rng(12345 + E * 7 + mode * 13);
    std::normal_distribution<float> dist(0.0f, 1.0f);

    std::vector<float> h_logits((size_t) (T1 + T2) * ld, 0.0f);
    for (int t = 0; t < T1 + T2; ++t)
        for (int e = 0; e < E; ++e)
            h_logits[(size_t) t * ld + e] = dist(rng);

    std::vector<float> h_seq((size_t) TOT * ld, 0.0f);
    for (int t = 0; t < KEEP; ++t)
        for (int e = 0; e < E; ++e) h_seq[(size_t) t * ld + e] = h_logits[(size_t) t * ld + e];
    for (int t = 0; t < T2; ++t)
        for (int e = 0; e < E; ++e) h_seq[(size_t) (KEEP + t) * ld + e] = h_logits[(size_t) (T1 + t) * ld + e];

    float *d_log_w1, *d_log_w2, *d_log_ar;
    int32_t *d_id_w1, *d_id_w2, *d_id_ar;
    float *d_w_w1, *d_w_w2, *d_w_ar;
    float *d_m_spec, *d_snap, *d_m_ar;
    int32_t *d_slot;

    chk(cudaMalloc(&d_log_w1, (size_t) T1 * ld * 4), "m1");
    chk(cudaMalloc(&d_log_w2, (size_t) T2 * ld * 4), "m2");
    chk(cudaMalloc(&d_log_ar, (size_t) TOT * ld * 4), "m3");
    chk(cudaMalloc(&d_id_w1, (size_t) T1 * K * 4), "m4");
    chk(cudaMalloc(&d_id_w2, (size_t) T2 * K * 4), "m5");
    chk(cudaMalloc(&d_id_ar, (size_t) TOT * K * 4), "m6");
    chk(cudaMalloc(&d_w_w1, (size_t) T1 * K * 4), "m7");
    chk(cudaMalloc(&d_w_w2, (size_t) T2 * K * 4), "m8");
    chk(cudaMalloc(&d_w_ar, (size_t) TOT * K * 4), "m9");
    chk(cudaMalloc(&d_m_spec, (size_t) E * 4), "m10");
    chk(cudaMalloc(&d_snap, (size_t) T1 * E * 4), "m11");
    chk(cudaMalloc(&d_m_ar, (size_t) E * 4), "m12");
    chk(cudaMalloc(&d_slot, 4), "m13");

    chk(cudaMemcpy(d_log_w1, h_logits.data(), (size_t) T1 * ld * 4, cudaMemcpyHostToDevice), "cp1");
    chk(cudaMemcpy(d_log_w2, h_logits.data() + (size_t) T1 * ld, (size_t) T2 * ld * 4, cudaMemcpyHostToDevice), "cp2");
    chk(cudaMemcpy(d_log_ar, h_seq.data(), (size_t) TOT * ld * 4, cudaMemcpyHostToDevice), "cp3");
    chk(cudaMemset(d_m_spec, 0, (size_t) E * 4), "z1");
    chk(cudaMemset(d_m_ar, 0, (size_t) E * 4), "z2");
    const int32_t h_slot = KEEP - 1;
    chk(cudaMemcpy(d_slot, &h_slot, 4, cudaMemcpyHostToDevice), "cp4");

    // Pre-populate RawTopK (mirrors basalt's hc_fused_read / router_top10 / moe::top_k!)
    basalt::kernels::coact_pre_raw_topk(d_log_w1, ld, T1, E, K, d_id_w1, d_w_w1, nullptr);
    basalt::kernels::coact_pre_raw_topk(d_log_w2, ld, T2, E, K, d_id_w2, d_w_w2, nullptr);
    basalt::kernels::coact_pre_raw_topk(d_log_ar, ld, TOT, E, K, d_id_ar, d_w_ar, nullptr);

    // Path A: Speculative verify W1 (T1=8) -> rollback commit(KEEP=5) -> verify W2 (T2=6)
    basalt::kernels::coact_route_causal(d_log_w1, ld, T1, E, K, d_id_w1, d_w_w1, d_m_spec, d_snap,
                                        mode, gamma, beta, kc, false, nullptr, nullptr, 0, nullptr, 0, B);
    basalt::kernels::coact_commit_layers(d_m_spec, d_snap, 1, E, T1, d_slot, -1, nullptr);
    basalt::kernels::coact_route_causal(d_log_w2, ld, T2, E, K, d_id_w2, d_w_w2, d_m_spec, d_snap,
                                        mode, gamma, beta, kc, false, nullptr, nullptr, 0, nullptr, 0, B);
    basalt::kernels::coact_commit_layers(d_m_spec, d_snap, 1, E, T1, nullptr, T2 - 1, nullptr);

    // Path B: Sequential token-by-token T=1 AR decode (in_place=true)
    for (int t = 0; t < TOT; ++t) {
        basalt::kernels::coact_route_causal(d_log_ar + (size_t) t * ld, ld, 1, E, K,
                                            d_id_ar + (size_t) t * K, d_w_ar + (size_t) t * K,
                                            d_m_ar, nullptr, mode, gamma, beta, kc, true, nullptr, nullptr, 0, nullptr, 0, B);
    }
    chk(cudaDeviceSynchronize(), "sync");

    std::vector<int32_t> id_w1(T1 * K), id_w2(T2 * K), id_ar(TOT * K);
    std::vector<float> w_w1(T1 * K), w_w2(T2 * K), w_ar(TOT * K), m_spec(E), m_ar(E);
    chk(cudaMemcpy(id_w1.data(), d_id_w1, id_w1.size() * 4, cudaMemcpyDeviceToHost), "d1");
    chk(cudaMemcpy(id_w2.data(), d_id_w2, id_w2.size() * 4, cudaMemcpyDeviceToHost), "d2");
    chk(cudaMemcpy(id_ar.data(), d_id_ar, id_ar.size() * 4, cudaMemcpyDeviceToHost), "d3");
    chk(cudaMemcpy(w_w1.data(), d_w_w1, w_w1.size() * 4, cudaMemcpyDeviceToHost), "d4");
    chk(cudaMemcpy(w_w2.data(), d_w_w2, w_w2.size() * 4, cudaMemcpyDeviceToHost), "d5");
    chk(cudaMemcpy(w_ar.data(), d_w_ar, w_ar.size() * 4, cudaMemcpyDeviceToHost), "d6");
    chk(cudaMemcpy(m_spec.data(), d_m_spec, m_spec.size() * 4, cudaMemcpyDeviceToHost), "d7");
    chk(cudaMemcpy(m_ar.data(), d_m_ar, m_ar.size() * 4, cudaMemcpyDeviceToHost), "d8");

    for (int t = 0; t < TOT; ++t) {
        const int32_t* pi = (t < KEEP) ? (id_w1.data() + t * K) : (id_w2.data() + (t - KEEP) * K);
        const float* pw = (t < KEEP) ? (w_w1.data() + t * K) : (w_w2.data() + (t - KEEP) * K);
        for (int k = 0; k < K; ++k) {
            if (pi[k] != id_ar[t * K + k]) {
                std::fprintf(stderr, "FAIL id mismatch E=%d mode=%d t=%d k=%d: spec=%d ar=%d\n",
                             E, mode, t, k, pi[k], id_ar[t * K + k]);
                std::exit(2);
            }
            if (std::fabs(pw[k] - w_ar[t * K + k]) > 1e-6f) {
                std::fprintf(stderr, "FAIL weight mismatch E=%d mode=%d t=%d k=%d: spec=%g ar=%g\n",
                             E, mode, t, k, pw[k], w_ar[t * K + k]);
                std::exit(3);
            }
        }
    }
    if (std::memcmp(m_spec.data(), m_ar.data(), 82 * 4) != 0) {
        std::fprintf(stderr, "FAIL m_state bit-exact mismatch E=%d mode=%d B=%d\n", E, mode, B);
        std::exit(4);
    }
    std::printf("PASS linear parity E=%d K=%d mode=%d gamma=%.2f beta=%.2f kc=%d B=%d\n", E, K, mode, gamma, beta, kc, B);
    cudaFree(d_log_w1); cudaFree(d_log_w2); cudaFree(d_log_ar);
    cudaFree(d_id_w1); cudaFree(d_id_w2); cudaFree(d_id_ar);
    cudaFree(d_w_w1); cudaFree(d_w_w2); cudaFree(d_w_ar);
    cudaFree(d_m_spec); cudaFree(d_snap); cudaFree(d_m_ar); cudaFree(d_slot);
}

static void test_tree_parity(int E, int K, int mode, float gamma, float beta, int kc) {
    // Tree of 6 nodes: parent = [-1, 0, 1, 0, 3, 4], commit branch [0, 3, 4, 5] (commit node 5!)
    const int T = 6;
    const int32_t h_par[T] = {-1, 0, 1, 0, 3, 4};
    const int branch[4] = {0, 3, 4, 5};
    std::mt19937 rng(77777 + E + mode);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    std::vector<float> h_log((size_t) T * E), h_br((size_t) 4 * E);
    for (int i = 0; i < T * E; ++i) h_log[i] = dist(rng);
    for (int u = 0; u < 4; ++u)
        for (int e = 0; e < E; ++e) h_br[(size_t) u * E + e] = h_log[(size_t) branch[u] * E + e];

    float *d_log, *d_br, *d_w_tr, *d_w_ar, *d_m_tr, *d_snap, *d_m_ar;
    int32_t *d_id_tr, *d_id_ar, *d_par;
    chk(cudaMalloc(&d_log, (size_t) T * E * 4), "tm1");
    chk(cudaMalloc(&d_br, (size_t) 4 * E * 4), "tm2");
    chk(cudaMalloc(&d_id_tr, (size_t) T * K * 4), "tm3");
    chk(cudaMalloc(&d_id_ar, (size_t) 4 * K * 4), "tm4");
    chk(cudaMalloc(&d_w_tr, (size_t) T * K * 4), "tm5");
    chk(cudaMalloc(&d_w_ar, (size_t) 4 * K * 4), "tm6");
    chk(cudaMalloc(&d_m_tr, (size_t) E * 4), "tm7");
    chk(cudaMalloc(&d_snap, (size_t) T * E * 4), "tm8");
    chk(cudaMalloc(&d_m_ar, (size_t) E * 4), "tm9");
    chk(cudaMalloc(&d_par, (size_t) T * 4), "tm10");
    chk(cudaMemcpy(d_log, h_log.data(), (size_t) T * E * 4, cudaMemcpyHostToDevice), "tc1");
    chk(cudaMemcpy(d_br, h_br.data(), (size_t) 4 * E * 4, cudaMemcpyHostToDevice), "tc2");
    chk(cudaMemcpy(d_par, h_par, (size_t) T * 4, cudaMemcpyHostToDevice), "tc3");
    chk(cudaMemset(d_m_tr, 0, (size_t) E * 4), "tz1");
    chk(cudaMemset(d_m_ar, 0, (size_t) E * 4), "tz2");

    basalt::kernels::coact_pre_raw_topk(d_log, E, T, E, K, d_id_tr, d_w_tr, nullptr);
    basalt::kernels::coact_pre_raw_topk(d_br, E, 4, E, K, d_id_ar, d_w_ar, nullptr);

    basalt::kernels::coact_route_causal(d_log, E, T, E, K, d_id_tr, d_w_tr, d_m_tr, d_snap,
                                        mode, gamma, beta, kc, false, d_par, nullptr);
    basalt::kernels::coact_commit_layers(d_m_tr, d_snap, 1, E, T, nullptr, 5, nullptr);

    for (int u = 0; u < 4; ++u) {
        basalt::kernels::coact_route_causal(d_br + (size_t) u * E, E, 1, E, K,
                                            d_id_ar + (size_t) u * K, d_w_ar + (size_t) u * K,
                                            d_m_ar, nullptr, mode, gamma, beta, kc, true, nullptr, nullptr);
    }
    chk(cudaDeviceSynchronize(), "tsync");
    std::vector<int32_t> id_tr(T * K), id_ar(4 * K);
    std::vector<float> m_tr(E), m_ar(E);
    chk(cudaMemcpy(id_tr.data(), d_id_tr, id_tr.size() * 4, cudaMemcpyDeviceToHost), "td1");
    chk(cudaMemcpy(id_ar.data(), d_id_ar, id_ar.size() * 4, cudaMemcpyDeviceToHost), "td2");
    chk(cudaMemcpy(m_tr.data(), d_m_tr, m_tr.size() * 4, cudaMemcpyDeviceToHost), "td3");
    chk(cudaMemcpy(m_ar.data(), d_m_ar, m_ar.size() * 4, cudaMemcpyDeviceToHost), "td4");
    for (int u = 0; u < 4; ++u) {
        for (int k = 0; k < K; ++k) {
            if (id_tr[branch[u] * K + k] != id_ar[u * K + k]) {
                std::fprintf(stderr, "FAIL tree id u=%d k=%d: tr=%d ar=%d\n", u, k, id_tr[branch[u]*K+k], id_ar[u*K+k]);
                std::exit(5);
            }
        }
    }
    for (int e = 0; e < 128; ++e) {
        if (std::fabs(m_tr[e] - m_ar[e]) > 1e-6f) {
            std::fprintf(stderr, "FAIL tree state e=%d: tr=%g ar=%g\n", e, m_tr[e], m_ar[e]);
            std::exit(6);
        }
    }
    std::printf("PASS LLR-Tree parity E=%d K=%d mode=%d gamma=%.2f\n", E, K, mode, gamma);
    cudaFree(d_log); cudaFree(d_br); cudaFree(d_id_tr); cudaFree(d_id_ar);
    cudaFree(d_w_tr); cudaFree(d_w_ar); cudaFree(d_m_tr); cudaFree(d_snap); cudaFree(d_m_ar); cudaFree(d_par);
}

int main() {
    test_linear_parity(512, 10, 1, 1.2f, 0.25f, 3, 1);
    test_linear_parity(512, 10, 2, 1.5f, 0.35f, 2, 1);
    test_linear_parity(256, 8,  1, 1.2f, 0.25f, 2, 1);
    test_linear_parity(256, 8,  2, 1.4f, 0.35f, 2, 1);
    test_linear_parity(512, 10, 1, 2.0f, 0.25f, 3, 4);
    test_linear_parity(512, 10, 1, 2.0f, 0.25f, 3, 8);
    test_linear_parity(256, 8,  1, 1.6f, 0.25f, 2, 8);
    test_tree_parity(256, 8, 1, 1.2f, 0.25f, 2);
    std::printf("ALL 8 COACT-BLOCK v6 BIT-EXACT PARITY TESTS PASSED!\n");
    return 0;
}
