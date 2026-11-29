// Ternary GEMM on the Apple M4 SME unit: what does streaming mode deliver for DASMind's matmul once the
// 2-bit weight decode and the per-128 block scales are included?
//
// Weights are 2-bit codes {0,1,2} -> {-1,0,+1} with one fp32 scale per row and 128 inputs; activations are
// int8 with one scale per token and 128 inputs (the kernel's format, scales widened to fp32). One 64-byte
// load holds 16 rows x 16 inputs; SME2 LUTI2 expands each 16-byte segment to 64 int8 weights through a table
// in ZT0, and SMOPA accumulates a 16-row x 16-token int32 tile (4 tiles = 64 rows per pass). Every 128 inputs
// the tiles are read out, converted and scaled into fp32 accumulators.
//
// Modes: "full" (as described, checked against a scalar reference), "no_readout" (one readout at the end, so
// the result is wrong on purpose: it shows the decode + SMOPA rate alone).
// The time does not depend on the number of tokens n <= 16, so for n tokens the useful rate is n/16 of it.
//
//   clang++ -O3 -std=c++20 -mcpu=apple-m4 bench/sme_ternary_gemm.cpp -o sme_gemm && ./sme_gemm [M K]
#include <arm_sme.h>

#include <pthread.h>
#include <pthread/qos.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>

namespace {
constexpr int QB = 128, TOK = 16, ROWS = 64;

struct Problem {
    int M, K;
    std::vector<uint8_t> codes;  // [M/16][K/16][64]: segment s = inputs 4s..4s+3, byte i = row i, bits 2q = input q
    std::vector<float> ws;       // [M][K/128]
    std::vector<int8_t> act;     // [K/4][64]: element 4j+q = token j, input 4*k4+q
    std::vector<float> as;       // [K/128][16]
    std::vector<int8_t> W;       // reference copies
    std::vector<int8_t> A;       // [16][K]
};

Problem make(int M, int K) {
    Problem p{M, K};
    p.W.resize((size_t)M * K);
    p.A.resize((size_t)TOK * K);
    p.ws.resize((size_t)M * (K / QB));
    p.as.resize((size_t)(K / QB) * TOK);
    uint64_t s = 0x9e3779b97f4a7c15ull;
    auto rnd = [&] { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; };
    for (auto& w : p.W) w = (int8_t)(rnd() % 3) - 1;
    for (auto& a : p.A) a = (int8_t)((int)(rnd() % 255) - 127);
    for (auto& w : p.ws) w = 0.01f + (float)(rnd() % 1000) * 1e-5f;
    for (auto& a : p.as) a = 0.02f + (float)(rnd() % 1000) * 1e-5f;
    p.codes.assign((size_t)M * K / 4, 0);
    for (int r = 0; r < M; ++r)
        for (int k = 0; k < K; ++k) {
            const int rb = r / 16, i = r % 16, k16 = k / 16, sg = (k % 16) / 4, q = k % 4;
            const size_t byte = ((size_t)rb * (K / 16) + k16) * 64 + sg * 16 + i;
            p.codes[byte] |= (uint8_t)((p.W[(size_t)r * K + k] + 1) << (2 * q));
        }
    p.act.resize((size_t)K / 4 * 64);
    for (int k4 = 0; k4 < K / 4; ++k4)
        for (int j = 0; j < TOK; ++j)
            for (int q = 0; q < 4; ++q) p.act[(size_t)k4 * 64 + 4 * j + q] = p.A[(size_t)j * K + 4 * k4 + q];
    return p;
}

// ZT0 holds 32-bit table entries; an 8-bit LUTI2 lookup of index i returns the low byte of entry i (measured)
alignas(64) const int8_t kTable[64] = {-1, 0, 0, 0, 0, 0, 0, 0, 1};

template <int T>
__attribute__((always_inline)) inline void tile_step(const uint8_t* c, svint8_t a0, svint8_t a1, svint8_t a2,
                                                     svint8_t a3, svbool_t p8) __arm_streaming __arm_inout("za")
    __arm_in("zt0") {
    const svuint8_t cv = svld1_u8(p8, c);
    svmopa_za32_s8_m(T, p8, p8, svluti2_lane_zt_s8(0, cv, 0), a0);
    svmopa_za32_s8_m(T, p8, p8, svluti2_lane_zt_s8(0, cv, 1), a1);
    svmopa_za32_s8_m(T, p8, p8, svluti2_lane_zt_s8(0, cv, 2), a2);
    svmopa_za32_s8_m(T, p8, p8, svluti2_lane_zt_s8(0, cv, 3), a3);
}

// Reads 4 rows (i..i+3) of tile T, converts them and adds scale(row) * scale(token) * value to acc (SME2
// multi-vector MOVA, SCVTF, load and store). acc and ws point at the tile's first row.
template <int T>
__attribute__((always_inline)) inline void readout4(float* acc, const float* ws, int kbs, int i, svfloat32_t asv)
    __arm_streaming __arm_in("za") {
    const svbool_t p32 = svptrue_b32();
    const svcount_t pc = svptrue_c32();
    const svfloat32x4_t v = svcvt_f32_s32_x4(svread_hor_za32_s32_vg4(T, i));
    float* o = acc + i * TOK;
    const svfloat32x4_t a = svld1_f32_x4(pc, o);
    const float* w = ws + (size_t)i * kbs;
    svst1_f32_x4(pc, o,
                 svcreate4_f32(svmla_f32_x(p32, svget4_f32(a, 0), svget4_f32(v, 0), svmul_n_f32_x(p32, asv, w[0])),
                               svmla_f32_x(p32, svget4_f32(a, 1), svget4_f32(v, 1), svmul_n_f32_x(p32, asv, w[kbs])),
                               svmla_f32_x(p32, svget4_f32(a, 2), svget4_f32(v, 2),
                                           svmul_n_f32_x(p32, asv, w[2 * kbs])),
                               svmla_f32_x(p32, svget4_f32(a, 3), svget4_f32(v, 3),
                                           svmul_n_f32_x(p32, asv, w[3 * kbs]))));
}

template <int T>
__attribute__((always_inline)) inline void readout(float* acc, const float* ws, int kbs, svfloat32_t asv)
    __arm_streaming __arm_in("za") {
    for (int i = 0; i < 16; i += 4) readout4<T>(acc, ws, kbs, i, asv);
}

inline svfloat32_t act_scales(const Problem& p, int kb) __arm_streaming {
    return svld1_f32(svptrue_b32(), p.as.data() + (size_t)kb * TOK);
}

// Serial: 64 rows per pass in tiles 0-3; after each 128-input block all four tiles are read out and zeroed.
// rows [r0, r1), multiples of 64; y is [M][16]. per_block=false reads out only once (the no_readout mode).
__arm_new("za") __arm_new("zt0") void sme_gemm_serial(const Problem& p, int r0, int r1, float* y, bool per_block)
    __arm_streaming {
    svldr_zt(0, kTable);
    const svbool_t p8 = svptrue_b8(), p32 = svptrue_b32();
    const int K = p.K, K16 = K / 16, KBS = K / QB;
    const int8_t* act = p.act.data();
    for (int r = r0; r < r1; r += ROWS) {
        float* acc = y + (size_t)r * TOK;
        for (int i = 0; i < ROWS * TOK; i += 16) svst1_f32(p32, acc + i, svdup_f32(0.f));
        const uint8_t* cb = p.codes.data() + (size_t)(r / 16) * K16 * 64;
        const size_t ts = (size_t)K16 * 64;  // next 16-row block
        const float* wsr = p.ws.data() + (size_t)r * KBS;
        svzero_za();
        for (int kb = 0; kb < KBS; ++kb) {
            for (int k16 = kb * 8; k16 < kb * 8 + 8; ++k16) {
                const int8_t* ap = act + (size_t)k16 * 4 * 64;
                const svint8_t a0 = svld1_s8(p8, ap), a1 = svld1_s8(p8, ap + 64), a2 = svld1_s8(p8, ap + 128),
                               a3 = svld1_s8(p8, ap + 192);
                const uint8_t* c = cb + (size_t)k16 * 64;
                tile_step<0>(c, a0, a1, a2, a3, p8);
                tile_step<1>(c + ts, a0, a1, a2, a3, p8);
                tile_step<2>(c + 2 * ts, a0, a1, a2, a3, p8);
                tile_step<3>(c + 3 * ts, a0, a1, a2, a3, p8);
            }
            if (per_block || kb == KBS - 1) {
                const svfloat32_t asv = act_scales(p, kb);
                readout<0>(acc, wsr + kb, KBS, asv);
                readout<1>(acc + 16 * TOK, wsr + 16 * KBS + kb, KBS, asv);
                readout<2>(acc + 32 * TOK, wsr + 32 * KBS + kb, KBS, asv);
                readout<3>(acc + 48 * TOK, wsr + 48 * KBS + kb, KBS, asv);
                svzero_za();
            }
        }
    }
}

// One 128-input block on tiles 2P, 2P+1 (32 rows), with the previous block's tiles 2Q, 2Q+1 read out one
// 4-row group per 16 inputs in between, so the SME unit never waits for a tile to drain.
template <int P>
__attribute__((always_inline)) inline void pp_block(const uint8_t* c, size_t ts, const int8_t* ap, float* acc,
                                                    const float* ws, int kbs, int kprev, svfloat32_t asvprev,
                                                    svbool_t p8) __arm_streaming __arm_inout("za") __arm_in("zt0") {
    constexpr int Q = 1 - P;
    for (int s = 0; s < 8; ++s) {
        const int8_t* a = ap + s * 256;
        const svint8_t a0 = svld1_s8(p8, a), a1 = svld1_s8(p8, a + 64), a2 = svld1_s8(p8, a + 128),
                       a3 = svld1_s8(p8, a + 192);
        tile_step<2 * P>(c + s * 64, a0, a1, a2, a3, p8);
        tile_step<2 * P + 1>(c + ts + s * 64, a0, a1, a2, a3, p8);
        if (kprev >= 0) {
            if (s < 4)
                readout4<2 * Q>(acc, ws + kprev, kbs, 4 * s, asvprev);
            else
                readout4<2 * Q + 1>(acc + 16 * TOK, ws + 16 * kbs + kprev, kbs, 4 * (s - 4), asvprev);
        }
    }
    if (kprev >= 0) svzero_mask_za(Q ? 0xCC : 0x33);  // za32 tiles 2,3 : 0,1
}

__arm_new("za") __arm_new("zt0") void sme_gemm_pipelined(const Problem& p, int r0, int r1, float* y)
    __arm_streaming {
    svldr_zt(0, kTable);
    const svbool_t p8 = svptrue_b8(), p32 = svptrue_b32();
    const int K = p.K, K16 = K / 16, KBS = K / QB;
    const size_t ts = (size_t)K16 * 64;
    for (int r = r0; r < r1; r += 32) {
        float* acc = y + (size_t)r * TOK;
        for (int i = 0; i < 32 * TOK; i += 16) svst1_f32(p32, acc + i, svdup_f32(0.f));
        const uint8_t* cb = p.codes.data() + (size_t)(r / 16) * K16 * 64;
        const float* wsr = p.ws.data() + (size_t)r * KBS;
        svzero_za();
        for (int kb = 0; kb < KBS; ++kb) {
            const uint8_t* c = cb + (size_t)kb * 8 * 64;
            const int8_t* ap = p.act.data() + (size_t)kb * 8 * 256;
            const svfloat32_t asvprev = act_scales(p, kb > 0 ? kb - 1 : 0);
            if (kb & 1)
                pp_block<1>(c, ts, ap, acc, wsr, KBS, kb - 1, asvprev, p8);
            else
                pp_block<0>(c, ts, ap, acc, wsr, KBS, kb - 1, asvprev, p8);
        }
        const int kl = KBS - 1;
        const svfloat32_t asv = act_scales(p, kl);
        if (kl & 1) {
            readout<2>(acc, wsr + kl, KBS, asv);
            readout<3>(acc + 16 * TOK, wsr + 16 * KBS + kl, KBS, asv);
        } else {
            readout<0>(acc, wsr + kl, KBS, asv);
            readout<1>(acc + 16 * TOK, wsr + 16 * KBS + kl, KBS, asv);
        }
    }
}

double ref_check(const Problem& p, const std::vector<float>& y) {
    const int KBS = p.K / QB;
    double worst = 0;
    for (int r = 0; r < p.M; r += 37)
        for (int j = 0; j < TOK; ++j) {
            double s = 0, mag = 0;
            for (int kb = 0; kb < KBS; ++kb) {
                int32_t d = 0;
                for (int k = kb * QB; k < (kb + 1) * QB; ++k) d += p.W[(size_t)r * p.K + k] * p.A[(size_t)j * p.K + k];
                const double t = (double)d * p.ws[(size_t)r * KBS + kb] * p.as[(size_t)kb * TOK + j];
                s += t;
                mag += std::fabs(t);
            }
            worst = std::max(worst, std::fabs(s - y[(size_t)r * TOK + j]) / std::max(mag, 1e-9));
        }
    return worst;
}

enum Mode { kPipelined, kSerial, kNoReadout };
const char* kModeName[] = {"full", "full_serial", "no_readout"};

double run_ns(const Problem& p, std::vector<float>& y, int threads, Mode mode, int iters) {
    auto one = [&](int t) {
        pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
        const int blocks = p.M / ROWS, b0 = blocks * t / threads, b1 = blocks * (t + 1) / threads;
        for (int it = 0; it < iters; ++it) {
            if (mode == kPipelined)
                sme_gemm_pipelined(p, b0 * ROWS, b1 * ROWS, y.data());
            else
                sme_gemm_serial(p, b0 * ROWS, b1 * ROWS, y.data(), mode == kSerial);
        }
    };
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<std::thread> th;
    for (int t = 1; t < threads; ++t) th.emplace_back(one, t);
    one(0);
    for (auto& x : th) x.join();
    return std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count() / iters;
}
}  // namespace

int main(int argc, char** argv) {
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    const int M = argc > 2 ? std::atoi(argv[1]) : 12288, K = argc > 2 ? std::atoi(argv[2]) : 2048;
    if (M % ROWS || K % QB) {
        std::fprintf(stderr, "M must be a multiple of %d and K of %d\n", ROWS, QB);
        return 1;
    }
    const Problem p = make(M, K);
    std::vector<float> y((size_t)M * TOK);
    std::printf("{\"M\": %d, \"K\": %d, \"weight_mb\": %.2f, \"tile_tokens\": %d", M, K, M * (double)K / 4 / 1e6, TOK);
    const double macs = (double)M * K * TOK;
    for (const Mode mode : {kPipelined, kSerial, kNoReadout}) {
        run_ns(p, y, 1, mode, 3);
        if (mode != kNoReadout)
            std::printf(", \"%s\": {\"max_rel_err\": %.2e", kModeName[mode], ref_check(p, y));
        else
            std::printf(", \"no_readout\": {\"note\": \"no per-block scaling, result not checked\"");
        for (const int t : {1, 2, 4}) {
            double best = 1e30;
            for (int rep = 0; rep < 5; ++rep) best = std::min(best, run_ns(p, y, t, mode, 20));
            std::printf(", \"threads_%d\": {\"us\": %.1f, \"gmac_s_16tok\": %.1f}", t, best / 1e3, macs / best);
        }
        std::printf("}");
    }
    std::printf("}\n");
    return 0;
}
