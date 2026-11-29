// Throughput of the int8 multiply-accumulate instructions available to the DASMind kernel on Apple M4:
// NEON SDOT/USDOT/SMMLA/USMMLA on one core, and the SME/SME2 matrix unit (SMOPA outer product and
// the SME2 multi-vector SDOT into ZA) with 1, 2 and 4 threads (the SME unit is shared by the P-core
// cluster, so the question is whether it adds throughput beyond the NEON pipes of the cores).
//
// Each loop issues independent accumulator chains so latency is hidden and only issue throughput
// remains; "SMMLA_lat" uses a single chain to expose the latency.  The clock is estimated from a chain
// of dependent scalar adds (1-cycle latency), so "per_cycle" does not rely on a nominal frequency.
// Prints one JSON object.
//
//   clang++ -O2 -std=c++20 -mcpu=apple-m4 bench/m4_int8_throughput.cpp -o /tmp/m4tp && /tmp/m4tp
#include <arm_neon.h>
#if defined(__ARM_FEATURE_SME)
#include <arm_sme.h>
#endif

#include <atomic>
#include <chrono>
#include <cstdio>
#include <thread>
#include <vector>

#define ACC 12
#define BAR(x) asm volatile("" : "+w"(x))

template <class F>
static double ns_per_op(F f, long iters, int per_iter) {
    double best = 1e30;
    for (int rep = 0; rep < 3; ++rep) {
        auto t0 = std::chrono::steady_clock::now();
        f(iters);
        double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        best = std::min(best, s * 1e9 / (double(iters) * per_iter));
    }
    return best;
}

static void add_chain(long n) {
    long x = 0;
    for (long i = 0; i < n; ++i)
        asm volatile(
            "add %0, %0, #1\n add %0, %0, #1\n add %0, %0, #1\n add %0, %0, #1\n"
            "add %0, %0, #1\n add %0, %0, #1\n add %0, %0, #1\n add %0, %0, #1\n"
            "add %0, %0, #1\n add %0, %0, #1\n add %0, %0, #1\n add %0, %0, #1\n"
            "add %0, %0, #1\n add %0, %0, #1\n add %0, %0, #1\n add %0, %0, #1\n"
            : "+r"(x));
}

template <int NA = ACC, class A, class B, class Op>
static void chains(long n, A a, B b, Op op) {
    int32x4_t c[NA];
    for (auto& x : c) x = vdupq_n_s32(0);
    for (long i = 0; i < n; ++i) {
        BAR(a);
        BAR(b);
#pragma unroll
        for (int k = 0; k < NA; ++k) c[k] = op(c[k], a, b);
    }
    for (auto& x : c) BAR(x);
}

#if defined(__ARM_FEATURE_SME)
// SMOPA int8 -> int32 into the four 32-bit ZA tiles: (SVL/32)^2 * 4 MACs each.
__arm_new("za") __arm_locally_streaming static void sme_smopa(long n) {
    const svbool_t pg = svptrue_b8();
    const svint8_t a = svdup_n_s8(1), b = svdup_n_s8(1);
    for (long i = 0; i < n; ++i) {
        svmopa_za32_s8_m(0, pg, pg, a, b);
        svmopa_za32_s8_m(1, pg, pg, a, b);
        svmopa_za32_s8_m(2, pg, pg, a, b);
        svmopa_za32_s8_m(3, pg, pg, a, b);
    }
}

#if defined(__ARM_FEATURE_SME2)
// SME2 SDOT (4 vectors x 1 vector, GEMV-shaped) into 8 independent ZA vector groups: 4 * SVL/8 MACs each.
__arm_new("za") __arm_locally_streaming static void sme2_sdot_vg4(long n) {
    const svint8_t m = svdup_n_s8(1);
    const svint8x4_t z = svcreate4_s8(m, m, m, m);
    for (long i = 0; i < n; ++i) {
        svdot_single_za32_s8_vg1x4(0, z, m);
        svdot_single_za32_s8_vg1x4(1, z, m);
        svdot_single_za32_s8_vg1x4(2, z, m);
        svdot_single_za32_s8_vg1x4(3, z, m);
        svdot_single_za32_s8_vg1x4(4, z, m);
        svdot_single_za32_s8_vg1x4(5, z, m);
        svdot_single_za32_s8_vg1x4(6, z, m);
        svdot_single_za32_s8_vg1x4(7, z, m);
    }
}
#endif

// Streaming-mode SVE integer ops (what decoding 2-bit codes inside an SME kernel would use): 2 per chain step.
static volatile uint8_t g_sink;
__arm_locally_streaming static void ssve_and_add(long n) {
    const svbool_t pg = svptrue_b8();
    const svuint8_t a = svdup_n_u8(1), m = svdup_n_u8(3);
    svuint8_t c0 = svdup_n_u8(0), c1 = c0, c2 = c0, c3 = c0, c4 = c0, c5 = c0, c6 = c0, c7 = c0;
    for (long i = 0; i < n; ++i) {
        c0 = svand_u8_x(pg, svadd_u8_x(pg, c0, a), m);
        c1 = svand_u8_x(pg, svadd_u8_x(pg, c1, a), m);
        c2 = svand_u8_x(pg, svadd_u8_x(pg, c2, a), m);
        c3 = svand_u8_x(pg, svadd_u8_x(pg, c3, a), m);
        c4 = svand_u8_x(pg, svadd_u8_x(pg, c4, a), m);
        c5 = svand_u8_x(pg, svadd_u8_x(pg, c5, a), m);
        c6 = svand_u8_x(pg, svadd_u8_x(pg, c6, a), m);
        c7 = svand_u8_x(pg, svadd_u8_x(pg, c7, a), m);
    }
    svuint8_t t = svadd_u8_x(pg, svadd_u8_x(pg, svadd_u8_x(pg, c0, c1), svadd_u8_x(pg, c2, c3)),
                             svadd_u8_x(pg, svadd_u8_x(pg, c4, c5), svadd_u8_x(pg, c6, c7)));
    g_sink = svaddv_u8(pg, t);
}

__arm_locally_streaming static long svl_bytes() { return (long)svcntb(); }
#endif

// Aggregate ns per op when T threads run f(iters) concurrently (wall time of the slowest thread).
template <class F>
static double ns_per_op_threads(F f, long iters, int per_iter, int T) {
    double best = 1e30;
    for (int rep = 0; rep < 3; ++rep) {
        std::atomic<int> ready{0};
        std::atomic<bool> go{false};
        std::vector<std::thread> th;
        for (int t = 0; t < T; ++t)
            th.emplace_back([&] {
                ready.fetch_add(1);
                while (!go.load()) {
                }
                f(iters);
            });
        while (ready.load() < T) {
        }
        auto t0 = std::chrono::steady_clock::now();
        go.store(true);
        for (auto& x : th) x.join();
        double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        best = std::min(best, s * 1e9 / (double(iters) * per_iter * T));
    }
    return best;
}

int main() {
    const long N = 40'000'000;
    ns_per_op(add_chain, 4 * N, 16);  // warm up: let the core reach its top clock first
    double ns_cycle = ns_per_op(add_chain, N, 16);
    const uint8x16_t u = vdupq_n_u8(1);
    const int8x16_t s = vdupq_n_s8(1);
    struct Row {
        const char* name;
        int macs;  // int8 multiply-accumulates per instruction
        double ns;
    } rows[] = {
        {"SDOT", 16, ns_per_op([&](long n) { chains(n, s, s, [](int32x4_t c, int8x16_t a, int8x16_t b) { return vdotq_s32(c, a, b); }); }, N, ACC)},
        {"USDOT", 16, ns_per_op([&](long n) { chains(n, u, s, [](int32x4_t c, uint8x16_t a, int8x16_t b) { return vusdotq_s32(c, a, b); }); }, N, ACC)},
        {"SMMLA", 32, ns_per_op([&](long n) { chains(n, s, s, [](int32x4_t c, int8x16_t a, int8x16_t b) { return vmmlaq_s32(c, a, b); }); }, N, ACC)},
        {"USMMLA", 32, ns_per_op([&](long n) { chains(n, u, s, [](int32x4_t c, uint8x16_t a, int8x16_t b) { return vusmmlaq_s32(c, a, b); }); }, N, ACC)},
        {"ADD.4S", 0, ns_per_op([&](long n) { chains(n, s, s, [](int32x4_t c, int8x16_t a, int8x16_t) { return vaddq_s32(c, vreinterpretq_s32_s8(a)); }); }, N, ACC)},
        {"SMMLA_lat", 32, ns_per_op([&](long n) { chains<1>(n, s, s, [](int32x4_t c, int8x16_t a, int8x16_t b) { return vmmlaq_s32(c, a, b); }); }, N / 4, 1)},
    };
#if defined(__ARM_FEATURE_SME)
    const long svl = svl_bytes();
    struct SRow {
        const char* name;
        long macs;
        int per_iter;
        void (*f)(long);
        long iters;
    } srows[] = {
        {"SMOPA_za32_s8", (svl / 4) * (svl / 4) * 4, 4, sme_smopa, N / 8},
#if defined(__ARM_FEATURE_SME2)
        {"SME2_SDOT_vg1x4", 4 * svl, 8, sme2_sdot_vg4, N / 8},
#endif
        {"SSVE_AND_ADD", 0, 16, ssve_and_add, N / 4},
    };
#endif
    ns_cycle = std::min(ns_cycle, ns_per_op(add_chain, N, 16));  // clock measured before and after
    const double ghz = 1.0 / ns_cycle;
    printf("{\"clock_ghz_est\": %.3f, \"accumulators\": %d, \"instr\": {", ghz, ACC);
    for (size_t i = 0; i < sizeof(rows) / sizeof(rows[0]); ++i) {
        const double ipc = ns_cycle / rows[i].ns;
        printf("%s\"%s\": {\"ns\": %.4f, \"per_cycle\": %.2f, \"int8_mac_per_cycle\": %.1f}", i ? ", " : "", rows[i].name,
               rows[i].ns, ipc, ipc * rows[i].macs);
    }
    printf("}");
#if defined(__ARM_FEATURE_SME)
    printf(", \"sme\": {\"svl_bytes\": %ld", svl);
    for (auto& r : srows) {
        printf(", \"%s\": {\"int8_mac_per_instr\": %ld", r.name, r.macs);
        for (int T : {1, 2, 4}) {
            const double ns = ns_per_op_threads(r.f, r.iters, r.per_iter, T);
            printf(", \"threads_%d\": {\"ns_per_instr_aggregate\": %.4f, \"per_cycle\": %.3f, \"int8_mac_per_cycle\": %.1f}",
                   T, ns, ns_cycle / ns, ns_cycle / ns * r.macs);
        }
        printf("}");
    }
    printf("}");
#endif
    printf("}\n");
}
