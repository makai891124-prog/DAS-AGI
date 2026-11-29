// CPU read bandwidth of Apple M4 from DRAM and from the P-cluster L2, for 1..N threads.
//
// Single-token decode has to stream every weight once per token, so this is the roofline for the DASMind
// GEMV: a decode step cannot be faster than (weight bytes) / (DRAM read bandwidth).  Each thread reads its
// own contiguous slice with NEON loads (4 x 64 B in flight per step) and folds the data into an XOR so the
// loads cannot be removed.  Threads run at QoS USER_INTERACTIVE like the kernel's pool.  Prints one JSON object.
//
//   clang++ -O2 -std=c++20 -mcpu=apple-m4 bench/m4_mem_bandwidth.cpp -o /tmp/m4bw && /tmp/m4bw
#include <arm_neon.h>
#if defined(__APPLE__)
#include <pthread/qos.h>
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

static uint8x16_t read_slice(const uint8_t* p, size_t n) {
    uint8x16_t a = vdupq_n_u8(0), b = a, c = a, d = a;
    for (size_t i = 0; i + 64 <= n; i += 64) {
        a = veorq_u8(a, vld1q_u8(p + i));
        b = veorq_u8(b, vld1q_u8(p + i + 16));
        c = veorq_u8(c, vld1q_u8(p + i + 32));
        d = veorq_u8(d, vld1q_u8(p + i + 48));
    }
    return veorq_u8(veorq_u8(a, b), veorq_u8(c, d));
}

static std::atomic<uint64_t> g_sink{0};

// Best-of-reps GB/s when T threads each read bytes/T, `passes` times over the same slice.
static double bandwidth(const uint8_t* buf, size_t bytes, int T, int passes, int reps) {
    double best = 0;
    for (int r = 0; r < reps; ++r) {
        std::atomic<int> ready{0};
        std::atomic<bool> go{false};
        std::vector<std::thread> th;
        const size_t slice = (bytes / T) & ~size_t(63);
        for (int t = 0; t < T; ++t)
            th.emplace_back([&, t] {
#if defined(__APPLE__)
                pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#endif
                ready.fetch_add(1);
                while (!go.load()) {
                }
                uint8x16_t x = vdupq_n_u8(0);
                for (int p = 0; p < passes; ++p) x = veorq_u8(x, read_slice(buf + t * slice, slice));
                g_sink.fetch_add(vgetq_lane_u64(vreinterpretq_u64_u8(x), 0));
            });
        while (ready.load() < T) {
        }
        auto t0 = std::chrono::steady_clock::now();
        go.store(true);
        for (auto& x : th) x.join();
        double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        best = std::max(best, double(slice) * T * passes / s / 1e9);
    }
    return best;
}

int main() {
    const size_t big = size_t(1) << 30;    // 1 GiB: far beyond every cache -> DRAM
    const size_t small = size_t(6) << 20;  // 6 MiB: fits the 16 MiB P-cluster L2 (like one gate_up matrix of 1.7B)
    uint8_t* buf = (uint8_t*)aligned_alloc(16384, big);
    for (size_t i = 0; i < big; i += 4096) buf[i] = (uint8_t)i;  // fault every page in before timing
    memset(buf, 1, big);
    const int hw = (int)std::thread::hardware_concurrency();
    std::vector<int> ts = {1, 2, 4, 6, 8, hw};
    ts.erase(std::unique(ts.begin(), ts.end()), ts.end());
    bandwidth(buf, big, 4, 1, 1);  // warm up clocks
    printf("{\"dram_buffer_mib\": %zu, \"l2_buffer_mib\": %zu, \"dram_gb_s\": {", big >> 20, small >> 20);
    for (size_t i = 0; i < ts.size(); ++i)
        printf("%s\"%d\": %.1f", i ? ", " : "", ts[i], bandwidth(buf, big, ts[i], 1, 5));
    printf("}, \"l2_gb_s\": {");
    for (size_t i = 0; i < ts.size(); ++i)
        printf("%s\"%d\": %.1f", i ? ", " : "", ts[i], bandwidth(buf, small, ts[i], 200, 5));
    printf("}, \"sink\": %llu}\n", (unsigned long long)(g_sink.load() & 1));
    free(buf);
}
