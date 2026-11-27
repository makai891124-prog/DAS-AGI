// Host orchestration: backends, threading, timing.  Not part of the audited hot kernels.
#include <time.h>

#include <algorithm>
#include <atomic>
#include <memory>
#include <thread>
#include <vector>

#include "btec2.hpp"

#if defined(__APPLE__)
#include <pthread.h>
#include <pthread/qos.h>
#endif

namespace btec2 {

uint64_t now_ns() {
#if defined(__APPLE__)
  return clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
#else
  timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return uint64_t(ts.tv_sec) * 1000000000ull + uint64_t(ts.tv_nsec);
#endif
}

void set_interactive_qos() {
#if defined(__APPLE__)
  pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#endif
}

namespace {
template <class T>
struct Aligned {
  T* p = nullptr;
  explicit Aligned(size_t n) { p = static_cast<T*>(::operator new[](std::max<size_t>(n, 1) * sizeof(T), std::align_val_t(128))); }
  ~Aligned() { ::operator delete[](p, std::align_val_t(128)); }
  Aligned(const Aligned&) = delete;
  Aligned& operator=(const Aligned&) = delete;
};

template <class F>
void parallel(int threads, F body) {
  if (threads <= 1) {
    body();
    return;
  }
  std::vector<std::thread> pool;
  for (int t = 0; t < threads; ++t) pool.emplace_back([&] {
    set_interactive_qos();
    body();
  });
  for (auto& th : pool) th.join();
}
}  // namespace

bool predict(const Model& m, int backend, const uint8_t* cells, size_t rows, uint32_t row_bytes, uint8_t* preds,
             int threads, MetalCtx* metal, std::string& err) {
  if (uint64_t(row_bytes) * 8 < m.h.input_bits) return err = "row_bytes too small for the model input", false;
  if (threads <= 0) threads = int(std::max(1u, std::thread::hardware_concurrency()));
  if (backend == kSingle || backend == kSingleMT) {
    const Single& s = m.single;
    if (backend == kSingle) threads = 1;
    constexpr size_t kChunk = 512;
    std::atomic<size_t> next{0};
    parallel(threads, [&] {
      Aligned<uint64_t> vbuf(single_vbuf_words(s));
      Aligned<uint8_t> sbuf(single_sbuf_bytes(s));
      single_init(s, vbuf.p, sbuf.p);
      for (size_t lo; (lo = next.fetch_add(kChunk)) < rows;) {
        const size_t hi = std::min(rows, lo + kChunk);
        for (size_t r = lo; r < hi; ++r) preds[r] = uint8_t(single_predict(s, cells + r * row_bytes, vbuf.p, sbuf.p));
      }
    });
    return true;
  }
  if (backend == kBatch) {
    if (!m.has_net) return err = "model was loaded without the bit-sliced netlist", false;
    const Net& n = m.net;
    if (row_bytes % 8 || uint64_t(row_bytes) * 8 < (n.input_bits + 63) / 64 * 64)
      return err = "batch backend needs row_bytes % 8 == 0 covering whole 64-bit input chunks", false;
    const size_t blocks = (rows + kBlock - 1) / kBlock;
    threads = int(std::min<size_t>(size_t(threads), std::max<size_t>(blocks, 1)));
    std::atomic<size_t> next{0};
    parallel(threads, [&] {
      Aligned<uint64_t> slots(net_slot_words(n));
      for (size_t b; (b = next.fetch_add(1)) < blocks;) {
        const size_t lo = b * kBlock;
        net_block(n, cells + lo * row_bytes, uint32_t(std::min<size_t>(kBlock, rows - lo)), row_bytes, slots.p,
                  preds + lo);
      }
    });
    return true;
  }
  if (backend == kMetal) {
    if (!metal) return err = "Metal context not available", false;
    uint64_t gpu_ns = 0;
    return metal_predict(metal, cells, rows, row_bytes, preds, &gpu_ns, err);
  }
  return err = "unknown backend", false;
}

}  // namespace btec2
