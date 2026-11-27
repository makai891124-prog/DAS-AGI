// C ABI (ctypes) for libbtec2.dylib.
#include <algorithm>
#include <cstring>
#include <memory>
#include <vector>

#include "btec2.hpp"

using namespace btec2;

namespace {
struct Handle {
  Model m;
  MetalCtx* metal = nullptr;
  ~Handle() { metal_destroy(metal); }
};
void put(char* dst, size_t cap, const std::string& s) {
  if (!dst || !cap) return;
  const size_t n = std::min(cap - 1, s.size());
  std::memcpy(dst, s.data(), n);
  dst[n] = 0;
}
Handle* finish(std::unique_ptr<Handle> h, bool ok, const std::string& err, char* e, size_t cap) {
  if (!ok) return put(e, cap, err), nullptr;
  return h.release();
}
}  // namespace

extern "C" {

void* btec2_load(const char* path, int build_net, char* err, size_t cap) {
  auto h = std::make_unique<Handle>();
  std::string e;
  const bool ok = load_model_file(path, h->m, e, build_net != 0);
  return finish(std::move(h), ok, e, err, cap);
}

void* btec2_load_bytes(const uint8_t* data, size_t size, int build_net, char* err, size_t cap) {
  auto h = std::make_unique<Handle>();
  std::string e;
  const bool ok = load_model(data, size, h->m, e, build_net != 0);
  return finish(std::move(h), ok, e, err, cap);
}

void btec2_free(void* p) { delete static_cast<Handle*>(p); }

// out[0..15]: input_bits, classes, group, planes, scalar_inputs, file_bytes, vec_frames, pool_frames,
// scal_frames, single_vec, single_pool, single_scal, net_ops, net_slots, net_ops_raw, net_adder_ops
int btec2_stats(void* p, uint64_t* out, int n) {
  const Model& m = static_cast<Handle*>(p)->m;
  const uint64_t v[16] = {m.h.input_bits,        m.h.classes,           m.h.group,             m.h.planes,
                          m.h.scalar_inputs,     m.file_bytes,          m.stats.vec_frames,    m.stats.pool_frames,
                          m.stats.scal_frames,   m.stats.single_vec,    m.stats.single_pool,   m.stats.single_scal,
                          m.stats.net_ops,       m.stats.net_slots,     m.stats.net_ops_raw,   m.stats.net_adder_ops};
  for (int i = 0; i < n && i < 16; ++i) out[i] = v[i];
  return 16;
}

int btec2_predict(void* p, int backend, const uint8_t* cells, uint64_t rows, uint32_t row_bytes, uint8_t* preds,
                  int threads, char* err, size_t cap) {
  Handle* h = static_cast<Handle*>(p);
  std::string e;
  if (backend == kMetal && !h->metal) {
    if (!h->m.has_net) return put(err, cap, "model was loaded without the netlist"), -1;
    h->metal = metal_create(h->m.net, e);
    if (!h->metal) return put(err, cap, e), -1;
  }
  if (!predict(h->m, backend, cells, rows, row_bytes, preds, threads, h->metal, e)) return put(err, cap, e), -1;
  return 0;
}

int btec2_scores_single(void* p, const uint8_t* cells, uint64_t rows, uint32_t row_bytes, uint32_t* scores) {
  const Single& s = static_cast<Handle*>(p)->m.single;
  std::vector<uint64_t> vbuf(single_vbuf_words(s));
  std::vector<uint8_t> sbuf(single_sbuf_bytes(s));
  single_init(s, vbuf.data(), sbuf.data());
  for (uint64_t r = 0; r < rows; ++r) single_scores(s, cells + r * row_bytes, vbuf.data(), sbuf.data(), scores + r * s.classes);
  return 0;
}

int btec2_scores_net(void* p, const uint8_t* cells, uint64_t rows, uint32_t row_bytes, uint32_t* scores) {
  const Model& m = static_cast<Handle*>(p)->m;
  if (!m.has_net || row_bytes % 8) return -1;
  std::vector<uint64_t> slots(net_slot_words(m.net));
  std::vector<uint8_t> preds(kBlock);
  for (uint64_t lo = 0; lo < rows; lo += kBlock) {
    const uint32_t n = uint32_t(std::min<uint64_t>(kBlock, rows - lo));
    net_block(m.net, cells + lo * row_bytes, n, row_bytes, slots.data(), preds.data());
    net_block_counts(m.net, slots.data(), n, scores + lo * m.net.classes);
  }
  return 0;
}

// Single-sample latency on one thread.  mode 0: cycle over rows (streaming, cold-ish);
// mode 1: the same row every call (cache-hot).  out: [total_ns, calls, min_call_ns, p50_ns, p99_ns, checksum]
int btec2_latency(void* p, const uint8_t* cells, uint64_t rows, uint32_t row_bytes, uint64_t calls, int mode,
                  uint64_t* out) {
  const Single& s = static_cast<Handle*>(p)->m.single;
  set_interactive_qos();
  std::vector<uint64_t> vbuf(single_vbuf_words(s));
  std::vector<uint8_t> sbuf(single_sbuf_bytes(s));
  single_init(s, vbuf.data(), sbuf.data());
  uint64_t check = 0;
  for (uint64_t i = 0; i < std::min<uint64_t>(calls, 2000); ++i)  // warm-up
    check += single_predict(s, cells + (mode ? 0 : i % rows) * row_bytes, vbuf.data(), sbuf.data());
  const uint64_t t0 = now_ns();
  for (uint64_t i = 0; i < calls; ++i)
    check += single_predict(s, cells + (mode ? 0 : i % rows) * row_bytes, vbuf.data(), sbuf.data());
  const uint64_t total = now_ns() - t0;
  const uint64_t probes = std::min<uint64_t>(calls, 20000);
  std::vector<uint64_t> each(probes);
  for (uint64_t i = 0; i < probes; ++i) {
    const uint64_t a = now_ns();
    check += single_predict(s, cells + (mode ? 0 : i % rows) * row_bytes, vbuf.data(), sbuf.data());
    each[i] = now_ns() - a;
  }
  std::sort(each.begin(), each.end());
  out[0] = total, out[1] = calls, out[2] = probes ? each[0] : 0, out[3] = probes ? each[probes / 2] : 0;
  out[4] = probes ? each[std::min<uint64_t>(probes - 1, probes * 99 / 100)] : 0, out[5] = check;
  return 0;
}

uint64_t btec2_now_ns() { return now_ns(); }

}  // extern "C"
