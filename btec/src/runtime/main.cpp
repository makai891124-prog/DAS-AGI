// btec_run: execute a .btec model over a BTEC slab (POSIX shm slot or .bits file) and print JSON.
//   btec_run MODEL.btec SLAB [--backend single|single-mt|batch|metal|all] [--threads N]
//            [--min-rows N] [--latency-calls N] [--preds FILE]
// All reported numbers are integers (ns, rows, parts-per-million) computed without floating point.
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "btec2.hpp"

using namespace btec2;

namespace {
#pragma pack(push, 1)
struct SlabHead {
  char magic[8];
  uint32_t version, header_bytes;
  uint64_t rows;
  uint32_t cell_bits, row_bytes;
  uint64_t data_offset, label_offset;
  uint32_t n_classes, meta_len;
  char schema[24];
};
#pragma pack(pop)

struct Slab {
  const uint8_t* base = nullptr;
  size_t size = 0;
  SlabHead h{};
  const uint8_t* cells() const { return base + h.data_offset; }
  const uint8_t* labels() const { return base + h.label_offset; }
};

bool open_slab(const std::string& src, Slab& s, std::string& err) {
  struct stat st;
  int fd = -1;
  if (::stat(src.c_str(), &st) == 0) {
    fd = ::open(src.c_str(), O_RDONLY);
  } else {
    const std::string name = src[0] == '/' ? src : "/" + src;
    fd = ::shm_open(name.c_str(), O_RDONLY, 0);
    if (fd >= 0 && ::fstat(fd, &st) != 0) ::close(fd), fd = -1;
  }
  if (fd < 0) return err = "cannot open slab " + src, false;
  s.size = size_t(st.st_size);
  void* p = ::mmap(nullptr, s.size, PROT_READ, MAP_SHARED, fd, 0);
  ::close(fd);
  if (p == MAP_FAILED) return err = "mmap failed for " + src, false;
  s.base = static_cast<const uint8_t*>(p);
  std::memcpy(&s.h, s.base, sizeof(SlabHead));
  if (std::memcmp(s.h.magic, "BTECSHM1", 8) || s.h.version != 1 || s.h.row_bytes % 8 ||
      s.h.data_offset + s.h.rows * s.h.row_bytes > s.size || s.h.label_offset + s.h.rows > s.size)
    return err = src + ": not a BTEC slab", false;
  return true;
}

std::string json_str(const std::string& s) {
  std::string out;
  for (unsigned char c : s) {
    if (c == '"' || c == '\\') out += '\\', out += char(c);
    else if (c < 0x20) {
      char buf[8];
      std::snprintf(buf, sizeof buf, "\\u%04x", c);
      out += buf;
    } else out += char(c);
  }
  return out;
}

const char* name_of(int b) {
  static const char* n[] = {"single", "single-mt", "batch", "metal"};
  return n[b & 3];
}
}  // namespace

int main(int argc, char** argv) {
  if (argc < 3) {
    std::fprintf(stderr, "usage: %s MODEL.btec SLAB [--backend single|single-mt|batch|metal|all] [--threads N] "
                         "[--min-rows N] [--latency-calls N] [--preds FILE]\n", argv[0]);
    return 2;
  }
  std::string backend = "all", preds_path;
  int threads = 0;
  uint64_t min_rows = 1000000, latency_calls = 200000;
  for (int i = 3; i + 1 < argc; i += 2) {
    const std::string k = argv[i], v = argv[i + 1];
    if (k == "--backend") backend = v;
    else if (k == "--threads") threads = std::stoi(v);
    else if (k == "--min-rows") min_rows = std::stoull(v);
    else if (k == "--latency-calls") latency_calls = std::stoull(v);
    else if (k == "--preds") preds_path = v;
    else return std::fprintf(stderr, "unknown option %s\n", k.c_str()), 2;
  }
  set_interactive_qos();
  std::string err;
  Model m;
  const uint64_t tl = now_ns();
  if (!load_model_file(argv[1], m, err)) return std::fprintf(stderr, "error: %s\n", err.c_str()), 1;
  const uint64_t load_ns = now_ns() - tl;
  Slab slab;
  if (!open_slab(argv[2], slab, err)) return std::fprintf(stderr, "error: %s\n", err.c_str()), 1;
  const size_t rows = slab.h.rows;
  const uint32_t rb = slab.h.row_bytes;
  std::printf("{\"model\":\"%s\",\"schema\":\"%s\",\"file_bytes\":%zu,\"load_ns\":%llu,\"frames\":[%llu,%llu,%llu],"
              "\"single_ops\":[%llu,%llu,%llu],\"net_ops\":%llu,\"net_adder_ops\":%llu,\"net_slots\":%llu,"
              "\"rows\":%zu}\n",
              json_str(argv[1]).c_str(), json_str(m.schema).c_str(), m.file_bytes, (unsigned long long)load_ns,
              (unsigned long long)m.stats.vec_frames, (unsigned long long)m.stats.pool_frames,
              (unsigned long long)m.stats.scal_frames, (unsigned long long)m.stats.single_vec,
              (unsigned long long)m.stats.single_pool, (unsigned long long)m.stats.single_scal,
              (unsigned long long)m.stats.net_ops, (unsigned long long)m.stats.net_adder_ops,
              (unsigned long long)m.stats.net_slots, rows);

  // Single-sample latency (one thread, P-core QoS).
  {
    std::vector<uint64_t> vbuf(single_vbuf_words(m.single));
    std::vector<uint8_t> sbuf(single_sbuf_bytes(m.single));
    single_init(m.single, vbuf.data(), sbuf.data());
    for (int mode = 0; mode < 2; ++mode) {
      uint64_t check = 0;
      for (uint64_t i = 0; i < 2000; ++i)
        check += single_predict(m.single, slab.cells() + (mode ? 0 : i % rows) * rb, vbuf.data(), sbuf.data());
      const uint64_t t0 = now_ns();
      for (uint64_t i = 0; i < latency_calls; ++i)
        check += single_predict(m.single, slab.cells() + (mode ? 0 : i % rows) * rb, vbuf.data(), sbuf.data());
      const uint64_t ns = now_ns() - t0;
      std::printf("{\"latency\":\"%s\",\"calls\":%llu,\"total_ns\":%llu,\"ps_per_call\":%llu,\"checksum\":%llu}\n",
                  mode ? "hot_same_row" : "stream_rows", (unsigned long long)latency_calls, (unsigned long long)ns,
                  (unsigned long long)(ns * 1000 / std::max<uint64_t>(1, latency_calls)), (unsigned long long)check);
    }
  }

  std::vector<int> backends;
  if (backend == "all") backends = {kSingle, kSingleMT, kBatch, kMetal};
  else
    for (int b = 0; b < 4; ++b)
      if (backend == name_of(b)) backends.push_back(b);
  if (backends.empty()) return std::fprintf(stderr, "unknown backend %s\n", backend.c_str()), 2;

  // Throughput input: the slab tiled up to --min-rows rows (one large batch, like the PyTorch baseline).
  const uint64_t reps = std::max<uint64_t>(1, (min_rows + rows - 1) / std::max<size_t>(rows, 1));
  const size_t big_rows = size_t(reps) * rows;
  std::vector<uint8_t> big(big_rows * rb), big_preds(big_rows);
  for (uint64_t r = 0; r < reps; ++r) std::memcpy(big.data() + r * rows * rb, slab.cells(), rows * rb);
  std::vector<uint8_t> preds(rows), first;
  for (int b : backends) {
    MetalCtx* metal = nullptr;
    if (b == kMetal && !(metal = metal_create(m.net, err))) {
      std::printf("{\"backend\":\"metal\",\"error\":\"%s\"}\n", json_str(err).c_str());
      continue;
    }
    if (!predict(m, b, slab.cells(), rows, rb, preds.data(), threads, metal, err))
      return std::fprintf(stderr, "error: %s\n", err.c_str()), 1;
    uint64_t correct = 0;
    for (size_t r = 0; r < rows; ++r) correct += preds[r] == slab.labels()[r];
    if (first.empty()) first = preds;
    const bool same = preds == first;
    predict(m, b, big.data(), big_rows, rb, big_preds.data(), threads, metal, err);  // warm-up
    uint64_t ns = ~0ull;
    for (int t = 0; t < 3; ++t) {
      const uint64_t t0 = now_ns();
      predict(m, b, big.data(), big_rows, rb, big_preds.data(), threads, metal, err);
      ns = std::min(ns, now_ns() - t0);
    }
    const unsigned long long total = (unsigned long long)big_rows;
    std::printf("{\"backend\":\"%s\",\"threads\":%d,\"correct\":%llu,\"accuracy_ppm\":%llu,\"matches_first\":%s,"
                "\"timed_rows\":%llu,\"best_of\":3,\"ns\":%llu,\"rows_per_s\":%llu}\n",
                name_of(b), threads, (unsigned long long)correct,
                (unsigned long long)(correct * 1000000 / std::max<size_t>(rows, 1)), same ? "true" : "false", total,
                (unsigned long long)ns, (unsigned long long)(ns ? total * 1000000000ull / ns : 0));
    metal_destroy(metal);
  }
  if (!preds_path.empty()) {
    FILE* f = std::fopen(preds_path.c_str(), "wb");
    if (f) std::fwrite(first.data(), 1, first.size(), f), std::fclose(f);
  }
  return 0;
}
