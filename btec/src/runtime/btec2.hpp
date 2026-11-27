// BTEC v2 native runtime: .btec loader/lowering plus integer-only bit kernels.
//
// Two lowered plans are built from one .btec file:
//   Single  position-sliced: one sample at a time, every vector wire is a 256-bit register
//           image (4 u64 data words + 4 zero pad words) so shifted reads are branch-free.
//   Net     sample-sliced (bit-sliced): every wire is one bit of kLanes*64 samples.  The
//           class popcounts (XOR3/MAJ carry-save adders) and the tie-to-lowest argmax
//           (comparator + mux) are compiled into the same gate list, so the CPU batch path
//           and the Metal path execute nothing but 3-input LUT gates.
// Literals are slot<<1 | invert; slot 0 is the constant 0 wire.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace btec2 {

constexpr uint32_t kPositions = 256;
constexpr uint32_t kMaxVec = 1u << 12;
constexpr uint32_t kMaxScalar = 1u << 18;
constexpr uint32_t kMaxClasses = 16;
constexpr uint32_t kLanes = 4;            // u64 words per bit-sliced slot
constexpr uint32_t kBlock = 64 * kLanes;  // samples per bit-sliced block
constexpr uint32_t kVecStride = 8;        // u64 words per vector slot: 4 data + 4 zero pad
constexpr uint32_t kScalSlack = 16;       // byte slack after scalar inputs (16-wide unpack)

#pragma pack(push, 1)
struct Header {
  char magic[8];
  uint16_t version;
  uint8_t arity, reserved0;
  uint16_t planes, positions;
  uint32_t scalar_inputs, input_bits, n_vec, n_pool, n_scal;
  uint16_t classes, group;
  uint32_t crc32, reserved1;
  char schema[16];
};
#pragma pack(pop)
static_assert(sizeof(Header) == 64, "BTEC2 header must be 64 bytes");

struct VecOp { uint32_t dst, a, b, c; uint8_t sa, sb, sc, lut; };  // shifts 0..255
struct PoolOp { uint32_t vec, dst; uint64_t mask[4]; };
struct GateOp { uint32_t a, b, c, dl; };  // dl = dst | lut << 24

struct Single {
  uint32_t planes = 0, scalar_inputs = 0, classes = 0, group = 0;
  uint32_t vec_slots = 0, vec_mask = 0, scal_slots = 0, scal_mask = 0;
  bool scal2 = false;  // every SCAL op reads the constant slot as its third input
  // Output region: class c votes are bytes [out_base + c*out_stride, + group) of the scalar buffer
  // (out_stride = group rounded up to 16, padding stays 0); constant votes are folded into out_bias.
  uint32_t out_base = 0, out_stride = 0, out_copies = 0;
  uint32_t out_bias[kMaxClasses] = {};
  std::vector<VecOp> vec;
  std::vector<PoolOp> pool;
  std::vector<GateOp> scal;
};

struct Net {
  uint32_t input_bits = 0, classes = 0, pred_bits = 0, count_bits = 0;
  uint32_t n_slots = 0, slot_mask = 0;
  std::vector<GateOp> ops;
  std::vector<uint32_t> pred;    // pred_bits literals, LSB first
  std::vector<uint32_t> counts;  // classes*count_bits literals (class-major, LSB first)
};

struct Stats {
  uint64_t vec_frames = 0, pool_frames = 0, scal_frames = 0;
  uint64_t single_vec = 0, single_pool = 0, single_scal = 0, single_outputs = 0;
  uint64_t net_ops_raw = 0, net_ops = 0, net_slots = 0, net_adder_ops = 0;
};

struct Model {
  Header h{};
  std::string schema;
  Single single;
  Net net;
  Stats stats;
  size_t file_bytes = 0;
  bool has_net = false;
};

// loader.cpp
bool load_model(const uint8_t* data, size_t size, Model& m, std::string& err, bool build_net = true);
bool load_model_file(const char* path, Model& m, std::string& err, bool build_net = true);

// kernels.cpp (integer only; audited with llvm-objdump)
size_t single_vbuf_words(const Single& s);
size_t single_sbuf_bytes(const Single& s);
void single_init(const Single& s, uint64_t* vbuf, uint8_t* sbuf);
void single_scores(const Single& s, const uint8_t* cell, uint64_t* vbuf, uint8_t* sbuf, uint32_t* scores);
uint32_t single_predict(const Single& s, const uint8_t* cell, uint64_t* vbuf, uint8_t* sbuf);
void transpose64(uint64_t a[64]);
size_t net_slot_words(const Net& n);
void net_block(const Net& n, const uint8_t* cells, uint32_t rows, uint32_t row_bytes, uint64_t* slots,
               uint8_t* preds);
void net_block_counts(const Net& n, const uint64_t* slots, uint32_t rows, uint32_t* scores);

// runner.cpp / metal.mm (host orchestration)
enum Backend : int { kSingle = 0, kSingleMT = 1, kBatch = 2, kMetal = 3 };
struct MetalCtx;
MetalCtx* metal_create(const Net& n, std::string& err);
void metal_destroy(MetalCtx* ctx);
bool metal_predict(MetalCtx* ctx, const uint8_t* cells, size_t rows, uint32_t row_bytes, uint8_t* preds,
                   uint64_t* gpu_ns, std::string& err);
bool predict(const Model& m, int backend, const uint8_t* cells, size_t rows, uint32_t row_bytes, uint8_t* preds,
             int threads, MetalCtx* metal, std::string& err);
void set_interactive_qos();
uint64_t now_ns();

}  // namespace btec2
