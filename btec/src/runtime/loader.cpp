// .btec v2 parser, validator and lowering (load time only; not part of the audited hot path).
#include <zlib.h>

#include <algorithm>
#include <cstring>
#include <deque>
#include <fstream>
#include <iterator>
#include <unordered_map>

#include "btec2.hpp"

namespace btec2 {
namespace {

// ---- 3-input LUT algebra: output = bit (a | b<<1 | c<<2) of the LUT byte ----------------
template <class F>
constexpr uint8_t make_lut(F f) {
  uint8_t r = 0;
  for (int i = 0; i < 8; ++i) r |= uint8_t((f(i & 1, (i >> 1) & 1, (i >> 2) & 1) & 1) << i);
  return r;
}
constexpr uint8_t kOr3 = make_lut([](int a, int b, int c) { return a | b | c; });
constexpr uint8_t kXor3 = make_lut([](int a, int b, int c) { return a ^ b ^ c; });  // 0x96
constexpr uint8_t kMaj = make_lut([](int a, int b, int c) { return (a & b) | (a & c) | (b & c); });
constexpr uint8_t kMux = make_lut([](int s, int x, int y) { return s ? x : y; });
constexpr uint8_t kGt = make_lut([](int x, int y, int g) { return (x & !y) | ((x == y) & g); });
static_assert(kXor3 == 0x96 && kMaj == 0xE8 && kOr3 == 0xFE, "LUT encoding");

template <class F>
uint8_t remap(uint8_t lut, F idx_map) {
  uint8_t r = 0;
  for (int i = 0; i < 8; ++i) r |= uint8_t(((lut >> idx_map(i)) & 1) << i);
  return r;
}
uint8_t flip(uint8_t lut, int v) { return remap(lut, [v](int i) { return i ^ (1 << v); }); }
uint8_t cof(uint8_t lut, int v, int val) {
  return remap(lut, [v, val](int i) { return (i & ~(1 << v)) | (val << v); });
}
uint8_t tie(uint8_t lut, int src, int dst) {  // input dst := input src
  return remap(lut, [src, dst](int i) { return (i & ~(1 << dst)) | (((i >> src) & 1) << dst); });
}
bool depends(uint8_t lut, int v) { return cof(lut, v, 0) != cof(lut, v, 1); }
uint8_t permute(uint8_t lut, const int perm[3]) {  // new input k = old input perm[k]
  return remap(lut, [perm](int n) {
    int o = 0;
    for (int k = 0; k < 3; ++k) o |= ((n >> k) & 1) << perm[k];
    return o;
  });
}

uint32_t pow2_at_least(uint64_t n) {
  uint32_t p = 1;
  while (p < n) p <<= 1;
  return p;
}

struct Key {
  uint32_t lut, a, b, c;
  bool operator==(const Key& o) const { return lut == o.lut && a == o.a && b == o.b && c == o.c; }
};
struct KeyHash {
  size_t operator()(const Key& k) const {
    uint64_t h = 0x9E3779B97F4A7C15ull;
    for (uint32_t v : {k.lut, k.a, k.b, k.c}) h = (h ^ v) * 0xBF58476D1CE4E5B9ull, h ^= h >> 29;
    return size_t(h);
  }
};

// ---- scalar-domain netlist builder over literals (vid<<1 | invert) -------------------------
struct Gate { uint8_t lut; uint32_t a, b, c; };

struct Builder {
  uint32_t n_pre = 0;  // vids 1..n_pre are values present before the first gate
  std::vector<Gate> gates;  // gate i defines vid n_pre + 1 + i
  std::unordered_map<Key, uint32_t, KeyHash> cse;

  uint32_t mk(uint8_t lut, uint32_t la, uint32_t lb, uint32_t lc) {
    uint32_t v[3] = {la, lb, lc};
    for (int i = 0; i < 3; ++i) {
      if (v[i] & 1) lut = flip(lut, i);
      v[i] >>= 1;
      if (v[i] == 0) lut = cof(lut, i, 0);
    }
    for (int i = 0; i < 3; ++i)
      for (int j = i + 1; j < 3; ++j)
        if (v[i] && v[i] == v[j]) lut = tie(lut, i, j), v[j] = 0;
    int nd = 0, last = 0;
    for (int i = 0; i < 3; ++i) {
      if (!depends(lut, i)) lut = cof(lut, i, 0), v[i] = 0;
      if (v[i]) ++nd, last = i;
    }
    if (nd == 0) return lut & 1;
    if (nd == 1) return (v[last] << 1) | (lut & 1);  // identity or NOT -> alias
    int perm[3] = {0, 1, 2};
    std::sort(perm, perm + 3, [&](int x, int y) {
      uint32_t kx = v[x] ? v[x] : UINT32_MAX, ky = v[y] ? v[y] : UINT32_MAX;
      return kx < ky;
    });
    lut = permute(lut, perm);
    uint32_t a = v[perm[0]], b = v[perm[1]], c = v[perm[2]];
    uint32_t inv = lut & 1;
    if (inv) lut = uint8_t(~lut);
    Key key{lut, a, b, c};
    auto it = cse.find(key);
    if (it != cse.end()) return (it->second << 1) | inv;
    gates.push_back({lut, a, b, c});
    uint32_t vid = n_pre + uint32_t(gates.size());
    cse.emplace(key, vid);
    return (vid << 1) | inv;
  }
};

struct Allocation {
  std::vector<uint32_t> phys;     // vid -> physical slot (UINT32_MAX = dead)
  std::vector<uint32_t> live;     // live gate indices in order
  std::vector<uint8_t> vid_live;  // liveness per vid
  uint32_t n_slots = 0;
};

Allocation allocate(const Builder& b, const std::vector<uint32_t>& outs, uint32_t min_slots) {
  const uint32_t n_vid = 1 + b.n_pre + uint32_t(b.gates.size());
  Allocation r;
  r.vid_live.assign(n_vid, 0);
  for (uint32_t lit : outs) r.vid_live[lit >> 1] = 1;
  for (size_t i = b.gates.size(); i-- > 0;) {
    if (!r.vid_live[b.n_pre + 1 + i]) continue;
    const Gate& g = b.gates[i];
    r.vid_live[g.a] = r.vid_live[g.b] = r.vid_live[g.c] = 1;
  }
  constexpr uint32_t kForever = UINT32_MAX;
  std::vector<uint32_t> last(n_vid, 0), first_use(n_vid, kForever);
  for (size_t i = 0; i < b.gates.size(); ++i) {
    if (!r.vid_live[b.n_pre + 1 + i]) continue;
    const uint32_t step = uint32_t(r.live.size());
    r.live.push_back(uint32_t(i));
    for (uint32_t x : {b.gates[i].a, b.gates[i].b, b.gates[i].c}) {
      last[x] = step;
      if (first_use[x] == kForever) first_use[x] = step;
    }
  }
  for (uint32_t lit : outs) last[lit >> 1] = kForever;
  r.phys.assign(n_vid, UINT32_MAX);
  for (uint32_t v = 0; v <= b.n_pre; ++v) r.phys[v] = v;
  std::vector<uint32_t> free_list;
  for (uint32_t v = b.n_pre; v >= 1; --v)  // pre values never read by a live gate are reusable
    if (first_use[v] == kForever && last[v] != kForever) free_list.push_back(v);
  uint32_t next = std::max<uint32_t>(b.n_pre + 1, min_slots);
  for (uint32_t s = b.n_pre + 1; s < next; ++s) free_list.push_back(s);
  std::vector<uint32_t> released;
  for (uint32_t step = 0; step < r.live.size(); ++step) {
    const uint32_t gi = r.live[step];
    const Gate& g = b.gates[gi];
    released.clear();
    for (uint32_t x : {g.a, g.b, g.c})
      if (x != 0 && last[x] == step && std::find(released.begin(), released.end(), x) == released.end())
        released.push_back(x);
    for (uint32_t x : released) free_list.push_back(r.phys[x]);
    uint32_t dst;
    if (!free_list.empty()) {
      dst = free_list.back();
      free_list.pop_back();
    } else {
      dst = next++;
    }
    r.phys[b.n_pre + 1 + gi] = dst;
  }
  r.n_slots = next;
  return r;
}

uint32_t phys_lit(const Allocation& a, uint32_t lit) { return (a.phys[lit >> 1] << 1) | (lit & 1); }

GateOp gate_op(const Allocation& a, const Builder& b, uint32_t gi) {
  const Gate& g = b.gates[gi];
  return {a.phys[g.a], a.phys[g.b], a.phys[g.c], a.phys[b.n_pre + 1 + gi] | (uint32_t(g.lut) << 24)};
}

// ---- decoded program ------------------------------------------------------------------------
struct VecFrame { uint8_t lut; uint32_t a, sa, b, sb, c, sc; };
struct PoolFrame { uint32_t v, start, len; };
struct ScalFrame { uint8_t lut; uint32_t a, b, c; };
struct Program {
  Header h;
  std::vector<VecFrame> vec;
  std::vector<PoolFrame> pool;
  std::vector<ScalFrame> scal;
  uint32_t n_scalar() const { return h.scalar_inputs + uint32_t(pool.size() + scal.size()); }
};

bool decode(const uint8_t* data, size_t size, Program& p, std::string& err) {
  if (size < sizeof(Header)) return err = "truncated .btec header", false;
  std::memcpy(&p.h, data, sizeof(Header));
  const Header& h = p.h;
  if (std::memcmp(h.magic, "BTEC2\0\0\0", 8) != 0 || h.version != 2) return err = "not a BTEC v2 file", false;
  const uint64_t n = uint64_t(h.n_vec) + h.n_pool + h.n_scal;
  if (size - sizeof(Header) != 8 * n) return err = "frame payload length mismatch", false;
  const uint8_t* body = data + sizeof(Header);
  if ((crc32(0L, body, uInt(8 * n)) & 0xFFFFFFFFu) != h.crc32) return err = "frame CRC mismatch", false;
  if (h.positions != (h.planes ? kPositions : 0)) return err = "positions must be 256 for vector programs", false;
  if ((h.arity != 2 && h.arity != 3) || h.classes < 1 || h.classes > kMaxClasses || h.group < 1)
    return err = "bad arity/classes/group", false;
  if (h.input_bits % 8 || h.scalar_inputs > h.input_bits) return err = "bad input_bits/scalar_inputs", false;
  if (uint64_t(h.planes) * kPositions > h.input_bits || (h.planes == 0 && h.n_vec))
    return err = "vector planes exceed the cell", false;
  if (uint64_t(h.planes) + h.n_vec > kMaxVec || uint64_t(h.scalar_inputs) + h.n_pool + h.n_scal > kMaxScalar)
    return err = "program too large for 12-bit vector / 18-bit scalar ids", false;
  if (uint64_t(h.classes) * h.group > uint64_t(h.scalar_inputs) + h.n_pool + h.n_scal)
    return err = "not enough scalar wires for the output groups", false;
  p.vec.clear(), p.pool.clear(), p.scal.clear();
  for (uint64_t i = 0; i < n; ++i) {
    uint64_t f;
    std::memcpy(&f, body + 8 * i, 8);
    const uint32_t op = uint32_t(f >> 62), lut = uint32_t(f >> 54) & 0xFF;
    const uint32_t a = uint32_t(f >> 36) & 0x3FFFF, b = uint32_t(f >> 18) & 0x3FFFF, c = uint32_t(f) & 0x3FFFF;
    const uint32_t want = i < h.n_vec ? 0u : i < uint64_t(h.n_vec) + h.n_pool ? 1u : 2u;
    if (op != want) return err = "frames are not in canonical VEC*, POOL*, SCAL* order", false;
    if (op == 0) {
      const uint32_t id = h.planes + uint32_t(p.vec.size());
      if ((a >> 6) >= id || (b >> 6) >= id || (c >> 6) >= id)
        return err = "VEC operand is not an earlier vector wire", false;
      p.vec.push_back({uint8_t(lut), a >> 6, a & 63, b >> 6, b & 63, c >> 6, c & 63});
    } else if (op == 1) {
      if (lut || (a & 63)) return err = "POOL frame has non-zero reserved bits", false;
      if ((a >> 6) >= h.planes + h.n_vec) return err = "POOL vector id out of range", false;
      if (c < 1 || b + c > kPositions) return err = "POOL window outside 0..256", false;
      p.pool.push_back({a >> 6, b, c});
    } else {
      const uint32_t id = h.scalar_inputs + h.n_pool + uint32_t(p.scal.size());
      if (a >= id || b >= id || c >= id) return err = "SCAL operand is not an earlier scalar wire", false;
      p.scal.push_back({uint8_t(lut), a, b, c});
    }
  }
  return true;
}

// ---- single-sample (position-sliced) lowering -----------------------------------------------
constexpr uint32_t kZero = 0, kOnes = 1;  // vector roots; planes start at 2
struct VAlias { uint32_t root, shift; };
struct VGate { uint8_t lut; VAlias in[3]; };

void lower_single(const Program& p, Model& m) {
  const Header& h = p.h;
  Single& s = m.single;
  s = Single{};
  s.planes = h.planes, s.scalar_inputs = h.scalar_inputs, s.classes = h.classes, s.group = h.group;

  std::vector<VAlias> wire;  // .btec vector wire -> alias
  for (uint32_t c = 0; c < h.planes; ++c) wire.push_back({2 + c, 0});
  std::vector<VGate> vg;
  std::unordered_map<Key, uint32_t, KeyHash> vcse;
  auto pack = [](VAlias a) { return (a.root << 8) | a.shift; };
  for (const VecFrame& f : p.vec) {
    uint8_t lut = f.lut;
    VAlias in[3];
    const uint32_t src[3] = {f.a, f.b, f.c}, sh[3] = {f.sa, f.sb, f.sc};
    bool used[3];
    for (int k = 0; k < 3; ++k) {
      VAlias w = wire[src[k]];
      w.shift += sh[k];
      if (w.root == kZero || w.shift >= kPositions) w = {kZero, 0};
      in[k] = w;
      used[k] = true;
      if (w.root == kZero) lut = cof(lut, k, 0), used[k] = false;
      else if (w.root == kOnes && w.shift == 0) lut = cof(lut, k, 1), used[k] = false;
    }
    for (int i = 0; i < 3; ++i)
      for (int j = i + 1; j < 3; ++j)
        if (used[i] && used[j] && pack(in[i]) == pack(in[j])) lut = tie(lut, i, j), used[j] = false;
    int nd = 0, last = 0;
    for (int k = 0; k < 3; ++k) {
      if (!depends(lut, k)) lut = cof(lut, k, 0), used[k] = false;
      if (!used[k]) in[k] = {kZero, 0};
      else ++nd, last = k;
    }
    if (nd == 0) {
      wire.push_back({(lut & 1) ? kOnes : kZero, 0});
      continue;
    }
    if (nd == 1 && !(lut & 1)) {  // identity: alias with composed shift
      wire.push_back(in[last]);
      continue;
    }
    int perm[3] = {0, 1, 2};
    std::sort(perm, perm + 3, [&](int x, int y) {
      uint32_t kx = used[x] ? pack(in[x]) : UINT32_MAX, ky = used[y] ? pack(in[y]) : UINT32_MAX;
      return kx < ky;
    });
    lut = permute(lut, perm);
    VGate g{lut, {in[perm[0]], in[perm[1]], in[perm[2]]}};
    Key key{lut, pack(g.in[0]), pack(g.in[1]), pack(g.in[2])};
    auto it = vcse.find(key);
    if (it != vcse.end()) {
      wire.push_back({it->second, 0});
      continue;
    }
    const uint32_t root = 2 + h.planes + uint32_t(vg.size());
    vg.push_back(g);
    vcse.emplace(key, root);
    wire.push_back({root, 0});
  }

  // POOL -> pre scalar values (after the cell bits); constants fold away.
  Builder b;
  struct PoolPlan { uint32_t root, lo, hi; };
  std::vector<PoolPlan> pools;
  std::unordered_map<uint64_t, uint32_t> pcse;
  std::vector<uint32_t> S;
  S.reserve(p.n_scalar());
  for (uint32_t i = 0; i < h.scalar_inputs; ++i) S.push_back((1 + i) << 1);
  for (const PoolFrame& f : p.pool) {
    const VAlias w = wire[f.v];
    const uint32_t lo = f.start + w.shift, hi = std::min<uint32_t>(f.start + f.len + w.shift, kPositions);
    if (w.root == kZero || lo >= kPositions) { S.push_back(0); continue; }
    if (w.root == kOnes) { S.push_back(1); continue; }
    const uint64_t key = (uint64_t(w.root) << 32) | (lo << 16) | hi;
    auto it = pcse.find(key);
    if (it != pcse.end()) { S.push_back(it->second); continue; }
    const uint32_t lit = (h.scalar_inputs + 1 + uint32_t(pools.size())) << 1;
    pools.push_back({w.root, lo, hi});
    pcse.emplace(key, lit);
    S.push_back(lit);
  }
  b.n_pre = h.scalar_inputs + uint32_t(pools.size());
  for (const ScalFrame& f : p.scal) S.push_back(b.mk(f.lut, S[f.a], S[f.b], S[f.c]));
  std::vector<uint32_t> outs(S.end() - uint32_t(h.classes) * h.group, S.end());
  Allocation al = allocate(b, outs, h.scalar_inputs + kScalSlack + 1);

  // Vector DCE from the live pools, then compact physical vector slots.
  std::vector<uint8_t> vlive(2 + h.planes + vg.size(), 0);
  for (size_t j = 0; j < pools.size(); ++j)
    if (al.vid_live[h.scalar_inputs + 1 + j]) vlive[pools[j].root] = 1;
  for (size_t i = vg.size(); i-- > 0;) {
    if (!vlive[2 + h.planes + i]) continue;
    for (const VAlias& x : vg[i].in) vlive[x.root] = 1;
  }
  std::vector<uint32_t> vphys(vlive.size(), 0);
  uint32_t nv = 2 + h.planes;
  for (uint32_t r = 0; r < 2 + h.planes; ++r) vphys[r] = r;
  for (size_t i = 0; i < vg.size(); ++i)
    if (vlive[2 + h.planes + i]) {
      vphys[2 + h.planes + i] = nv++;
      const VGate& g = vg[i];
      s.vec.push_back({nv - 1, vphys[g.in[0].root], vphys[g.in[1].root], vphys[g.in[2].root], uint8_t(g.in[0].shift),
                       uint8_t(g.in[1].shift), uint8_t(g.in[2].shift), g.lut});
    }
  s.vec_slots = nv;
  s.vec_mask = pow2_at_least(nv) - 1;
  for (size_t j = 0; j < pools.size(); ++j) {
    const uint32_t vid = h.scalar_inputs + 1 + uint32_t(j);
    if (!al.vid_live[vid]) continue;
    PoolOp op{vphys[pools[j].root], al.phys[vid], {0, 0, 0, 0}};
    for (uint32_t q = pools[j].lo; q < pools[j].hi; ++q) op.mask[q >> 6] |= 1ull << (q & 63);
    s.pool.push_back(op);
  }
  // Contiguous output region: class c votes are the bytes [out_base + c*out_stride, +group).
  // The first output literal of each gate places that gate directly in its region byte; for an
  // inverted literal the gate stores NOT value and every reader's LUT input is flipped instead.
  // Constants become per-class bias; any remaining literal (input/pool value, or a gate already
  // placed) gets one trailing copy gate (LUT 0xAA = a, 0x55 = NOT a; b = c = constant slot 0).
  // Output values are never freed by the allocator, so the copies can read them after the last
  // gate.
  const uint32_t n_out = uint32_t(outs.size());
  s.out_stride = (h.group + 15) & ~15u;
  s.out_base = (std::max<uint32_t>(al.n_slots, h.scalar_inputs + kScalSlack + 1) + 15) & ~15u;
  const uint32_t first_gate = b.n_pre + 1;
  std::vector<uint8_t> placed(al.phys.size(), 0), inv_of(al.phys.size(), 0);
  struct Copy { uint32_t vid, inv, slot; };
  std::vector<Copy> copies;
  for (uint32_t o = 0; o < n_out; ++o) {
    const uint32_t vid = outs[o] >> 1, inv = outs[o] & 1;
    const uint32_t slot = s.out_base + (o / h.group) * s.out_stride + o % h.group;
    if (vid == 0) {
      s.out_bias[o / h.group] += inv;
    } else if (vid >= first_gate && !placed[vid]) {
      al.phys[vid] = slot;
      placed[vid] = 1;
      inv_of[vid] = uint8_t(inv);
    } else {
      copies.push_back({vid, inv, slot});
    }
  }
  for (uint32_t gi : al.live) {
    const Gate& g = b.gates[gi];
    GateOp op = gate_op(al, b, gi);
    uint8_t lut = g.lut;
    if (inv_of[g.a]) lut = flip(lut, 0);
    if (inv_of[g.b]) lut = flip(lut, 1);
    if (inv_of[g.c]) lut = flip(lut, 2);
    if (inv_of[first_gate + gi]) lut = uint8_t(~lut);
    op.dl = (op.dl & 0xFFFFFFu) | (uint32_t(lut) << 24);
    s.scal.push_back(op);
  }
  for (const Copy& c : copies)
    s.scal.push_back({al.phys[c.vid], 0, 0, c.slot | (uint32_t((c.inv ^ inv_of[c.vid]) ? 0x55 : 0xAA) << 24)});
  s.out_copies = uint32_t(copies.size());
  s.scal2 = std::all_of(s.scal.begin(), s.scal.end(), [](const GateOp& g) { return g.c == 0; });
  s.scal_slots = s.out_base + h.classes * s.out_stride;
  s.scal_mask = pow2_at_least(uint64_t(s.scal_slots) + kScalSlack) - 1;
  m.stats.single_vec = s.vec.size();
  m.stats.single_pool = s.pool.size();
  m.stats.single_scal = s.scal.size();
  m.stats.single_outputs = s.out_copies;
}

// ---- bit-sliced netlist lowering (vector ops expanded per position) -------------------------
bool lower_net(const Program& p, Model& m, std::string& err) {
  const Header& h = p.h;
  Builder b;
  b.n_pre = h.input_bits;
  std::vector<std::vector<uint32_t>> V;
  V.reserve(h.planes + p.vec.size());
  for (uint32_t c = 0; c < h.planes; ++c) {
    std::vector<uint32_t> w(kPositions);
    for (uint32_t q = 0; q < kPositions; ++q) w[q] = (1 + q * h.planes + c) << 1;
    V.push_back(std::move(w));
  }
  for (const VecFrame& f : p.vec) {
    std::vector<uint32_t> w(kPositions);
    for (uint32_t q = 0; q < kPositions; ++q) {
      auto at = [&](uint32_t id, uint32_t s) { return q + s < kPositions ? V[id][q + s] : 0u; };
      w[q] = b.mk(f.lut, at(f.a, f.sa), at(f.b, f.sb), at(f.c, f.sc));
    }
    V.push_back(std::move(w));
  }
  std::vector<uint32_t> S;
  S.reserve(p.n_scalar());
  for (uint32_t i = 0; i < h.scalar_inputs; ++i) S.push_back((1 + i) << 1);
  for (const PoolFrame& f : p.pool) {
    const std::vector<uint32_t>& w = V[f.v];
    uint32_t acc = w[f.start], q = f.start + 1, end = f.start + f.len;
    for (; q + 1 < end; q += 2) acc = b.mk(kOr3, acc, w[q], w[q + 1]);
    if (q < end) acc = b.mk(kOr3, acc, w[q], 0);
    S.push_back(acc);
  }
  for (const ScalFrame& f : p.scal) S.push_back(b.mk(f.lut, S[f.a], S[f.b], S[f.c]));
  V.clear();
  const size_t raw = b.gates.size();

  // Carry-save (XOR3 / MAJ) popcount per class.
  const uint32_t C = h.classes, G = h.group;
  std::vector<std::vector<uint32_t>> cnt(C);
  const size_t base = S.size() - size_t(C) * G;
  uint32_t width = 1;
  for (uint32_t c = 0; c < C; ++c) {
    std::vector<std::deque<uint32_t>> col(1);
    for (uint32_t g = 0; g < G; ++g) col[0].push_back(S[base + size_t(c) * G + g]);
    for (size_t k = 0; k < col.size(); ++k) {
      while (col[k].size() >= 2) {
        const uint32_t x = col[k].front(); col[k].pop_front();
        const uint32_t y = col[k].front(); col[k].pop_front();
        uint32_t z = 0;
        if (!col[k].empty()) z = col[k].front(), col[k].pop_front();
        if (col.size() == k + 1) col.emplace_back();
        col[k].push_back(b.mk(kXor3, x, y, z));
        col[k + 1].push_back(b.mk(kMaj, x, y, z));
      }
    }
    for (auto& q : col) cnt[c].push_back(q.empty() ? 0u : q.front());
    width = std::max<uint32_t>(width, uint32_t(cnt[c].size()));
  }
  for (auto& v : cnt) v.resize(width, 0u);

  // Argmax with ties to the lowest class: LSB-first comparator + muxes.
  uint32_t pred_bits = 1;
  while ((1u << pred_bits) < C) ++pred_bits;
  std::vector<uint32_t> best = cnt[0], idx(pred_bits, 0u);
  for (uint32_t c = 1; c < C; ++c) {
    uint32_t gt = 0;
    for (uint32_t k = 0; k < width; ++k) gt = b.mk(kGt, cnt[c][k], best[k], gt);
    for (uint32_t k = 0; k < width; ++k) best[k] = b.mk(kMux, gt, cnt[c][k], best[k]);
    for (uint32_t j = 0; j < pred_bits; ++j) idx[j] = b.mk(kMux, gt, (c >> j) & 1, idx[j]);
  }
  std::vector<uint32_t> outs = idx;
  for (auto& v : cnt) outs.insert(outs.end(), v.begin(), v.end());
  const uint32_t min_slots = 1 + (h.input_bits + 63) / 64 * 64;
  Allocation al = allocate(b, outs, min_slots);
  if (al.n_slots >= (1u << 24)) return err = "netlist needs more than 2^24 slots", false;

  Net& n = m.net;
  n = Net{};
  n.input_bits = h.input_bits, n.classes = C, n.pred_bits = pred_bits, n.count_bits = width;
  n.ops.reserve(al.live.size());
  for (uint32_t gi : al.live) n.ops.push_back(gate_op(al, b, gi));
  for (uint32_t lit : idx) n.pred.push_back(phys_lit(al, lit));
  for (auto& v : cnt)
    for (uint32_t lit : v) n.counts.push_back(phys_lit(al, lit));
  n.n_slots = al.n_slots;
  n.slot_mask = pow2_at_least(al.n_slots) - 1;
  m.stats.net_ops_raw = raw;
  m.stats.net_ops = n.ops.size();
  m.stats.net_slots = n.n_slots;
  m.stats.net_adder_ops = b.gates.size() - raw;
  m.has_net = true;
  return true;
}

}  // namespace

bool load_model(const uint8_t* data, size_t size, Model& m, std::string& err, bool build_net) {
  Program p;
  if (!decode(data, size, p, err)) return false;
  m = Model{};
  m.h = p.h;
  m.schema.assign(p.h.schema, strnlen(p.h.schema, sizeof(p.h.schema)));
  m.file_bytes = size;
  m.stats.vec_frames = p.vec.size();
  m.stats.pool_frames = p.pool.size();
  m.stats.scal_frames = p.scal.size();
  lower_single(p, m);
  return build_net ? lower_net(p, m, err) : true;
}

bool load_model_file(const char* path, Model& m, std::string& err, bool build_net) {
  std::ifstream f(path, std::ios::binary);
  if (!f) return err = std::string("cannot open ") + path, false;
  std::vector<uint8_t> buf((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
  return load_model(buf.data(), buf.size(), m, err, build_net);
}

}  // namespace btec2
