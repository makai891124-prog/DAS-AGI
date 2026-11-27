// Integer-only BTEC v2 hot kernels.  No floating point, no dequantisation; every slot index is
// masked with (power-of-two capacity - 1).  Branches depend only on the model plan and on
// loop counters / row counts, never on sample bits.
#include <cstring>

#include "btec2.hpp"

#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#define BTEC_NEON 1
#endif

namespace btec2 {

size_t single_vbuf_words(const Single& s) { return size_t(s.vec_mask + 1) * kVecStride; }
size_t single_sbuf_bytes(const Single& s) { return size_t(s.scal_mask + 1); }
size_t net_slot_words(const Net& n) { return size_t(n.slot_mask + 1) * kLanes; }

void single_init(const Single& s, uint64_t* vbuf, uint8_t* sbuf) {
  std::memset(vbuf, 0, single_vbuf_words(s) * sizeof(uint64_t));
  for (uint32_t w = 0; w < 4; ++w) vbuf[1 * kVecStride + w] = ~0ull;  // ONES root
  std::memset(sbuf, 0, single_sbuf_bytes(s));
}

#if BTEC_NEON
namespace {
const uint8x16_t kBitSel = {1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128};
const uint8x16_t kEven = {0, 1, 0, 1, 2, 3, 2, 3, 0, 1, 0, 1, 2, 3, 2, 3};  // nibble -> bits 0,2
const uint8x16_t kOdd = {0, 0, 1, 1, 0, 0, 1, 1, 2, 2, 3, 3, 2, 2, 3, 3};   // nibble -> bits 1,3

struct Lut {
  uint64x2_t l[8];
  explicit Lut(uint32_t lut) {
    const uint8x16_t t = vtstq_u8(vdupq_n_u8(uint8_t(lut)), kBitSel);
    l[0] = vreinterpretq_u64_u8(vdupq_laneq_u8(t, 0));
    l[1] = vreinterpretq_u64_u8(vdupq_laneq_u8(t, 1));
    l[2] = vreinterpretq_u64_u8(vdupq_laneq_u8(t, 2));
    l[3] = vreinterpretq_u64_u8(vdupq_laneq_u8(t, 3));
    l[4] = vreinterpretq_u64_u8(vdupq_laneq_u8(t, 4));
    l[5] = vreinterpretq_u64_u8(vdupq_laneq_u8(t, 5));
    l[6] = vreinterpretq_u64_u8(vdupq_laneq_u8(t, 6));
    l[7] = vreinterpretq_u64_u8(vdupq_laneq_u8(t, 7));
  }
  // Shannon tree of 7 BSL (bit-select, the 0xCA ternary) over input a, then b, then c.
  inline uint64x2_t eval(uint64x2_t a, uint64x2_t b, uint64x2_t c) const {
    const uint64x2_t t0 = vbslq_u64(a, l[1], l[0]), t1 = vbslq_u64(a, l[3], l[2]);
    const uint64x2_t t2 = vbslq_u64(a, l[5], l[4]), t3 = vbslq_u64(a, l[7], l[6]);
    return vbslq_u64(c, vbslq_u64(b, t3, t2), vbslq_u64(b, t1, t0));
  }
};

// Words 2h, 2h+1 of (256-bit image >> s); the zero pad words make every s in 0..255 safe and
// USHL by 64 yields 0, so s % 64 == 0 needs no special case.
inline uint64x2_t shifted(const uint64_t* v, uint32_t s, uint32_t h) {
  const uint64_t* p = v + 2 * h + (s >> 6);
  const int64x2_t r = vdupq_n_s64(-int64_t(s & 63)), l = vdupq_n_s64(64 - int64_t(s & 63));
  return vorrq_u64(vshlq_u64(vld1q_u64(p), r), vshlq_u64(vld1q_u64(p + 1), l));
}

inline uint8x16_t nib4(uint8x16_t x, uint8x16_t table) {
  return vsliq_n_u8(vqtbl1q_u8(table, vandq_u8(x, vdupq_n_u8(0x0F))), vqtbl1q_u8(table, vshrq_n_u8(x, 4)), 2);
}
}  // namespace
#endif

namespace {
#if !BTEC_NEON
inline uint64_t even_bits(uint64_t x) {
  x &= 0x5555555555555555ull;
  x = (x | (x >> 1)) & 0x3333333333333333ull;
  x = (x | (x >> 2)) & 0x0F0F0F0F0F0F0F0Full;
  x = (x | (x >> 4)) & 0x00FF00FF00FF00FFull;
  x = (x | (x >> 8)) & 0x0000FFFF0000FFFFull;
  return (x | (x >> 16)) & 0x00000000FFFFFFFFull;
}
#endif

void load_planes(const Single& s, const uint8_t* cell, uint64_t* vbuf) {
  uint64_t* dst = vbuf + 2 * kVecStride;
  if (s.planes == 1) {
    std::memcpy(dst, cell, 32);
  } else if (s.planes == 2) {
#if BTEC_NEON
    uint8_t* d0 = reinterpret_cast<uint8_t*>(dst);
    uint8_t* d1 = reinterpret_cast<uint8_t*>(dst + kVecStride);
    for (uint32_t h = 0; h < 2; ++h) {  // vld2q de-interleaves even/odd bytes, TBL de-interleaves bits
      const uint8x16x2_t x = vld2q_u8(cell + 32 * h);
      vst1q_u8(d0 + 16 * h, vsliq_n_u8(nib4(x.val[0], kEven), nib4(x.val[1], kEven), 4));
      vst1q_u8(d1 + 16 * h, vsliq_n_u8(nib4(x.val[0], kOdd), nib4(x.val[1], kOdd), 4));
    }
#else
    uint64_t w[8];
    std::memcpy(w, cell, 64);
    for (uint32_t j = 0; j < 4; ++j) {
      dst[j] = even_bits(w[2 * j]) | (even_bits(w[2 * j + 1]) << 32);
      dst[kVecStride + j] = even_bits(w[2 * j] >> 1) | (even_bits(w[2 * j + 1] >> 1) << 32);
    }
#endif
  } else {
    for (uint32_t c = 0; c < s.planes; ++c) {
      uint64_t* d = dst + size_t(c) * kVecStride;
      for (uint32_t w = 0; w < 4; ++w) {
        uint64_t acc = 0;
        for (uint32_t q = 0; q < 64; ++q) {
          const uint32_t bit = (64 * w + q) * s.planes + c;
          acc |= uint64_t((cell[bit >> 3] >> (bit & 7)) & 1) << q;
        }
        d[w] = acc;
      }
    }
  }
}

void unpack_scalar(const uint8_t* cell, uint32_t n, uint8_t* out) {
  uint32_t i = 0;
#if BTEC_NEON
  const uint8x16_t idx[4] = {{0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1},
                             {2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3},
                             {4, 4, 4, 4, 4, 4, 4, 4, 5, 5, 5, 5, 5, 5, 5, 5},
                             {6, 6, 6, 6, 6, 6, 6, 6, 7, 7, 7, 7, 7, 7, 7, 7}};
  for (; i + 64 <= n; i += 64) {
    const uint8x16_t bytes = vcombine_u8(vld1_u8(cell + i / 8), vdup_n_u8(0));
    for (uint32_t j = 0; j < 4; ++j)
      vst1q_u8(out + i + 16 * j, vshrq_n_u8(vtstq_u8(vqtbl1q_u8(bytes, idx[j]), kBitSel), 7));
  }
#endif
  for (; i < n; ++i) out[i] = (cell[i >> 3] >> (i & 7)) & 1;
}
}  // namespace

void single_scores(const Single& s, const uint8_t* cell, uint64_t* vbuf, uint8_t* sbuf, uint32_t* scores) {
  const uint32_t vm = s.vec_mask, sm = s.scal_mask;
  if (s.planes) load_planes(s, cell, vbuf);
  unpack_scalar(cell, s.scalar_inputs, sbuf + 1);
  for (const VecOp& op : s.vec) {
    const uint64_t* A = vbuf + size_t(op.a & vm) * kVecStride;
    const uint64_t* B = vbuf + size_t(op.b & vm) * kVecStride;
    const uint64_t* C = vbuf + size_t(op.c & vm) * kVecStride;
    uint64_t* D = vbuf + size_t(op.dst & vm) * kVecStride;
#if BTEC_NEON
    const Lut lut(op.lut);
    for (uint32_t h = 0; h < 2; ++h)
      vst1q_u64(D + 2 * h, lut.eval(shifted(A, op.sa, h), shifted(B, op.sb, h), shifted(C, op.sc, h)));
#else
    for (uint32_t w = 0; w < 4; ++w) {
      auto sh = [w](const uint64_t* v, uint32_t s) {
        const uint64_t* p = v + w + (s >> 6);
        const uint32_t r = s & 63;
        return (p[0] >> r) | ((p[1] << (63 - r)) << 1);
      };
      const uint64_t a = sh(A, op.sa), b = sh(B, op.sb), c = sh(C, op.sc);
      uint64_t r = 0;
      for (uint32_t i = 0; i < 8; ++i) {
        const uint64_t m = ((i & 1) ? a : ~a) & ((i & 2) ? b : ~b) & ((i & 4) ? c : ~c);
        r |= m & (0 - uint64_t((op.lut >> i) & 1));
      }
      D[w] = r;
    }
#endif
  }
  for (const PoolOp& op : s.pool) {
    const uint64_t* v = vbuf + size_t(op.vec & vm) * kVecStride;
#if BTEC_NEON
    const uint64x2_t o = vorrq_u64(vandq_u64(vld1q_u64(v), vld1q_u64(op.mask)),
                                   vandq_u64(vld1q_u64(v + 2), vld1q_u64(op.mask + 2)));
    uint64_t t;  // integer UMOV (clang would otherwise pick the bit-identical FMOV x, d)
    asm("umov %x0, %1.d[0]" : "=r"(t) : "w"(vorr_u64(vget_low_u64(o), vget_high_u64(o))));
#else
    const uint64_t t = (v[0] & op.mask[0]) | (v[1] & op.mask[1]) | (v[2] & op.mask[2]) | (v[3] & op.mask[3]);
#endif
    sbuf[op.dst & sm] = uint8_t(t != 0);
  }
  if (s.scal2) {  // plan-level choice: every third operand is the constant slot
    for (const GateOp& g : s.scal) {
      const uint32_t idx = sbuf[g.a & sm] | (sbuf[g.b & sm] << 1);
      sbuf[g.dl & sm] = uint8_t((g.dl >> (24 + idx)) & 1);
    }
  } else {
    for (const GateOp& g : s.scal) {
      const uint32_t idx = sbuf[g.a & sm] | (sbuf[g.b & sm] << 1) | (sbuf[g.c & sm] << 2);
      sbuf[g.dl & sm] = uint8_t((g.dl >> (24 + idx)) & 1);
    }
  }
  // Class votes are contiguous 0/1 bytes (zero padded to 16): score = byte sum + constant bias.
  for (uint32_t c = 0; c < s.classes; ++c) {
    const uint8_t* v = sbuf + ((s.out_base + c * s.out_stride) & sm);
    uint32_t acc = s.out_bias[c];
#if BTEC_NEON
    for (uint32_t i = 0; i < s.out_stride;) {
      uint8x16_t a8 = vdupq_n_u8(0);
      const uint32_t end = i + 16 * 255 < s.out_stride ? i + 16 * 255 : s.out_stride;
      for (; i < end; i += 16) a8 = vaddq_u8(a8, vld1q_u8(v + i));
      uint32_t t;  // UADDLV + integer UMOV (clang would otherwise move the sum out with FMOV w, s)
      asm("uaddlv %h1, %1.16b\n\tumov %w0, %1.h[0]" : "=r"(t), "+w"(a8));
      acc += t;
    }
#else
    for (uint32_t i = 0; i < s.out_stride; ++i) acc += v[i];
#endif
    scores[c] = acc;
  }
}

uint32_t single_predict(const Single& s, const uint8_t* cell, uint64_t* vbuf, uint8_t* sbuf) {
  uint32_t sc[kMaxClasses];
  single_scores(s, cell, vbuf, sbuf, sc);
  uint32_t best = sc[0], arg = 0;
  for (uint32_t c = 1; c < s.classes; ++c) {
    const bool gt = sc[c] > best;  // strict: ties keep the lowest class (lowered to CSEL)
    best = gt ? sc[c] : best;
    arg = gt ? c : arg;
  }
  return arg;
}

// LSB-first 64x64 bit transpose: out[i] bit j = in[j] bit i.
void transpose64(uint64_t a[64]) {
  uint64_t m = 0x00000000FFFFFFFFull;
  for (uint32_t j = 32; j != 0; j >>= 1, m ^= m << j) {
    for (uint32_t k = 0; k < 64; k = ((k | j) + 1) & ~j) {
      const uint64_t t = ((a[k] >> j) ^ a[k | j]) & m;
      a[k] ^= t << j;
      a[k | j] ^= t;
    }
  }
}

void net_block(const Net& n, const uint8_t* cells, uint32_t rows, uint32_t row_bytes, uint64_t* slots,
               uint8_t* preds) {
  const uint32_t mask = n.slot_mask, chunks = (n.input_bits + 63) / 64;
  for (uint32_t w = 0; w < kLanes; ++w) slots[w] = 0;
  alignas(64) uint64_t t[64];
  for (uint32_t g = 0; g < kLanes; ++g) {
    for (uint32_t k = 0; k < chunks; ++k) {
      for (uint32_t j = 0; j < 64; ++j) {
        const uint32_t r = g * 64 + j;
        uint64_t w = 0;
        if (r < rows) std::memcpy(&w, cells + size_t(r) * row_bytes + 8 * k, 8);
        t[j] = w;
      }
      transpose64(t);
      for (uint32_t j = 0; j < 64; ++j) slots[size_t((1 + 64 * k + j) & mask) * kLanes + g] = t[j];
    }
  }
  for (const GateOp& op : n.ops) {
    const uint64_t* A = slots + size_t(op.a & mask) * kLanes;
    const uint64_t* B = slots + size_t(op.b & mask) * kLanes;
    const uint64_t* C = slots + size_t(op.c & mask) * kLanes;
    uint64_t* D = slots + size_t(op.dl & mask) * kLanes;
#if BTEC_NEON
    const Lut lut(op.dl >> 24);
    uint64x2_t r[kLanes / 2];
    for (uint32_t h = 0; h < kLanes / 2; ++h)
      r[h] = lut.eval(vld1q_u64(A + 2 * h), vld1q_u64(B + 2 * h), vld1q_u64(C + 2 * h));
    for (uint32_t h = 0; h < kLanes / 2; ++h) vst1q_u64(D + 2 * h, r[h]);
#else
    uint64_t r[kLanes];
    for (uint32_t w = 0; w < kLanes; ++w) {
      const uint64_t a = A[w], b = B[w], c = C[w];
      uint64_t acc = 0;
      for (uint32_t i = 0; i < 8; ++i) {
        const uint64_t m = ((i & 1) ? a : ~a) & ((i & 2) ? b : ~b) & ((i & 4) ? c : ~c);
        acc |= m & (0 - uint64_t((op.dl >> (24 + i)) & 1));
      }
      r[w] = acc;
    }
    for (uint32_t w = 0; w < kLanes; ++w) D[w] = r[w];
#endif
  }
  for (uint32_t r = 0; r < rows; ++r) {
    uint32_t p = 0;
    for (uint32_t k = 0; k < n.pred_bits; ++k) {
      const uint32_t lit = n.pred[k];
      const uint64_t w = slots[size_t((lit >> 1) & mask) * kLanes + (r >> 6)] ^ (0 - uint64_t(lit & 1));
      p |= uint32_t((w >> (r & 63)) & 1) << k;
    }
    preds[r] = uint8_t(p);
  }
}

void net_block_counts(const Net& n, const uint64_t* slots, uint32_t rows, uint32_t* scores) {
  const uint32_t mask = n.slot_mask;
  for (uint32_t r = 0; r < rows; ++r)
    for (uint32_t c = 0; c < n.classes; ++c) {
      uint32_t v = 0;
      for (uint32_t k = 0; k < n.count_bits; ++k) {
        const uint32_t lit = n.counts[size_t(c) * n.count_bits + k];
        const uint64_t w = slots[size_t((lit >> 1) & mask) * kLanes + (r >> 6)] ^ (0 - uint64_t(lit & 1));
        v |= uint32_t((w >> (r & 63)) & 1) << k;
      }
      scores[size_t(r) * n.classes + c] = v;
    }
}

}  // namespace btec2
