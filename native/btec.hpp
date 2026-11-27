#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace btec {
using std::size_t;
using Cell = std::array<uint32_t, 8>;
using Tape = std::array<Cell, 16>;
static_assert(sizeof(Tape) == 512);

struct Frame {
    uint8_t lut, a, b, c, route, dst;
    uint16_t signature;
    uint32_t mask;
    uint32_t leaves[8];
};

inline Frame decode(uint64_t u) {
    Frame f{};
    f.lut = u >> 56;
    f.a = (u >> 52) & 15;
    f.b = (u >> 48) & 15;
    f.c = (u >> 44) & 15;
    f.route = (u >> 36) & 255;
    f.dst = (u >> 32) & 15;
    f.mask = (u >> 16) & 65535;
    f.mask |= f.mask << 16;
    f.signature = u & 65535;
    for (unsigned i = 0; i < 8; ++i) f.leaves[i] = 0u - ((f.lut >> i) & 1u);
    return f;
}

inline uint32_t mux(uint32_t s, uint32_t t, uint32_t f) {
    return f ^ (s & (t ^ f));
}

template<typename Gate>
inline Cell map(const Cell &a, const Cell &b, const Cell &c, Gate op) {
    Cell value;
    for (unsigned i = 0; i < 8; ++i) value[i] = op(a[i], b[i], c[i]);
    return value;
}

inline Cell evaluate(const Frame &f, const Cell &a, const Cell &b, const Cell &c) {
    switch (f.lut) {
        case 0x96: return map(a,b,c, [](auto x, auto y, auto z){ return x ^ y ^ z; });
        case 0xe8: return map(a,b,c, [](auto x, auto y, auto z){ return (x & y) | ((x ^ y) & z); });
        case 0xca: return map(a,b,c, mux);
        case 0x78: return map(a,b,c, [](auto x, auto y, auto z){ return x ^ (y & z); });
        case 0x3c: return map(a,b,c, [](auto x, auto y, auto){ return x ^ y; });
        case 0xc3: return map(a,b,c, [](auto x, auto y, auto){ return ~(x ^ y); });
        default:
            return map(a,b,c, [&](auto x, auto y, auto z) {
                const auto &m = f.leaves;
                return mux(x, mux(y, mux(z,m[7],m[6]), mux(z,m[5],m[4])),
                              mux(y, mux(z,m[3],m[2]), mux(z,m[1],m[0])));
            });
    }
}

inline void step(Tape &t, const Frame &f) {
    const Cell v = evaluate(f, t[f.a], t[f.b], t[f.c]);
    auto &dst = t[f.dst];
    if (!f.route && f.mask == UINT32_MAX) {
        dst = v;
        return;
    }
    unsigned whole = f.route / 32, bits = f.route % 32;
    for (unsigned i = 0; i < 8; ++i) {
        unsigned j = (i - whole) & 7;
        uint32_t r = v[j];
        if (bits) r = (r << bits) | (v[(j - 1) & 7] >> (32 - bits));
        dst[i] = mux(f.mask, r, dst[i]);
    }
}

// Exact-match fusion only: even a changed mask or route must go through the VM.
inline bool is_q8_program(const std::vector<uint64_t> &raw) {
    if (raw.empty() || raw.size() % 4 || raw.size() > 48) return false;
    for (size_t i = 0; i < raw.size(); i += 4) {
        uint64_t t = 4+i/4;
        if (raw[i] != (0x78210002ffff0000ULL | (t<<44)) ||
            raw[i+1] != 0x3c200002ffff0000ULL ||
            raw[i+2] != (0xc3000000ffff0000ULL | (t<<48) | (t<<44)) ||
            raw[i+3] != (0x3c100001ffff0000ULL | (t<<48) | (t<<44))) return false;
    }
    return true;
}

inline void q8_fused(Tape &t, size_t length) {
    Cell x=t[0], y=t[1], sign=t[2];
    for (size_t j = 0; j < length; ++j) {
        const auto &token=t[4+j];
        for (size_t k = 0; k < x.size(); ++k) {
            sign[k] ^= x[k] ^ (y[k] & token[k]);
            x[k] ^= ~token[k];
            y[k] ^= token[k];
        }
    }
    t[0]=x; t[1]=y; t[2]=sign;
}

#ifdef BTEC_METAL
double metal_once(const std::vector<uint64_t> &program, std::vector<Tape> &tapes);
#endif
}
