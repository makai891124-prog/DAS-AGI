#include <arm_neon.h>
#include <cstddef>
#include <cstdint>
#include <sys/sysctl.h>

namespace {
bool flag(const char *name) {
    int value = 0;
    size_t size = sizeof(value);
    return sysctlbyname(name, &value, &size, nullptr, 0) == 0 && value == 1;
}

uint32_t distance(const uint8_t *a, const uint8_t *b) {
    uint16x8_t total = vdupq_n_u16(0);
    for (unsigned i = 0; i < 512; i += 64) {
        uint8x16_t sum = vdupq_n_u8(0);
        for (unsigned j = 0; j < 64; j += 16)
            sum = vaddq_u8(sum, vcntq_u8(veorq_u8(vld1q_u8(a+i+j), vld1q_u8(b+i+j))));
        total = vpadalq_u8(total, sum);
    }
    return vaddvq_u16(total);
}
}

extern "C" bool m4_has_bmopa() {
    return flag("hw.optional.arm.FEAT_SME2") && flag("hw.optional.arm.SME_BI32I32");
}

// Host validates buffer shapes. Output pairs are (first row ID, Hamming distance).
extern "C" void m4_neon(const uint8_t *db, size_t rows, const uint8_t *q, size_t count,
                        uint32_t *out) {
    for (size_t j = 0; j < count; ++j) {
        uint32_t best = 4097, id = 0;
        for (size_t i = 0; i < rows; ++i) {
            uint32_t d = distance(db+i*512, q+j*512);
            if (d < best) { best = d; id = static_cast<uint32_t>(i); }
        }
        out[2*j] = id;
        out[2*j+1] = best;
    }
}
