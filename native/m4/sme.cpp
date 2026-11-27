#include <arm_sme.h>
#include <cstddef>
#include <cstdint>

// db: [16-row tile, 128 words, 16 rows]; queries remain row-major.
// The 512-bit streaming layout is an explicit contract, not an SVE assumption.
extern "C" __arm_new("za") __arm_locally_streaming
int m4_sme(const uint32_t *db, size_t rows, const uint32_t *q, size_t count, uint32_t *out) {
    if (svcntw() != 16) return 1;
    const svbool_t all = svptrue_b32();
    for (size_t first = 0; first < count; first += 16) {
        const unsigned n = count-first < 16 ? count-first : 16;
        alignas(64) uint32_t query[128][16]{};
        for (unsigned j = 0; j < n; ++j) {
            out[2*(first+j)+1] = 4097;
            for (unsigned w = 0; w < 128; ++w) query[w][j] = q[(first+j)*128+w];
        }
        for (size_t base = 0; base < rows; base += 16) {
            svzero_za();
            for (unsigned w = 0; w < 128; ++w)
                svbmopa_za32_u32_m(0, all, all, svld1_u32(all, query[w]),
                                    svld1_u32(all, db+base*128+w*16));
            const unsigned valid = rows-base < 16 ? rows-base : 16;
            svbool_t active = svwhilelt_b32_u32(0, valid);
            for (unsigned j = 0; j < n; ++j) {
                auto matches = svread_hor_za32_u32_m(svdup_u32(0), all, 0, j);
                uint32_t best = svmaxv_u32(active, matches);
                uint32_t *pair = out+2*(first+j);
                if (4096-best < pair[1]) {
                    auto tied = svcmpeq_n_u32(active, matches, best);
                    pair[0] = base + svminv_u32(tied, svindex_u32(0,1));
                    pair[1] = 4096-best;
                }
            }
        }
    }
    return 0;
}

extern "C" __arm_new("zt0") __arm_locally_streaming
void m4_luti4(const uint8_t *table, const uint8_t *packed, size_t labels, uint8_t *out) {
    svldr_zt(0, table);
    const size_t width = svcntb();
    for (size_t i = 0; i < labels; i += width) {
        size_t left = labels-i;
        auto indices = svld1_u8(svwhilelt_b8_u64(0, left<width ? (left+1)/2 : width/2),
                                packed+i/2);
        svst1_u8(svwhilelt_b8_u64(0,left), out+i, svluti4_lane_zt_u8(0,indices,0));
    }
}
