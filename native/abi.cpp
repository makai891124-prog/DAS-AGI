#include "btec.hpp"
#include <cstring>
#include <new>

// Trusted host buffers; descriptors contain only bounded slot indices, never addresses.
extern "C" int btec_once_v1(const char *code, size_t bytes, const char *input,
                            char *output, size_t size, int fused) noexcept {
    using namespace btec;
    const uint16_t one=1;
    if (*reinterpret_cast<const unsigned char*>(&one)!=1) return 1;
    if (!code || !input || !output || !bytes || bytes%8 || bytes>32768 ||
        !size || size%sizeof(Tape) || size>16384*sizeof(Tape)) return 2;
    if (uint64_t(bytes/8)*(size/sizeof(Tape)) > 32000000) return 3;
    try {
        std::vector<uint64_t> raw(bytes/8);
        std::memcpy(raw.data(),code,bytes);
        if (fused && !is_q8_program(raw)) return 4;
        std::vector<Frame> program;
        if (!fused) {
            program.reserve(raw.size());
            for (auto u : raw) program.push_back(decode(u));
        }
        for (size_t pos=0; pos<size; pos+=sizeof(Tape)) {
            Tape t;
            std::memcpy(&t,input+pos,sizeof t);
            if (fused) q8_fused(t,raw.size()/4);
            else for (const auto &f : program) step(t,f);
            std::memcpy(output+pos,&t,sizeof t);
        }
    } catch (const std::bad_alloc &) { return 5; }
    return 0;
}
