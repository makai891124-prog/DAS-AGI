#include "btec.hpp"
#include <algorithm>
#include <charconv>
#include <chrono>
#include <cstring>
#include <fstream>
#include <future>
#include <iostream>
#include <stdexcept>
#include <string>

using namespace btec;

namespace {
std::vector<char> read_bytes(std::istream &in, size_t limit) {
    std::vector<char> bytes;
    char buf[8192];
    while (in.read(buf, sizeof buf) || in.gcount()) {
        size_t n = static_cast<size_t>(in.gcount());
        if (n > limit - bytes.size()) throw std::runtime_error("input exceeds size limit");
        bytes.insert(bytes.end(), buf, buf+n);
    }
    if (!in.eof() || in.bad()) throw std::runtime_error("input read failed");
    return bytes;
}

unsigned positive(const std::string &text, unsigned max) {
    unsigned n = 0;
    auto end = text.data() + text.size();
    auto r = std::from_chars(text.data(), end, n);
    if (r.ec != std::errc{} || r.ptr != end || n == 0 || n > max)
        throw std::runtime_error("positive integer out of range: " + text);
    return n;
}

struct Counts { uint64_t rounds=0, fixed=0, resonant=0, limit=0; };

Counts run(const std::vector<Frame> &program, Tape *begin, Tape *end,
           unsigned rounds, bool fixed, bool resonance, bool once) {
    Counts counts;
    for (auto *t = begin; t != end; ++t) {
        for (unsigned n = 1; n <= rounds; ++n) {
            Tape previous;
            if (fixed) previous = *t;
            for (const auto &f : program) step(*t, f);
            ++counts.rounds;
            if (once) break;
            if (fixed && previous == *t) { ++counts.fixed; break; }
            const auto &last = program.back();
            if (resonance && ((*t)[last.dst][0] & 65535u) == last.signature) {
                ++counts.resonant; break;
            }
            if (n == rounds) ++counts.limit;
        }
    }
    return counts;
}
}

int main(int argc, char **argv) {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);
    if (argc != 5) {
        std::cerr << "usage: btec PROGRAM.btec once|fixed|resonance|both MAX_ROUNDS THREADS|metal|q8 < tapes.bin > result.bin\n";
        return 2;
    }
    try {
        uint16_t one = 1;
        if (*reinterpret_cast<const unsigned char*>(&one) != 1)
            throw std::runtime_error("this build requires a little-endian host");
        std::string policy = argv[2], backend = argv[4];
        bool once = policy == "once", fixed = policy == "fixed" || policy == "both";
        bool resonance = policy == "resonance" || policy == "both";
        if (!once && !fixed && !resonance) throw std::runtime_error("unknown stop policy");
        unsigned rounds = positive(argv[3], 65536);
        if (once && rounds != 1) throw std::runtime_error("once requires MAX_ROUNDS=1");
        bool metal = backend == "metal", fused = backend == "q8";
        if ((metal || fused) && !once) throw std::runtime_error("selected backend supports only once");
#ifndef BTEC_METAL
        if (metal) throw std::runtime_error("metal backend not compiled");
#endif
        unsigned threads = metal || fused ? 1 : positive(backend, 16);
        std::ifstream file(argv[1], std::ios::binary);
        if (!file) throw std::runtime_error("cannot open program");
        auto code = read_bytes(file, 8 * 4096);
        if (code.empty() || code.size() % 8) throw std::runtime_error("expected 1..4096 complete 8-byte frames");
        std::vector<uint64_t> raw(code.size()/8);
        std::memcpy(raw.data(), code.data(), code.size());
        if (fused && !is_q8_program(raw)) throw std::runtime_error("not an exact Q8 program");
        std::vector<Frame> program;
        for (auto u : raw) program.push_back(decode(u));
        auto input = read_bytes(std::cin, 16384 * sizeof(Tape));
        if (input.empty() || input.size() % sizeof(Tape)) throw std::runtime_error("expected complete 512-byte tapes");
        std::vector<Tape> tapes(input.size()/sizeof(Tape));
        std::memcpy(tapes.data(), input.data(), input.size());
        if (uint64_t(tapes.size()) * rounds * program.size() > 32000000)
            throw std::runtime_error("work budget exceeds 32 million tape-frames");
        threads = std::min<unsigned>(threads, tapes.size());
        Counts total;
        auto start = std::chrono::steady_clock::now();
        double gpu_ms = 0;
        if (metal) {
#ifdef BTEC_METAL
            gpu_ms = metal_once(raw, tapes);
            total.rounds = tapes.size();
#endif
        } else if (fused) {
            for (auto &t : tapes) q8_fused(t, raw.size()/4);
            total.rounds = tapes.size();
        } else {
            auto worker = [&](unsigned i) {
                return run(program, tapes.data()+i*tapes.size()/threads,
                           tapes.data()+(i+1)*tapes.size()/threads, rounds, fixed, resonance, once);
            };
            std::vector<std::future<Counts>> jobs;
            for (unsigned i = 1; i < threads; ++i)
                jobs.emplace_back(std::async(std::launch::async, worker, i));
            total = worker(0);
            for (auto &job : jobs) {
                auto c = job.get();
                total.rounds += c.rounds; total.fixed += c.fixed;
                total.resonant += c.resonant; total.limit += c.limit;
            }
        }
        double ms = std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
        std::cout.write(reinterpret_cast<const char*>(tapes.data()), input.size()).flush();
        if (!std::cout) throw std::runtime_error("output write failed");
        std::cerr << "{\"tapes\":" << tapes.size() << ",\"frames\":" << program.size()
                  << ",\"rounds\":" << total.rounds << ",\"fixed\":" << total.fixed
                  << ",\"resonant\":" << total.resonant << ",\"limit\":" << total.limit
                  << ",\"dispatch_ms\":" << ms << ",\"gpu_ms\":" << gpu_ms << "}\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << "btec: " << e.what() << '\n'; return 1;
    }
}
