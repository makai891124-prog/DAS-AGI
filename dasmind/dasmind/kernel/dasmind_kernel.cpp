// SPDX-License-Identifier: MIT
// DASMind ternary inference kernel for Apple Silicon (NEON SDOT + I8MM SMMLA).
//
// Runs Qwen3-architecture models whose linear layers (and tied embedding) are
// stored as PQ2_0 ternary blocks: 128 weights share one fp16 scale, each weight
// is a 2-bit code q in {0,1,2} meaning (q-1)*scale.
//
// Weights are repacked once at load time into "quad tiles": 4 output rows x 128
// inputs = 128 code bytes + 4 fp16 scales.  Codes are bit-plane interleaved so a
// single shift+mask yields an int8x16 holding 8 consecutive weights of two rows,
// which is exactly the operand shape of SDOT (with a duplicated activation
// chunk) and of SMMLA (with a pair of tokens).  The -1 offset is removed with
// dot(q-1, a) = dot(q, a) - sum(a), so the inner loop is pure integer work and
// float math happens once per 128-weight block.
#include <arm_neon.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#if defined(__APPLE__)
#include <sys/sysctl.h>
#endif
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include <fcntl.h>
#include <pthread.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#if defined(__APPLE__)
#include <pthread/qos.h>
#endif

#define DM_API extern "C" __attribute__((visibility("default")))

namespace {

constexpr int QK = 128;                 // weights per block
constexpr int TILE_CODE_BYTES = 128;    // 4 rows x 128 weights x 2 bits
constexpr uint32_t GGML_F32 = 0, GGML_PQ2_0 = 142;

inline void cpu_relax() { __asm__ __volatile__("yield"); }

void* aligned_alloc_bytes(size_t n) {
    void* p = nullptr;
    if (posix_memalign(&p, 128, n ? n : 128) != 0) return nullptr;
    return p;
}

// ---------------------------------------------------------------- thread pool
using TaskFn = void (*)(void* arg, int task, int tid);

// Performance cores + 2.  Using every core (incl. all efficiency cores) makes
// each matmul wait for the slowest straggler and measured 2-3x slower on M4.
int default_threads() {
    int hw = (int)std::thread::hardware_concurrency();
#if defined(__APPLE__)
    int perf = 0;
    size_t len = sizeof(perf);
    if (sysctlbyname("hw.perflevel0.physicalcpu", &perf, &len, nullptr, 0) == 0 && perf > 0)
        return std::min(hw, perf + 2);
#endif
    return std::max(1, std::min(hw, 8));
}

class Pool {
public:
    explicit Pool(int n) : n_(n < 1 ? 1 : n) {
        for (int i = 1; i < n_; ++i) th_.emplace_back([this, i] { loop(i); });
    }
    ~Pool() {
        stop_.store(true);
        {
            std::lock_guard<std::mutex> g(m_);
            gen_.fetch_add(1);
        }
        cv_.notify_all();
        for (auto& t : th_) t.join();
    }
    int size() const { return n_; }
    void run(int ntasks, TaskFn fn, void* arg) {
        if (ntasks <= 0) return;
        if (n_ == 1 || ntasks == 1) {
            for (int i = 0; i < ntasks; ++i) fn(arg, i, 0);
            return;
        }
        fn_ = fn;
        arg_ = arg;
        ntasks_ = ntasks;
        next_.store(0, std::memory_order_relaxed);
        pending_.store(n_ - 1, std::memory_order_relaxed);
        gen_.fetch_add(1, std::memory_order_seq_cst);
        if (sleeping_.load(std::memory_order_seq_cst) > 0) {
            std::lock_guard<std::mutex> g(m_);
            cv_.notify_all();
        }
        work(0);
        while (pending_.load(std::memory_order_acquire) != 0) cpu_relax();
    }

private:
    void work(int tid) {
        int t;
        while ((t = next_.fetch_add(1, std::memory_order_relaxed)) < ntasks_) fn_(arg_, t, tid);
    }
    void loop(int tid) {
#if defined(__APPLE__)
        pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#endif
        uint64_t seen = 0;
        for (;;) {
            uint64_t g;
            int spins = 0;
            auto t0 = std::chrono::steady_clock::now();
            while ((g = gen_.load(std::memory_order_acquire)) == seen) {
                cpu_relax();
                if (++spins == 512) {
                    spins = 0;
                    if (std::chrono::steady_clock::now() - t0 > std::chrono::milliseconds(3)) {
                        std::unique_lock<std::mutex> lk(m_);
                        sleeping_.fetch_add(1, std::memory_order_seq_cst);
                        cv_.wait(lk, [&] { return gen_.load(std::memory_order_seq_cst) != seen; });
                        sleeping_.fetch_sub(1, std::memory_order_seq_cst);
                        t0 = std::chrono::steady_clock::now();
                    }
                }
            }
            seen = g;
            if (stop_.load()) return;
            work(tid);
            pending_.fetch_sub(1, std::memory_order_acq_rel);
        }
    }
    int n_;
    std::vector<std::thread> th_;
    // Separate 128-byte lines: workers poll gen_, claim via next_, report via pending_.
    alignas(128) std::atomic<uint64_t> gen_{0};
    std::atomic<int> sleeping_{0};
    alignas(128) std::atomic<int> next_{0};
    alignas(128) std::atomic<int> pending_{0};
    alignas(128) std::atomic<bool> stop_{false};
    std::mutex m_;
    std::condition_variable cv_;
    TaskFn fn_ = nullptr;
    void* arg_ = nullptr;
    int ntasks_ = 0;
};

template <class F>
struct Closure {
    F f;
    static void call(void* a, int t, int tid) { static_cast<Closure*>(a)->f(t, tid); }
};
template <class F>
void parallel_for(Pool& p, int ntasks, F&& f) {
    Closure<std::decay_t<F>> c{std::forward<F>(f)};
    p.run(ntasks, &Closure<std::decay_t<F>>::call, &c);
}

// ---------------------------------------------------------------- GGUF
struct GTensor {
    std::string name;
    int nd = 0;
    int64_t ne[4] = {1, 1, 1, 1};
    uint32_t type = 0;
    uint64_t off = 0;
};

struct GGUF {
    int fd = -1;
    size_t size = 0;
    const uint8_t* base = nullptr;
    size_t pos = 0;
    size_t data_off = 0;
    std::unordered_map<std::string, GTensor> tensors;
    std::unordered_map<std::string, double> num;
    std::unordered_map<std::string, std::string> str;
    std::unordered_map<std::string, uint64_t> arr_len;

    ~GGUF() {
        if (base) munmap((void*)base, size);
        if (fd >= 0) close(fd);
    }
    bool need(size_t n) const { return pos + n <= size; }
    template <class T>
    T rd() {
        T v;
        if (!need(sizeof(T))) throw std::runtime_error("truncated GGUF");
        std::memcpy(&v, base + pos, sizeof(T));
        pos += sizeof(T);
        return v;
    }
    std::string rstr() {
        uint64_t n = rd<uint64_t>();
        if (!need(n)) throw std::runtime_error("truncated GGUF string");
        std::string s((const char*)base + pos, n);
        pos += n;
        return s;
    }
    double rscalar(uint32_t t) {
        switch (t) {
            case 0: return rd<uint8_t>();
            case 1: return rd<int8_t>();
            case 2: return rd<uint16_t>();
            case 3: return rd<int16_t>();
            case 4: return rd<uint32_t>();
            case 5: return rd<int32_t>();
            case 6: return rd<float>();
            case 7: return rd<uint8_t>();
            case 10: return (double)rd<uint64_t>();
            case 11: return (double)rd<int64_t>();
            case 12: return rd<double>();
        }
        throw std::runtime_error("bad GGUF scalar type");
    }
    void skip_value(uint32_t t) {
        if (t == 8) {
            rstr();
        } else if (t == 9) {
            uint32_t it = rd<uint32_t>();
            uint64_t n = rd<uint64_t>();
            for (uint64_t i = 0; i < n; ++i) skip_value(it);
        } else {
            rscalar(t);
        }
    }
    void open_file(const char* path) {
        fd = ::open(path, O_RDONLY);
        if (fd < 0) throw std::runtime_error(std::string("cannot open ") + path);
        struct stat st;
        fstat(fd, &st);
        size = (size_t)st.st_size;
        void* p = mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
        if (p == MAP_FAILED) throw std::runtime_error("mmap failed");
        base = (const uint8_t*)p;
        if (size < 24 || std::memcmp(base, "GGUF", 4) != 0) throw std::runtime_error("not a GGUF file");
        pos = 4;
        uint32_t ver = rd<uint32_t>();
        if (ver < 2) throw std::runtime_error("unsupported GGUF version");
        uint64_t nt = rd<uint64_t>(), nkv = rd<uint64_t>();
        for (uint64_t i = 0; i < nkv; ++i) {
            std::string k = rstr();
            uint32_t t = rd<uint32_t>();
            if (t == 8) {
                str[k] = rstr();
            } else if (t == 9) {
                uint32_t it = rd<uint32_t>();
                uint64_t n = rd<uint64_t>();
                arr_len[k] = n;
                for (uint64_t j = 0; j < n; ++j) skip_value(it);
            } else {
                num[k] = rscalar(t);
            }
        }
        for (uint64_t i = 0; i < nt; ++i) {
            GTensor g;
            g.name = rstr();
            g.nd = (int)rd<uint32_t>();
            if (g.nd > 4) throw std::runtime_error("tensor rank > 4");
            for (int d = 0; d < g.nd; ++d) g.ne[d] = (int64_t)rd<uint64_t>();
            g.type = rd<uint32_t>();
            g.off = rd<uint64_t>();
            tensors[g.name] = g;
        }
        size_t align = num.count("general.alignment") ? (size_t)num["general.alignment"] : 32;
        data_off = (pos + align - 1) / align * align;
    }
    const GTensor& t(const std::string& n) const {
        auto it = tensors.find(n);
        if (it == tensors.end()) throw std::runtime_error("missing tensor " + n);
        return it->second;
    }
    const uint8_t* data(const GTensor& g) const { return base + data_off + g.off; }
    double getn(const std::string& k) const {
        auto it = num.find(k);
        if (it == num.end()) throw std::runtime_error("missing metadata " + k);
        return it->second;
    }
};

// ---------------------------------------------------------------- ternary matrix
struct TMat {
    int rows = 0, cols = 0, nq = 0, nb = 0;
    uint8_t* codes = nullptr;  // [nq][nb][128]
    __fp16* sc = nullptr;      // [nq][nb][4]
    void free_all() {
        std::free(codes);
        std::free(sc);
        codes = nullptr;
        sc = nullptr;
    }
    size_t bytes() const { return (size_t)nq * nb * (TILE_CODE_BYTES + 8); }
};

// Byte/shift position of weight (row r in tile, element e in block).
inline void tile_pos(int r, int e, int& byte, int& shift) {
    int pair = r >> 1, rr = r & 1, c = e >> 3, w = e & 7, j = c >> 2, k = c & 3;
    byte = pair * 64 + j * 16 + rr * 8 + w;
    shift = 2 * k;
}

void repack(Pool& pool, const GGUF& g, const std::vector<std::string>& names, TMat& m) {
    int cols = -1, rows = 0;
    for (auto& n : names) {
        const GTensor& t = g.t(n);
        if (t.type != GGML_PQ2_0)
            throw std::runtime_error(n + ": unsupported tensor type " + std::to_string(t.type) +
                                     " (DASMind needs PQ2_0 ternary GGUF)");
        if (cols < 0) cols = (int)t.ne[0];
        if (t.ne[0] != cols) throw std::runtime_error("column mismatch while fusing " + n);
        if (t.ne[1] % 4 && names.size() > 1) throw std::runtime_error("fused rows must be multiples of 4");
        rows += (int)t.ne[1];
    }
    if (cols % QK) throw std::runtime_error("cols not multiple of 128");
    m.rows = rows;
    m.cols = cols;
    m.nb = cols / QK;
    m.nq = (rows + 3) / 4;
    size_t ntile = (size_t)m.nq * m.nb;
    m.codes = (uint8_t*)aligned_alloc_bytes(ntile * TILE_CODE_BYTES);
    m.sc = (__fp16*)aligned_alloc_bytes(ntile * 4 * sizeof(__fp16));
    if (!m.codes || !m.sc) throw std::runtime_error("out of memory");
    // padded rows: code 1 (=0 weight) and zero scale
    std::memset(m.codes, 0x55, ntile * TILE_CODE_BYTES);
    std::memset(m.sc, 0, ntile * 4 * sizeof(__fp16));
    std::vector<const uint8_t*> src;
    std::vector<int> start;
    int acc = 0;
    for (auto& n : names) {
        src.push_back(g.data(g.t(n)));
        start.push_back(acc);
        acc += (int)g.t(n).ne[1];
    }
    const size_t row_bytes = (size_t)m.nb * 34;
    parallel_for(pool, m.nq, [&](int q, int) {
        uint8_t* dst = m.codes + (size_t)q * m.nb * TILE_CODE_BYTES;
        __fp16* dsc = m.sc + (size_t)q * m.nb * 4;
        for (int r = 0; r < 4; ++r) {
            int row = q * 4 + r;
            if (row >= rows) break;
            int s = 0;
            while (s + 1 < (int)start.size() && row >= start[s + 1]) ++s;
            const uint8_t* srow = src[s] + (size_t)(row - start[s]) * row_bytes;
            for (int b = 0; b < m.nb; ++b) {
                const uint8_t* blk = srow + (size_t)b * 34;
                __fp16 d;
                std::memcpy(&d, blk, 2);
                dsc[b * 4 + r] = d;
                uint8_t* t = dst + (size_t)b * TILE_CODE_BYTES;
                for (int e = 0; e < QK; ++e) {
                    int qv = (blk[2 + e / 4] >> (2 * (e % 4))) & 3;
                    int byte, sh;
                    tile_pos(r, e, byte, sh);
                    t[byte] = (uint8_t)((t[byte] & ~(3 << sh)) | (qv << sh));
                }
            }
        }
    });
}

// Dequantize one row (embedding lookup).
void tmat_row(const TMat& m, int row, float* out) {
    int q = row >> 2, r = row & 3;
    for (int b = 0; b < m.nb; ++b) {
        const uint8_t* t = m.codes + ((size_t)q * m.nb + b) * TILE_CODE_BYTES;
        float d = (float)m.sc[((size_t)q * m.nb + b) * 4 + r];
        for (int e = 0; e < QK; ++e) {
            int byte, sh;
            tile_pos(r, e, byte, sh);
            out[b * QK + e] = (float)(((t[byte] >> sh) & 3) - 1) * d;
        }
    }
}

// ---------------------------------------------------------------- activations
// Quantized activations in token-pair layout: for pair p and block b, 256 bytes
// = 16 chunks x [8 int8 of token 2p | 8 int8 of token 2p+1].  For a single
// token the "pair" is the token duplicated, which is what SDOT needs.
struct QAct {
    int n = 0, np = 0, nb = 0;
    int8_t* q = nullptr;      // [np][nb][256]
    float* d = nullptr;       // [n][nb]
    int32_t* s = nullptr;     // [n][nb]
    float* d4 = nullptr;      // [np][nb][4]
    int32_t* s4 = nullptr;    // [np][nb][4]
    size_t cap_pairs = 0, cap_nb = 0;
    void ensure(int pairs, int blocks) {
        if ((size_t)pairs <= cap_pairs && (size_t)blocks <= cap_nb) return;
        std::free(q); std::free(d); std::free(s); std::free(d4); std::free(s4);
        cap_pairs = std::max((size_t)pairs, cap_pairs);
        cap_nb = std::max((size_t)blocks, cap_nb);
        q = (int8_t*)aligned_alloc_bytes(cap_pairs * cap_nb * 256);
        d = (float*)aligned_alloc_bytes(cap_pairs * 2 * cap_nb * 4);
        s = (int32_t*)aligned_alloc_bytes(cap_pairs * 2 * cap_nb * 4);
        d4 = (float*)aligned_alloc_bytes(cap_pairs * cap_nb * 16);
        s4 = (int32_t*)aligned_alloc_bytes(cap_pairs * cap_nb * 16);
    }
    ~QAct() { std::free(q); std::free(d); std::free(s); std::free(d4); std::free(s4); }
};

inline void quant_block(const float* x, int8_t* out, float& d, int32_t& sum) {
    float32x4_t mx = vdupq_n_f32(0);
    for (int i = 0; i < QK; i += 4) mx = vmaxq_f32(mx, vabsq_f32(vld1q_f32(x + i)));
    float amax = vmaxvq_f32(mx);
    d = amax / 127.0f;
    float id = amax > 0 ? 127.0f / amax : 0.0f;
    int32x4_t acc = vdupq_n_s32(0);
    for (int i = 0; i < QK; i += 8) {
        int32x4_t a = vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(x + i), id));
        int32x4_t b = vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(x + i + 4), id));
        acc = vaddq_s32(acc, vaddq_s32(a, b));
        int16x8_t h = vcombine_s16(vqmovn_s32(a), vqmovn_s32(b));
        vst1_s8(out + i, vqmovn_s16(h));
    }
    sum = vaddvq_s32(acc);
}

void quantize_acts(Pool& pool, const float* X, int ldx, int n, int cols, QAct& A) {
    const int nb = cols / QK;
    const int np = (n + 1) / 2;
    A.ensure(np, nb);
    A.n = n;
    A.np = np;
    A.nb = nb;
    auto job = [&](int p, int) {
        int t0 = 2 * p, t1 = 2 * p + 1;
        alignas(16) int8_t q0[QK], q1[QK];
        for (int b = 0; b < nb; ++b) {
            float d0, d1;
            int32_t s0, s1;
            quant_block(X + (size_t)t0 * ldx + b * QK, q0, d0, s0);
            if (t1 < n) {
                quant_block(X + (size_t)t1 * ldx + b * QK, q1, d1, s1);
            } else if (n == 1) {
                std::memcpy(q1, q0, QK);
                d1 = d0;
                s1 = s0;
            } else {
                std::memset(q1, 0, QK);
                d1 = 0;
                s1 = 0;
            }
            int8_t* o = A.q + ((size_t)p * nb + b) * 256;
            for (int c = 0; c < 16; ++c) {
                std::memcpy(o + 16 * c, q0 + 8 * c, 8);
                std::memcpy(o + 16 * c + 8, q1 + 8 * c, 8);
            }
            A.d[(size_t)t0 * nb + b] = d0;
            A.s[(size_t)t0 * nb + b] = s0;
            if (t1 < n) {
                A.d[(size_t)t1 * nb + b] = d1;
                A.s[(size_t)t1 * nb + b] = s1;
            }
            float* dd = A.d4 + ((size_t)p * nb + b) * 4;
            int32_t* ss = A.s4 + ((size_t)p * nb + b) * 4;
            dd[0] = d0; dd[1] = d1; dd[2] = d0; dd[3] = d1;
            ss[0] = s0; ss[1] = s1; ss[2] = s0; ss[3] = s1;
        }
    };
    if (np >= 4)
        parallel_for(pool, np, job);
    else
        for (int p = 0; p < np; ++p) job(p, 0);
}

// ---------------------------------------------------------------- kernels
// Software prefetch distance for the weight stream (bytes; DM_PF=0 disables).
// Each GEMV task starts a fresh 16 KB stream, so a hint ahead of the hardware
// prefetcher measured ~2% faster decode on M4.
static const int g_pf_dist = getenv("DM_PF") ? atoi(getenv("DM_PF")) : 2048;
static const int g_pf_loc = 3;
#define DEC0(v) vreinterpretq_s8_u8(vandq_u8((v), m3))
#define DEC1(v) vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8((v), 2), m3))
#define DEC2(v) vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8((v), 4), m3))
#define DEC3(v) vreinterpretq_s8_u8(vshrq_n_u8((v), 6))

// Single token: y[4*q .. 4*q+3] for tiles [q0, q1).
// The 2-bit codes are masked in place instead of shifted down: (v & 0x0C) is
// 4*q and (v & 0x30) is 16*q, so they go through USDOT (unsigned x signed)
// into separate accumulators that are rescaled exactly with one shift-right-
// accumulate per block.  Chunk 3 uses v >> 6 and shares the unscaled
// accumulator with chunk 0.  4 decode ops per 16 code bytes instead of 6.
void gemv_tiles(const TMat& W, const QAct& A, float* y, int q0, int q1) {
    const uint8x16_t k0 = vdupq_n_u8(0x03), k1 = vdupq_n_u8(0x0C), k2 = vdupq_n_u8(0x30);
    const int nb = W.nb;
    for (int q = q0; q < q1; ++q) {
        const uint8_t* cp = W.codes + (size_t)q * nb * TILE_CODE_BYTES;
        const __fp16* sp = W.sc + (size_t)q * nb * 4;
        const int8_t* ap = A.q;
        float32x4_t facc = vdupq_n_f32(0);
        for (int b = 0; b < nb; ++b, cp += TILE_CODE_BYTES, sp += 4, ap += 256) {
            if (g_pf_dist) __builtin_prefetch(cp + g_pf_dist, 0, g_pf_loc);
            int32x4_t a0 = vdupq_n_s32(0), a1 = a0, a2 = a0, b0 = a0, b1 = a0, b2 = a0;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                uint8x16_t v0 = vld1q_u8(cp + 16 * j), v1 = vld1q_u8(cp + 64 + 16 * j);
                int8x16_t x0 = vld1q_s8(ap + 64 * j), x1 = vld1q_s8(ap + 64 * j + 16);
                int8x16_t x2 = vld1q_s8(ap + 64 * j + 32), x3 = vld1q_s8(ap + 64 * j + 48);
                a0 = vusdotq_s32(a0, vandq_u8(v0, k0), x0);
                b0 = vusdotq_s32(b0, vandq_u8(v1, k0), x0);
                a1 = vusdotq_s32(a1, vandq_u8(v0, k1), x1);
                b1 = vusdotq_s32(b1, vandq_u8(v1, k1), x1);
                a2 = vusdotq_s32(a2, vandq_u8(v0, k2), x2);
                b2 = vusdotq_s32(b2, vandq_u8(v1, k2), x2);
                a0 = vusdotq_s32(a0, vshrq_n_u8(v0, 6), x3);
                b0 = vusdotq_s32(b0, vshrq_n_u8(v1, 6), x3);
            }
            a0 = vsraq_n_s32(vsraq_n_s32(a0, a1, 2), a2, 4);
            b0 = vsraq_n_s32(vsraq_n_s32(b0, b1, 2), b2, 4);
            int32x4_t s = vpaddq_s32(a0, b0);
            s = vsubq_s32(s, vdupq_n_s32(A.s[b]));
            float32x4_t sc = vmulq_n_f32(vcvt_f32_f16(vld1_f16(sp)), A.d[b]);
            facc = vfmaq_f32(facc, vcvtq_f32_s32(s), sc);
        }
        vst1q_f32(y + 4 * q, facc);
    }
}

// Many tokens (token pairs) with SMMLA: Y[t*ldy + row].
template <int TP>
inline void gemm_tile_tp(const TMat& W, const QAct& A, int q, int p0, float* Y, int ldy, int n) {
    const uint8x16_t m3 = vdupq_n_u8(3);
    const int nb = W.nb;
    const uint8_t* cp = W.codes + (size_t)q * nb * TILE_CODE_BYTES;
    const __fp16* sp = W.sc + (size_t)q * nb * 4;
    float32x4_t f0[TP], f1[TP];
    for (int t = 0; t < TP; ++t) f0[t] = f1[t] = vdupq_n_f32(0);
    for (int b = 0; b < nb; ++b, cp += TILE_CODE_BYTES, sp += 4) {
        int32x4_t c0[TP], c1[TP];
        for (int t = 0; t < TP; ++t) c0[t] = c1[t] = vdupq_n_s32(0);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint8x16_t v0 = vld1q_u8(cp + 16 * j), v1 = vld1q_u8(cp + 64 + 16 * j);
            int8x16_t w00 = DEC0(v0), w01 = DEC1(v0), w02 = DEC2(v0), w03 = DEC3(v0);
            int8x16_t w10 = DEC0(v1), w11 = DEC1(v1), w12 = DEC2(v1), w13 = DEC3(v1);
#pragma unroll
            for (int t = 0; t < TP; ++t) {
                const int8_t* ap = A.q + ((size_t)(p0 + t) * nb + b) * 256 + 64 * j;
                int8x16_t x0 = vld1q_s8(ap), x1 = vld1q_s8(ap + 16), x2 = vld1q_s8(ap + 32), x3 = vld1q_s8(ap + 48);
                c0[t] = vmmlaq_s32(c0[t], w00, x0);
                c1[t] = vmmlaq_s32(c1[t], w10, x0);
                c0[t] = vmmlaq_s32(c0[t], w01, x1);
                c1[t] = vmmlaq_s32(c1[t], w11, x1);
                c0[t] = vmmlaq_s32(c0[t], w02, x2);
                c1[t] = vmmlaq_s32(c1[t], w12, x2);
                c0[t] = vmmlaq_s32(c0[t], w03, x3);
                c1[t] = vmmlaq_s32(c1[t], w13, x3);
            }
        }
        float32x4_t dw = vcvt_f32_f16(vld1_f16(sp));
        float32x4_t dw0 = vzip1q_f32(dw, dw), dw1 = vzip2q_f32(dw, dw);
#pragma unroll
        for (int t = 0; t < TP; ++t) {
            size_t o = ((size_t)(p0 + t) * nb + b) * 4;
            float32x4_t da = vld1q_f32(A.d4 + o);
            int32x4_t sa = vld1q_s32(A.s4 + o);
            f0[t] = vfmaq_f32(f0[t], vcvtq_f32_s32(vsubq_s32(c0[t], sa)), vmulq_f32(dw0, da));
            f1[t] = vfmaq_f32(f1[t], vcvtq_f32_s32(vsubq_s32(c1[t], sa)), vmulq_f32(dw1, da));
        }
    }
    // lanes: [r0 t0, r0 t1, r1 t0, r1 t1]
    for (int t = 0; t < TP; ++t) {
        int t0 = 2 * (p0 + t), t1 = t0 + 1;
        float a[4], c[4];
        vst1q_f32(a, f0[t]);
        vst1q_f32(c, f1[t]);
        float* y0 = Y + (size_t)t0 * ldy + 4 * q;
        y0[0] = a[0]; y0[1] = a[2]; y0[2] = c[0]; y0[3] = c[2];
        if (t1 < n) {
            float* y1 = Y + (size_t)t1 * ldy + 4 * q;
            y1[0] = a[1]; y1[1] = a[3]; y1[2] = c[1]; y1[3] = c[3];
        }
    }
}

// Few token pairs (TP <= 2): same in-place masking trick as gemv_tiles but with
// USMMLA, accumulating the 4^k-scaled chunk levels separately and folding them
// with exact shift-right-accumulates once per block.
template <int TP>
inline void gemm_tile_tp_masked(const TMat& W, const QAct& A, int q, int p0, float* Y, int ldy, int n) {
    const uint8x16_t k0 = vdupq_n_u8(0x03), k1 = vdupq_n_u8(0x0C), k2 = vdupq_n_u8(0x30);
    const int nb = W.nb;
    const uint8_t* cp = W.codes + (size_t)q * nb * TILE_CODE_BYTES;
    const __fp16* sp = W.sc + (size_t)q * nb * 4;
    float32x4_t f0[TP], f1[TP];
    for (int t = 0; t < TP; ++t) f0[t] = f1[t] = vdupq_n_f32(0);
    for (int b = 0; b < nb; ++b, cp += TILE_CODE_BYTES, sp += 4) {
        if (g_pf_dist) __builtin_prefetch(cp + g_pf_dist, 0, g_pf_loc);
        int32x4_t c0[TP][3], c1[TP][3];
        for (int t = 0; t < TP; ++t)
            for (int l = 0; l < 3; ++l) c0[t][l] = c1[t][l] = vdupq_n_s32(0);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint8x16_t v0 = vld1q_u8(cp + 16 * j), v1 = vld1q_u8(cp + 64 + 16 * j);
            uint8x16_t w00 = vandq_u8(v0, k0), w01 = vandq_u8(v0, k1), w02 = vandq_u8(v0, k2), w03 = vshrq_n_u8(v0, 6);
            uint8x16_t w10 = vandq_u8(v1, k0), w11 = vandq_u8(v1, k1), w12 = vandq_u8(v1, k2), w13 = vshrq_n_u8(v1, 6);
#pragma unroll
            for (int t = 0; t < TP; ++t) {
                const int8_t* ap = A.q + ((size_t)(p0 + t) * nb + b) * 256 + 64 * j;
                int8x16_t x0 = vld1q_s8(ap), x1 = vld1q_s8(ap + 16), x2 = vld1q_s8(ap + 32), x3 = vld1q_s8(ap + 48);
                c0[t][0] = vusmmlaq_s32(c0[t][0], w00, x0);
                c1[t][0] = vusmmlaq_s32(c1[t][0], w10, x0);
                c0[t][1] = vusmmlaq_s32(c0[t][1], w01, x1);
                c1[t][1] = vusmmlaq_s32(c1[t][1], w11, x1);
                c0[t][2] = vusmmlaq_s32(c0[t][2], w02, x2);
                c1[t][2] = vusmmlaq_s32(c1[t][2], w12, x2);
                c0[t][0] = vusmmlaq_s32(c0[t][0], w03, x3);
                c1[t][0] = vusmmlaq_s32(c1[t][0], w13, x3);
            }
        }
        float32x4_t dw = vcvt_f32_f16(vld1_f16(sp));
        float32x4_t dw0 = vzip1q_f32(dw, dw), dw1 = vzip2q_f32(dw, dw);
#pragma unroll
        for (int t = 0; t < TP; ++t) {
            size_t o = ((size_t)(p0 + t) * nb + b) * 4;
            float32x4_t da = vld1q_f32(A.d4 + o);
            int32x4_t sa = vld1q_s32(A.s4 + o);
            int32x4_t s0 = vsraq_n_s32(vsraq_n_s32(c0[t][0], c0[t][1], 2), c0[t][2], 4);
            int32x4_t s1 = vsraq_n_s32(vsraq_n_s32(c1[t][0], c1[t][1], 2), c1[t][2], 4);
            f0[t] = vfmaq_f32(f0[t], vcvtq_f32_s32(vsubq_s32(s0, sa)), vmulq_f32(dw0, da));
            f1[t] = vfmaq_f32(f1[t], vcvtq_f32_s32(vsubq_s32(s1, sa)), vmulq_f32(dw1, da));
        }
    }
    for (int t = 0; t < TP; ++t) {
        int t0 = 2 * (p0 + t), t1 = t0 + 1;
        float a[4], c[4];
        vst1q_f32(a, f0[t]);
        vst1q_f32(c, f1[t]);
        float* y0 = Y + (size_t)t0 * ldy + 4 * q;
        y0[0] = a[0]; y0[1] = a[2]; y0[2] = c[0]; y0[3] = c[2];
        if (t1 < n) {
            float* y1 = Y + (size_t)t1 * ldy + 4 * q;
            y1[0] = a[1]; y1[1] = a[3]; y1[2] = c[1]; y1[3] = c[3];
        }
    }
}

void gemm_tiles(const TMat& W, const QAct& A, float* Y, int ldy, int q0, int q1) {
    const int np = A.np;
    for (int q = q0; q < q1; ++q) {
        int p = 0;
        for (; p + 4 <= np; p += 4) gemm_tile_tp<4>(W, A, q, p, Y, ldy, A.n);
        for (; p + 2 <= np; p += 2) gemm_tile_tp_masked<2>(W, A, q, p, Y, ldy, A.n);
        for (; p < np; ++p) gemm_tile_tp_masked<1>(W, A, q, p, Y, ldy, A.n);
    }
}

// Y[n][ldy] (rows padded to multiple of 4) = W * acts
void matmul(Pool& pool, const TMat& W, const QAct& A, float* Y, int ldy) {
    static const int env_chunk = getenv("DM_CHUNK") ? atoi(getenv("DM_CHUNK")) : 0;
    // ~8 tile-pairs of work per task: small tasks cost a contended atomic each.
    const int chunk = env_chunk > 0 ? env_chunk : std::max(2, 8 / A.np);
    const int ntask = (W.nq + chunk - 1) / chunk;
    if (A.n == 1) {
        parallel_for(pool, ntask, [&](int t, int) {
            gemv_tiles(W, A, Y, t * chunk, std::min(W.nq, (t + 1) * chunk));
        });
    } else {
        parallel_for(pool, ntask, [&](int t, int) {
            gemm_tiles(W, A, Y, ldy, t * chunk, std::min(W.nq, (t + 1) * chunk));
        });
    }
}

// ---------------------------------------------------------------- model
struct Layer {
    TMat qkv, o, gu, down;
    std::vector<float> attn_norm, ffn_norm, q_norm, k_norm;
};

struct Model {
    int n_vocab = 0, dim = 0, n_layer = 0, n_head = 0, n_kv = 0, hd = 0, ffn = 0, ctx_train = 0;
    float eps = 1e-6f;
    std::vector<Layer> layers;
    TMat emb;  // also the tied LM head
    bool tied = true;
    TMat head;
    std::vector<float> out_norm;
    std::vector<float> inv_freq;
    float attn_factor = 1.0f;
    size_t weight_bytes = 0;
};

std::vector<float> load_f32(const GGUF& g, const std::string& n) {
    const GTensor& t = g.t(n);
    if (t.type != GGML_F32) throw std::runtime_error(n + ": expected F32");
    size_t cnt = 1;
    for (int d = 0; d < t.nd; ++d) cnt *= (size_t)t.ne[d];
    std::vector<float> v(cnt);
    std::memcpy(v.data(), g.data(t), cnt * 4);
    return v;
}

struct KV {
    int n_seq = 0, ctx = 0;
    std::vector<__fp16*> k, v;  // per layer: [n_seq][n_kv][ctx][hd]
    void release() {
        for (auto p : k) std::free(p);
        for (auto p : v) std::free(p);
        k.clear();
        v.clear();
    }
};

struct Engine {
    Model m;
    Pool* pool = nullptr;
    KV kv;
    int max_batch = 0;
    // scratch
    std::vector<float> x, xn, qkv, att, gu, hbuf, tmp, logits_pad;
    QAct qa;
    std::vector<std::vector<float>> tscratch;  // per thread attention scratch
    std::vector<float> rope_cs;                // [n][hd/2][2]
    double last_ms = 0;
    double prof[10] = {0};  // ms per stage, see dm_profile
    ~Engine() {
        for (auto& L : m.layers) {
            L.qkv.free_all();
            L.o.free_all();
            L.gu.free_all();
            L.down.free_all();
        }
        m.emb.free_all();
        if (!m.tied) m.head.free_all();
        kv.release();
        delete pool;
    }
    void ensure_batch(int n) {
        if (n <= max_batch) return;
        max_batch = n;
        const int qd = m.n_head * m.hd, kvd = m.n_kv * m.hd;
        x.assign((size_t)n * m.dim, 0);
        xn.assign((size_t)n * m.dim, 0);
        qkv.assign((size_t)n * (qd + 2 * kvd), 0);
        att.assign((size_t)n * qd, 0);
        gu.assign((size_t)n * 2 * m.ffn, 0);
        hbuf.assign((size_t)n * m.ffn, 0);
        tmp.assign((size_t)n * m.dim, 0);
        rope_cs.assign((size_t)n * m.hd, 0);
    }
};

// Per-stage wall time accumulators (ms): embed, qkv, rope/kv, attn, o, ffn_gu, act, down, head, misc
using clk = std::chrono::steady_clock;
inline double ms_since(clk::time_point& t) {
    auto n = clk::now();
    double d = std::chrono::duration<double, std::milli>(n - t).count();
    t = n;
    return d;
}

void rmsnorm(const float* x, const float* w, float* o, int n, float eps) {
    float32x4_t s = vdupq_n_f32(0);
    int i = 0;
    for (; i + 4 <= n; i += 4) {
        float32x4_t v = vld1q_f32(x + i);
        s = vfmaq_f32(s, v, v);
    }
    float ss = vaddvq_f32(s);
    for (; i < n; ++i) ss += x[i] * x[i];
    float r = 1.0f / std::sqrt(ss / n + eps);
    for (i = 0; i + 4 <= n; i += 4) vst1q_f32(o + i, vmulq_f32(vmulq_n_f32(vld1q_f32(x + i), r), vld1q_f32(w + i)));
    for (; i < n; ++i) o[i] = x[i] * r * w[i];
}

inline float dot_f32_f16(const float* q, const __fp16* k, int n) {
    float32x4_t a0 = vdupq_n_f32(0), a1 = a0;
    for (int i = 0; i < n; i += 8) {
        float16x8_t kk = vld1q_f16(k + i);
        a0 = vfmaq_f32(a0, vld1q_f32(q + i), vcvt_f32_f16(vget_low_f16(kk)));
        a1 = vfmaq_f32(a1, vld1q_f32(q + i + 4), vcvt_high_f32_f16(kk));
    }
    return vaddvq_f32(vaddq_f32(a0, a1));
}

inline void axpy_f16(float* o, float a, const __fp16* v, int n) {
    for (int i = 0; i < n; i += 8) {
        float16x8_t vv = vld1q_f16(v + i);
        vst1q_f32(o + i, vfmaq_n_f32(vld1q_f32(o + i), vcvt_f32_f16(vget_low_f16(vv)), a));
        vst1q_f32(o + i + 4, vfmaq_n_f32(vld1q_f32(o + i + 4), vcvt_high_f32_f16(vv), a));
    }
}

// One forward step over a micro-batch of entries (seq, token, pos).
void forward(Engine& E, int n, const int* seq, const int* tok, const int* pos, int n_out, const int* out_rows,
             float* logits, int* argmax) {
    Model& M = E.m;
    Pool& P = *E.pool;
    E.ensure_batch(n);
    const int D = M.dim, H = M.n_head, KVH = M.n_kv, HD = M.hd, F = M.ffn;
    const int QD = H * HD, KVD = KVH * HD, QKVD = QD + 2 * KVD, half = HD / 2, grp = H / KVH;
    const int ctx = E.kv.ctx;
    auto tp = clk::now();
    for (int i = 0; i < n; ++i) tmat_row(M.emb, tok[i], &E.x[(size_t)i * D]);
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < half; ++j) {
            float ang = (float)pos[i] * M.inv_freq[j];
            E.rope_cs[(size_t)i * HD + 2 * j] = std::cos(ang) * M.attn_factor;
            E.rope_cs[(size_t)i * HD + 2 * j + 1] = std::sin(ang) * M.attn_factor;
        }
    }
    const float scale = 1.0f / std::sqrt((float)HD);
    int nthreads = P.size();
    if ((int)E.tscratch.size() < nthreads) E.tscratch.resize(nthreads);
    E.prof[0] += ms_since(tp);
    for (int l = 0; l < M.n_layer; ++l) {
        Layer& L = M.layers[l];
        __fp16* Kc = E.kv.k[l];
        __fp16* Vc = E.kv.v[l];
        for (int i = 0; i < n; ++i) rmsnorm(&E.x[(size_t)i * D], L.attn_norm.data(), &E.xn[(size_t)i * D], D, M.eps);
        quantize_acts(P, E.xn.data(), D, n, D, E.qa);
        E.prof[9] += ms_since(tp);
        matmul(P, L.qkv, E.qa, E.qkv.data(), QKVD);
        E.prof[1] += ms_since(tp);
        // q/k norm + rope + kv write
        auto qk_job = [&](int i, int) {
            float* q = &E.qkv[(size_t)i * QKVD];
            float* k = q + QD;
            float* v = k + KVD;
            const float* cs = &E.rope_cs[(size_t)i * HD];
            for (int h = 0; h < H + KVH; ++h) {
                float* x = h < H ? q + h * HD : k + (h - H) * HD;
                rmsnorm(x, h < H ? L.q_norm.data() : L.k_norm.data(), x, HD, M.eps);
                for (int j = 0; j < half; ++j) {
                    float c = cs[2 * j], s = cs[2 * j + 1];
                    float a = x[j], b = x[j + half];
                    x[j] = a * c - b * s;
                    x[j + half] = a * s + b * c;
                }
            }
            size_t base = (size_t)seq[i] * KVH;
            for (int h = 0; h < KVH; ++h) {
                __fp16* kd = Kc + ((base + h) * ctx + pos[i]) * HD;
                __fp16* vd = Vc + ((base + h) * ctx + pos[i]) * HD;
                for (int d = 0; d < HD; d += 4) {
                    vst1_f16(kd + d, vcvt_f16_f32(vld1q_f32(k + h * HD + d)));
                    vst1_f16(vd + d, vcvt_f16_f32(vld1q_f32(v + h * HD + d)));
                }
            }
        };
        if (n >= 4)
            parallel_for(P, n, qk_job);
        else
            for (int i = 0; i < n; ++i) qk_job(i, 0);
        E.prof[2] += ms_since(tp);
        // attention: task = (entry, kv head)
        parallel_for(P, n * KVH, [&](int task, int tid) {
            int i = task / KVH, g = task % KVH;
            int T = pos[i] + 1;
            auto& sc = E.tscratch[tid];
            if ((int)sc.size() < T * grp + grp * HD) sc.resize((size_t)T * grp + grp * HD + 64);
            float* S = sc.data();
            float* O = S + (size_t)T * grp;
            const __fp16* Kb = Kc + ((size_t)seq[i] * KVH + g) * ctx * HD;
            const __fp16* Vb = Vc + ((size_t)seq[i] * KVH + g) * ctx * HD;
            const float* qb = &E.qkv[(size_t)i * QKVD] + (size_t)g * grp * HD;
            for (int r = 0; r < grp; ++r) {
                const float* qh = qb + r * HD;
                float* Sr = S + (size_t)r * T;
                float mx = -INFINITY;
                for (int t = 0; t < T; ++t) {
                    float v = dot_f32_f16(qh, Kb + (size_t)t * HD, HD) * scale;
                    Sr[t] = v;
                    mx = std::max(mx, v);
                }
                float sum = 0;
                for (int t = 0; t < T; ++t) {
                    float e = std::exp(Sr[t] - mx);
                    Sr[t] = e;
                    sum += e;
                }
                float inv = 1.0f / sum;
                float* Or = O + r * HD;
                std::memset(Or, 0, HD * sizeof(float));
                for (int t = 0; t < T; ++t) axpy_f16(Or, Sr[t] * inv, Vb + (size_t)t * HD, HD);
                std::memcpy(&E.att[(size_t)i * QD + (size_t)(g * grp + r) * HD], Or, HD * sizeof(float));
            }
        });
        E.prof[3] += ms_since(tp);
        quantize_acts(P, E.att.data(), QD, n, QD, E.qa);
        matmul(P, L.o, E.qa, E.tmp.data(), D);
        E.prof[4] += ms_since(tp);
        for (size_t z = 0; z < (size_t)n * D; ++z) E.x[z] += E.tmp[z];
        for (int i = 0; i < n; ++i) rmsnorm(&E.x[(size_t)i * D], L.ffn_norm.data(), &E.xn[(size_t)i * D], D, M.eps);
        quantize_acts(P, E.xn.data(), D, n, D, E.qa);
        E.prof[9] += ms_since(tp);
        matmul(P, L.gu, E.qa, E.gu.data(), 2 * F);
        E.prof[5] += ms_since(tp);
        for (int i = 0; i < n; ++i) {
            const float* g = &E.gu[(size_t)i * 2 * F];
            const float* u = g + F;
            float* h = &E.hbuf[(size_t)i * F];
            for (int j = 0; j < F; ++j) h[j] = g[j] / (1.0f + std::exp(-g[j])) * u[j];
        }
        quantize_acts(P, E.hbuf.data(), F, n, F, E.qa);
        E.prof[6] += ms_since(tp);
        matmul(P, L.down, E.qa, E.tmp.data(), D);
        E.prof[7] += ms_since(tp);
        for (size_t z = 0; z < (size_t)n * D; ++z) E.x[z] += E.tmp[z];
    }
    if (n_out <= 0) return;
    const TMat& Hd = M.tied ? M.emb : M.head;
    const int VP = Hd.nq * 4;
    for (int o = 0; o < n_out; ++o)
        rmsnorm(&E.x[(size_t)out_rows[o] * D], M.out_norm.data(), &E.xn[(size_t)o * D], D, M.eps);
    if (E.logits_pad.size() < (size_t)n_out * VP) E.logits_pad.resize((size_t)n_out * VP);
    quantize_acts(P, E.xn.data(), D, n_out, D, E.qa);
    matmul(P, Hd, E.qa, E.logits_pad.data(), VP);
    for (int o = 0; o < n_out; ++o) {
        const float* lp = &E.logits_pad[(size_t)o * VP];
        if (logits) std::memcpy(logits + (size_t)o * M.n_vocab, lp, (size_t)M.n_vocab * sizeof(float));
        if (argmax) {
            int best = 0;
            float bv = lp[0];
            for (int v = 1; v < M.n_vocab; ++v)
                if (lp[v] > bv) {
                    bv = lp[v];
                    best = v;
                }
            argmax[o] = best;
        }
    }
    E.prof[8] += ms_since(tp);
}

void set_err(char* err, int len, const std::string& s) {
    if (err && len > 0) {
        std::snprintf(err, (size_t)len, "%s", s.c_str());
    }
}

}  // namespace

// ================================================================ C API
DM_API void* dm_create(const char* path, int n_threads, const float* inv_freq, int n_freq, float attn_factor,
                       char* err, int errlen) {
    Engine* E = nullptr;
    try {
        GGUF g;
        g.open_file(path);
        E = new Engine();
        E->pool = new Pool(n_threads > 0 ? n_threads : default_threads());
        Model& M = E->m;
        std::string a = g.str.count("general.architecture") ? g.str["general.architecture"] : "";
        if (a != "qwen3") throw std::runtime_error("unsupported architecture '" + a + "' (need qwen3)");
        M.n_layer = (int)g.getn(a + ".block_count");
        M.dim = (int)g.getn(a + ".embedding_length");
        M.ffn = (int)g.getn(a + ".feed_forward_length");
        M.n_head = (int)g.getn(a + ".attention.head_count");
        M.n_kv = (int)g.getn(a + ".attention.head_count_kv");
        M.hd = g.num.count(a + ".attention.key_length") ? (int)g.getn(a + ".attention.key_length") : M.dim / M.n_head;
        M.eps = (float)g.getn(a + ".attention.layer_norm_rms_epsilon");
        M.ctx_train = (int)g.getn(a + ".context_length");
        if (M.hd % 8 || M.dim % QK || M.ffn % QK || (M.n_head * M.hd) % QK)
            throw std::runtime_error("unsupported model dimensions");
        if (n_freq != M.hd / 2) throw std::runtime_error("inv_freq length must be head_dim/2");
        M.inv_freq.assign(inv_freq, inv_freq + n_freq);
        M.attn_factor = attn_factor;
        repack(*E->pool, g, {"token_embd.weight"}, M.emb);
        M.n_vocab = M.emb.rows;
        M.tied = !g.tensors.count("output.weight");
        if (!M.tied) repack(*E->pool, g, {"output.weight"}, M.head);
        M.out_norm = load_f32(g, "output_norm.weight");
        M.layers.resize(M.n_layer);
        M.weight_bytes = M.emb.bytes() + (M.tied ? 0 : M.head.bytes());
        for (int l = 0; l < M.n_layer; ++l) {
            std::string p = "blk." + std::to_string(l) + ".";
            Layer& L = M.layers[l];
            repack(*E->pool, g, {p + "attn_q.weight", p + "attn_k.weight", p + "attn_v.weight"}, L.qkv);
            repack(*E->pool, g, {p + "attn_output.weight"}, L.o);
            repack(*E->pool, g, {p + "ffn_gate.weight", p + "ffn_up.weight"}, L.gu);
            repack(*E->pool, g, {p + "ffn_down.weight"}, L.down);
            L.attn_norm = load_f32(g, p + "attn_norm.weight");
            L.ffn_norm = load_f32(g, p + "ffn_norm.weight");
            L.q_norm = load_f32(g, p + "attn_q_norm.weight");
            L.k_norm = load_f32(g, p + "attn_k_norm.weight");
            M.weight_bytes += L.qkv.bytes() + L.o.bytes() + L.gu.bytes() + L.down.bytes();
        }
        return E;
    } catch (const std::exception& ex) {
        set_err(err, errlen, ex.what());
        delete E;
        return nullptr;
    }
}

DM_API void dm_free(void* h) { delete static_cast<Engine*>(h); }

// info: n_vocab, dim, n_layer, n_head, n_kv, head_dim, ffn, ctx_train, n_threads, weight_bytes(MB)
DM_API int dm_info(void* h, int64_t* info) {
    Engine* E = static_cast<Engine*>(h);
    const Model& M = E->m;
    int64_t v[10] = {M.n_vocab, M.dim, M.n_layer, M.n_head, M.n_kv, M.hd, M.ffn, M.ctx_train, E->pool->size(),
                     (int64_t)M.weight_bytes};
    std::memcpy(info, v, sizeof(v));
    return 10;
}

DM_API int dm_set_threads(void* h, int n) {
    Engine* E = static_cast<Engine*>(h);
    if (n <= 0) n = default_threads();
    if (n != E->pool->size()) {
        delete E->pool;
        E->pool = new Pool(n);
    }
    return E->pool->size();
}

DM_API int dm_kv_alloc(void* h, int n_seq, int ctx, char* err, int errlen) {
    Engine* E = static_cast<Engine*>(h);
    const Model& M = E->m;
    E->kv.release();
    size_t per = (size_t)n_seq * M.n_kv * ctx * M.hd;
    for (int l = 0; l < M.n_layer; ++l) {
        auto* k = (__fp16*)aligned_alloc_bytes(per * sizeof(__fp16));
        auto* v = (__fp16*)aligned_alloc_bytes(per * sizeof(__fp16));
        if (!k || !v) {
            std::free(k);
            std::free(v);
            E->kv.release();
            set_err(err, errlen, "KV cache allocation failed");
            return -1;
        }
        E->kv.k.push_back(k);
        E->kv.v.push_back(v);
    }
    E->kv.n_seq = n_seq;
    E->kv.ctx = ctx;
    return 0;
}

// Copy the first n positions of KV from seq src to seq dst (prefix sharing).
DM_API int dm_kv_copy(void* h, int src, int dst, int n) {
    Engine* E = static_cast<Engine*>(h);
    const Model& M = E->m;
    if (src < 0 || dst < 0 || src >= E->kv.n_seq || dst >= E->kv.n_seq || n > E->kv.ctx) return -1;
    for (int l = 0; l < M.n_layer; ++l)
        for (int g = 0; g < M.n_kv; ++g) {
            size_t so = ((size_t)src * M.n_kv + g) * E->kv.ctx * M.hd, d = ((size_t)dst * M.n_kv + g) * E->kv.ctx * M.hd;
            std::memcpy(E->kv.k[l] + d, E->kv.k[l] + so, (size_t)n * M.hd * sizeof(__fp16));
            std::memcpy(E->kv.v[l] + d, E->kv.v[l] + so, (size_t)n * M.hd * sizeof(__fp16));
        }
    return 0;
}

// Run entries (seq[i], tok[i], pos[i]).  For each of the n_out rows listed in
// out_rows, write logits (n_vocab floats each, may be NULL) and argmax ids.
DM_API int dm_decode(void* h, int n, const int* seq, const int* tok, const int* pos, int n_out, const int* out_rows,
                     float* logits, int* argmax, char* err, int errlen) {
    Engine* E = static_cast<Engine*>(h);
    const Model& M = E->m;
    if (E->kv.ctx == 0) {
        set_err(err, errlen, "KV cache not allocated");
        return -1;
    }
    for (int i = 0; i < n; ++i) {
        if (seq[i] < 0 || seq[i] >= E->kv.n_seq || pos[i] < 0 || pos[i] >= E->kv.ctx || tok[i] < 0 ||
            tok[i] >= M.n_vocab) {
            set_err(err, errlen, "entry out of range (seq/pos/token)");
            return -1;
        }
    }
    for (int o = 0; o < n_out; ++o)
        if (out_rows[o] < 0 || out_rows[o] >= n) {
            set_err(err, errlen, "out_rows out of range");
            return -1;
        }
    try {
#if defined(__APPLE__)
        static thread_local bool qos_set = false;
        if (!qos_set && getenv("DM_NO_QOS") == nullptr) {
            pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
            qos_set = true;
        }
#endif
        auto t0 = std::chrono::steady_clock::now();
        forward(*E, n, seq, tok, pos, n_out, out_rows, logits, argmax);
        E->last_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    } catch (const std::exception& ex) {
        set_err(err, errlen, ex.what());
        return -1;
    }
    return 0;
}

DM_API double dm_last_ms(void* h) { return static_cast<Engine*>(h)->last_ms; }

// Copy (and optionally reset) per-stage profile: embed, qkv, qk-norm/rope/kv, attention, o-proj,
// gate/up, swiglu+quant, down, lm-head, norms/quant.
DM_API void dm_profile(void* h, double* out, int reset) {
    Engine* E = static_cast<Engine*>(h);
    std::memcpy(out, E->prof, sizeof(E->prof));
    if (reset) std::memset(E->prof, 0, sizeof(E->prof));
}

// Benchmark one ternary GEMV/GEMM over a layer matrix (0=qkv,1=o,2=gate_up,3=down,4=lm_head).
DM_API double dm_bench_matmul(void* h, int which, int n_tokens, int iters) {
    Engine* E = static_cast<Engine*>(h);
    Model& M = E->m;
    const TMat& W = which == 4 ? M.emb : which == 0 ? M.layers[0].qkv : which == 1 ? M.layers[0].o
                                 : which == 2 ? M.layers[0].gu : M.layers[0].down;
    std::vector<float> X((size_t)n_tokens * W.cols);
    for (size_t i = 0; i < X.size(); ++i) X[i] = std::sin((float)i * 0.37f);
    std::vector<float> Y((size_t)n_tokens * W.nq * 4);
    QAct A;
    quantize_acts(*E->pool, X.data(), W.cols, n_tokens, W.cols, A);
    matmul(*E->pool, W, A, Y.data(), W.nq * 4);
    auto t0 = std::chrono::steady_clock::now();
    for (int it = 0; it < iters; ++it) matmul(*E->pool, W, A, Y.data(), W.nq * 4);
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / iters;
}

// ---------------------------------------------------------------- sampling
namespace {
inline uint64_t xorshift(uint64_t& s) {
    s ^= s << 13;
    s ^= s >> 7;
    s ^= s << 17;
    return s;
}
}  // namespace

DM_API int dm_sample(const float* logits_in, int n_vocab, float temp, int top_k, float top_p, float min_p,
                     uint64_t* rng, const int* recent, int n_recent, float rep_penalty, float presence_penalty) {
    std::vector<float> lg(logits_in, logits_in + n_vocab);
    for (int i = 0; i < n_recent; ++i) {
        int t = recent[i];
        if (t < 0 || t >= n_vocab) continue;
        float& v = lg[t];
        if (rep_penalty != 1.0f) v = v > 0 ? v / rep_penalty : v * rep_penalty;
        v -= presence_penalty;
    }
    if (temp <= 0.0f) return (int)(std::max_element(lg.begin(), lg.end()) - lg.begin());
    int k = top_k > 0 ? std::min(top_k, n_vocab) : std::min(n_vocab, 1024);
    std::vector<int> idx(n_vocab);
    for (int i = 0; i < n_vocab; ++i) idx[i] = i;
    std::partial_sort(idx.begin(), idx.begin() + k, idx.end(), [&](int a, int b) { return lg[a] > lg[b]; });
    std::vector<double> p(k);
    double mx = lg[idx[0]], sum = 0;
    for (int i = 0; i < k; ++i) {
        p[i] = std::exp((lg[idx[i]] - mx) / temp);
        sum += p[i];
    }
    for (auto& v : p) v /= sum;
    int keep = k;
    if (min_p > 0) {
        double th = p[0] * min_p;
        for (int i = 0; i < k; ++i)
            if (p[i] < th) {
                keep = std::max(1, i);
                break;
            }
    }
    if (top_p > 0 && top_p < 1) {
        double c = 0;
        for (int i = 0; i < keep; ++i) {
            c += p[i];
            if (c >= top_p) {
                keep = i + 1;
                break;
            }
        }
    }
    double tot = 0;
    for (int i = 0; i < keep; ++i) tot += p[i];
    double r = (double)(xorshift(*rng) >> 11) / (double)(1ULL << 53) * tot;
    for (int i = 0; i < keep; ++i) {
        r -= p[i];
        if (r <= 0) return idx[i];
    }
    return idx[keep - 1];
}

// ---------------------------------------------------------------- memory search
// Hamming top-k over packed binary codes (CNT popcount), used by long-term memory.
DM_API int dm_hamming_topk(const uint64_t* db, int n, int words, const uint64_t* q, int k, int* out_idx,
                           int* out_dist) {
    if (k <= 0 || n <= 0) return 0;
    k = std::min(k, n);
    std::vector<std::pair<int, int>> best;
    best.reserve(k + 1);
    for (int i = 0; i < n; ++i) {
        const uint64_t* row = db + (size_t)i * words;
        uint32x4_t acc = vdupq_n_u32(0);
        int w = 0;
        for (; w + 2 <= words; w += 2) {
            uint8x16_t x = veorq_u8(vreinterpretq_u8_u64(vld1q_u64(row + w)), vreinterpretq_u8_u64(vld1q_u64(q + w)));
            acc = vpadalq_u16(acc, vpaddlq_u8(vcntq_u8(x)));
        }
        int dist = (int)vaddvq_u32(acc);
        for (; w < words; ++w) dist += __builtin_popcountll(row[w] ^ q[w]);
        if ((int)best.size() < k || dist < best.back().first) {
            auto it = std::upper_bound(best.begin(), best.end(), std::make_pair(dist, i));
            best.insert(it, {dist, i});
            if ((int)best.size() > k) best.pop_back();
        }
    }
    for (int i = 0; i < (int)best.size(); ++i) {
        out_idx[i] = best[i].second;
        out_dist[i] = best[i].first;
    }
    return (int)best.size();
}
