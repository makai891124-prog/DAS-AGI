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

// All performance cores plus some efficiency cores, leaving two E-cores for the OS.  Using
// every core makes each matmul wait for the slowest straggler (slower on M4 at 10 threads).
int default_threads() {
    int hw = (int)std::thread::hardware_concurrency();
#if defined(__APPLE__)
    int perf = 0, eff = 0;
    size_t len = sizeof(perf);
    if (sysctlbyname("hw.perflevel0.physicalcpu", &perf, &len, nullptr, 0) == 0 && perf > 0) {
        len = sizeof(eff);
        if (sysctlbyname("hw.perflevel1.physicalcpu", &eff, &len, nullptr, 0) != 0) eff = 0;
        // 8 on M4 (4P+6E), where it beat 6 for decode, verify and prefill; P+2 with <= 4 E-cores.
        return std::min(hw, perf + std::clamp(eff - 2, 2, 4));
    }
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

inline int tmat_code(const TMat& m, int row, int col) {
    int byte, sh;
    tile_pos(row & 3, col % QK, byte, sh);
    return (m.codes[((size_t)(row >> 2) * m.nb + col / QK) * TILE_CODE_BYTES + byte] >> sh) & 3;
}
inline __fp16 tmat_scale(const TMat& m, int row, int b) { return m.sc[((size_t)(row >> 2) * m.nb + b) * 4 + (row & 3)]; }

// New TMat from a subset of rows (vocabulary-trimmed LM head).
void tmat_gather(Pool& pool, const TMat& src, const int* ids, int n, TMat& m) {
    m.rows = n;
    m.cols = src.cols;
    m.nb = src.nb;
    m.nq = (n + 3) / 4;
    size_t ntile = (size_t)m.nq * m.nb;
    m.codes = (uint8_t*)aligned_alloc_bytes(ntile * TILE_CODE_BYTES);
    m.sc = (__fp16*)aligned_alloc_bytes(ntile * 4 * sizeof(__fp16));
    if (!m.codes || !m.sc) throw std::runtime_error("out of memory");
    std::memset(m.codes, 0x55, ntile * TILE_CODE_BYTES);
    std::memset(m.sc, 0, ntile * 4 * sizeof(__fp16));
    parallel_for(pool, m.nq, [&](int q, int) {
        for (int r = 0; r < 4 && q * 4 + r < n; ++r) {
            int row = ids[q * 4 + r];
            for (int b = 0; b < m.nb; ++b) {
                m.sc[((size_t)q * m.nb + b) * 4 + r] = tmat_scale(src, row, b);
                uint8_t* t = m.codes + ((size_t)q * m.nb + b) * TILE_CODE_BYTES;
                for (int e = 0; e < QK; ++e) {
                    int byte, sh;
                    tile_pos(r, e, byte, sh);
                    t[byte] = (uint8_t)((t[byte] & ~(3 << sh)) | (tmat_code(src, row, b * QK + e) << sh));
                }
            }
        }
    });
}

// ---------------------------------------------------------------- sparse FFN layouts
// Row-major copy of selected matrix rows for row-gather GEMV (output sparsity).
// Block b of row r: 32 code bytes; weight e sits in byte (e/64)*16 + e%16 at
// bits 2*((e/16)%4), so (v & 3), (v & 0xC), (v & 0x30), v >> 6 line up with
// 16 consecutive activations each (natural order, see QNat).
struct RowMat {
    int rows = 0, nb = 0;
    uint8_t* codes = nullptr;  // [rows][nb][32]
    __fp16* sc = nullptr;      // [rows][nb]
    void free_all() {
        std::free(codes);
        std::free(sc);
        codes = nullptr;
        sc = nullptr;
        rows = 0;
    }
    size_t bytes() const { return (size_t)rows * nb * 34; }
};

// Transposed (neuron-major) down projection for input-sparse GEMV:
// codes[i][s][32] holds outputs 128*s .. 128*s+127 of neuron i, so the nout/4
// bytes of a neuron are contiguous and an inactive neuron costs no memory
// traffic.  Inside the 32 bytes output o sits in byte (o/64)*16 + o%16 at bits
// 2*((o/16)%4).  Scales keep the per-(output row, 128-neuron group)
// granularity of the original: sc[g][o].
struct ColMat {
    int nin = 0, nout = 0, ng = 0, ns = 0;
    uint8_t* codes = nullptr;  // [nin][ns][32]
    __fp16* sc = nullptr;      // [ng][nout]
    void free_all() {
        std::free(codes);
        std::free(sc);
        codes = nullptr;
        sc = nullptr;
        nin = 0;
    }
    size_t bytes() const { return (size_t)nin * nout / 4 + (size_t)ng * nout * 2; }
};

void build_rows(Pool& pool, const TMat& m, int row0, int nrows, RowMat& R) {
    R.free_all();
    R.rows = nrows;
    R.nb = m.nb;
    R.codes = (uint8_t*)aligned_alloc_bytes((size_t)nrows * m.nb * 32);
    R.sc = (__fp16*)aligned_alloc_bytes((size_t)nrows * m.nb * sizeof(__fp16));
    if (!R.codes || !R.sc) throw std::runtime_error("out of memory");
    parallel_for(pool, nrows, [&](int i, int) {
        const int row = row0 + i;
        for (int b = 0; b < m.nb; ++b) {
            uint8_t* d = R.codes + ((size_t)i * m.nb + b) * 32;
            std::memset(d, 0, 32);
            for (int e = 0; e < QK; ++e)
                d[(e / 64) * 16 + e % 16] |= (uint8_t)(tmat_code(m, row, b * QK + e) << (2 * ((e / 16) % 4)));
            R.sc[(size_t)i * m.nb + b] = tmat_scale(m, row, b);
        }
    });
}

void build_cols(Pool& pool, const TMat& m, ColMat& C) {
    C.free_all();
    if (m.rows % QK) throw std::runtime_error("down projection rows must be a multiple of 128");
    C.nin = m.cols;
    C.nout = m.rows;
    C.ng = m.nb;
    C.ns = C.nout / 128;
    C.codes = (uint8_t*)aligned_alloc_bytes((size_t)C.nin * C.nout / 4);
    C.sc = (__fp16*)aligned_alloc_bytes((size_t)C.ng * C.nout * sizeof(__fp16));
    if (!C.codes || !C.sc) throw std::runtime_error("out of memory");
    parallel_for(pool, C.nin, [&](int i, int) {
        for (int s = 0; s < C.ns; ++s) {
            uint8_t* d = C.codes + ((size_t)i * C.ns + s) * 32;
            std::memset(d, 0, 32);
            for (int oo = 0; oo < 128; ++oo)
                d[(oo / 64) * 16 + oo % 16] |= (uint8_t)(tmat_code(m, s * 128 + oo, i) << (2 * ((oo / 16) % 4)));
        }
    });
    parallel_for(pool, C.ng, [&](int g, int) {
        for (int o = 0; o < C.nout; ++o) C.sc[(size_t)g * C.nout + o] = tmat_scale(m, o, g);
    });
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

inline void qact_shape(QAct& A, int n, int nb) {
    const int np = (n + 1) / 2;
    A.ensure(np, nb);
    A.n = n;
    A.np = np;
    A.nb = nb;
}

// Block b of token pair p (tokens 2p, 2p+1 of X; a lone last token is paired
// with zeros, a single token with itself).  Blocks are independent, so any
// split of the (p, b) range over threads gives identical bytes.
inline void qact_pair_block(const float* X, int ldx, int p, int b, QAct& A) {
    const int n = A.n, nb = A.nb;
    int t0 = 2 * p, t1 = 2 * p + 1;
    alignas(16) int8_t q0[QK], q1[QK];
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

void quantize_acts(Pool& pool, const float* X, int ldx, int n, int cols, QAct& A) {
    const int nb = cols / QK;
    qact_shape(A, n, nb);
    const int np = A.np;
    if (np >= 4) {
        parallel_for(pool, np, [&](int p, int) {
            for (int b = 0; b < nb; ++b) qact_pair_block(X, ldx, p, b, A);
        });
    } else if (np * nb >= 64) {
        // few tokens (speculative verify): split the blocks instead of serialising
        const int BC = 8, nc = (nb + BC - 1) / BC;
        parallel_for(pool, np * nc, [&](int t, int) {
            const int p = t / nc, b1 = std::min(nb, (t % nc + 1) * BC);
            for (int b = (t % nc) * BC; b < b1; ++b) qact_pair_block(X, ldx, p, b, A);
        });
    } else {
        for (int p = 0; p < np; ++p)
            for (int b = 0; b < nb; ++b) qact_pair_block(X, ldx, p, b, A);
    }
}

// Quantize block b of a single token into the token-pair layout (token
// duplicated), exactly as quantize_acts does for n == 1.  A must already be
// shaped with A.ensure(1, nb) and n = np = 1.
inline void qact_block_n1(const float* x, int b, QAct& A) {
    alignas(16) int8_t q0[QK];
    float d0;
    int32_t s0;
    quant_block(x, q0, d0, s0);
    const int nb = A.nb;
    int8_t* o = A.q + (size_t)b * 256;
    for (int c = 0; c < 16; ++c) {
        std::memcpy(o + 16 * c, q0 + 8 * c, 8);
        std::memcpy(o + 16 * c + 8, q0 + 8 * c, 8);
    }
    A.d[b] = d0;
    A.s[b] = s0;
    float* dd = A.d4 + (size_t)b * 4;
    int32_t* ss = A.s4 + (size_t)b * 4;
    dd[0] = dd[1] = dd[2] = dd[3] = d0;
    ss[0] = ss[1] = ss[2] = ss[3] = s0;
    (void)nb;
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

// Single-token GEMV over the tile range [q0, q1) only (e.g. just the up half of gate_up).
void matmul_range(Pool& pool, const TMat& W, const QAct& A, float* Y, int q0, int q1) {
    const int chunk = 8;
    const int ntask = (q1 - q0 + chunk - 1) / chunk;
    parallel_for(pool, ntask, [&](int t, int) {
        gemv_tiles(W, A, Y, q0 + t * chunk, std::min(q1, q0 + (t + 1) * chunk));
    });
}

// Natural-order int8 activations of one token (same quantizer as QAct).
struct QNat {
    std::vector<int8_t> q;
    std::vector<float> d;
    std::vector<int32_t> s;
    void quant(const float* x, int cols) {
        const int nb = cols / QK;
        q.resize(cols);
        d.resize(nb);
        s.resize(nb);
        for (int b = 0; b < nb; ++b) quant_block(x + b * QK, q.data() + b * QK, d[b], s[b]);
    }
};

// y[idx[k]] for k in [k0, k1): row-gather GEMV.  The integer dot per row and
// the float epilogue (fma of (dot - sum) by scale*d, block by block) are the
// same operations as gemv_tiles, so gathered rows equal the dense result bit
// for bit.
void rows_gemv(const RowMat& R, const QNat& X, const int* idx, int k0, int k1, float* y) {
    const uint8x16_t m0 = vdupq_n_u8(0x03), m1 = vdupq_n_u8(0x0C), m2 = vdupq_n_u8(0x30);
    const int nb = R.nb;
    const size_t rowb = (size_t)nb * 32;
    for (int k = k0; k < std::min(k1, k0 + 8); ++k)
        for (size_t o = 0; o < rowb; o += 128) __builtin_prefetch(R.codes + idx[k] * rowb + o, 0, 3);
    for (int k = k0; k < k1; k += 4) {
        int r[4];
        for (int j = 0; j < 4; ++j) r[j] = idx[std::min(k + j, k1 - 1)];
        for (int j = k + 8; j < std::min(k1, k + 12); ++j)
            for (size_t o = 0; o < rowb; o += 128) __builtin_prefetch(R.codes + idx[j] * rowb + o, 0, 3);
        float32x4_t facc = vdupq_n_f32(0);
        for (int b = 0; b < nb; ++b) {
            const int8_t* xp = X.q.data() + b * QK;
            int8x16_t x0 = vld1q_s8(xp), x1 = vld1q_s8(xp + 16), x2 = vld1q_s8(xp + 32), x3 = vld1q_s8(xp + 48);
            int8x16_t x4 = vld1q_s8(xp + 64), x5 = vld1q_s8(xp + 80), x6 = vld1q_s8(xp + 96), x7 = vld1q_s8(xp + 112);
            int32x4_t tot[4];
            float16x4_t sc = vdup_n_f16(0);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint8_t* c = R.codes + ((size_t)r[j] * nb + b) * 32;
                if (g_pf_dist) __builtin_prefetch(c + 256, 0, g_pf_loc);
                uint8x16_t v0 = vld1q_u8(c), v1 = vld1q_u8(c + 16);
                int32x4_t a0 = vdupq_n_s32(0), a1 = a0, a2 = a0;
                a0 = vusdotq_s32(a0, vandq_u8(v0, m0), x0);
                a1 = vusdotq_s32(a1, vandq_u8(v0, m1), x1);
                a2 = vusdotq_s32(a2, vandq_u8(v0, m2), x2);
                a0 = vusdotq_s32(a0, vshrq_n_u8(v0, 6), x3);
                a0 = vusdotq_s32(a0, vandq_u8(v1, m0), x4);
                a1 = vusdotq_s32(a1, vandq_u8(v1, m1), x5);
                a2 = vusdotq_s32(a2, vandq_u8(v1, m2), x6);
                a0 = vusdotq_s32(a0, vshrq_n_u8(v1, 6), x7);
                tot[j] = vsraq_n_s32(vsraq_n_s32(a0, a1, 2), a2, 4);
                switch (j) {
                    case 0: sc = vld1_lane_f16(R.sc + (size_t)r[0] * nb + b, sc, 0); break;
                    case 1: sc = vld1_lane_f16(R.sc + (size_t)r[1] * nb + b, sc, 1); break;
                    case 2: sc = vld1_lane_f16(R.sc + (size_t)r[2] * nb + b, sc, 2); break;
                    default: sc = vld1_lane_f16(R.sc + (size_t)r[3] * nb + b, sc, 3); break;
                }
            }
            int32x4_t s = vpaddq_s32(vpaddq_s32(tot[0], tot[1]), vpaddq_s32(tot[2], tot[3]));
            s = vsubq_s32(s, vdupq_n_s32(X.s[b]));
            facc = vfmaq_f32(facc, vcvtq_f32_s32(s), vmulq_n_f32(vcvt_f32_f16(sc), X.d[b]));
        }
        float o[4];
        vst1q_f32(o, facc);
        for (int j = 0; j < 4 && k + j < k1; ++j) y[r[j]] = o[j];
    }
}

// Input-sparse down projection, phase 1: exact int16 partial sums
// out[o] = sum over active neurons i of group g of code(o, i) * q[i]
// (|sum| <= 2*127*128 < 2^15) for all outputs.
void cols_group(const ColMat& C, const int8_t* q, const int* act, int na, int g, int16_t* out) {
    const uint8x16_t m3 = vdupq_n_u8(3);
    const size_t rowb = (size_t)C.ns * 32;
    const uint8_t* gbase = C.codes + (size_t)g * QK * rowb;
    // Rows of active neurons are scattered: fetch the first two lines of each
    // up front, then stay two 128 B lines ahead (one line = 4 stripes).
    for (int k = 0; k < na; ++k) {
        __builtin_prefetch(gbase + act[k] * rowb, 0, 3);
        if (C.ns > 4) __builtin_prefetch(gbase + act[k] * rowb + 128, 0, 3);
    }
    for (int s = 0; s < C.ns; ++s) {
        if ((s & 3) == 0 && s + 8 < C.ns)
            for (int k = 0; k < na; ++k) __builtin_prefetch(gbase + act[k] * rowb + (s + 8) * 32, 0, 3);
        const uint8_t* base = gbase + s * 32;
        int16x8_t acc[16];
        for (int c = 0; c < 16; ++c) acc[c] = vdupq_n_s16(0);
        for (int k = 0; k < na; ++k) {
            const int i = act[k];
            const uint8_t* cp = base + i * rowb;
            const int8x16_t qv = vdupq_n_s8(q[i]);
            const int8x8_t qh = vget_low_s8(qv);
            uint8x16_t v0 = vld1q_u8(cp), v1 = vld1q_u8(cp + 16);
            int8x16_t d0 = DEC0(v0), d1 = DEC1(v0), d2 = DEC2(v0), d3 = DEC3(v0);
            int8x16_t e0 = DEC0(v1), e1 = DEC1(v1), e2 = DEC2(v1), e3 = DEC3(v1);
            acc[0] = vmlal_s8(acc[0], vget_low_s8(d0), qh);
            acc[1] = vmlal_high_s8(acc[1], d0, qv);
            acc[2] = vmlal_s8(acc[2], vget_low_s8(d1), qh);
            acc[3] = vmlal_high_s8(acc[3], d1, qv);
            acc[4] = vmlal_s8(acc[4], vget_low_s8(d2), qh);
            acc[5] = vmlal_high_s8(acc[5], d2, qv);
            acc[6] = vmlal_s8(acc[6], vget_low_s8(d3), qh);
            acc[7] = vmlal_high_s8(acc[7], d3, qv);
            acc[8] = vmlal_s8(acc[8], vget_low_s8(e0), qh);
            acc[9] = vmlal_high_s8(acc[9], e0, qv);
            acc[10] = vmlal_s8(acc[10], vget_low_s8(e1), qh);
            acc[11] = vmlal_high_s8(acc[11], e1, qv);
            acc[12] = vmlal_s8(acc[12], vget_low_s8(e2), qh);
            acc[13] = vmlal_high_s8(acc[13], e2, qv);
            acc[14] = vmlal_s8(acc[14], vget_low_s8(e3), qh);
            acc[15] = vmlal_high_s8(acc[15], e3, qv);
        }
        for (int c = 0; c < 16; ++c) vst1q_s16(out + s * 128 + 8 * c, acc[c]);
    }
}

// Phase 2 for outputs [o0, o1): the dense kernel's float epilogue, group by
// group in order (a group with no active neuron contributes exactly +0).
void cols_epilogue(const ColMat& C, const QNat& H, const int* cnt, const int16_t* gsum, int o0, int o1, float* y) {
    for (int o = o0; o < o1; o += 8) {
        float32x4_t a = vdupq_n_f32(0), b = vdupq_n_f32(0);
        for (int g = 0; g < C.ng; ++g) {
            if (!cnt[g]) continue;
            const int32x4_t sg = vdupq_n_s32(H.s[g]);
            const float dg = H.d[g];
            float16x8_t s16 = vld1q_f16(C.sc + (size_t)g * C.nout + o);
            int16x8_t v = vld1q_s16(gsum + (size_t)g * C.nout + o);
            a = vfmaq_f32(a, vcvtq_f32_s32(vsubq_s32(vmovl_s16(vget_low_s16(v)), sg)),
                          vmulq_n_f32(vcvt_f32_f16(vget_low_f16(s16)), dg));
            b = vfmaq_f32(b, vcvtq_f32_s32(vsubq_s32(vmovl_high_s16(v), sg)),
                          vmulq_n_f32(vcvt_high_f32_f16(s16), dg));
        }
        vst1q_f32(y + o, a);
        vst1q_f32(y + o + 4, b);
    }
}

// ---------------------------------------------------------------- model
struct Layer {
    TMat qkv, o, gu, down;
    std::vector<float> attn_norm, ffn_norm, q_norm, k_norm;
    RowMat gate_rows, up_rows;  // built on demand for sparse FFN modes
    ColMat down_t;
};

// FFN execution modes (per layer):
//   0 dense
//   1 up-routed:   keep neuron i if |u_i| * fac_i > thr   (dense up, gathered gate rows, sparse down)
//   2 gate-routed: keep if |silu(g_i)| * fac_i > thr     (dense gate, gathered up rows, sparse down)
//   3 static:      keep a fixed neuron list               (gathered gate+up rows, sparse down)
//   4 h-routed:    keep if |h_i| * fac_i > thr            (dense gate+up, sparse down)
enum { FFN_DENSE = 0, FFN_UP = 1, FFN_GATE = 2, FFN_STATIC = 3, FFN_H = 4 };

struct LayerCfg {
    bool skip_attn = false, skip_ffn = false;
    std::vector<float> attn_bias, ffn_bias;  // added to the sublayer output (or replaces it when skipped)
    int mode = FFN_DENSE;
    float thr = 0;
    std::vector<float> fac;      // per-neuron routing factor (empty = 1)
    std::vector<int> idx;        // static mode: kept neurons
    std::vector<uint8_t> keep;   // static mode: mask over neurons
    std::vector<int> gidx;       // static mode: idx[gidx[g] .. gidx[g+1]) lie in neuron group g
};

struct Cfg {
    std::vector<LayerCfg> L;
    bool sub_head = false;
};

// Calibration statistics (collected over every token of every forward call).
constexpr int HIST_BINS = 512, HIST_KEY0 = 103 << 4;  // bins of 1/16 octave from 2^-24
struct Stats {
    int64_t tokens = 0;
    int ang_stride = 4;
    std::vector<double> cos_sub;    // [L][2] sum of cos(x_in, x_out) for attention / FFN sublayers
    std::vector<double> ang;        // [L+1][L+1] sum of angular distance between layer-boundary states
    std::vector<int64_t> ang_n;
    std::vector<double> mean_sub;   // [L][2][D] sum of sublayer outputs
    std::vector<double> neuron;     // [L][5][F] sum |u|, |silu g|, |h|, h, h^2
    std::vector<int64_t> hist;      // [L][3][HIST_BINS] of |u|*fac, |silu g|*fac, |h|*fac
    std::vector<float> fac;         // [3][L][F] factors used for the histograms
    std::vector<float> hs;          // scratch: boundary states of sampled tokens
};

inline int hist_bin(float v) {
    uint32_t b;
    std::memcpy(&b, &v, 4);
    int k = (int)(b >> 19) - HIST_KEY0;
    return k < 0 ? 0 : k >= HIST_BINS ? HIST_BINS - 1 : k;
}

struct Model {
    int n_vocab = 0, dim = 0, n_layer = 0, n_head = 0, n_kv = 0, hd = 0, ffn = 0, ctx_train = 0;
    float eps = 1e-6f;
    std::vector<Layer> layers;
    TMat emb;  // also the tied LM head
    bool tied = true;
    TMat head;
    TMat sub;                  // vocabulary-trimmed head (draft use)
    std::vector<int> sub_ids;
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
    Cfg cfg[2];             // 0 = main model, 1 = draft (self-speculation)
    int active = 0;
    bool sparse_exec = true;  // single-token decode uses the sparse kernels (else masked-dense simulation)
    Stats* stats = nullptr;
    QNat qn_x, qn_h;
    std::vector<int> sel, act, gstart;
    std::vector<int16_t> gsum;
    std::vector<int64_t> kept;  // [L][2] FFN neurons kept / seen in sparse modes
    std::vector<float> xin;
    ~Engine() {
        for (auto& L : m.layers) {
            L.qkv.free_all();
            L.o.free_all();
            L.gu.free_all();
            L.down.free_all();
            L.gate_rows.free_all();
            L.up_rows.free_all();
            L.down_t.free_all();
        }
        m.emb.free_all();
        if (!m.tied) m.head.free_all();
        m.sub.free_all();
        delete stats;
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

// G queries against one fp16 K row at once: per query the same operations in the same order as
// the single-query dot product (two FMA chains over i ascending, then add + horizontal sum, then
// scale), so bit-identical; the row is converted once and G independent chains hide FMA latency.
template <int G>
inline void dot_g_f16(const float* const* q, const __fp16* k, int n, float scale, float* const* out, int t) {
    float32x4_t a0[G], a1[G];
    for (int g = 0; g < G; ++g) a0[g] = a1[g] = vdupq_n_f32(0);
    for (int i = 0; i < n; i += 8) {
        float16x8_t kk = vld1q_f16(k + i);
        float32x4_t lo = vcvt_f32_f16(vget_low_f16(kk)), hi = vcvt_high_f32_f16(kk);
#pragma unroll
        for (int g = 0; g < G; ++g) {
            a0[g] = vfmaq_f32(a0[g], vld1q_f32(q[g] + i), lo);
            a1[g] = vfmaq_f32(a1[g], vld1q_f32(q[g] + i + 4), hi);
        }
    }
    for (int g = 0; g < G; ++g) out[g][t] = vaddvq_f32(vaddq_f32(a0[g], a1[g])) * scale;
}

// Causal attention of nq queries that share one KV head of one sequence; query
// j sees positions [0, Tq[j]) with Tq non-decreasing in j.  S: nq x Tmax scratch.
void attend_shared(const float* const* qp, const int* Tq, int nq, const __fp16* Kb, const __fp16* Vb, int HD,
                   float scale, float* S, float* const* Op) {
    const int Tmax = Tq[nq - 1];
    float* Sp[64];
    for (int j = 0; j < nq; ++j) Sp[j] = S + (size_t)j * Tmax;
    int js = 0;
    for (int t = 0; t < Tmax; ++t) {
        while (Tq[js] <= t) ++js;
        const __fp16* kr = Kb + (size_t)t * HD;
        int j = js;
        for (; j + 4 <= nq; j += 4) dot_g_f16<4>(qp + j, kr, HD, scale, Sp + j, t);
        switch (nq - j) {
            case 3: dot_g_f16<3>(qp + j, kr, HD, scale, Sp + j, t); break;
            case 2: dot_g_f16<2>(qp + j, kr, HD, scale, Sp + j, t); break;
            case 1: dot_g_f16<1>(qp + j, kr, HD, scale, Sp + j, t); break;
        }
    }
    float inv[64];
    for (int j = 0; j < nq; ++j) {
        float* Sr = Sp[j];
        float mx = -INFINITY;
        for (int t = 0; t < Tq[j]; ++t) mx = std::max(mx, Sr[t]);
        float sum = 0;
        for (int t = 0; t < Tq[j]; ++t) {
            float e = std::exp(Sr[t] - mx);
            Sr[t] = e;
            sum += e;
        }
        inv[j] = 1.0f / sum;
        for (int t = 0; t < Tq[j]; ++t) Sr[t] *= inv[j];
    }
    // P.V with the outputs in registers: 32 dims of 2 queries per pass over t.  Every output element
    // still accumulates fma(o, v[t], p[t]) for t = 0, 1, ... from 0, exactly as the
    // single-query o += p[t] * v[t] loop did.
    for (int c = 0; c < HD; c += 32) {
        for (int j = 0; j < nq; j += 2) {
            const bool two = j + 1 < nq;
            const float* p0 = Sp[j];
            const float* p1 = two ? Sp[j + 1] : nullptr;
            const int T0 = Tq[j], T1 = two ? Tq[j + 1] : T0;
            float32x4_t A0[8], A1[8];
            for (int k = 0; k < 8; ++k) A0[k] = A1[k] = vdupq_n_f32(0);
            const __fp16* vr = Vb + c;
            int t = 0;
            if (two)
                for (; t < T0; ++t, vr += HD) {
                    float32x4_t v[8];
                    for (int k = 0; k < 4; ++k) {
                        float16x8_t vv = vld1q_f16(vr + 8 * k);
                        v[2 * k] = vcvt_f32_f16(vget_low_f16(vv));
                        v[2 * k + 1] = vcvt_high_f32_f16(vv);
                    }
                    const float a0 = p0[t], a1 = p1[t];
#pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        A0[k] = vfmaq_n_f32(A0[k], v[k], a0);
                        A1[k] = vfmaq_n_f32(A1[k], v[k], a1);
                    }
                }
            float32x4_t* AL = two ? A1 : A0;
            const float* pl = two ? p1 : p0;
            for (; t < T1; ++t, vr += HD) {
                const float a = pl[t];
                for (int k = 0; k < 4; ++k) {
                    float16x8_t vv = vld1q_f16(vr + 8 * k);
                    AL[2 * k] = vfmaq_n_f32(AL[2 * k], vcvt_f32_f16(vget_low_f16(vv)), a);
                    AL[2 * k + 1] = vfmaq_n_f32(AL[2 * k + 1], vcvt_high_f32_f16(vv), a);
                }
            }
            for (int k = 0; k < 8; ++k) {
                vst1q_f32(Op[j] + c + 4 * k, A0[k]);
                if (two) vst1q_f32(Op[j + 1] + c + 4 * k, A1[k]);
            }
        }
    }
}

// Constant added to a sublayer's output (replaces a skipped sublayer, or compensates pruned neurons).
inline void add_bias(float* x, const std::vector<float>& b, int n, int D) {
    if (b.empty()) return;
    for (int i = 0; i < n; ++i)
        for (int d = 0; d < D; ++d) x[(size_t)i * D + d] += b[d];
}

inline float silu_mul(float g, float u) { return g / (1.0f + std::exp(-g)) * u; }

// Accumulate per-neuron statistics and routing-score histograms for one token.
void stats_ffn(Stats& S, int l, int n_layer, int F, const float* g, const float* u, const float* h) {
    double* N = &S.neuron[(size_t)l * 5 * F];
    int64_t* Hh = &S.hist[(size_t)l * 3 * HIST_BINS];
    const float* fu = &S.fac[((size_t)0 * n_layer + l) * F];
    const float* fg = &S.fac[((size_t)1 * n_layer + l) * F];
    const float* fh = &S.fac[((size_t)2 * n_layer + l) * F];
    for (int j = 0; j < F; ++j) {
        float sg = g[j] / (1.0f + std::exp(-g[j]));
        float au = std::fabs(u[j]), ag = std::fabs(sg), ah = std::fabs(h[j]);
        N[j] += au;
        N[F + j] += ag;
        N[2 * F + j] += ah;
        N[3 * F + j] += h[j];
        N[4 * F + j] += (double)h[j] * h[j];
        Hh[hist_bin(au * fu[j])]++;
        Hh[HIST_BINS + hist_bin(ag * fg[j])]++;
        Hh[2 * HIST_BINS + hist_bin(ah * fh[j])]++;
    }
}

inline double cosine(const float* a, const float* b, int n) {
    double ab = 0, aa = 0, bb = 0;
    for (int i = 0; i < n; ++i) {
        ab += (double)a[i] * b[i];
        aa += (double)a[i] * a[i];
        bb += (double)b[i] * b[i];
    }
    return ab / std::sqrt(aa * bb + 1e-30);
}

// Prepare sparse layouts a layer's FFN mode needs (idempotent).
void ensure_layouts(Engine& E, int l, int mode) {
    Layer& L = E.m.layers[l];
    const int F = E.m.ffn;
    if (mode == FFN_DENSE) return;
    if (!L.down_t.codes) build_cols(*E.pool, L.down, L.down_t);
    if ((mode == FFN_UP || mode == FFN_STATIC) && !L.gate_rows.codes) build_rows(*E.pool, L.gu, 0, F, L.gate_rows);
    if ((mode == FFN_GATE || mode == FFN_STATIC) && !L.up_rows.codes) build_rows(*E.pool, L.gu, F, F, L.up_rows);
}

// Keep test of the activation-sparsity modes (identical in both paths).
inline bool ffn_keep(const LayerCfg& C, int j, float g, float u, float h) {
    const float f = C.fac.empty() ? 1.0f : C.fac[j];
    switch (C.mode) {
        case FFN_UP: return std::fabs(u) * f > C.thr;
        case FFN_GATE: return std::fabs(g / (1.0f + std::exp(-g))) * f > C.thr;
        case FFN_STATIC: return C.keep[j] != 0;
        case FFN_H: return std::fabs(h) * f > C.thr;
        default: return true;
    }
}

// FFN of one layer: E.xn holds the normed input, E.qa its quantization; output in E.tmp.
// Profile slots: 5 gate/up GEMV, 6 SwiGLU+quant (sparse: fused group task), 7 down.
void ffn_block(Engine& E, int l, const LayerCfg& C, int n, clk::time_point& tp) {
    Model& M = E.m;
    Layer& L = M.layers[l];
    Pool& P = *E.pool;
    const int D = M.dim, F = M.ffn, ng = F / QK;
    const bool sparse = C.mode != FFN_DENSE && n == 1 && E.sparse_exec && !E.stats && L.down_t.codes &&
                        (C.mode == FFN_H || C.mode == FFN_GATE || L.gate_rows.codes) &&
                        (C.mode == FFN_H || C.mode == FFN_UP || L.up_rows.codes);
    if (!sparse) {
        // ---- dense / masked-dense simulation path (any n)
        matmul(P, L.gu, E.qa, E.gu.data(), 2 * F);
        E.prof[5] += ms_since(tp);
        auto row = [&](int i, int j0, int j1) {
            const float* g = &E.gu[(size_t)i * 2 * F];
            const float* u = g + F;
            float* h = &E.hbuf[(size_t)i * F];
            int64_t kept = 0;
            for (int j = j0; j < j1; ++j) {
                h[j] = silu_mul(g[j], u[j]);
                if (C.mode != FFN_DENSE) {
                    if (ffn_keep(C, j, g[j], u[j], h[j]))
                        ++kept;
                    else
                        h[j] = 0.0f;
                }
            }
            if (C.mode != FFN_DENSE) __atomic_fetch_add(&E.kept[(size_t)l * 2], kept, __ATOMIC_RELAXED);
        };
        if (C.mode != FFN_DENSE) E.kept[(size_t)l * 2 + 1] += (int64_t)n * F;
        if (E.stats) {
            for (int i = 0; i < n; ++i) {
                const float* g = &E.gu[(size_t)i * 2 * F];
                float* h = &E.hbuf[(size_t)i * F];
                for (int j = 0; j < F; ++j) h[j] = silu_mul(g[j], g[F + j]);
                stats_ffn(*E.stats, l, M.n_layer, F, g, g + F, h);
                if (C.mode != FFN_DENSE) row(i, 0, F);
            }
            quantize_acts(P, E.hbuf.data(), F, n, F, E.qa);
        } else if (n == 1) {
            E.qa.ensure(1, ng);
            E.qa.n = E.qa.np = 1;
            E.qa.nb = ng;
            parallel_for(P, ng, [&](int g, int) {
                row(0, g * QK, (g + 1) * QK);
                qact_block_n1(&E.hbuf[(size_t)g * QK], g, E.qa);
            });
        } else if (n < 8) {
            // few tokens (speculative verify): one task per (token pair, 128-group), as for n == 1
            qact_shape(E.qa, n, ng);
            parallel_for(P, E.qa.np * ng, [&](int t, int) {
                const int p = t / ng, g = t % ng;
                row(2 * p, g * QK, (g + 1) * QK);
                if (2 * p + 1 < n) row(2 * p + 1, g * QK, (g + 1) * QK);
                qact_pair_block(E.hbuf.data(), F, p, g, E.qa);
            });
        } else {
            parallel_for(P, n, [&](int i, int) { row(i, 0, F); });
            quantize_acts(P, E.hbuf.data(), F, n, F, E.qa);
        }
        E.prof[6] += ms_since(tp);
        matmul(P, L.down, E.qa, E.tmp.data(), D);
        E.prof[7] += ms_since(tp);
        return;
    }
    // ---- sparse single-token path, bit-identical to the simulation above.
    // One task per 128-neuron group: select, gather the missing gate/up rows,
    // SwiGLU, quantize the group, and accumulate its exact int16 down sums.
    float* gb = E.gu.data();
    float* ub = gb + F;
    if (C.mode == FFN_H) matmul(P, L.gu, E.qa, gb, 2 * F);
    if (C.mode == FFN_UP) matmul_range(P, L.gu, E.qa, gb, F / 4, F / 2);
    if (C.mode == FFN_GATE) matmul_range(P, L.gu, E.qa, gb, 0, F / 4);
    if (C.mode != FFN_H) E.qn_x.quant(E.xn.data(), D);
    E.prof[5] += ms_since(tp);
    QNat& H = E.qn_h;
    H.q.resize(F);
    H.d.resize(ng);
    H.s.resize(ng);
    E.act.resize(F);
    E.gstart.resize(ng);
    E.gsum.resize((size_t)ng * D);
    parallel_for(P, ng, [&](int g, int) {
        const int j0 = g * QK;
        int sel[QK], ns = 0;
        alignas(16) float hl[QK];
        std::memset(hl, 0, sizeof(hl));
        if (C.mode == FFN_STATIC) {
            for (int k = C.gidx[g]; k < C.gidx[g + 1]; ++k) sel[ns++] = C.idx[k];
        } else if (C.mode == FFN_UP || C.mode == FFN_GATE) {
            for (int j = j0; j < j0 + QK; ++j) {
                sel[ns] = j;
                ns += ffn_keep(C, j, gb[j], ub[j], 0.0f);
            }
        }
        if (C.mode == FFN_UP || C.mode == FFN_STATIC) rows_gemv(L.gate_rows, E.qn_x, sel, 0, ns, gb);
        if (C.mode == FFN_GATE || C.mode == FFN_STATIC) rows_gemv(L.up_rows, E.qn_x, sel, 0, ns, ub);
        if (C.mode == FFN_H) {
            for (int j = j0; j < j0 + QK; ++j) {
                float v = silu_mul(gb[j], ub[j]);
                if (ffn_keep(C, j, gb[j], ub[j], v)) {
                    hl[j - j0] = v;
                    ++ns;
                }
            }
        } else {
            for (int k = 0; k < ns; ++k) hl[sel[k] - j0] = silu_mul(gb[sel[k]], ub[sel[k]]);
        }
        int8_t* q = &H.q[j0];
        quant_block(hl, q, H.d[g], H.s[g]);
        int* al = &E.act[j0];
        int na = 0;
        for (int i = 0; i < QK; ++i) {
            al[na] = i;
            na += q[i] != 0;
        }
        E.gstart[g] = na;
        if (na) cols_group(L.down_t, q, al, na, g, &E.gsum[(size_t)g * D]);
        __atomic_fetch_add(&E.kept[(size_t)l * 2], (int64_t)ns, __ATOMIC_RELAXED);
    });
    E.kept[(size_t)l * 2 + 1] += F;
    E.prof[6] += ms_since(tp);
    parallel_for(P, D / 128, [&](int t, int) {
        cols_epilogue(L.down_t, H, E.gstart.data(), E.gsum.data(), t * 128, t * 128 + 128, E.tmp.data());
    });
    E.prof[7] += ms_since(tp);
}

void stats_boundary(Engine& E, int b, int n) {
    Stats& S = *E.stats;
    const int D = E.m.dim;
    for (int i = 0, k = 0; i < n; i += S.ang_stride, ++k)
        std::memcpy(&S.hs[((size_t)b * ((n + S.ang_stride - 1) / S.ang_stride) + k) * D], &E.x[(size_t)i * D],
                    D * sizeof(float));
}

void stats_finish(Engine& E, int n) {
    Stats& S = *E.stats;
    const int D = E.m.dim, NL = E.m.n_layer + 1, nt = (n + S.ang_stride - 1) / S.ang_stride;
    parallel_for(*E.pool, NL, [&](int a, int) {
        for (int b = a + 1; b < NL; ++b) {
            double acc = 0;
            for (int k = 0; k < nt; ++k) {
                double c = cosine(&S.hs[((size_t)a * nt + k) * D], &S.hs[((size_t)b * nt + k) * D], D);
                acc += std::acos(std::max(-1.0, std::min(1.0, c))) / M_PI;
            }
            S.ang[(size_t)a * NL + b] += acc;
            S.ang_n[(size_t)a * NL + b] += nt;
        }
    });
    S.tokens += n;
}

// One forward step over a micro-batch of entries (seq, token, pos).
void forward(Engine& E, int n, const int* seq, const int* tok, const int* pos, int n_out, const int* out_rows,
             float* logits, int* argmax) {
    Model& M = E.m;
    Pool& P = *E.pool;
    E.ensure_batch(n);
    const Cfg& CF = E.cfg[E.active];
    Stats* ST = E.stats;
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
    // runs of consecutive positions of one sequence (speculative verify, prefill) share K/V reads;
    // at most g_att_q queries (tokens x heads of a KV group) per task keeps enough tasks for the pool
    static const int g_att_q = getenv("DM_ATT_Q") ? std::max(1, std::min(64, atoi(getenv("DM_ATT_Q")))) : 8;
    std::vector<int> runs;
    const int run_cap = std::max(1, g_att_q / grp);
    for (int i = 0; i < n; ++i)
        if (i == 0 || seq[i] != seq[i - 1] || pos[i] != pos[i - 1] + 1 || i - runs.back() >= run_cap)
            runs.push_back(i);
    runs.push_back(n);
    const int nrun = (int)runs.size() - 1;
    int nthreads = P.size();
    if ((int)E.tscratch.size() < nthreads) E.tscratch.resize(nthreads);
    if (ST) {
        size_t need = (size_t)(M.n_layer + 1) * ((n + ST->ang_stride - 1) / ST->ang_stride) * D;
        if (ST->hs.size() < need) ST->hs.resize(need);
        stats_boundary(E, 0, n);
        E.xin.resize((size_t)n * D);
    }
    E.prof[0] += ms_since(tp);
    for (int l = 0; l < M.n_layer; ++l) {
        Layer& L = M.layers[l];
        __fp16* Kc = E.kv.k[l];
        __fp16* Vc = E.kv.v[l];
        const LayerCfg& C = CF.L[l];
        if (ST) std::memcpy(E.xin.data(), E.x.data(), (size_t)n * D * sizeof(float));
        if (C.skip_attn) {
            add_bias(E.x.data(), C.attn_bias, n, D);
        } else {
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
            // attention: task = (run of consecutive positions of one sequence, kv head); the run's
            // tokens x grp query heads share each K/V row (attend_shared, bit-identical per query)
            parallel_for(P, nrun * KVH, [&](int task, int tid) {
                const int ri = task / KVH, g = task % KVH;
                const int i0 = runs[ri], m = runs[ri + 1] - i0, nq = m * grp;
                const int Tmax = pos[i0 + m - 1] + 1;
                auto& sc = E.tscratch[tid];
                const size_t need = (size_t)nq * Tmax + (size_t)nq * HD + 64;
                if (sc.size() < need) sc.resize(need);
                float* S = sc.data();
                float* O = S + (size_t)nq * Tmax;
                const float* qp[64];
                float* Op[64];
                int Tq[64];
                for (int j = 0; j < nq; ++j) {
                    const int i = i0 + j / grp, r = j % grp;
                    qp[j] = &E.qkv[(size_t)i * QKVD] + (size_t)(g * grp + r) * HD;
                    Tq[j] = pos[i] + 1;
                    Op[j] = O + (size_t)j * HD;
                }
                const __fp16* Kb = Kc + ((size_t)seq[i0] * KVH + g) * ctx * HD;
                const __fp16* Vb = Vc + ((size_t)seq[i0] * KVH + g) * ctx * HD;
                attend_shared(qp, Tq, nq, Kb, Vb, HD, scale, S, Op);
                for (int j = 0; j < nq; ++j)
                    std::memcpy(&E.att[(size_t)(i0 + j / grp) * QD + (size_t)(g * grp + j % grp) * HD], Op[j],
                                HD * sizeof(float));
            });
            E.prof[3] += ms_since(tp);
            quantize_acts(P, E.att.data(), QD, n, QD, E.qa);
            matmul(P, L.o, E.qa, E.tmp.data(), D);
            E.prof[4] += ms_since(tp);
            for (size_t z = 0; z < (size_t)n * D; ++z) E.x[z] += E.tmp[z];
            add_bias(E.x.data(), C.attn_bias, n, D);
            if (ST)
                for (int i = 0; i < n; ++i) {
                    ST->cos_sub[(size_t)l * 2] += cosine(&E.xin[(size_t)i * D], &E.x[(size_t)i * D], D);
                    double* ms = &ST->mean_sub[(size_t)l * 2 * D];
                    for (int d = 0; d < D; ++d) ms[d] += E.tmp[(size_t)i * D + d];
                }
        }
        if (ST) std::memcpy(E.xin.data(), E.x.data(), (size_t)n * D * sizeof(float));
        if (C.skip_ffn) {
            add_bias(E.x.data(), C.ffn_bias, n, D);
        } else {
            for (int i = 0; i < n; ++i)
                rmsnorm(&E.x[(size_t)i * D], L.ffn_norm.data(), &E.xn[(size_t)i * D], D, M.eps);
            quantize_acts(P, E.xn.data(), D, n, D, E.qa);
            E.prof[9] += ms_since(tp);
            ffn_block(E, l, C, n, tp);
            for (size_t z = 0; z < (size_t)n * D; ++z) E.x[z] += E.tmp[z];
            add_bias(E.x.data(), C.ffn_bias, n, D);
            if (ST)
                for (int i = 0; i < n; ++i) {
                    ST->cos_sub[(size_t)l * 2 + 1] += cosine(&E.xin[(size_t)i * D], &E.x[(size_t)i * D], D);
                    double* ms = &ST->mean_sub[((size_t)l * 2 + 1) * D];
                    for (int d = 0; d < D; ++d) ms[d] += E.tmp[(size_t)i * D + d];
                }
        }
        if (ST) stats_boundary(E, l + 1, n);
    }
    if (ST) stats_finish(E, n);
    if (n_out <= 0) return;
    const bool use_sub = CF.sub_head && M.sub.rows > 0;
    const TMat& Hd = use_sub ? M.sub : M.tied ? M.emb : M.head;
    const int VP = Hd.nq * 4, NV = use_sub ? M.sub.rows : M.n_vocab;
    for (int o = 0; o < n_out; ++o)
        rmsnorm(&E.x[(size_t)out_rows[o] * D], M.out_norm.data(), &E.xn[(size_t)o * D], D, M.eps);
    if (E.logits_pad.size() < (size_t)n_out * VP) E.logits_pad.resize((size_t)n_out * VP);
    quantize_acts(P, E.xn.data(), D, n_out, D, E.qa);
    matmul(P, Hd, E.qa, E.logits_pad.data(), VP);
    for (int o = 0; o < n_out; ++o) {
        const float* lp = &E.logits_pad[(size_t)o * VP];
        if (logits && !use_sub) std::memcpy(logits + (size_t)o * M.n_vocab, lp, (size_t)M.n_vocab * sizeof(float));
        if (logits && use_sub) {
            float* lo = logits + (size_t)o * M.n_vocab;
            std::fill(lo, lo + M.n_vocab, -1e30f);
            for (int v = 0; v < NV; ++v) lo[M.sub_ids[v]] = lp[v];
        }
        if (argmax) {
            int best = 0;
            float bv = lp[0];
            for (int v = 1; v < NV; ++v)
                if (lp[v] > bv) {
                    bv = lp[v];
                    best = v;
                }
            argmax[o] = use_sub ? M.sub_ids[best] : best;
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
        if (M.hd % 32 || M.dim % QK || M.ffn % QK || (M.n_head * M.hd) % QK)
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
        E->cfg[0].L.resize(M.n_layer);
        E->cfg[1].L.resize(M.n_layer);
        E->kept.assign((size_t)M.n_layer * 2, 0);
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

// ================================================================ pruning / sparsity / scoring API
namespace {
LayerCfg* layer_cfg(Engine* E, int p, int l) {
    if (p < 0 || p > 1 || l < 0 || l >= E->m.n_layer) return nullptr;
    return &E->cfg[p].L[l];
}

// Chunked LM head over selected rows: per row log p(target) and argmax, never
// materialising more than CH x vocab logits.
void head_score(Engine& E, int n_out, const int* rows, const int* target, float* logprob, int* argmax) {
    Model& M = E.m;
    Pool& P = *E.pool;
    const TMat& Hd = M.tied ? M.emb : M.head;
    const int VP = Hd.nq * 4, D = M.dim, NV = M.n_vocab, CH = 64;
    for (int o0 = 0; o0 < n_out; o0 += CH) {
        const int m = std::min(CH, n_out - o0);
        for (int o = 0; o < m; ++o)
            rmsnorm(&E.x[(size_t)rows[o0 + o] * D], M.out_norm.data(), &E.xn[(size_t)o * D], D, M.eps);
        if (E.logits_pad.size() < (size_t)m * VP) E.logits_pad.resize((size_t)m * VP);
        quantize_acts(P, E.xn.data(), D, m, D, E.qa);
        matmul(P, Hd, E.qa, E.logits_pad.data(), VP);
        parallel_for(P, m, [&](int o, int) {
            const float* lp = &E.logits_pad[(size_t)o * VP];
            int best = 0;
            float bv = lp[0];
            for (int v = 1; v < NV; ++v)
                if (lp[v] > bv) {
                    bv = lp[v];
                    best = v;
                }
            double sum = 0;
            for (int v = 0; v < NV; ++v) sum += std::exp((double)(lp[v] - bv));
            if (argmax) argmax[o0 + o] = best;
            if (logprob) logprob[o0 + o] = (float)((double)lp[target[o0 + o]] - bv - std::log(sum));
        });
    }
}
}  // namespace

// Select the active profile (0 = main, 1 = draft); returns the previous one.
DM_API int dm_cfg_select(void* h, int p) {
    Engine* E = static_cast<Engine*>(h);
    int prev = E->active;
    if (p == 0 || p == 1) E->active = p;
    return prev;
}

// Reset a profile to the dense model.
DM_API int dm_cfg_reset(void* h, int p) {
    Engine* E = static_cast<Engine*>(h);
    if (p < 0 || p > 1) return -1;
    E->cfg[p].L.assign(E->m.n_layer, LayerCfg());
    E->cfg[p].sub_head = false;
    return 0;
}

DM_API int dm_cfg_skip(void* h, int p, int l, int skip_attn, int skip_ffn) {
    LayerCfg* C = layer_cfg(static_cast<Engine*>(h), p, l);
    if (!C) return -1;
    C->skip_attn = skip_attn != 0;
    C->skip_ffn = skip_ffn != 0;
    return 0;
}

// Bias (dim floats) added to a sublayer's output, or standing in for it when skipped
// (which: 0 attention, 1 FFN); NULL clears.
DM_API int dm_cfg_bias(void* h, int p, int l, int which, const float* v) {
    Engine* E = static_cast<Engine*>(h);
    LayerCfg* C = layer_cfg(E, p, l);
    if (!C || which < 0 || which > 1) return -1;
    auto& b = which == 0 ? C->attn_bias : C->ffn_bias;
    if (v)
        b.assign(v, v + E->m.dim);
    else
        b.clear();
    return 0;
}

// FFN mode for one layer (see FFN_* above).  fac: ffn floats or NULL; idx: kept neurons (static mode).
DM_API int dm_cfg_ffn(void* h, int p, int l, int mode, float thr, const float* fac, const int* idx, int n_idx,
                      char* err, int errlen) {
    Engine* E = static_cast<Engine*>(h);
    LayerCfg* C = layer_cfg(E, p, l);
    const int F = E->m.ffn;
    if (!C || mode < FFN_DENSE || mode > FFN_H) {
        set_err(err, errlen, "bad profile/layer/mode");
        return -1;
    }
    try {
        C->mode = mode;
        C->thr = thr;
        if (fac)
            C->fac.assign(fac, fac + F);
        else
            C->fac.clear();
        C->idx.clear();
        C->keep.clear();
        if (mode == FFN_STATIC) {
            C->keep.assign(F, 0);
            for (int k = 0; k < n_idx; ++k) {
                if (idx[k] < 0 || idx[k] >= F) throw std::runtime_error("neuron index out of range");
                C->keep[idx[k]] = 1;
            }
            for (int j = 0; j < F; ++j)
                if (C->keep[j]) C->idx.push_back(j);
            C->gidx.assign(F / QK + 1, 0);
            for (int g = 0, k = 0; g <= F / QK; ++g) {
                while (k < (int)C->idx.size() && C->idx[k] < g * QK) ++k;
                C->gidx[g] = k;
            }
        }
        ensure_layouts(*E, l, mode);
    } catch (const std::exception& ex) {
        C->mode = FFN_DENSE;
        set_err(err, errlen, ex.what());
        return -1;
    }
    return 0;
}

// Install a vocabulary subset for the trimmed head (n = 0 removes it).
DM_API int dm_set_subhead(void* h, const int* ids, int n, char* err, int errlen) {
    Engine* E = static_cast<Engine*>(h);
    Model& M = E->m;
    try {
        M.sub.free_all();
        M.sub = TMat();
        M.sub_ids.clear();
        if (n <= 0) return 0;
        for (int i = 0; i < n; ++i)
            if (ids[i] < 0 || ids[i] >= M.n_vocab) throw std::runtime_error("token id out of range");
        M.sub_ids.assign(ids, ids + n);
        tmat_gather(*E->pool, M.tied ? M.emb : M.head, ids, n, M.sub);
    } catch (const std::exception& ex) {
        set_err(err, errlen, ex.what());
        return -1;
    }
    return 0;
}

DM_API int dm_cfg_subhead(void* h, int p, int on) {
    Engine* E = static_cast<Engine*>(h);
    if (p < 0 || p > 1) return -1;
    E->cfg[p].sub_head = on != 0;
    return 0;
}

// Per layer [kept, seen] FFN neuron counts of sparse modes since the last reset (2*L int64).
DM_API int dm_sparse_counts(void* h, int64_t* out, int reset) {
    Engine* E = static_cast<Engine*>(h);
    if (out) std::copy(E->kept.begin(), E->kept.end(), out);
    if (reset) std::fill(E->kept.begin(), E->kept.end(), 0);
    return (int)E->kept.size();
}

// 1: single-token decode runs the sparse kernels; 0: masked-dense simulation (same numbers).
DM_API void dm_sparse_exec(void* h, int on) { static_cast<Engine*>(h)->sparse_exec = on != 0; }

// Bytes held by sparse-FFN layouts and the trimmed head.
DM_API double dm_extra_bytes(void* h) {
    Engine* E = static_cast<Engine*>(h);
    double b = (double)E->m.sub.bytes();
    for (auto& L : E->m.layers) b += (double)L.gate_rows.bytes() + L.up_rows.bytes() + L.down_t.bytes();
    return b;
}

// Start collecting calibration statistics (resets them); forward then uses the simulation path.
DM_API int dm_stats_begin(void* h, int ang_stride) {
    Engine* E = static_cast<Engine*>(h);
    const Model& M = E->m;
    delete E->stats;
    auto* S = new Stats();
    const int L = M.n_layer, NL = L + 1;
    S->ang_stride = std::max(1, ang_stride);
    S->cos_sub.assign((size_t)L * 2, 0);
    S->ang.assign((size_t)NL * NL, 0);
    S->ang_n.assign((size_t)NL * NL, 0);
    S->mean_sub.assign((size_t)L * 2 * M.dim, 0);
    S->neuron.assign((size_t)L * 5 * M.ffn, 0);
    S->hist.assign((size_t)L * 3 * HIST_BINS, 0);
    S->fac.assign((size_t)3 * L * M.ffn, 1.0f);
    E->stats = S;
    return 0;
}

// Routing factors used by the histograms (kind 0: |u|, 1: |silu g|, 2: |h|).
DM_API int dm_stats_fac(void* h, int kind, int l, const float* fac) {
    Engine* E = static_cast<Engine*>(h);
    if (!E->stats || kind < 0 || kind > 2 || l < 0 || l >= E->m.n_layer) return -1;
    std::memcpy(&E->stats->fac[((size_t)kind * E->m.n_layer + l) * E->m.ffn], fac, (size_t)E->m.ffn * 4);
    return 0;
}

DM_API void dm_stats_end(void* h) {
    Engine* E = static_cast<Engine*>(h);
    delete E->stats;
    E->stats = nullptr;
}

// Copy statistics as doubles.  what: 0 tokens, 1 cos_sub [L][2], 2 mean angular distance [L+1][L+1],
// 3 sum of sublayer outputs [L][2][D], 4 neuron sums [L][5][F], 5 histograms [L][3][512].
DM_API int64_t dm_stats_get(void* h, int what, double* out) {
    Engine* E = static_cast<Engine*>(h);
    const Stats* S = E->stats;
    if (!S) return -1;
    switch (what) {
        case 0: out[0] = (double)S->tokens; return 1;
        case 1: std::copy(S->cos_sub.begin(), S->cos_sub.end(), out); return (int64_t)S->cos_sub.size();
        case 2:
            for (size_t i = 0; i < S->ang.size(); ++i) out[i] = S->ang_n[i] ? S->ang[i] / S->ang_n[i] : 0.0;
            return (int64_t)S->ang.size();
        case 3: std::copy(S->mean_sub.begin(), S->mean_sub.end(), out); return (int64_t)S->mean_sub.size();
        case 4: std::copy(S->neuron.begin(), S->neuron.end(), out); return (int64_t)S->neuron.size();
        case 5:
            for (size_t i = 0; i < S->hist.size(); ++i) out[i] = (double)S->hist[i];
            return (int64_t)S->hist.size();
        default: return -1;
    }
}

// Forward entries like dm_decode, then for each out row: log p(target) and argmax (chunked head).
DM_API int dm_score(void* h, int n, const int* seq, const int* tok, const int* pos, int n_out, const int* out_rows,
                    const int* target, float* logprob, int* argmax, char* err, int errlen) {
    Engine* E = static_cast<Engine*>(h);
    const Model& M = E->m;
    if (E->kv.ctx == 0) {
        set_err(err, errlen, "KV cache not allocated");
        return -1;
    }
    for (int i = 0; i < n; ++i)
        if (seq[i] < 0 || seq[i] >= E->kv.n_seq || pos[i] < 0 || pos[i] >= E->kv.ctx || tok[i] < 0 ||
            tok[i] >= M.n_vocab) {
            set_err(err, errlen, "entry out of range (seq/pos/token)");
            return -1;
        }
    for (int o = 0; o < n_out; ++o)
        if (out_rows[o] < 0 || out_rows[o] >= n || target[o] < 0 || target[o] >= M.n_vocab) {
            set_err(err, errlen, "out_rows/target out of range");
            return -1;
        }
    try {
        auto t0 = std::chrono::steady_clock::now();
        forward(*E, n, seq, tok, pos, 0, nullptr, nullptr, nullptr);
        if (n_out > 0) head_score(*E, n_out, out_rows, target, logprob, argmax);
        E->last_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    } catch (const std::exception& ex) {
        set_err(err, errlen, ex.what());
        return -1;
    }
    return 0;
}

// y = W x for one layer matrix (0 qkv, 1 o, 2 gate_up, 3 down) with the kernel's int8 activations.
DM_API int dm_matvec(void* h, int l, int which, const float* x, float* y) {
    Engine* E = static_cast<Engine*>(h);
    if (l < 0 || l >= E->m.n_layer || which < 0 || which > 3) return -1;
    const Layer& L = E->m.layers[l];
    const TMat& W = which == 0 ? L.qkv : which == 1 ? L.o : which == 2 ? L.gu : L.down;
    QAct A;
    quantize_acts(*E->pool, x, W.cols, 1, W.cols, A);
    std::vector<float> Y((size_t)W.nq * 4);
    matmul(*E->pool, W, A, Y.data(), W.nq * 4);
    std::memcpy(y, Y.data(), (size_t)W.rows * sizeof(float));
    return W.rows;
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
