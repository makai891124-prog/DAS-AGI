// CUDA kernels for the quaternion HyperWorld primitives.
//
// The scan  h_t = c_t h_{t-1} + b_t  is associative in the pair (c, b):
//   (c2, b2) o (c1, b1) = (c2 c1, c2 b1 + b2).
// Long sequences are cut into S chunks per lane:  (1) every chunk reduces to one pair,
// (2) one thread per lane chains the chunk pairs into per-chunk carry-in states,
// (3) every chunk re-runs its recurrence from its carry-in and writes the states.
// With S = 1 only phase 3 runs.  The adjoint  G_t = gh_t + conj(c_{t+1}) G_{t+1}  is the same
// recurrence in reverse time, so the same three phases serve the backward pass.
#include "hw_kernels.h"

namespace hw {
namespace {

template <typename T>
struct Q {
  T w, x, y, z;
};

template <typename T>
__device__ __forceinline__ Q<T> qzero() {
  return Q<T>{T(0), T(0), T(0), T(0)};
}
template <typename T>
__device__ __forceinline__ Q<T> qone() {
  return Q<T>{T(1), T(0), T(0), T(0)};
}
template <typename T>
__device__ __forceinline__ Q<T> qmul(const Q<T>& a, const Q<T>& b) {
  Q<T> r;
  r.w = a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z;
  r.x = a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y;
  r.y = a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x;
  r.z = a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w;
  return r;
}
template <typename T>
__device__ __forceinline__ Q<T> qadd(const Q<T>& a, const Q<T>& b) {
  return Q<T>{a.w + b.w, a.x + b.x, a.y + b.y, a.z + b.z};
}
template <typename T>
__device__ __forceinline__ Q<T> qconj(const Q<T>& a) {
  return Q<T>{a.w, -a.x, -a.y, -a.z};
}

template <typename T>
__device__ __forceinline__ Q<T> ldq(const T* p) {
  return Q<T>{p[0], p[1], p[2], p[3]};
}
template <>
__device__ __forceinline__ Q<float> ldq<float>(const float* p) {
  float4 v = *reinterpret_cast<const float4*>(p);
  return Q<float>{v.x, v.y, v.z, v.w};
}
template <typename T>
__device__ __forceinline__ void stq(T* p, const Q<T>& q) {
  p[0] = q.w;
  p[1] = q.x;
  p[2] = q.y;
  p[3] = q.z;
}
template <>
__device__ __forceinline__ void stq<float>(float* p, const Q<float>& q) {
  *reinterpret_cast<float4*>(p) = make_float4(q.w, q.x, q.y, q.z);
}

constexpr int kBlock = 128;

// Step index i counts in processing order: t = i (forward) or T-1-i (adjoint).
template <typename T, bool BWD>
__device__ __forceinline__ void coef_input(const T* c, const T* u, long base, long K, long Tn, long i, Q<T>& a,
                                           Q<T>& in) {
  if (!BWD) {
    long e = (base + i * K) * 4;
    a = ldq<T>(c + e);
    in = u ? ldq<T>(u + e) : qzero<T>();
  } else {
    long t = Tn - 1 - i;
    a = (t + 1 < Tn) ? qconj(ldq<T>(c + (base + (t + 1) * K) * 4)) : qzero<T>();
    in = ldq<T>(u + (base + t * K) * 4);
  }
}

template <typename T, bool BWD>
__global__ void seg_reduce(const T* c, const T* u, T* seg, long lanes, long K, long Tn, int S) {
  long lane = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (lane >= lanes) return;
  int m = blockIdx.y;
  long L = (Tn + S - 1) / S;
  long i0 = (long)m * L, i1 = min(Tn, i0 + L);
  long base = (lane / K) * Tn * K + lane % K;
  Q<T> C = qone<T>(), V = qzero<T>();
#pragma unroll 4
  for (long i = i0; i < i1; ++i) {
    Q<T> a, in;
    coef_input<T, BWD>(c, u, base, K, Tn, i, a, in);
    C = qmul(a, C);
    V = qadd(qmul(a, V), in);
  }
  T* o = seg + (lane * S + m) * 8;
  stq<T>(o, C);
  stq<T>(o + 4, V);
}

template <typename T>
__global__ void seg_carry(const T* init, const T* seg, T* carry, long lanes, int S) {
  long lane = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (lane >= lanes) return;
  Q<T> h = ldq<T>(init + lane * 4);
  for (int m = 0; m < S; ++m) {
    stq<T>(carry + (lane * S + m) * 4, h);
    const T* s = seg + (lane * S + m) * 8;
    h = qadd(qmul(ldq<T>(s), h), ldq<T>(s + 4));
  }
}

template <typename T>
__global__ void scan_apply_fwd(const T* c, const T* b, const T* carry, T* h, long lanes, long K, long Tn, int S) {
  long lane = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (lane >= lanes) return;
  int m = blockIdx.y;
  long L = (Tn + S - 1) / S;
  long i0 = (long)m * L, i1 = min(Tn, i0 + L);
  long base = (lane / K) * Tn * K + lane % K;
  Q<T> s = ldq<T>(carry + (lane * S + m) * 4);
#pragma unroll 4
  for (long i = i0; i < i1; ++i) {
    Q<T> a, in;
    coef_input<T, false>(c, b, base, K, Tn, i, a, in);
    s = qadd(qmul(a, s), in);
    stq<T>(h + (base + i * K) * 4, s);
  }
}

template <typename T>
__global__ void scan_apply_bwd(const T* c, const T* gh, const T* hfwd, const T* h0, const T* carry, T* dc, T* G,
                               long lanes, long K, long Tn, int S) {
  long lane = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (lane >= lanes) return;
  int m = blockIdx.y;
  long L = (Tn + S - 1) / S;
  long i0 = (long)m * L, i1 = min(Tn, i0 + L);
  long base = (lane / K) * Tn * K + lane % K;
  Q<T> s = ldq<T>(carry + (lane * S + m) * 4);
#pragma unroll 4
  for (long i = i0; i < i1; ++i) {
    Q<T> a, in;
    coef_input<T, true>(c, gh, base, K, Tn, i, a, in);
    s = qadd(qmul(a, s), in);
    long t = Tn - 1 - i;
    Q<T> hp = t > 0 ? ldq<T>(hfwd + (base + (t - 1) * K) * 4) : ldq<T>(h0 + lane * 4);
    stq<T>(G + (base + t * K) * 4, s);
    stq<T>(dc + (base + t * K) * 4, qmul(s, qconj(hp)));
  }
}

// workspace layout: seg (lanes*S*8) | carry (lanes*S*4) | zero-init (lanes*4, adjoint only)
template <typename T>
void run_scan(const T* c, const T* b, const T* h0, T* h, T* ws, long B, long T_, long K, int S, cudaStream_t st) {
  long lanes = B * K;
  dim3 grid((unsigned)((lanes + kBlock - 1) / kBlock), (unsigned)S);
  if (S > 1) {
    T* seg = ws;
    T* carry = ws + lanes * S * 8;
    seg_reduce<T, false><<<grid, kBlock, 0, st>>>(c, b, seg, lanes, K, T_, S);
    seg_carry<T><<<(unsigned)((lanes + kBlock - 1) / kBlock), kBlock, 0, st>>>(h0, seg, carry, lanes, S);
    scan_apply_fwd<T><<<grid, kBlock, 0, st>>>(c, b, carry, h, lanes, K, T_, S);
  } else {
    scan_apply_fwd<T><<<grid, kBlock, 0, st>>>(c, b, h0, h, lanes, K, T_, 1);
  }
}

template <typename T>
void run_scan_bwd(const T* c, const T* hfwd, const T* h0, const T* gh, T* dc, T* G, T* ws, long B, long T_, long K,
                  int S, cudaStream_t st) {
  long lanes = B * K;
  dim3 grid((unsigned)((lanes + kBlock - 1) / kBlock), (unsigned)S);
  T* seg = ws;
  T* carry = ws + lanes * S * 8;
  T* zero = ws + lanes * S * 12;
  cudaMemsetAsync(zero, 0, sizeof(T) * lanes * 4, st);
  if (S > 1) {
    seg_reduce<T, true><<<grid, kBlock, 0, st>>>(c, gh, seg, lanes, K, T_, S);
    seg_carry<T><<<(unsigned)((lanes + kBlock - 1) / kBlock), kBlock, 0, st>>>(zero, seg, carry, lanes, S);
    scan_apply_bwd<T><<<grid, kBlock, 0, st>>>(c, gh, hfwd, h0, carry, dc, G, lanes, K, T_, S);
  } else {
    scan_apply_bwd<T><<<grid, kBlock, 0, st>>>(c, gh, hfwd, h0, zero, dc, G, lanes, K, T_, 1);
  }
}

template <typename T>
__device__ __forceinline__ T t_sin(T x);
template <>
__device__ __forceinline__ float t_sin<float>(float x) {
  return sinf(x);
}
template <>
__device__ __forceinline__ double t_sin<double>(double x) {
  return sin(x);
}
template <typename T>
__device__ __forceinline__ T t_cos(T x);
template <>
__device__ __forceinline__ float t_cos<float>(float x) {
  return cosf(x);
}
template <>
__device__ __forceinline__ double t_cos<double>(double x) {
  return cos(x);
}
template <typename T>
__device__ __forceinline__ T t_sqrt(T x);
template <>
__device__ __forceinline__ float t_sqrt<float>(float x) {
  return sqrtf(x);
}
template <>
__device__ __forceinline__ double t_sqrt<double>(double x) {
  return sqrt(x);
}

template <typename T>
__global__ void qexp_fwd_k(const T* g, const unsigned char* live, T* q, long N, long K) {
  long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= N) return;
  T gx = g[i * 3], gy = g[i * 3 + 1], gz = g[i * 3 + 2];
  T n = t_sqrt<T>(gx * gx + gy * gy + gz * gz + T(1e-12));
  T s = t_sin<T>(n) / n;
  Q<T> r{t_cos<T>(n), s * gx, s * gy, s * gz};
  if (live && !live[i / K]) r = qone<T>();
  stq<T>(q + i * 4, r);
}

template <typename T>
__global__ void qexp_bwd_k(const T* gq, const T* g, const unsigned char* live, T* gg, long N, long K) {
  long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= N) return;
  if (live && !live[i / K]) {
    gg[i * 3] = gg[i * 3 + 1] = gg[i * 3 + 2] = T(0);
    return;
  }
  T gx = g[i * 3], gy = g[i * 3 + 1], gz = g[i * 3 + 2];
  Q<T> u = ldq<T>(gq + i * 4);
  T n2 = gx * gx + gy * gy + gz * gz + T(1e-12);
  T n = t_sqrt<T>(n2);
  T sn = t_sin<T>(n), cs = t_cos<T>(n);
  T s = sn / n;
  // d(sin n / n)/dn / n = (n cos n - sin n) / n^3; series near 0 avoids the cancellation
  T r;
  if (n < T(0.1)) {
    r = T(-1.0 / 3.0) + n2 * (T(1.0 / 30.0) + n2 * (T(-1.0 / 840.0) + n2 * T(1.0 / 45360.0)));
  } else {
    r = (n * cs - sn) / (n2 * n);
  }
  T dot = gx * u.x + gy * u.y + gz * u.z;
  T wcoef = -sn / n * u.w;
  gg[i * 3] = wcoef * gx + s * u.x + r * dot * gx;
  gg[i * 3 + 1] = wcoef * gy + s * u.y + r * dot * gy;
  gg[i * 3 + 2] = wcoef * gz + s * u.z + r * dot * gz;
}

template <typename T>
__global__ void quad_fwd_k(const T* q, T* f, long N) {
  long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= N) return;
  Q<T> a = ldq<T>(q + i * 4);
  T* o = f + i * 10;
  o[0] = a.w * a.w; o[1] = a.w * a.x; o[2] = a.w * a.y; o[3] = a.w * a.z;
  o[4] = a.x * a.x; o[5] = a.x * a.y; o[6] = a.x * a.z;
  o[7] = a.y * a.y; o[8] = a.y * a.z;
  o[9] = a.z * a.z;
}

template <typename T>
__global__ void quad_bwd_k(const T* gf, const T* q, T* gq, long N) {
  long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= N) return;
  Q<T> a = ldq<T>(q + i * 4);
  const T* g = gf + i * 10;
  Q<T> r;
  r.w = T(2) * g[0] * a.w + g[1] * a.x + g[2] * a.y + g[3] * a.z;
  r.x = g[1] * a.w + T(2) * g[4] * a.x + g[5] * a.y + g[6] * a.z;
  r.y = g[2] * a.w + g[5] * a.x + T(2) * g[7] * a.y + g[8] * a.z;
  r.z = g[3] * a.w + g[6] * a.x + g[8] * a.y + T(2) * g[9] * a.z;
  stq<T>(gq + i * 4, r);
}

inline unsigned nblocks(long n) { return (unsigned)((n + 255) / 256); }

}  // namespace

long scan_ws_elems(long B, long K, int S) { return B * K * ((long)S * 12 + 4); }

void scan_fwd(int dt, const void* c, const void* b, const void* h0, void* h, void* ws, long B, long T, long K, int S,
              cudaStream_t st) {
  if (dt == 0)
    run_scan<float>((const float*)c, (const float*)b, (const float*)h0, (float*)h, (float*)ws, B, T, K, S, st);
  else
    run_scan<double>((const double*)c, (const double*)b, (const double*)h0, (double*)h, (double*)ws, B, T, K, S, st);
}

void scan_bwd(int dt, const void* c, const void* hfwd, const void* h0, const void* gh, void* dc, void* G, void* ws,
              long B, long T, long K, int S, cudaStream_t st) {
  if (dt == 0)
    run_scan_bwd<float>((const float*)c, (const float*)hfwd, (const float*)h0, (const float*)gh, (float*)dc,
                        (float*)G, (float*)ws, B, T, K, S, st);
  else
    run_scan_bwd<double>((const double*)c, (const double*)hfwd, (const double*)h0, (const double*)gh, (double*)dc,
                         (double*)G, (double*)ws, B, T, K, S, st);
}

void qexp_fwd(int dt, const void* g, const unsigned char* live, void* q, long N, long K, cudaStream_t st) {
  if (dt == 0)
    qexp_fwd_k<float><<<nblocks(N), 256, 0, st>>>((const float*)g, live, (float*)q, N, K);
  else
    qexp_fwd_k<double><<<nblocks(N), 256, 0, st>>>((const double*)g, live, (double*)q, N, K);
}

void qexp_bwd(int dt, const void* gq, const void* g, const unsigned char* live, void* gg, long N, long K,
              cudaStream_t st) {
  if (dt == 0)
    qexp_bwd_k<float><<<nblocks(N), 256, 0, st>>>((const float*)gq, (const float*)g, live, (float*)gg, N, K);
  else
    qexp_bwd_k<double><<<nblocks(N), 256, 0, st>>>((const double*)gq, (const double*)g, live, (double*)gg, N, K);
}

void quad_fwd(int dt, const void* q, void* f, long N, cudaStream_t st) {
  if (dt == 0)
    quad_fwd_k<float><<<nblocks(N), 256, 0, st>>>((const float*)q, (float*)f, N);
  else
    quad_fwd_k<double><<<nblocks(N), 256, 0, st>>>((const double*)q, (double*)f, N);
}

void quad_bwd(int dt, const void* gf, const void* q, void* gq, long N, cudaStream_t st) {
  if (dt == 0)
    quad_bwd_k<float><<<nblocks(N), 256, 0, st>>>((const float*)gf, (const float*)q, (float*)gq, N);
  else
    quad_bwd_k<double><<<nblocks(N), 256, 0, st>>>((const double*)gf, (const double*)q, (double*)gq, N);
}

}  // namespace hw
