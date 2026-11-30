// Launchers for the HyperWorld CUDA kernels. Implemented in hw_kernels.cu (no torch headers there).
#pragma once
#include <cuda_runtime.h>

namespace hw {

// Quaternion affine scan  h_t = c_t * h_{t-1} + b_t  (Hamilton product, h_{-1} = h0).
// Layout (B, T, K, 4) contiguous; h0 is (B, K, 4).  dtype: 0 = float32, 1 = float64.
// b may be nullptr (pure product scan).  ws holds scan_ws_elems(B, K, S) scalars of the same dtype.
long scan_ws_elems(long B, long K, int S);
void scan_fwd(int dt, const void* c, const void* b, const void* h0, void* h, void* ws, long B, long T, long K, int S,
              cudaStream_t st);
// Adjoint of the scan.  gh = dL/dh, hfwd = forward output.  Writes G (= dL/db) and dc = G * conj(h_{t-1}).
void scan_bwd(int dt, const void* c, const void* hfwd, const void* h0, const void* gh, void* dc, void* G, void* ws,
              long B, long T, long K, int S, cudaStream_t st);

// exp of a pure quaternion (last dim 3 -> 4); live (optional, one flag per N/K group) forces the identity when 0.
void qexp_fwd(int dt, const void* g, const unsigned char* live, void* q, long N, long K, cudaStream_t st);
void qexp_bwd(int dt, const void* gq, const void* g, const unsigned char* live, void* gg, long N, long K,
              cudaStream_t st);

// Upper triangle of q q^T (10 numbers, torch.triu_indices order).
void quad_fwd(int dt, const void* q, void* f, long N, cudaStream_t st);
void quad_bwd(int dt, const void* gf, const void* q, void* gq, long N, cudaStream_t st);

}  // namespace hw
