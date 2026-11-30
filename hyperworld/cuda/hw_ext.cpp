// torch bindings for the HyperWorld CUDA kernels (compiled by the host compiler, no device code here).
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

#include <algorithm>
#include <cstdint>
#include <tuple>

#include "hw_kernels.h"

namespace {

int dtype_code(const at::Tensor& t) {
  if (t.scalar_type() == at::kFloat) return 0;
  if (t.scalar_type() == at::kDouble) return 1;
  TORCH_CHECK(false, "hw_ext: only float32 / float64 tensors are supported");
}

at::Tensor prep(const at::Tensor& t, const char* name) {
  TORCH_CHECK(t.is_cuda(), "hw_ext: ", name, " must be a CUDA tensor");
  at::Tensor r = t.contiguous();
  if (reinterpret_cast<std::uintptr_t>(r.data_ptr()) % 16 != 0) r = r.clone();
  return r;
}

// Heuristic: enough threads to fill the GPU, but chunks of at least 64 steps.
int pick_segments(long lanes, long T, int requested) {
  if (requested > 0) return (int)std::min<long>(requested, std::max<long>(T, 1));
  long s = (20000 + lanes - 1) / std::max<long>(lanes, 1);
  s = std::min<long>(s, 32);
  s = std::min<long>(s, std::max<long>(T / 64, 1));
  return (int)std::max<long>(s, 1);
}

at::Tensor scan_fwd(const at::Tensor& c_, const c10::optional<at::Tensor>& b_, const at::Tensor& h0_,
                    int64_t segments) {
  at::Tensor c = prep(c_, "c"), h0 = prep(h0_, "h0");
  TORCH_CHECK(c.dim() == 4 && c.size(3) == 4, "c must be (B, T, K, 4)");
  const long B = c.size(0), T = c.size(1), K = c.size(2);
  TORCH_CHECK(h0.sizes() == at::IntArrayRef({B, K, 4}), "h0 must be (B, K, 4)");
  TORCH_CHECK(c.scalar_type() == h0.scalar_type(), "dtype mismatch");
  at::Tensor b;
  if (b_.has_value()) {
    b = prep(*b_, "b");
    TORCH_CHECK(b.sizes() == c.sizes() && b.scalar_type() == c.scalar_type(), "b must match c");
  }
  const c10::cuda::CUDAGuard guard(c.device());
  at::Tensor h = at::empty_like(c);
  if (c.numel() == 0) return h;
  const int S = pick_segments(B * K, T, (int)segments);
  at::Tensor ws = at::empty({hw::scan_ws_elems(B, K, S)}, c.options());
  hw::scan_fwd(dtype_code(c), c.data_ptr(), b.defined() ? b.data_ptr() : nullptr, h0.data_ptr(), h.data_ptr(),
               ws.data_ptr(), B, T, K, S, at::cuda::getCurrentCUDAStream());
  return h;
}

std::tuple<at::Tensor, at::Tensor> scan_bwd(const at::Tensor& c_, const at::Tensor& h_, const at::Tensor& h0_,
                                            const at::Tensor& gh_, int64_t segments) {
  at::Tensor c = prep(c_, "c"), h = prep(h_, "h"), h0 = prep(h0_, "h0"), gh = prep(gh_, "gh");
  const long B = c.size(0), T = c.size(1), K = c.size(2);
  const c10::cuda::CUDAGuard guard(c.device());
  at::Tensor dc = at::empty_like(c), G = at::empty_like(c);
  if (c.numel() == 0) return std::make_tuple(dc, G);
  const int S = pick_segments(B * K, T, (int)segments);
  at::Tensor ws = at::empty({hw::scan_ws_elems(B, K, S)}, c.options());
  hw::scan_bwd(dtype_code(c), c.data_ptr(), h.data_ptr(), h0.data_ptr(), gh.data_ptr(), dc.data_ptr(), G.data_ptr(),
               ws.data_ptr(), B, T, K, S, at::cuda::getCurrentCUDAStream());
  return std::make_tuple(dc, G);
}

at::Tensor qexp_fwd(const at::Tensor& g_, const c10::optional<at::Tensor>& live_, int64_t K) {
  at::Tensor g = prep(g_, "g");
  TORCH_CHECK(g.size(-1) == 3, "g must end with a dimension of size 3");
  const long N = g.numel() / 3;
  at::Tensor live;
  if (live_.has_value()) {
    live = live_->to(at::kByte).contiguous();
    TORCH_CHECK(live.numel() * K == N, "live must hold one flag per K quaternions");
  }
  const c10::cuda::CUDAGuard guard(g.device());
  auto shape = g.sizes().vec();
  shape.back() = 4;
  at::Tensor q = at::empty(shape, g.options());
  if (N == 0) return q;
  hw::qexp_fwd(dtype_code(g), g.data_ptr(), live.defined() ? live.data_ptr<uint8_t>() : nullptr, q.data_ptr(), N, K,
               at::cuda::getCurrentCUDAStream());
  return q;
}

at::Tensor qexp_bwd(const at::Tensor& gq_, const at::Tensor& g_, const c10::optional<at::Tensor>& live_, int64_t K) {
  at::Tensor gq = prep(gq_, "gq"), g = prep(g_, "g");
  const long N = g.numel() / 3;
  at::Tensor live;
  if (live_.has_value()) live = live_->to(at::kByte).contiguous();
  const c10::cuda::CUDAGuard guard(g.device());
  at::Tensor gg = at::empty_like(g);
  if (N == 0) return gg;
  hw::qexp_bwd(dtype_code(g), gq.data_ptr(), g.data_ptr(), live.defined() ? live.data_ptr<uint8_t>() : nullptr,
               gg.data_ptr(), N, K, at::cuda::getCurrentCUDAStream());
  return gg;
}

at::Tensor quad_fwd(const at::Tensor& q_) {
  at::Tensor q = prep(q_, "q");
  TORCH_CHECK(q.size(-1) == 4, "q must end with a dimension of size 4");
  const long N = q.numel() / 4;
  const c10::cuda::CUDAGuard guard(q.device());
  auto shape = q.sizes().vec();
  shape.back() = 10;
  at::Tensor f = at::empty(shape, q.options());
  if (N == 0) return f;
  hw::quad_fwd(dtype_code(q), q.data_ptr(), f.data_ptr(), N, at::cuda::getCurrentCUDAStream());
  return f;
}

at::Tensor quad_bwd(const at::Tensor& gf_, const at::Tensor& q_) {
  at::Tensor gf = prep(gf_, "gf"), q = prep(q_, "q");
  const long N = q.numel() / 4;
  const c10::cuda::CUDAGuard guard(q.device());
  at::Tensor gq = at::empty_like(q);
  if (N == 0) return gq;
  hw::quad_bwd(dtype_code(q), gf.data_ptr(), q.data_ptr(), gq.data_ptr(), N, at::cuda::getCurrentCUDAStream());
  return gq;
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("scan_fwd", &scan_fwd, "quaternion affine scan forward (CUDA)");
  m.def("scan_bwd", &scan_bwd, "quaternion affine scan adjoint (CUDA)");
  m.def("qexp_fwd", &qexp_fwd, "pure-quaternion exp forward (CUDA)");
  m.def("qexp_bwd", &qexp_bwd, "pure-quaternion exp backward (CUDA)");
  m.def("quad_fwd", &quad_fwd, "upper triangle of q q^T forward (CUDA)");
  m.def("quad_bwd", &quad_bwd, "upper triangle of q q^T backward (CUDA)");
}
