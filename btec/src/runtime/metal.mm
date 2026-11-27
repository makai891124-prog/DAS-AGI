// Metal backend: the bit-sliced netlist on the GPU, 32 samples per thread (one uint lane each).
// The shader uses only 32-bit integer logic; the CPU only copies raw cells into a shared buffer.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <cstdlib>
#include <cstring>

#include "btec2.hpp"

namespace btec2 {

static const char* kShader = R"MSL(
#include <metal_stdlib>
using namespace metal;

struct Params { uint n_ops, n_words, rows, row_words, chunks, mask, pred_bits, pad; };

static inline uint lut3(uint lut, uint a, uint b, uint c) {
  uint l[8];
  for (uint i = 0; i < 8; ++i) l[i] = 0u - ((lut >> i) & 1u);
  uint t0 = l[0] ^ (a & (l[0] ^ l[1])), t1 = l[2] ^ (a & (l[2] ^ l[3]));
  uint t2 = l[4] ^ (a & (l[4] ^ l[5])), t3 = l[6] ^ (a & (l[6] ^ l[7]));
  uint u0 = t0 ^ (b & (t0 ^ t1)), u1 = t2 ^ (b & (t2 ^ t3));
  return u0 ^ (c & (u0 ^ u1));
}

static inline void transpose32(thread uint* x) {
  uint m = 0x0000FFFFu;
  for (uint j = 16; j != 0; j >>= 1, m ^= m << j) {
    for (uint k = 0; k < 32; k = ((k | j) + 1) & ~j) {
      uint t = ((x[k] >> j) ^ x[k | j]) & m;
      x[k] ^= t << j;
      x[k | j] ^= t;
    }
  }
}

kernel void btec_net(device const uint4* ops [[buffer(0)]], device const uint* cells [[buffer(1)]],
                     device uint* slots [[buffer(2)]], device uchar* preds [[buffer(3)]],
                     constant Params& p [[buffer(4)]], constant uint* pred_lits [[buffer(5)]],
                     uint w [[thread_position_in_grid]]) {
  const uint W = p.n_words;
  slots[w] = 0u;
  for (uint k = 0; k < p.chunks; ++k) {
    uint x[32];
    for (uint j = 0; j < 32; ++j) {
      const uint r = w * 32u + j;
      x[j] = r < p.rows ? cells[r * p.row_words + k] : 0u;
    }
    transpose32(x);
    for (uint j = 0; j < 32; ++j) slots[((1u + 32u * k + j) & p.mask) * W + w] = x[j];
  }
  for (uint i = 0; i < p.n_ops; ++i) {
    const uint4 op = ops[i];
    const uint a = slots[(op.x & p.mask) * W + w];
    const uint b = slots[(op.y & p.mask) * W + w];
    const uint c = slots[(op.z & p.mask) * W + w];
    slots[(op.w & p.mask) * W + w] = lut3(op.w >> 24, a, b, c);
  }
  for (uint j = 0; j < 32; ++j) {
    const uint r = w * 32u + j;
    uint pr = 0u;
    for (uint k = 0; k < p.pred_bits; ++k) {
      const uint lit = pred_lits[k];
      const uint v = slots[((lit >> 1) & p.mask) * W + w] ^ (0u - (lit & 1u));
      pr |= ((v >> j) & 1u) << k;
    }
    if (r < p.rows) preds[r] = uchar(pr);
  }
}
)MSL";

const char* metal_shader_source() { return kShader; }

struct MetalCtx {
  id<MTLDevice> dev = nil;
  id<MTLCommandQueue> queue = nil;
  id<MTLComputePipelineState> pso = nil;
  id<MTLBuffer> ops = nil, pred_lits = nil, slots = nil, cells = nil, preds = nil;
  uint32_t n_ops = 0, mask = 0, pred_bits = 0, input_bits = 0;
  size_t chunk_rows = 0;
};

struct Params { uint32_t n_ops, n_words, rows, row_words, chunks, mask, pred_bits, pad; };

MetalCtx* metal_create(const Net& n, std::string& err) {
  @autoreleasepool {
    auto* ctx = new MetalCtx;
    ctx->dev = MTLCreateSystemDefaultDevice();
    if (!ctx->dev) return err = "no Metal device", delete ctx, nullptr;
    NSError* e = nil;
    MTLCompileOptions* opt = [MTLCompileOptions new];
    id<MTLLibrary> lib = [ctx->dev newLibraryWithSource:[NSString stringWithUTF8String:kShader] options:opt error:&e];
    if (!lib) return err = std::string("Metal compile failed: ") + e.localizedDescription.UTF8String, delete ctx, nullptr;
    ctx->pso = [ctx->dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"btec_net"] error:&e];
    if (!ctx->pso) return err = "Metal pipeline failed", delete ctx, nullptr;
    ctx->queue = [ctx->dev newCommandQueue];
    ctx->n_ops = uint32_t(n.ops.size()), ctx->mask = n.slot_mask, ctx->pred_bits = n.pred_bits;
    ctx->input_bits = n.input_bits;
    ctx->ops = [ctx->dev newBufferWithLength:std::max<size_t>(16, n.ops.size() * 16) options:MTLResourceStorageModeShared];
    ctx->pred_lits = [ctx->dev newBufferWithLength:std::max<size_t>(16, n.pred.size() * 4)
                                           options:MTLResourceStorageModeShared];
    if (!n.ops.empty()) std::memcpy(ctx->ops.contents, n.ops.data(), n.ops.size() * 16);
    if (!n.pred.empty()) std::memcpy(ctx->pred_lits.contents, n.pred.data(), n.pred.size() * 4);
    const char* env = std::getenv("BTEC_METAL_CHUNK");
    ctx->chunk_rows = env ? std::strtoull(env, nullptr, 10) : (1u << 16);
    // Keep the private slot buffer <= 512 MiB: (slots) x (rows/32 words) x 4 bytes.
    ctx->chunk_rows = std::min<size_t>(ctx->chunk_rows, (size_t(1) << 32) / (size_t(n.slot_mask) + 1));
    ctx->chunk_rows = std::max<size_t>(32, ctx->chunk_rows / 32 * 32);
    const size_t words = ctx->chunk_rows / 32;
    ctx->slots = [ctx->dev newBufferWithLength:size_t(n.slot_mask + 1) * words * 4 options:MTLResourceStorageModePrivate];
    if (!ctx->slots) return err = "Metal slot buffer allocation failed", delete ctx, nullptr;
    return ctx;
  }
}

void metal_destroy(MetalCtx* ctx) { delete ctx; }

bool metal_predict(MetalCtx* ctx, const uint8_t* cells, size_t rows, uint32_t row_bytes, uint8_t* preds,
                   uint64_t* gpu_ns, std::string& err) {
  @autoreleasepool {
    if (row_bytes % 4 || uint64_t(row_bytes) * 8 < (ctx->input_bits + 31) / 32 * 32)
      return err = "Metal backend needs row_bytes % 4 == 0 covering whole 32-bit input chunks", false;
    const size_t in_bytes = std::max<size_t>(16, rows * row_bytes);
    if (!ctx->cells || ctx->cells.length < in_bytes)
      ctx->cells = [ctx->dev newBufferWithLength:in_bytes options:MTLResourceStorageModeShared];
    if (!ctx->preds || ctx->preds.length < std::max<size_t>(16, rows))
      ctx->preds = [ctx->dev newBufferWithLength:std::max<size_t>(16, rows) options:MTLResourceStorageModeShared];
    std::memcpy(ctx->cells.contents, cells, rows * row_bytes);
    const uint64_t t0 = now_ns();
    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];  // serial dispatch: slots reused per chunk
    [enc setComputePipelineState:ctx->pso];
    [enc setBuffer:ctx->ops offset:0 atIndex:0];
    [enc setBuffer:ctx->slots offset:0 atIndex:2];
    [enc setBuffer:ctx->pred_lits offset:0 atIndex:5];
    const NSUInteger tg = std::min<NSUInteger>(ctx->pso.maxTotalThreadsPerThreadgroup, 256);
    for (size_t lo = 0; lo < rows; lo += ctx->chunk_rows) {
      const uint32_t n = uint32_t(std::min(ctx->chunk_rows, rows - lo));
      const uint32_t words = uint32_t(ctx->chunk_rows / 32);
      Params p{ctx->n_ops, words, n, row_bytes / 4, (ctx->input_bits + 31) / 32, ctx->mask, ctx->pred_bits, 0};
      [enc setBuffer:ctx->cells offset:lo * row_bytes atIndex:1];
      [enc setBuffer:ctx->preds offset:lo atIndex:3];
      [enc setBytes:&p length:sizeof(p) atIndex:4];
      [enc dispatchThreads:MTLSizeMake((n + 31) / 32, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
    }
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (gpu_ns) *gpu_ns = now_ns() - t0;
    if (cb.status != MTLCommandBufferStatusCompleted) return err = "Metal command buffer failed", false;
    std::memcpy(preds, ctx->preds.contents, rows);
    return true;
  }
}

}  // namespace btec2
