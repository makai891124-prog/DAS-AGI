#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>

namespace {
constexpr const char *shader = R"MSL(
#include <metal_stdlib>
using namespace metal;
kernel void nearest(device const uint *db [[buffer(0)]], device const uint *q [[buffer(1)]],
                    device uint2 *out [[buffer(2)]], constant uint &rows [[buffer(3)]],
                    uint id [[thread_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    uint tiles=(rows+31)/32, group=id/32, tile=group%tiles, query=group/tiles;
    uint row=tile*32+lane, d=0;
    for (uint w=0; w<128; ++w)
        d += popcount(db[(tile*128+w)*32+lane] ^ q[query*128+w]);
    d = row<rows ? d : 4097;
    uint best=simd_min(d), first=simd_min(d==best ? row : 0xffffffffu);
    if (!lane) out[group]=uint2(first,best);
}
)MSL";

struct Slot {
    id<MTLBuffer> query, partial;
    id<MTLCommandBuffer> command;
    size_t first = 0, count = 0;
};
struct Index {
    id<MTLBuffer> db;
    id<MTLCommandQueue> queue;
    id<MTLComputePipelineState> pipe;
    uint32_t rows, tiles;
    Slot slot[2];
};
int fail(char *err, const char *message) {
    std::snprintf(err, 512, "%s", message ?: "unknown Metal error");
    return 1;
}
int collect(Index &s, Slot &b, uint32_t *out, char *err) {
    if (!b.command) return 0;
    [b.command waitUntilCompleted];
    auto cmd = b.command;
    b.command = nil;
    if (cmd.status != MTLCommandBufferStatusCompleted)
        return fail(err, cmd.error.localizedDescription.UTF8String);
    const auto *v = static_cast<const uint32_t *>(b.partial.contents);
    for (size_t j = 0; j < b.count; ++j) {
        uint32_t best = 4097, id = 0;
        for (size_t i = 0; i < s.tiles; ++i, v += 2)
            if (v[1] < best) { id = v[0]; best = v[1]; }
        out[2*(b.first+j)] = id;
        out[2*(b.first+j)+1] = best;
    }
    return 0;
}
void drain(Index &s) {
    for (auto &b : s.slot) {
        [b.command waitUntilCompleted];
        b.command = nil;
    }
}
}

extern "C" void *m4_metal_open(const uint32_t *packed, uint32_t rows, char *err) {
    @autoreleasepool {
        auto dev = MTLCreateSystemDefaultDevice();
        if (!dev || !dev.hasUnifiedMemory) { fail(err, "unified-memory Metal device required"); return nullptr; }
        NSError *error = nil;
        auto lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:shader] options:nil error:&error];
        if (!lib) { fail(err, error.localizedDescription.UTF8String); return nullptr; }
        std::unique_ptr<Index> s(new(std::nothrow) Index{});
        if (!s) { fail(err, "index allocation failed"); return nullptr; }
        s->pipe = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"nearest"] error:&error];
        if (!s->pipe || s->pipe.threadExecutionWidth != 32) {
            fail(err, error.localizedDescription.UTF8String ?: "requires 32-lane SIMD groups"); return nullptr;
        }
        s->rows = rows;
        s->tiles = (rows+31)/32;
        auto mode = MTLResourceStorageModeShared;
        s->db = [dev newBufferWithBytes:packed length:size_t(s->tiles)*32*512 options:mode];
        s->queue = [dev newCommandQueue];
        if (!s->db || !s->queue) { fail(err, "Metal index or queue allocation failed"); return nullptr; }
        for (auto &b : s->slot) {
            b.query = [dev newBufferWithLength:16*512 options:mode];
            b.partial = [dev newBufferWithLength:16*s->tiles*8 options:mode];
            if (!b.query || !b.partial) { fail(err, "Metal slot allocation failed"); return nullptr; }
        }
        return s.release();
    }
}

extern "C" int m4_metal_search(Index *s, const uint32_t *q, size_t count, uint32_t *out, char *err) {
    @autoreleasepool {
        for (size_t first = 0; first < count; first += 16) {
            Slot &b = s->slot[(first/16)%2];
            if (collect(*s, b, out, err)) { drain(*s); return 1; }
            b.first = first;
            b.count = std::min<size_t>(16,count-first);
            std::memcpy(b.query.contents, q+first*128, b.count*512);
            auto cmd = [s->queue commandBuffer];
            auto enc = [cmd computeCommandEncoder];
            if (!enc) { drain(*s); return fail(err, "cannot create Metal command encoder"); }
            [enc setComputePipelineState:s->pipe];
            [enc setBuffer:s->db offset:0 atIndex:0];
            [enc setBuffer:b.query offset:0 atIndex:1];
            [enc setBuffer:b.partial offset:0 atIndex:2];
            [enc setBytes:&s->rows length:4 atIndex:3];
            [enc dispatchThreads:MTLSizeMake(s->tiles*32*b.count,1,1)
              threadsPerThreadgroup:MTLSizeMake(128,1,1)];
            [enc endEncoding];
            [cmd commit];
            b.command = cmd;
        }
        for (auto &b : s->slot)
            if (collect(*s, b, out, err)) { drain(*s); return 1; }
        return 0;
    }
}
extern "C" void m4_metal_close(Index *s) { delete s; }
