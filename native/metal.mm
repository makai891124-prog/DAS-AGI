#include "btec.hpp"
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstring>
#include <stdexcept>

// Each aligned group of eight SIMD lanes owns one tape. Shuffles rotate across
// its eight uints, without communicating between independent tapes.
static const char *shader = R"MSL(
#include <metal_stdlib>
using namespace metal;
inline uint sel(uint s,uint t,uint f) { return f ^ (s & (t ^ f)); }
inline uint gate(uint u,uint a,uint b,uint c) {
    switch (u) {
        case 0x96: return a^b^c;
        case 0xe8: return (a&b)|((a^b)&c);
        case 0xca: return sel(a,b,c);
        case 0x78: return a^(b&c);
        case 0x3c: return a^b;
        case 0xc3: return ~(a^b);
        default:
            uint v[8];
            for (uint i=0;i<8;i++) v[i]=0u-((u>>i)&1u);
            return sel(a,sel(b,sel(c,v[7],v[6]),sel(c,v[5],v[4])),
                         sel(b,sel(c,v[3],v[2]),sel(c,v[1],v[0])));
    }
}
kernel void transition(device uint *io [[buffer(0)]], device const uint2 *p [[buffer(1)]],
                       constant uint &frames [[buffer(2)]], uint id [[thread_position_in_grid]],
                       ushort lane [[thread_index_in_simdgroup]]) {
    uint t=id>>3, w=id&7, s[16];
    for (uint i=0;i<16;++i) s[i]=io[128*t+8*i+w];
    for (uint i=0;i<frames;++i) {
        uint lo=p[i].x, hi=p[i].y, dst=hi&15, route=(hi>>4)&255;
        uint v=gate(hi>>24,s[(hi>>20)&15],s[(hi>>16)&15],s[(hi>>12)&15]);
        if(route) {
            uint j=(w-(route>>5))&7, k=route&31;
            ushort group=lane & ~ushort(7);
            uint x=simd_shuffle(v,ushort(group+j)), y=simd_shuffle(v,ushort(group+((j-1)&7)));
            v=k ? ((x<<k)|(y>>((32-k)&31))) : x;
        }
        uint mask=lo>>16;
        s[dst]=sel(mask|(mask<<16),v,s[dst]);
    }
    for (uint i=0;i<16;++i) io[128*t+8*i+w]=s[i];
}
)MSL";

double btec::metal_once(const std::vector<uint64_t> &program, std::vector<Tape> &tapes) {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) throw std::runtime_error("no Metal device");
        NSError *err = nil;
        auto lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:shader] options:nil error:&err];
        if (!lib) throw std::runtime_error(err.localizedDescription.UTF8String);
        auto fn = [lib newFunctionWithName:@"transition"];
        auto pipeline = [dev newComputePipelineStateWithFunction:fn error:&err];
        if (!pipeline) throw std::runtime_error(err.localizedDescription.UTF8String);
        size_t width = pipeline.threadExecutionWidth;
        if (!width || width % 8 || width > pipeline.maxTotalThreadsPerThreadgroup)
            throw std::runtime_error("unsupported Metal SIMD group width");
        size_t size = tapes.size() * sizeof(Tape);
        auto io = [dev newBufferWithBytes:tapes.data() length:size options:MTLResourceStorageModeShared];
        auto p = [dev newBufferWithBytes:program.data() length:program.size()*8 options:MTLResourceStorageModeShared];
        auto queue = [dev newCommandQueue];
        auto cmd = [queue commandBuffer];
        auto enc = [cmd computeCommandEncoder];
        if (!io || !p || !enc) throw std::runtime_error("Metal buffer or encoder allocation failed");
        uint32_t frames = static_cast<uint32_t>(program.size());
        [enc setComputePipelineState:pipeline];
        [enc setBuffer:io offset:0 atIndex:0]; [enc setBuffer:p offset:0 atIndex:1];
        [enc setBytes:&frames length:sizeof frames atIndex:2];
        [enc dispatchThreads:MTLSizeMake(8*tapes.size(),1,1) threadsPerThreadgroup:MTLSizeMake(width,1,1)];
        [enc endEncoding]; [cmd commit]; [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted)
            throw std::runtime_error(cmd.error.localizedDescription.UTF8String ?: "Metal command failed");
        std::memcpy(tapes.data(), io.contents, size);
        return (cmd.GPUEndTime - cmd.GPUStartTime) * 1000;
    }
}
