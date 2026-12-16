// Native mixed dense projections on synthetic affine data. No weights or model needed.
// clang++ -std=c++20 -fobjc-arc -framework Foundation -framework Metal -Isrc/core \
//   -Isrc/models/qwen4 tests/ht_branches.mm -o /tmp/ht_branches && /tmp/ht_branches
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "safetensors.hpp"
#include "ht_branches.hpp"
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>

struct Matrix {
    mi::TensorView w, s, b;
    uint32_t out, in, experts, bits;
};
static void check(bool ok, const char* why) {
    if (!ok) throw std::runtime_error(why);
}
static uint16_t bf(float x) { return uint16_t(std::bit_cast<uint32_t>(x) >> 16); }
static float fp(uint16_t x) { return std::bit_cast<float>(uint32_t(x) << 16); }

static void trial(id<MTLDevice> dev, id<MTLCommandQueue> queue, q4m::HtBranches& ht,
                  uint32_t bits, uint32_t rows, uint32_t n, uint32_t k, bool head, bool skip, size_t shift = 0) {
    const size_t off = 32, stride = size_t(k) * bits / 8, groups = k / 64;
    auto alloc = [&](size_t bytes) {
        id<MTLBuffer> buf = [dev newBufferWithLength:off + bytes + 32 options:MTLResourceStorageModeShared];
        check(buf != nil, "buffer allocation");
        memset(buf.contents, 0, buf.length);
        return buf;
    };
    Matrix a{{}, {}, {}, n, k, 0, bits};
    a.w = {alloc(n * stride), off, n * stride, nullptr, bits == 16 ? mi::DType::BF16 : mi::DType::U32, {n, bits == 16 ? k : int(stride/4)}};
    if (bits != 16) {
        for (auto* v : {&a.s, &a.b})
            *v = {alloc(n * groups * 2), off, n * groups * 2, nullptr, mi::DType::BF16, {n, int64_t(groups)}};
    }
    auto payload = [&](id<MTLBuffer> buf) { return static_cast<uint8_t*>(buf.contents) + off; };
    id<MTLBuffer> x = alloc(size_t(rows)*k*2), y = alloc(size_t(rows)*n*4), parts = alloc(size_t(rows)*((n+7)/8)*8);
    memset(y.contents, 0x7f, y.length);
    auto* in = reinterpret_cast<__fp16*>(payload(x));
    auto* out = reinterpret_cast<float*>(payload(y));
    auto* raw = payload(a.w.buffer);
    std::vector<float> weights(size_t(n)*k);
    for (uint32_t i=0; i<rows*k; ++i) in[i]=__fp16((int((i*37u + i/k*7u)%103u)-52)/64.0f);
    for (uint32_t j=0; j<n; ++j) for (uint32_t i=0; i<k; ++i) {
        const auto t = size_t(j)*k+i, g = t/64;
        if (bits == 16) {
            const auto b = bf((int((t*47u)%127)-63)/79.0f);
            reinterpret_cast<uint16_t*>(raw)[t]=b;
            weights[t]=fp(b);
        } else {
            const auto scale = bf((g%3==0 ? -1.f : 1.f)*(1+(g%7))/443.0f);
            const auto bias = bf((int(g%13)-6)/11.f);
            reinterpret_cast<uint16_t*>(payload(a.s.buffer))[g]=scale;
            reinterpret_cast<uint16_t*>(payload(a.b.buffer))[g]=bias;
            const uint32_t code = ((t*113u + (t>>3)*13u + 101u) & ((1u<<bits)-1));
            // Independent little-endian bit writer, including crossings of byte and U32 boundaries.
            for (uint32_t b=0; b<bits; ++b) {
                const size_t pos=t*bits+b;
                raw[pos/8]|=uint8_t(((code>>b)&1u)<<(pos%8));
            }
            weights[t]=fp(bias)+code*fp(scale);
        }
    }
    // Move only the read-only weight views. The float activation buffers stay aligned.
    if (shift) {
        for (auto* v : {&a.w, &a.s, &a.b}) {
            if (!v->valid()) continue;
            auto* base = payload(v->buffer);
            std::memmove(base + shift, base, v->nbytes);
            v->offset += shift;
        }
    }
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    auto reject = [&](const Matrix& bad) {
        try { ht.encode(enc,bad,x,off,y,off,rows); }
        catch (const std::runtime_error&) { return; }
        throw std::runtime_error("invalid weight was accepted");
    };
    auto bad = a;
    bad.bits=4; reject(bad); // This path must never process legacy affine Q4.
    bad=a; bad.w.nbytes-=2; reject(bad);
    bad=a; bad.experts=1; reject(bad);
    if (bits!=16) {bad=a; bad.b={}; reject(bad);}
    ht.encode(enc, a, x, off, y, off, rows, head ? parts : nil, off, !skip);
    // PEFT needs full logits, but discards the uncorrected argmax. A single
    // vector projection with no candidate buffer must preserve every bit.
    const bool paired = head && rows == 1 && !skip;
    id<MTLBuffer> plain = nil;
    if (paired) {
        plain = alloc(size_t(n) * 4);
        memset(plain.contents, 0x7f, plain.length);
        ht.encode(enc, a, x, off, plain, off, rows);
    }
    [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
    check(cb.status==MTLCommandBufferStatusCompleted, "GPU command failed");
    if (paired)
        check(std::memcmp(y.contents, plain.contents, y.length) == 0, "logits-only path changed head scores or padding");
    struct Part {uint32_t index; float value;};
    auto* p=reinterpret_cast<Part*>(payload(parts));
    double worst=0;
    for (uint32_t r=0;r<rows;++r) {
        float best=-INFINITY;
        uint32_t idx=0;
        for(uint32_t j=0;j<n;++j) {
            double ref=0;
            for(uint32_t i=0;i<k;++i) ref+=float(in[size_t(r)*k+i])*weights[size_t(j)*k+i];
            const auto val=out[size_t(r)*n+j];
            if (!skip) {
                const double err=std::abs(double(val)-ref);
                worst=std::max(worst,err);
                check(std::isfinite(val) && err<0.0003+0.00004*std::abs(ref),"CPU projection mismatch");
            } else check(std::bit_cast<uint32_t>(val)==0x7f7f7f7fu,"skip_logits wrote output");
            if (j%8==0 || ref>best) {best=float(ref);idx=j;}
            if (head && (j%8==7 || j+1==n)) {
                const auto part=p[size_t(r)*((n+7)/8)+j/8];
                check(part.index==idx && std::abs(part.value-best)<0.001,"head argmax block mismatch");
            }
        }
    }
    check(payload(y)[-1]==0x7f && payload(y)[size_t(rows)*n*4]==0x7f,"output bounds");
    printf("bits=%u rows=%u n=%u k=%u head=%d skip=%d max_err=%.7g\n",bits,rows,n,k,head,skip,worst);
}
int main() {
    @autoreleasepool {
        auto dev=MTLCreateSystemDefaultDevice();
        check(dev!=nil, "Metal unavailable");
        auto queue=[dev newCommandQueue];
        q4m::HtBranches ht;
        ht.init(dev);
        for(uint32_t bits:{6u,8u,16u}) {
            trial(dev,queue,ht,bits,1,32,2048,false,false);
            trial(dev,queue,ht,bits,1,32,2048,false,false,1);
            trial(dev,queue,ht,bits,9,32,2048,false,false,3);
            trial(dev,queue,ht,bits,1,104,2048,true,false,1);
            trial(dev,queue,ht,bits,7,128,128,false,false);
            trial(dev,queue,ht,bits,8,32,2048,false,false);
            trial(dev,queue,ht,bits,34,40,192,false,false);
            trial(dev,queue,ht,bits,2048,32,128,false,false);
            trial(dev,queue,ht,bits,65,32,2048,false,false);
            trial(dev,queue,ht,bits,1,104,2048,true,false);
            trial(dev,queue,ht,bits,1,111,128,true,false,3);
            trial(dev,queue,ht,bits,4,504,128,true,true);
        }
        puts("HT dense GPU synthetic checks passed");
    }
    return 0;
}
