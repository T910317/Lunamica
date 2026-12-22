#pragma once
#import <Metal/Metal.h>
#include <memory>
#include <string>

namespace q4m {
class Moe;
struct MoeWeights;

// Research-only. One instance per loaded model, called under the model's
// existing request lock. A lane belongs to one (layer, chunk slot).
class Ht35Bridge {
public:
    Ht35Bridge(id<MTLDevice> dev, const std::string& model, const std::string& cache,
               const char* spec, unsigned layers, dispatch_queue_t worker);
    ~Ht35Bridge();
    Ht35Bridge(const Ht35Bridge&) = delete;
    Ht35Bridge& operator=(const Ht35Bridge&) = delete;
    void encode(Moe& moe, id<MTLCommandBuffer> cb, id<MTLComputeCommandEncoder> __strong& active,
                const MoeWeights& w, id input, unsigned count, unsigned layer, unsigned slot);
    // Call before and after creating the existing shared-expert reduction
    // encoder. Both expert paths must finish before reduction.
    void wait(id<MTLCommandBuffer> cb, unsigned layer, unsigned slot);
    void scatter(Moe& moe, id<MTLComputeCommandEncoder> enc, unsigned count, unsigned layer, unsigned slot);
    void reference_norm(Moe& moe, id<MTLComputeCommandEncoder> enc, id y, unsigned count, unsigned layer, unsigned slot);
    void finish();
    void abandon() noexcept;
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
} // namespace q4m
