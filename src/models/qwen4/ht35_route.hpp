#pragma once

#include "qwen4_parts.hpp"

namespace q4m {

// Optional split of one routed expert in a mixed BM64 prefill. Keep the
// prepare -> project -> [scatter] -> Moe::encode_reduce sequence ordered on
// the same queue, without another MoE call reusing scratch in between.
// These methods do not end the encoder, commit, wait or read a GPU buffer.
struct Ht35Route {
    uint32_t expert = 0;           // zero-based, 0..255
    uint32_t rows = 0;             // plane capacity. 0 = counts only, with skip=false
    uint32_t in_stride = 0, out_stride = 0;  // FP16 elements between channels
    id input = nil, output = nil;  // MTLBuffers, [2048,stride], unweighted output
    id stats = nil;                // optional MTLBuffer of (256+rows) uint32_t
    bool skip = false;             // false = gather/stats and run the full GPU FFN
    id reference = nil;            // optional FP16 [rows,2048] capture for skip=false
    id publish = nil;             // optional shared 3 x u32: usable, invalid half, wrote slots
    uint32_t min_rows = 1;         // below this, gather zeros and retain full GPU work

#ifdef HT_MOE_DISPATCH_TEST
    static id test_mid(Moe&);      // verify gate/up is also skipped
#endif

    // stats[0:256] = all routed counts. stats[256+j] = original token*8+k
    // (k in ascending expert ID order), or UINT32_MAX for unused rows.
    // Outside [min_rows,rows], zero all input rows, retain all GPU
    // work and ignore external output. No partial expert replacement.
    static void prepare(Moe&, id<MTLComputeCommandEncoder>, const MoeWeights&, id x,
                        uint32_t M, const Ht35Route&);
    // After prepare, the input plane may be handed to the external runner.
    // external_shared=true leaves shared slots for a separate shared pack.
    static void project(Moe&, id<MTLComputeCommandEncoder>, const MoeWeights&, id x,
                        uint32_t M, bool external_shared);
    // After project, copy unweighted GPU outputs in input row order. Zero
    // the unused rows, including all rows if the expert exceeded capacity.
    // Below min_rows the reference is untouched. Check stats before reading.
    static void capture(Moe&, id<MTLComputeCommandEncoder>, uint32_t M, const Ht35Route&);
    // Call after project and the external completion event when skip=true.
    // Writes raw FP16 results only. Moe::encode_reduce applies weights once.
    static void scatter(Moe&, id<MTLComputeCommandEncoder>, uint32_t M, const Ht35Route&);
};

} // namespace q4m
