// Use real Metal compilation except for one deliberately unavailable pipeline.
// No change to production APIs or environment beyond the documented switches.
#define main ht_projection_fixture
#include "ht_branches.mm"
#undef main

@interface HTFailDevice : NSObject
@property(nonatomic, strong) id<MTLDevice> real;
@property(nonatomic, copy) NSString* fail;
@property(nonatomic, assign) NSUInteger failures;
@end

@implementation HTFailDevice
- (id<MTLLibrary>)newLibraryWithSource:(NSString*)source options:(MTLCompileOptions*)opts error:(NSError**)err {
    return [self.real newLibraryWithSource:source options:opts error:err];
}
- (id<MTLComputePipelineState>)newComputePipelineStateWithFunction:(id<MTLFunction>)fn error:(NSError**)err {
    if ([fn.name isEqualToString:self.fail]) {
        self.failures++;
        if (err && ![fn.name isEqualToString:@"ht_vec8"])
            *err = [NSError errorWithDomain:@"HTPipelineTest" code:7 userInfo:nil];
        return nil;
    }
    return [self.real newComputePipelineStateWithFunction:fn error:err];
}
@end

int main() {
    @autoreleasepool {
        auto dev = MTLCreateSystemDefaultDevice();
        check(dev != nil, "device");
        auto queue = [dev newCommandQueue];
        auto wrapper = [HTFailDevice new];
        wrapper.real = dev;
        for (auto* key : {"LUNAMICA_Q8_PREFILL", "LUNAMICA_Q8_REG",
                          "LUNAMICA_FAST_DECODE", "LUNAMICA_FAST_GDN"})
            setenv(key, "1", 1);
        auto buffer = [dev newBufferWithLength:32u * 2048u * 2u options:MTLResourceStorageModeShared];
        check(buffer != nil, "BF16 fixture");
        Matrix gate{{buffer, 0, buffer.length, nullptr, mi::DType::BF16, {32, 2048}}, {}, {}, 32, 2048, 0, 16};
        for (NSString* name in @[@"ht_vec", @"ht_tiled", @"ht_q8_prefill", @"ht_q8_reg",
                                  @"ht_vec8", @"ht_gdn_decode", @"none"]) {
            wrapper.fail = name;
            wrapper.failures = 0;
            q4m::HtBranches ht;
            const auto fail = [&](NSString* fn) { return [name isEqualToString:fn]; };
            bool failed = false;
            try {
                ht.init((id<MTLDevice>)wrapper);
            } catch (const std::runtime_error&) {
                failed = true;
            }
            check(wrapper.failures == (fail(@"none") ? 0u : 1u), "failed to inject pipeline failure");
            check(failed == (fail(@"ht_vec") || fail(@"ht_tiled")), "required vs optional pipeline");
            if (failed) continue;
            const bool prefill = !fail(@"ht_q8_prefill");
            check(ht.use_q8_prefill(8, 128, 64, false) == prefill, "Q8 prefill fallback");
            check(ht.use_q8_registers(8, 128, 64, false) == (prefill && !fail(@"ht_q8_reg")), "Q8 registers");
            check(ht.use_q8_decode(8, 1, 64, 256, false) == !fail(@"ht_vec8"), "Q8 decode fallback");
            // A nil encoder makes this a selection probe only. The separate GDN
            // suite executes the paired projections and compares their outputs.
            check(ht.try_gdn_gates(nil, gate, gate, buffer, buffer, buffer, 1) ==
                  !(fail(@"ht_vec8") || fail(@"ht_gdn_decode")), "paired GDN fallback");
            trial(dev, queue, ht, 8, 129, 64, 256, false, false, 3);
            trial(dev, queue, ht, 8, 1, 64, 256, false, false, 1);
            trial(dev, queue, ht, 16, 1, 32, 2048, false, false, 1);
        }
        std::puts("PASS HT optional PSO failure, sibling independence and real Metal fallback outputs");
    }
    return 0;
}
