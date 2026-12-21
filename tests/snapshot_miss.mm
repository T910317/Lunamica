// The fake command tests failure bookkeeping only. Never perturb global memory pressure.
#import <Metal/Metal.h>
#include "state_bank.hpp"
#include <cassert>

@interface FailedCapture : NSObject
@end
@implementation FailedCapture
- (void)waitUntilCompleted {}
- (MTLCommandBufferStatus)status { return MTLCommandBufferStatusError; }
- (NSError*)error {
    return [NSError errorWithDomain:MTLCommandBufferErrorDomain
                               code:MTLCommandBufferErrorInternal
                           userInfo:@{NSLocalizedDescriptionKey:@"not-for-logs"}];
}
@end

int main() {
    @autoreleasepool {
        auto d = MTLCreateSystemDefaultDevice();
        assert(d);
        id<MTLBuffer> b = [d newBufferWithLength:16384 options:MTLResourceStorageModePrivate];
        assert(b);
        id state = b;
        id job = nil;
        int drops = 0;
        auto lost = [&] { ++drops; };
        using namespace mi::state_bank;
        assert(wait_and_pin_candidate(job, state, lost) && drops == 0);
        mark_buffer_volatile(state);
        [b setPurgeableState:MTLPurgeableStateEmpty];
        assert(!wait_and_pin_candidate(job, state, lost) && drops == 1);
        discard_and_release_buffer(state);
        assert(state == nil);
        job = [FailedCapture new];
        assert(!wait_and_pin_candidate(job, state, lost) && drops == 2 && job == nil);
        job = [FailedCapture new];
        assert(!poll_capture_cb(job, lost) && drops == 3 && job == nil);
    }
}
