// CPU-only ordering checks. No model, framework, device or event is required.
#include "qwen4_async_projection.hpp"

#include <atomic>
#include <barrier>
#include <cstdio>
#include <stdexcept>
#include <thread>

using Pack = q4m::AsyncProjection;

static void check(bool ok) {
    if (!ok) throw std::runtime_error("invalid asynchronous projection handoff");
}

int main() {
    // A synchronous completion followed by a submit exception must not count
    // twice. Even the last completion cannot release a still-submitting pack.
    Pack early(2);
    early.start(0);
    check(early.enter(0));
    early.validated(0);
    check(!early.finish(0));
    early.fail(0, Pack::Error::Submit);
    check(!early.enter(0) && !early.finish(0) && early.snapshot().left == 1);
    early.skip(1);
    check(early.seal() && !early.seal() && !early.finish(0));
    const auto a = early.snapshot();
    check(a.started == 1 && !a.returned && a.entered == 1 && a.validated == 1 &&
          a.duplicate == 1 && a.submit_error == 1 && a.skipped == 2 && a.finished == 3 && !a.left);

    // A throw without a callback cannot prove that an output is safe.
    Pack uncertain(2);
    uncertain.start(0);
    uncertain.fail(0, Pack::Error::Submit);
    uncertain.skip(0);
    check(!uncertain.finish(0));
    uncertain.skip(1);
    check(!uncertain.seal() && uncertain.snapshot().left == 1);
    check(uncertain.enter(0));
    uncertain.validated(0);
    const auto held = uncertain.snapshot();
    check(held.left == 1 && held.entered == 1 && held.validated == 1 && held.finished == 2);
    check(uncertain.finish(0) && !uncertain.enter(0) && !uncertain.finish(0));

    // Cover every split between inline and late completion, including all
    // eight sub-blocks and reverse completion order.
    for (int n = 1; n <= 8; ++n) {
        for (unsigned mask = 0; mask < (1u << n); ++mask) {
            Pack p(n);
            for (int b = 0; b < n; ++b) {
                p.start(b);
                if (mask & (1u << b)) check(p.enter(b) && !p.finish(b));
                p.returned(b);
            }
            unsigned published = p.seal();
            check(p.snapshot().finished == mask);
            for (int b = n - 1; b >= 0; --b) {
                if (mask & (1u << b)) continue;
                check(!published && p.enter(b));
                published += p.finish(b);
            }
            const auto end = p.snapshot();
            check(published == 1 && !end.left && end.sealed && end.finished == (1u << n) - 1 &&
                  end.started == end.returned && end.entered == end.finished);
        }
    }

    Pack errors(3);
    for (int b = 0; b < 3; ++b) {
        errors.start(b);
        errors.returned(b);
        check(errors.enter(b));
    }
    errors.fail(0, Pack::Error::Service);
    errors.fail(1, Pack::Error::Backing);
    errors.fail(2, Pack::Error::Callback);
    check(!errors.seal() && !errors.finish(2) && !errors.finish(0) && errors.finish(1));
    const auto e = errors.snapshot();
    check(e.service_error == 1 && e.backing_error == 2 && e.callback_error == 4 && !e.validated);

    Pack cancelled(8);
    for (int b = 0; b < 8; ++b) cancelled.skip(b);
    check(cancelled.seal() && !cancelled.seal() && cancelled.snapshot().skipped == 255);

    for (int i = 0; i < 100; ++i) {
        Pack raced(2);
        raced.start(0);
        raced.returned(0);
        raced.start(1);
        std::barrier start(4);
        std::atomic<unsigned> entries{0}, published{0};
        auto callback = [&](int b) {
            start.arrive_and_wait();
            if (!raced.enter(b)) return;
            ++entries;
            raced.validated(b);
            if (raced.finish(b)) ++published;
        };
        std::thread first(callback, 0), duplicate(callback, 0), other(callback, 1);
        start.arrive_and_wait();
        raced.returned(1);
        if (raced.seal()) ++published;
        first.join();
        duplicate.join();
        other.join();
        check(entries == 2 && published == 1 && raced.snapshot().duplicate == 1);
    }
    std::puts("PASS async projection handoff, uncertain submit, 510 completion masks and 100 races");
}
