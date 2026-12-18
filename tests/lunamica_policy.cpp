// Differential tests at the C boundary using the historical v8 conditions.
#include "lunamica_policy.h"
#include "short_handoff.hpp"
#include "guest_prefixes.hpp"
#include "../src/core/snapshot_hold.hpp"
#include "../src/core/kv_window.hpp"
#include "../src/server/phrase_cost.hpp"
#include "timed_order.hpp"
#include <atomic>
#include <chrono>
#include <future>
#include <vector>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <initializer_list>

int main() {
    int checks = 0;
    auto check = [&](bool match) {
        if (!match) {
            std::cerr << "policy mismatch at case " << checks << '\n';
            std::exit(1);
        }
        ++checks;
    };
    {
        using mi::server_detail::PhraseCost;
        const std::string word = "老板";
        for (size_t split = 1; split < word.size(); ++split) {
            PhraseCost table;
            table.start(word, 8.0f);
            const std::string suffix = word.substr(split);
            check(!table.index(0, suffix + "娘"));
            check(!table.index(1, "木板"));
            check(table.index(2, "找老板娘"));
            check(!table.index(3, "老闆"));
            float raw[] = {10, 10, 10, 10};
            float out[] = {10, 10, 2, 10};
            table.apply(raw, out);
            check(out[0] == 10);
            table.observe("請問");
            for (size_t i = 0; i < split; ++i) table.observe(word.substr(i, 1));
            table.apply(raw, out);
            check(out[0] == 2 && out[1] == 10 && out[2] == 2 && out[3] == 10);
            out[0] = -5;
            table.apply(raw, out);
            check(out[0] == -5);
            table.observe("木");
            out[0] = 10;
            table.apply(raw, out);
            check(out[0] == 10);
        }
        PhraseCost repeat;
        repeat.start("abab", 3.0f);
        check(!repeat.index(0, "bab"));
        repeat.observe("aba");
        const float zero[1] = {0};
        float adjusted[1] = {0};
        repeat.apply(zero, adjusted);
        check(adjusted[0] == -3);
    }
    {
        using mi::first_kv_reservation;
        check(first_kv_reservation(16637, 179651, 196608, 2048, true) == 16384);
        check(first_kv_reservation(20733, 175555, 196608, 2048, false) == 175555);
        check(first_kv_reservation(0, 70164, 196608, 2048, true) == 70164);
        check(first_kv_reservation(0, 196609, 196608, 2048, true) == 196609);
        for (int chunk : {0, 512, 1024, 1536, 2048, 4096, 32768})
        for (int slack : {0, 1, 320, 4096, 4097})
        for (int n : {16383, 16384, 16385, 32767, 32768, 179651})
        for (bool enabled : {false, true}) {
            const int base = 196608 - n - slack;
            const int first = first_kv_reservation(base, n, 196608, chunk, enabled);
            const bool split = enabled && n >= 32768 && slack <= 4096 &&
                               chunk > 0 && 16384 % chunk == 0;
            check(first == (split ? 16384 : n));
            if (!split) continue;
            for (int stop : {chunk, 16384, 16384 + chunk, n}) {
                int reserved = first;
                for (int i = 0; i < stop; i += chunk) {
                    if (i == first) reserved = n;
                    check(std::min(n, i + chunk) <= reserved);
                }
                check(reserved == (stop > first ? n : first));
            }
        }
    }
    // The decision is a snapshot, not another ticket or a request reference.
    {
        using mi::server_detail::GuestPrefixes;
        using Wait = GuestPrefixes::Wait;
        GuestPrefixes queue;
        std::vector<int> tokens(343, 1);
        Wait first(queue, tokens, 286);
        tokens.back() = 9;
        Wait second(queue, tokens, 286);
        tokens.front() = 8;
        Wait different(queue, tokens, 286);
        check(!first.take()); // Same system prefix with a different question.
        check(!first.take()); // No double removal.
        check(second.take()); // One unrelated peer.
        check(!different.take());
        Wait single(queue, tokens, 286);
        { Wait abandoned(queue, tokens, 285); }
        Wait disabled(queue, tokens, 0);
        Wait invalid(queue, tokens, tokens.size() + 1);
        check(!single.take());
        check(!disabled.take());
        check(!invalid.take());
    }
    // Cold guests are allowed to forgo an implicit cache entry only under contention.
    for (int enabled : {0, 1, 2})
    for (int start : {-1, 0, 1, 128, INT32_MAX})
    for (int cut : {INT32_MIN, 0, 127, 128, 256, 286, 510, 511, INT32_MAX})
    for (int total : {INT32_MIN, 255, 256, 343, 383, 384, 512, 513, INT32_MAX})
    for (int behind : {-1, 0, 1, 2, 7}) {
        const bool want = enabled == 1 && start == 0 && behind >= 1 &&
                          total >= 256 && total <= 512 && cut >= std::max(128, total - 255) &&
                          cut <= total - 2;
        check(luna_cold_guest_v1(enabled, start, cut, total, behind) == want);
        check(mi::server_detail::cold_guest_cpp(enabled, start, cut, total, behind) == want);
        check(mi::server_detail::cold_guest(enabled, start, cut, total, behind) == want);
    }
    // A long, implicit system prefix and a short suffix share a single turn.
    for (int eligible : {0, 1, 2})
    for (int start : {INT32_MIN, -1, 0, 225, 226, 4321, INT32_MAX})
    for (int cut : {-1, 0, 4095, 4096, 4321, 16629, INT32_MAX})
    for (int total : {-1, 8192, 8416, 8417, 20724, 20725, 26500, INT32_MAX}) {
        const bool want = eligible == 1 && start >= 0 && int64_t(cut) - start >= 4096 &&
            int64_t(total) - cut >= 4096;
        check(luna_tool_span_v1(eligible, start, cut, total) == want);
        check(mi::server_detail::tool_span_cpp(eligible, start, cut, total) == want);
    }
    {
        // Initial, resumed, and replayed advances must cross the same cut.
        std::vector<int> trace;
        auto chunk = [&](int a, int b) { trace.push_back(a); trace.push_back(b); return b != 1234; };
        auto pin = [&](int at) { trace.push_back(-at); return at != 1200; };
        using mi::server_detail::advance_cut;
        check(advance_cut(225, 20724, 16629, chunk, pin));
        check(trace == std::vector<int>({225, 16629, -16629, 16629, 20724}));
        trace.clear();
        check(advance_cut(6144, 16629, 16629, chunk, pin));
        check(advance_cut(16629, 20724, 16629, chunk, pin));
        check(trace == std::vector<int>({6144, 16629, -16629, 16629, 20724}));
        trace.clear();
        check(!advance_cut(225, 2500, 1234, chunk, pin));
        check(trace == std::vector<int>({225, 1234}));
        trace.clear();
        check(!advance_cut(225, 2500, 1200, chunk, pin));
        check(trace == std::vector<int>({225, 1200, -1200}));
        trace.clear();
        check(advance_cut(0, 1100, 0, chunk, pin));
        check(advance_cut(1100, 1500, 16629, chunk, pin));
        check(trace == std::vector<int>({0, 1100, 1100, 1500}));
        trace.clear();
        auto body = [&](int a, int b) {
            const int peer = a == 8433 ? 12540 : 0;
            return advance_cut(a, b, peer, chunk, pin);
        };
        check(advance_cut(2048, 16667, 8433, body, pin));
        check(trace == std::vector<int>({2048, 8433, -8433, 8433, 12540, -12540, 12540, 16667}));
        trace.clear();
        auto cancel_after_pin = [&](int at) { trace.push_back(-at); return at != 8433; };
        check(!advance_cut(2048, 16667, 8433, body, cancel_after_pin));
        check(trace == std::vector<int>({2048, 8433, -8433}));
    }
    for (int eligible : {0, 1, 2, 255})
    for (int start : {INT32_MIN, -1, 0, 225, 226, 4321, INT32_MAX})
    for (int cut : {-1, 0, 4095, 4096, 4321, 16636, INT32_MAX})
    for (int total : {-1, 0, 4322, 4323, 8416, 8417, 16666, INT32_MAX}) {
        const bool valid = eligible == 1 && start >= 0 && int64_t(cut) - start >= 4096 &&
            int64_t(total) - cut >= 2 && int64_t(total) - cut < 4096;
        check(luna_tool_prefix_v1(eligible, start, cut, total) == valid);
        check(mi::server_detail::tool_prefix_cpp(eligible, start, cut, total) == valid);
    }
    {
        struct Entry {
            bool valid = true;
            int pin_priority = 2;
            mi::SnapshotHold hold{};
            uint64_t transient = 0;
        };
        struct Host {
            uint64_t observed = 0;
            void finish_yield_snapshot(uint64_t n) noexcept { observed += n; }
        } host;
        {
            mi::ScopedYieldSnapshot cleanup(host, 0);
        }
        check(host.observed == 0);
        try {
            mi::ScopedYieldSnapshot cleanup(host, 11);
            throw 1;
        } catch (int) {}
        check(host.observed == 11);
        {
            mi::ScopedYieldSnapshot cleanup(host, 5);
        }
        check(host.observed == 16);
        std::vector<Entry> ring(2);
        uint64_t serial = 0;
        const auto token = mi::tag_checkpoint(ring[0], serial);
        check(token && !mi::retire_checkpoint(ring, 0));
        check(!mi::retire_checkpoint(ring, token + 1));
        check(mi::retire_checkpoint(ring, token));
        check(ring[0].valid && ring[0].pin_priority == 0 && !ring[0].transient);
        check(!mi::retire_checkpoint(ring, token));
        check(ring[1].pin_priority == 2);
        ring[0] = {};
        const auto stale = mi::tag_checkpoint(ring[0], serial);
        const auto live = mi::tag_checkpoint(ring[0], serial);
        check(stale != live && !mi::retire_checkpoint(ring, stale));
        check(ring[0].pin_priority == 2 && ring[0].transient == live);
        ring[0].hold = {42, 1};
        check(!mi::retire_checkpoint(ring, live));
        check(ring[0].pin_priority == 2 && !ring[0].transient && ring[0].hold.generation == 42);
        ring[0].hold = {};
        check(!mi::retire_checkpoint(ring, live));
        const auto duplicate = mi::tag_checkpoint(ring[0], serial);
        mi::retain_snapshot(ring[0], 2);
        check(!mi::retire_checkpoint(ring, duplicate) && ring[0].pin_priority == 2);
        const auto evicted = mi::tag_checkpoint(ring[0], serial);
        ring[0].valid = false;
        check(!mi::retire_checkpoint(ring, evicted) && ring[0].pin_priority == 2);
        ring.clear();
        check(!mi::retire_checkpoint(ring, evicted));
        ring.emplace_back();
        const auto newer = mi::tag_checkpoint(ring[0], serial);
        check(!mi::retire_checkpoint(ring, evicted));
        ring[0].pin_priority = 3;
        check(!mi::retire_checkpoint(ring, newer) && ring[0].pin_priority == 3);
        ring[0].pin_priority = 2;
        serial = UINT64_MAX;
        check(!mi::tag_checkpoint(ring[0], serial) && !ring[0].transient);
        check(serial == UINT64_MAX && ring[0].pin_priority == 2);
    }
    {
        struct Slot {
            bool valid;
            int pin_priority;
            uint64_t last_used_seq;
            mi::SnapshotHold hold{};
        };
        struct Manager {
            std::vector<Slot> ring;
            uint64_t seq = 7;
            uint64_t hold_latest_snapshot() { return mi::hold_latest(ring, seq); }
            void release_snapshot_hold(uint64_t id) { mi::release_hold(ring, id); }
        } model{{{true, 2, 6}, {true, 1, 7}}};
        auto& ring = model.ring;
        auto victim = [&](size_t preferred, int priority) {
            return mi::avoid_parked(ring, preferred, priority);
        };
        check(victim(1, 1) == 1);
        {
            mi::ScopedSnapshotHold hold(model, false);
            check(victim(1, 1) == 1);
        }
        try {
            mi::ScopedSnapshotHold hold(model, true);
            check(victim(1, 1) == ring.size());  // skip ordinary write
            check(victim(1, 2) == 1);            // host checkpoint still wins
            ring[1].last_used_seq = ++model.seq;
            {
                mi::ScopedSnapshotHold other(model, true);
                ring.push_back({true, 1, 9});    // growth invalidates raw pointers
                check(victim(1, 1) == 2);
            }
            check(victim(1, 1) == 2);            // one of two holders left
            throw 1;
        } catch (int) {}
        check(victim(1, 1) == 1);
        const auto stale = model.hold_latest_snapshot();
        ring[1].valid = false;
        check(victim(1, 1) == 1);                // released by memory pressure
        ring[1] = {true, 1, model.seq = 10};
        const auto current = model.hold_latest_snapshot();
        check(current != stale && current != 0);
        model.release_snapshot_hold(stale);
        check(victim(1, 1) == 2);
        model.release_snapshot_hold(current);
        check(victim(1, 1) == 1);
        ring = {{true, 1, model.seq = 11}};
        mi::ScopedSnapshotHold only(model, true);
        check(victim(0, 0) == 1 && victim(0, 2) == 0);
        ring.clear(); // release after full cache clear
    }
    for (int mode : {0, 1, 2, 3, 255})
    for (int fresh : {-1, 0, 65535, 65536, 98303, 98304, 131072, 163840, 196389, INT32_MAX})
    for (int used : {INT32_MIN, -1, 0, 6, 7, 8, 9, 10, 11, 12, INT32_MAX})
    for (int64_t t : {-1LL, 0LL, 2499999LL, 2500000LL, 4100000LL, 4100001LL,
                      4499999LL, 4500000LL, 4600000LL, 6100000LL, 6100001LL, 9999999999LL}) {
        const int more = (fresh >= 65536) + (fresh >= 98304) + (fresh >= 131072) + (fresh >= 163840);
        const int64_t budget = (mode == 1 ? 4500000 : 2500000) + more * 500000;
        int64_t expected = 0;
        if (mode <= 1 && fresh >= 0 && used >= 0 && used < 8 + more && t >= 0) {
            if (!mode && t < budget) expected = 2000000;
            if (mode && t <= budget-400000) expected = std::min<int64_t>(2000000,budget-t);
        }
        check(luna_progress_us_v1(fresh, used, t, mode) == expected);
        check(mi::server_detail::progress_us_cpp(fresh, used, t, mode) == expected);
    }
    // The ninth and tenth starts must fit this handoff, never a new
    // checkpoint or a priority ticket arriving during dispatch.
    {
        using namespace mi::server_detail;
        check(spare_loan_us(16, 4096, 8, 2870000) == 1630000);
        check(spare_ready(8, 8, 0));
        check(!spare_ready(8, 9, 0));
        check(!spare_ready(8, 7, 0));
        check(!spare_ready(8, 8, 1));
        check(!spare_ready(0, 0, 0));
        for (int n : {-1, 0, 8, 9, 10, 16, INT32_MAX})
        for (int fresh : {-1, 0, 4095, 4096, 6144, INT32_MAX})
        for (int used : {-1, 0, 7, 8, 9, 10, INT32_MAX})
        for (int64_t us : {-1LL, 0LL, 2499999LL, 2870000LL, 3300000LL, 3300001LL, 4500000LL}) {
            const auto t = luna_spare_us_v1(n, fresh, used, us);
            check(t == spare_us_cpp(n, fresh, used, us));
            check(!t || (t >= 1200000 && t <= 2000000 && t + us <= 4500000));
        }
    }
    {
        using namespace mi::server_detail;
        // Replay the second checkpoint with fixed clocks. An invitation
        // can still be refused after the loan was calculated.
        auto second = [&](int prior, int ms, int arrivals, bool cancel, int wanted) {
            bool aborted = false;
            int used = prior;
            auto handoff = [&] {
                if (used < 8) return mixed_loan_us(used++, 3000000) > 0;
                if (!spare_loan_us(16, 4096, used, 3000000)) return false;
                const int left = 16 - used++;
                return spare_ready(left, left + arrivals, arrivals);
            };
            const int count = bounded_handoffs(16 - prior, aborted,
                [&] { return cancel && used == 8; }, handoff, [&] { return ms; });
            check(count == wanted);
            check(aborted == cancel);
            check(mixed_loan_us(used, 3000000) == 0);
        };
        second(5, 1500, 0, false, 3);
        second(5, 1499, 0, false, 5);
        second(6, 1500, 0, false, 3);
        second(6, 500, 1, false, 2);
        second(6, 500, 0, true, 2);
    }
    // An exhausted early allowance must not permanently disarm the callback.
    // A cached prefix, a nearly finished tail or a spurious wake cannot earn a turn.
    using mi::server_detail::ProgressWindow;
    for (int fresh : {-1, 8191, 8192, 65536, 98304, INT32_MAX})
    for (int span : {INT32_MIN, 0, 66047, 66048, 68842, 98815, 98816, 196287, INT32_MAX})
    for (int used : {-1, 7, 8, 9, 10, 16})
    for (int64_t spent : {INT64_C(-1), INT64_C(0), INT64_C(4333777), INT64_C(4600000),
                          INT64_C(4600001), INT64_C(5100000), INT64_C(5100001), INT64_MAX})
    for (uint8_t mode : {0, 1, 2, 3}) {
        const auto actual = luna_advance_us_v1(fresh, span, used, spent, mode);
        check(actual == mi::server_detail::advance_us_cpp(fresh, span, used, spent, mode));
        if (actual) check(actual >= 400000 && actual <= 2000000);
    }
    {
        ProgressWindow p{253, 196287};
        check(!p.advance(8445, 8, 0, true));
        check(!p.release_small_save(true, 1));
        p.advance_mode = 1;
        check(p.release_small_save(true, 1));
        check(!p.release_small_save(false, 1));
        check(!p.release_small_save(true, 0));
        check(!p.release_small_save(true, 2));
        check(!p.recheck(3, 8, 0, true, 6397, 8444, 1));
        check(p.recheck(3, 8, 0, true, 6397, 8445, 1));
        check(!p.recheck(3, 8, 0, true, 6397, 8445, 1, 1));
        check(!p.recheck(3, 8, 0, true, 6397, 8445, 9));
        check(p.sweep_due(6397, 8445, 8, 3830018, true, 3, 1));
        check(p.sweep_due(6397, 8445, 8, 3830018, true, 9, 0));
        check(!p.sweep_due(6397, 8445, 8, 3830018, true, 8, 0));
        check(!p.sweep_due(6398, 8445, 8, 3830018, true, 3, 1));
        check(!p.sweep_due(6397, 8445, 8, 5100001, true, 3, 1));
        check(!p.sweep_due(6397, 8445, 7, 0, true, 3, 1));
        check(!p.sweep_due(6397, 8445, 8, 3830018, false, 3, 1));
        check(!p.sweep_due(6397, 65789, 8, 0, true, 3, 1));
        check(!p.advance(8445, 8, 0, false));
        check(p.advance(8445, 9, 5100000, true) == 400000);
        check(!p.advance(8445, 9, 5100001, true));
        check(!p.advance(8445, 10, 0, true));
        check(!p.recheck(4, 10, 0, true, 8445, 253 + 98304, 1));
        check(p.recheck(4, 10, 0, true, 8445, 253 + 131072, 1));
        check(!p.advance(196287-511, 8, 0, true));
        check(p.advance(196287-512, 8, 0, true) == 2000000);
        check(!p.advance(INT32_MIN, 8, 0, true));
        p.base = 131072;
        check(!p.advance(p.base + 8192, 8, 0, true));
        p.base = 253;
        p.backlog = 10;
        check(!p.release_small_save(true, 1));
        check(!p.advance(8445, 8, 0, true));
        p.backlog = 0; p.initial = 12;
        check(!p.advance(8445, 8, 0, true));
        p.initial = 0; p.end = 68842;
        check(!p.advance(8445, 9, 4333777, true));
        p.advance_mode = 2;
        check(p.release_small_save(true, 1));
        check(p.advance(8445, 9, 4333777, true) == 666223);
        check(!p.advance(8445, 10, 0, true));
        check(!p.ordinary(65536+253, 10, 0, true));
        check(p.retry(8445, 8445, true, false, 8));
        check(!p.retry(8445, 8444, true, false, 8));
        check(!p.retry(8445, 8445, true, true, 8));
    }
    const ProgressWindow w{81920, 278310};
    const ProgressWindow deep{81920, 278310, 0, 16};
    {
        mi::server_detail::TimedOrder order;
        int priority = 0, interactive = 0;
        auto text = order.publish([&] { ++priority; }, 31, true, false);
        auto stream = order.publish([&] { ++interactive; }, 32, false, true);
        auto live = order.publish([&] { ++priority; }, 33, true, false);
        const auto remove = [&](bool tool) { --(tool ? interactive : priority); };
        const auto fin = [](int fd, bool detect) { return fd != 33 && detect; };
        check(order.sweep(fin, remove) == 1);
        check(order.sweep(fin, remove) == 0);
        check(priority == 1 && interactive == 1);
        check(!order.watching(text) && order.watching(live) && order.watching(stream));
        check(!order.forget(text)); // original waiter must not decrement twice
        auto later = order.publish([&] { ++priority; }, 31, true, false);
        check(later > live && !order.forget(text) && order.watching(later));
        check(!mi::server_detail::ticket_matches(false, later, true, live));
        check(order.forget(live));
        --priority;
        check(order.sweep([](int, bool) { return true; }, remove) == 2);
        check(priority == 0 && interactive == 0 && !order.forget(stream));
        // A peer disconnects during the first guest. A concurrent waiter and
        // the owner must never both count that disconnect.
        for (int n = 0; n < 40; ++n) {
            std::atomic<int> entries{0};
            auto id = order.publish([&] { ++entries; }, 42, true, true);
            bool disconnected = false;
            auto gone = [&](int fd, bool fin) { return disconnected && fd == 42 && fin; };
            auto retire = [&](bool) { --entries; };
            check(order.sweep(gone, retire) == 0 && order.watching(id));
            disconnected = true;
            auto thread = std::async(std::launch::async, [&] {
                if (order.forget(id)) --entries;
            });
            order.sweep(gone, retire);
            thread.get();
            check(!order.watching(id) && entries == 0);
        }
        auto untouched = order.publish([&] { ++priority; });
        check(!order.watching(untouched) && order.sweep(fin, remove) == 0 && priority == 1);
    }
    {
        // Pause after obtaining a ticket but before publishing its counters.
        // The snapshot must not pair that serial with the old counters.
        mi::server_detail::TimedOrder order;
        std::promise<void> inside, release, sampling;
        auto go = release.get_future();
        std::atomic<int> count{0};
        auto publisher = std::async(std::launch::async, [&] {
            return order.publish([&] {
                inside.set_value();
                go.wait();
                ++count;
            });
        });
        inside.get_future().wait();
        auto reader = std::async(std::launch::async, [&] {
            sampling.set_value();
            return order.sample([&](uint64_t serial) {
                return std::make_pair(serial, count.load());
            });
        });
        sampling.get_future().wait();
        check(reader.wait_for(std::chrono::milliseconds(20)) == std::future_status::timeout);
        release.set_value();
        check(publisher.get() == 1);
        const auto snap = reader.get();
        check(snap.first == 1 && snap.second == 1);
        const auto late = order.publish([&] { ++count; });
        check(!mi::server_detail::ticket_matches(false, late, true, snap.first));
    }
    const ProgressWindow earned{81920, 278310, 0, 16, 0, 0, 99};
    {
        using namespace mi::server_detail;
        check(ticket_matches(true, 99, true, 0, 99));
        check(!ticket_matches(true, 100, true, 0, 99));
        check(!ticket_matches(true, 0, true, 0, 99));
        check(!ticket_matches(false, 98, true, 0, 99));
        check(!ticket_matches(true, 98, true, 98, 99));
        check(ticket_matches(false, 98, true, 98, 99));
        check(ticket_matches(true, 100, true, 0, 0));
        using namespace std::chrono;
        const steady_clock::time_point now{};
        const auto deadline = loan_deadline(now, 1200000);
        check(deadline - now == microseconds(1200000));
        check(deadline - (now + milliseconds(100)) == milliseconds(1100));
        check(before_deadline(deadline - microseconds(1), deadline));
        check(!before_deadline(deadline, deadline));
        check(!before_deadline(deadline + microseconds(1), deadline));
    }
    check(!deep.recheck(3, 7, 4155069, true, 88064, 90112, 9));
    check(earned.recheck(3, 7, 4155069, true, 88064, 90112, 9));
    check(!earned.recheck(3, 7, 4155069, true, 88064, 90111, 9));
    check(!earned.recheck(3, 7, 4155069, true, 88064, 90112, 10));
    check(!earned.recheck(3, 7, 4155069, true, 88064, 90112, 8));
    check(!earned.recheck(3, 7, 4155069, true, 88064, 90112, 9, 1, 1));
    check(!earned.recheck(3, 7, 4155069, false, 88064, 90112, 9));
    check(earned.grant(90112, 7, 4100000, true) == 400000);
    check(earned.grant(90112, 7, 4155069, true) == 1594931);
    check(earned.grant(90112, 7, 4550001, true) == 0);
    check(earned.retry(90112, 90112, true, false, 7));
    check(!earned.retry(90112, 90112, true, true, 7));
    check(!earned.retry(90112, 90111, true, false, 7));
    check(!earned.retry(90112, 90112, false, false, 7));
    check(!earned.retry(90112, 90112, true, false, 0));
    check(!deep.retry(90112, 90112, true, false, 7));
    check(earned.recheck(3, 7, 4550001, true, 90112, 94208, 9));
    check(earned.grant(81920 + 65536, 7, 4155069, true) == 844931);
    check(earned.grant(90112, 8, 4155069, true) == deep.grant(90112, 8, 4155069, true));
    const ProgressWindow last{81920, 278310, 0, 16, 0, 0, 99, true};
    const ProgressWindow no_deadline{81920, 278310, 0, 16, 0, 0, 0, true};
    check(last.recheck(7, 15, 8319873, true, 100352, 102400, 1));
    check(!last.recheck(7, 15, 8319873, true, 100352, 102400, 2));
    check(!last.recheck(7, 15, 8319873, true, 100352, 102400, 1, 1, 1));
    check(!last.recheck(7, 15, 8319873, true, 100352, 102400, 0));
    check(!last.recheck(7, 15, 8319873, true, 100352, 102399, 1));
    check(last.grant(102400, 15, 8319873, true) == 1180127);
    check(!no_deadline.grant(102400, 15, 8319873, true));
    check(!earned.grant(102400, 15, 8319873, true));
    check(!last.grant(102400, 15, 8500001, true));
    check(!last.grant(102400, 14, 8319873, true));
    check(!last.grant(102400, 16, 8319873, true));
    check(!last.grant(102400, 15, 8319873, false));
    check(!last.retry(102400, 102400, true, true, 15));
    check(!last.retry(102400, 102399, true, false, 15));
    const ProgressWindow ninth{81920, 278310, 0, 16, 9, 77};
    check(ninth.recheck(2, 8, 2000000, true, 86016, 90112, 8, 1, 1));
    check(!ninth.recheck(2, 8, 2000000, true, 86016, 90112, 8, 1, 0));
    check(!ninth.recheck(2, 8, 2000000, true, 86016, 90112, 9, 2, 2));
    check(!ninth.recheck(2, 8, 2000000, true, 86016, 90111, 8, 1, 1));
    check(!ninth.recheck(2, 8, 4550001, true, 86016, 90112, 8, 1, 1));
    check(ninth.recheck(2, 8, 2000000, true, 86016, 147456, 8, 1, 0));
    check(!deep.recheck(2, 8, 2000000, true, 86016, 90112, 8, 1, 1));
    check(ninth.recheck(3, 9, 2200000, true, 90112, 94208, 7, 0, 0));
    using mi::server_detail::ticket_matches;
    check(ticket_matches(false, 76, true, 77));
    check(ticket_matches(false, 77, true, 77));
    check(!ticket_matches(false, 78, true, 77));
    check(!ticket_matches(false, 0, true, 77));
    check(!ticket_matches(true, 0, true, 77));
    check(!ticket_matches(false, 77, true, 0));
    check(ticket_matches(true, 0, true, 0));
    check(ticket_matches(false, 88, false, 0));
    for (int n : {INT32_MIN, 0, 8, 9, 10, 16, 17, INT32_MAX})
    for (int p : {-1, 0, 8, 9, 15, 16, INT32_MAX})
    for (int left : {INT32_MIN, 0, 1, 2, 7, 8, 9, INT32_MAX})
    for (int waiting : {-1, 0, 1, 2, 7, 8, 9, INT32_MAX})
    for (int live : {-1, 0, 1, 2, 7, 8, INT32_MAX})
    for (int safe : {0, 1, 2, 7, INT32_MAX}) {
        const auto timed = luna_timed_text_v1(n, p, left, waiting, live, safe);
        check(timed == mi::server_detail::timed_text_cpp(n, p, left, waiting, live, safe));
        if (timed) check(live > 0 && live < waiting && safe == live && waiting == left);
    }
    check(deep.grant(81920 + 8191, 8, 0, true) == 0);
    check(deep.grant(81920 + 8192, 8, 0, false) == 0);
    check(deep.grant(81920 + 8192, 8, 3600000, true) == 2000000);
    check(!deep.recheck(2, 8, 3600000, true, 86016, 88064, 8));
    check(deep.recheck(2, 8, 3600000, true, 86016, 90112, 8));
    // One of nine priority tickets is still pending: wait for ordinary credit.
    check(!deep.recheck(2, 8, 3600000, true, 86016, 90112, 8, 1));
    check(deep.recheck(2, 8, 3600000, true, 86016, 147456, 8, 1));
    check(deep.recheck(2, 8, 4549999, true, 86016, 90112, 8, 0));
    check(!deep.grant(90112, 8, 4550001, true));
    check(deep.retry(90112, 90112, true, false, 8));
    check(!deep.retry(90112, 90112, true, true, 8));
    check(!deep.retry(90112, 90111, true, false, 8));
    check(!deep.retry(90112, 90112, false, false, 8));
    check(!w.retry(90112, 90112, true, false, 8));
    // Ordinary credit can expire while saving. The secondary grant
    // still needs an interactive-only permit, and one text ticket remains.
    check(deep.ordinary(147456, 8, 4599999, true) > 0);
    check(deep.ordinary(147456, 8, 4600001, true) == 0);
    check(deep.grant(147456, 8, 4600001, true) > 0);
    check(!mi::server_detail::spare_ready(8, 8, 1));
    check(deep.retry(147456, 147456, true, false, 8));
    check(!deep.retry(147456, 147456, true, false, 7));
    check(deep.recheck(2, 8, 4600001, true, 147456, 180224, 8, 1));
    check(deep.recheck(2, 8, 4550001, true, 90112, 94208, 8, 0));
    check(!deep.recheck(2, 8, 3600000, true, 86016, 90112, 0));
    check(!deep.recheck(2, 8, 3600000, true, 86016, 90112, 9));
    check(!deep.recheck(2, 8, 3600000, true, 86016, 90112, 7));
    check(deep.recheck(2, 8, 3600000, true, 86016, 278310 - 512, 8));
    check(!deep.recheck(2, 8, 3600000, true, 86016, 278310 - 511, 8));
    check(!deep.recheck(6, 16, 3600000, true, 86016, 278310 - 512, 1));
    check(deep.grant(81920 + 65536, 8, 4600000, true) == w.grant(81920 + 65536, 8, 4600000, true));
    for (int n : {-1, 0, 8, 9, 12, 16, INT32_MAX})
    for (int fresh : {INT32_MIN, -1, 8191, 8192, 12288, 20480, 65536, INT32_MAX})
    for (int used : {-1, 0, 7, 8, 9, 10, 12, 15, 16, INT32_MAX})
    for (int64_t us : {-1LL, 0LL, 4550000LL, 4550001LL, 8300000LL, 8300001LL, 8319873LL, 8500000LL, 8500001LL, 9500000LL}) {
        const auto tail = luna_last_us_v1(fresh, used, us, n);
        check(tail == mi::server_detail::last_us_cpp(fresh, used, us, n));
        check(!tail || (tail >= 1000000 && tail <= 2000000 && us + tail <= 9500000 && n == used + 1));
        const auto early = luna_early_us_v1(fresh, used, us, n);
        check(early == mi::server_detail::early_us_cpp(fresh, used, us, n));
        check(!early || (early >= 1200000 && early <= 2000000 && us + early <= 9500000));
        const auto granted = luna_backlog_us_v1(fresh, used, us, n);
        check(granted == mi::server_detail::backlog_us_cpp(fresh, used, us, n));
        check(!granted || (granted >= 1200000 && granted <= 2000000 && us + granted <= 9500000));
    }
    const ProgressWindow burst{81920, 93477, 16};
    check(burst.grant(83967, 8, 0, true) == 0);
    check(burst.grant(83968, 8, 4600000, true) == 0);
    check(burst.grant(83968, 8, 2999999, false) == 2000000);
    check(burst.grant(81919, 0, 0, true) == 0);
    check(burst.grant(93478, 0, 0, true) == 0);
    check(!burst.recheck(2, 8, 4128458, true, 86016, 88064, 8));
    check(burst.recheck(2, 8, 1650000, false, 86016, 88064, 8));
    check(!burst.recheck(2, 8, 1650000, false, 86016, 88063, 8));
    check(!burst.recheck(2, 8, 1650000, true, 86016, 88064, 8));
    check(burst.recheck(4, 15, 4400000, false, 90112, 92160, 1));
    check(!burst.recheck(4, 16, 3100000, false, 90112, 92160, 2));
    check(!burst.recheck(3, 11, 0, true, 88064, 90112, 0));
    check(!burst.recheck(3, 11, 6100001, true, 88064, 90112, 8));
    check(!burst.recheck(4, 12, 0, true, 90112, 92160, 8));
    for (int initial : {INT32_MIN, -1, 0, 8, 9, 10, 12, 16, INT32_MAX})
    for (int rows : {-1, 0, 2047, 2048, 4096, 6144, 8192, 65536, 163840, INT32_MAX})
    for (int used : {-1, 0, 7, 8, 9, 10, 11, 12, 14, 15, 16})
    for (int mixed : {0, 1, 2})
    for (int64_t us : {-1LL, 0LL, 2499999LL, 4100000LL, 4600000LL, 6100000LL, 6100001LL}) {
        const auto actual = luna_burst_us_v1(rows, used, us, mixed, initial);
        check(actual == mi::server_detail::burst_us_cpp(rows, used, us, mixed, initial));
        if (initial >= 0 && (initial <= 8 || mixed)) check(actual == luna_progress_us_v1(rows, used, us, mixed));
        if (rows < 0 || used < 0 || used >= 16 || initial < 0 || mixed > 1 || us < 0) check(!actual);
        check(actual == 0 || (actual >= 400000 && actual <= 2000000));
    }
    check(w.recheck(8, 8, 3980000, true, 86016, 163840, 1));
    check(w.recheck(2, 8, 2400000, false, 86016, 163840, 1));
    check(!w.recheck(8, 8, 0, true, 86016, 147455, 1));
    check(w.recheck(8, 8, 0, true, 86016, 147456, 1));
    check(!w.recheck(8, 8, 0, true, 147455, 147456, 1));
    check(!w.recheck(8, 8, 0, true, 86016, 147456, 0));
    check(!w.recheck(8, 8, 0, true, 86016, 277799, 1));
    check(!w.recheck(8, 7, 0, true, 86016, 147456, 1));
    check(!w.recheck(8, 8, 0, true, 81919, 147456, 1));
    check(w.recheck(11, 11, 6100000, true, 273920, 277798, 1));
    check(!w.recheck(12, 12, 0, true, 273920, 277798, 1));
    check(!w.recheck(8, 8, 0, true, 81920, INT32_MIN, 1));
    {
        // All tickets must be watched. Never outrank priority text or
        // change the ordering of a bonus handoff for a larger backlog.
        mi::server_detail::TimedOrder q;
        std::atomic<int> total{0}, priority{0};
        auto add = [&](int fd) { return q.publish([&] { ++total; }, fd, true, true); };
        auto first = [&] { return q.oldest_interactive(total, priority); };
        const auto a = add(5);
        check(first() == 0);
        check(q.oldest_interactive(total, priority, a) == a);
        const auto frozen = q.sample([](uint64_t last) { return last; });
        check(frozen == a);
        ++priority; check(!q.oldest_interactive(total, priority, a)); --priority;
        const auto b = add(6), c = add(7);
        check(first() == a);
        check(q.forget(a)); --total;
        const auto continuation = add(8);
        check(!q.oldest_interactive(total, priority, frozen));
        check(q.oldest_interactive(total, priority, b) == b);
        check(first() == b);
        check(!mi::server_detail::ticket_matches(true, continuation, true, 0, first()));
        check(q.sweep([](int fd, bool) { return fd == 6; }, [&](bool extra) {
            check(extra); --total;
        }) == 1);
        check(!q.forget(b) && first() == c);
        ++total; check(first() == 0); --total;
        ++priority; check(first() == 0); --priority;
        const auto text = q.publish([&] { ++total; }, 9, true, false);
        check(first() == 0);
        check(q.forget(text)); --total;
        for (int fd = 10; fd < 16; ++fd) add(fd);
        check(first() == c);
        add(16);
        check(first() == 0);
    }
    // A missing prompt capture, a park, a shared/explicit cut or a bad finish
    // must keep the ordinary output save. An invalid flag is never true.
    for (int enabled : {0, 1, 2})
    for (int timed : {0, 1, 255})
    for (int extended : {0, 1, 2})
    for (int stored : {0, 1, 2})
    for (int plain : {0, 1, 2})
    for (int clean : {0, 1, 2}) {
        bool want = enabled == 1 && timed == 1 && extended == 1 &&
                    stored == 1 && plain == 1 && clean == 1;
        check(luna_prompt_only_v1(enabled, timed, extended, stored, plain, clean) == want);
        check(mi::server_detail::prompt_only_cpp(enabled, timed, extended, stored, plain, clean) == want);
        check(mi::server_detail::prompt_only(enabled, timed, extended, stored, plain, clean) == want);
    }
    for (int active : {0, 1, 2})
    for (int eligible : {0, 1, 255})
    for (int thinking : {0, 1, 2})
    for (int forced : {0, 1, 2})
    for (uint64_t n : {0ull, 512ull, 513ull, 559ull, 568ull, 655ull, 768ull, 769ull, 4096ull, ~0ull})
    for (int k : {INT32_MIN, 0, 1, 192, 384, 385, INT32_MAX}) {
        const bool want = active == 1 && eligible == 1 && !thinking && !forced &&
                          n >= 513 && n <= 768 && k >= 1 && k <= 384;
        check(luna_auto_guest_v1(active, eligible, thinking, forced, n, k) == want);
        check(mi::server_detail::auto_guest_cpp(active, eligible, thinking, forced, n, k) == want);
    }
    for (int enabled : {0, 1, 2, 255})
    for (int thinking : {0, 1, 2, 255})
    for (uint64_t n : {0ull, 1ull, 512ull, 513ull, 4095ull, 4096ull, 196288ull})
    for (int k : {INT32_MIN, 0, 1, 64, 384, 385, INT32_MAX}) {
        int want = 0;
        if (enabled == 1 && thinking <= 1 && k > 0) {
            if (n >= 4096) want = 1;
            if (!thinking && n >= 1 && n <= 512 && k <= 384) want = 2;
        }
        check(luna_tool_turn_v1(enabled, thinking, n, k) == want);
        check(mi::server_detail::tool_turn_cpp(enabled, thinking, n, k) == want);
    }
    for (int mode : {0, 1, 2, 3, 255})
    for (uint64_t n : {0ull, 1ull, 42ull, 512ull, 513ull, ~0ull})
    for (int k : {INT32_MIN, -1, 0, 1, 64, 65, 288, 384, 385, 1500, 1501, INT32_MAX}) {
        const bool want = n && n <= 512 && ((mode == 1 && k > 64 && k <= 1500) ||
                                            (mode == 2 && k > 0 && k <= 384));
        check(luna_interactive_v1(mode, n, k) == want);
        check(mi::server_detail::interactive_cpp(mode, n, k) == want);
    }
    for (int mode : {0, 1, 2, 255})
    for (int n : {INT32_MIN, -1, 0, 1, 111, 112, 113, INT32_MAX})
    for (int64_t elapsed : {-1LL, 0LL, 1999999LL, 2000000LL, 9999999999LL}) {
        const bool want = mode == 1 && n > 0 && (elapsed >= 2000000 || n >= 112);
        check(luna_park_v1(mode, n, elapsed) == want);
        check(mi::server_detail::park_cpp(mode, n, elapsed, 2000000) == want);
    }
    for (int n : {-1, 0, 5, 7, 8, INT32_MAX})
    for (int64_t t : {-1LL, 0LL, 2499999LL, 2500000LL, 4100000LL, 4100001LL, 9999999999LL}) {
        const int64_t grant = n<0 || n>=8 || t<0 || t>4100000 ? 0 :
                              (t<2500000 ? 2000000 : 4500000-t);
        check(luna_loan_us_v1(n, t) == grant);
        check(mi::server_detail::loan_us_cpp(n, t) == grant);
        check(luna_park_v2(1, 10, 600000, grant) == (grant <= 600000));
        check(mi::server_detail::park_cpp(1, 10, 600000, grant) == (grant <= 600000));
    }
    for (int used : {INT32_MIN, -1, 0, 1, 6, 7, 8, 9, INT32_MAX})
    for (int64_t elapsed : {-1LL, 0LL, 1LL, 2499999LL, 2500000LL, 2500001LL, 9999999999LL}) {
        const bool want = used >= 0 && used < 8 && elapsed >= 0 && elapsed < 2500000;
        check(luna_admit8_v1(used, elapsed) == want);
        check(mi::server_detail::admit8_cpp(used, elapsed) == want);
    }
    for (int round : {-1, 0, 1, 2, 3, 4, 6, 7, 8, INT32_MAX})
    for (int prev : {-1, 0, 1, 2048, INT32_MAX})
    for (int pos : {-1, 0, 2048, 2049, 4095, 4096, INT32_MAX})
    for (int end : {-1, 0, 2048, 2560, 4607, 4608, INT32_MAX})
    for (int n : {-1, 0, 1, INT32_MAX}) {
        const bool want = (round == 1 || round == 2) && prev > 0 && n > 0 &&
            int64_t(pos) - prev >= 2048 && int64_t(end) - pos >= 512;
        check(luna_recheck_v1(round, prev, pos, end, n) == want);
        check(mi::server_detail::recheck_cpp(round, prev, pos, end, n) == want);
        const bool late = round >= 1 && round < 8 && prev > 0 && n > 0 &&
            int64_t(pos) - prev >= 2048 && int64_t(end) - pos >= 512;
        check(luna_recheck8_v1(round, prev, pos, end, n) == late);
        check(mi::server_detail::recheck8_cpp(round, prev, pos, end, n) == late);
    }

    for (int enable : {0, 1})
    for (int n : {0, 512, 513})
    for (int k : {-1, 0, 1, 64, 65})
        check(luna_short_v1(enable, n, k) == (enable && n <= 512 && k > 0 && k <= 64));

    for (int waiting : {INT32_MIN, -1, 0, 1, 2, 3, 4, INT32_MAX}) {
        const int budget = waiting <= 0 ? 0 : waiting >= 3 ? 3 : waiting;
        check(luna_short3_v1(waiting) == budget);
        check(mi::server_detail::short3_budget_cpp(waiting) == budget);
        for (int cancel_at = 0; cancel_at <= 3; ++cancel_at)
        for (int fail_at = 0; fail_at <= 3; ++fail_at) {
            int attempts = 0, queue = waiting;
            bool aborted = false;
            int served = mi::server_detail::short3_handoffs(queue, aborted,
                [&] { return attempts == cancel_at; },
                [&] {
                    queue = 12; // later arrivals cannot extend the original budget
                    return attempts++ != fail_at;
                });
            int want = std::min({budget, cancel_at, fail_at});
            check(served == want);
            check(aborted == (cancel_at < budget && cancel_at <= fail_at));
            check(attempts == want + (fail_at < budget && fail_at < cancel_at));
        }
    }

    for (int n : {INT32_MIN, -1, 0, 1, 3, 4, 7, 8, INT32_MAX})
    for (int served : {-1, 0, 2, 3, 4, 5, 6, 7, INT32_MAX})
    for (int ms : {-1, 0, 1499, 1500, INT32_MAX}) {
        const bool want = served >= 3 && served < 7 && n > served && ms >= 0 && ms < 1500;
        check(luna_extra_short_v1(n, served, ms) == want);
        check(mi::server_detail::extra_short_cpp(n, served, ms) == want);
    }
    for (int enabled : {0, 1, 2})
    for (int round : {1, 2, 3})
    for (int prior : {INT32_MIN, 2, 3, 4, 5, INT32_MAX})
    for (int n : {INT32_MIN, 3, 4, 5, 6, INT32_MAX})
    for (int served : {-1, 2, 3, 4, 5, INT32_MAX})
    for (int ms : {-1, 1499, 1500, 2999, 3000, INT32_MAX}) {
        const bool want = enabled == 1 && round == 2 && ms >= 1500 && ms < 3000 &&
            ((prior == 3 && n == 5 && (served == 3 || served == 4)) ||
             ((prior == 3 || prior == 4) && n == 4 && served == 3));
        check(luna_drain_v1(enabled, round, prior, n, served, ms) == want);
        check(mi::server_detail::drain_cpp(enabled, round, prior, n, served, ms) == want);
    }
    // A new priority ticket may arrive during the cancel check. A drain
    // permit can still go only to a resumable guest, never the newcomer.
    for (int expected : {-1, 0, 1, 2, 3})
    for (int current : {0, 1, 2, 3})
    for (int priority : {0, 1, 2}) {
        check(mi::server_detail::drain_ready(expected, current, priority) ==
              ((expected == 1 || expected == 2) && current == expected && priority == 0));
    }
    // The last two turns still count failed invitations and honour both clocks.
    for (int n : {4, 5, 6})
    for (int fail : {2, 3, 4, 5})
    for (int cancel : {2, 3, 4, 5})
    for (int total : {4100000, 4100001}) {
        int calls = 0, queue = n;
        bool aborted = false;
        int served = mi::server_detail::bounded_handoffs(queue, aborted,
            [&] { return calls == cancel; },
            [&] {
                if (calls >= 3 && !mi::server_detail::mixed_loan_us(3 + calls, total)) return false;
                queue = 16;
                return calls++ != fail;
            },
            [] { return 2100; },
            [&](int done, int64_t ms) { return mi::server_detail::drain(1, 2, 3, n, done, ms); });
        int cap = n > 5 ? 3 : n;
        int expected = std::min({cap, fail, cancel, total <= 4100000 ? 5 : 3});
        check(served == expected);
        check(aborted == (expected == cancel && cancel < cap));
        check(calls == expected + (fail == expected && fail < cancel && fail < cap &&
              (fail < 3 || total <= 4100000)));
    }
    for (int n : {-1, 0, 2, 3, 4, 7, 9})
    for (int slow : {0, 180, 400, 512})
    for (int cancel : {0, 2, 3, 4, 7})
    for (int fail : {0, 2, 3, 5, 7}) {
        int calls = 0, now = 0, queue = n;
        bool aborted = false;
        int count = mi::server_detail::bounded_handoffs(queue, aborted,
            [&] { return calls == cancel; },
            [&] { queue = 100; now += slow; return calls++ != fail; },
            [&] { return now; });
        int budget = std::clamp(n, 0, 7);
        if (slow == 400) budget = std::min(budget, 4);
        if (slow == 512) budget = std::min(budget, 3);
        check(count == std::min({budget, cancel, fail}));
        check(aborted == (cancel < budget && cancel <= fail));
        check(calls == count + (fail < budget && fail < cancel));
    }
    for (int prev : {0, 512, 8192})
    for (int size : {512, 7679, 7680, 8192, 8704, 8705})
    for (int age : {-1, 0, 9999, 10000})
    for (int rows : {0, 1536, 1792, 2048, 2304, 2560, 3072})
    for (int waiting : {0, 1}) {
        bool recent = prev > 0 && std::abs(prev - size) <= 512 && age >= 0 && age < 10000;
        check(luna_first_v1(waiting, prev, size, age, rows) == (waiting || recent ? rows : 0));
    }
    for (int first = 1280; first <= 3328; first += 128)
    for (int end : {6656, 6657, 6912, 7168, 7169, 8286})
    for (int cut : {0, 6655, 6656, 8217, end-1, end}) {
        bool ok = first >= 1536 && first <= 3072 && first%256 == 0 &&
                  end-first > 4096 && cut >= 6656 && cut < end;
        check(luna_second_v1(first, end, cut) == (ok ? 6144-first : 0));
    }
    for (int enabled : {0, 1})
    for (int rounds = 1; rounds <= 32; ++rounds)
    for (int remaining : {31, 32})
    for (int drafted : {7, 8, 10, 12, 20, 40, 64})
    for (int accepted = 0; accepted <= drafted; ++accepted)
    for (int offset : {-1, 0, 1}) {
        int produced = rounds + accepted;
        bool early = rounds == 8;
        int us = produced * (early ? 7500 : 6650) + offset;
        bool want = enabled && remaining >= 32 && rounds%8 == 0 && drafted >= 8 &&
            100*accepted <= (early ? 35 : 40)*drafted &&
            us >= (early ? 7500 : 6650)*produced && 2*produced <= (early ? 3 : 4)*rounds;
        check(luna_bypass_v1(enabled, remaining, rounds, drafted, accepted, produced, us) == want);
    }
    // SSD checkpoint admission: limits first, then reuse * (prefill - read) > write.
    struct Disk {
        uint64_t bytes = 100, cap = 1000, written = 0, budget = 0;
        uint64_t free_bytes = 600, min_free = 500;
        uint32_t reuse = 2;
        uint64_t prefill_us = 900, write_us = 1000, read_us = 300;
    };
    auto check_disk = [&](uint8_t enabled, uint64_t tokens, Disk c) {
        const auto [bytes, cap, written, budget, free_bytes, min_free, reuse, prefill_us, write_us, read_us] = c;
        int want;
        if (enabled != 1) want = 0;
        else if (tokens == 0 || bytes == 0) want = -6;
        else if (tokens < 1024) want = -1;
        else if (cap > 0 && bytes > cap) want = -2;
        // Use subtraction and division so the independent oracle is exact at UINT64_MAX.
        else if (budget > 0 && (written > budget || bytes > budget - written)) want = -3;
        else if (free_bytes < bytes || free_bytes - bytes < min_free) want = -4;
        else {
            const uint64_t gain = prefill_us > read_us ? prefill_us - read_us : 0;
            want = gain != 0 && reuse > write_us / gain ? 1 : -5;
        }
        check(luna_disk_v1(enabled, tokens, 1024, bytes, cap, written, budget, free_bytes,
                           min_free, reuse, prefill_us, write_us, read_us) == want);
    };
    for (int enabled : {0, 1})
    for (uint64_t tokens : {0ull, 1023ull, 1024ull, 65536ull})
    for (uint64_t bytes : {0ull, 100ull, 1001ull})
    for (uint64_t cap : {0ull, 1000ull})
    for (uint64_t written : {0ull, 900ull, 901ull})
    for (uint64_t budget : {0ull, 1000ull})
    for (uint64_t free_bytes : {0ull, 599ull, 600ull})
    for (uint64_t min_free : {0ull, 500ull})
    for (uint32_t reuse : {0u, 1u, 2u, 3u})
    for (uint64_t read_us : {0ull, 300ull, 900ull, 2000ull})
    for (uint64_t write_us : {0ull, 1000ull, 1200ull})
        check_disk(enabled, tokens, {bytes, cap, written, budget, free_bytes, min_free,
                                     reuse, 900, write_us, read_us});
    check_disk(1, 1024, {.written = UINT64_MAX, .budget = UINT64_MAX});
    check_disk(1, 1024, {.written = UINT64_MAX - 100, .budget = UINT64_MAX});
    check_disk(1, 1024, {.free_bytes = UINT64_MAX, .min_free = UINT64_MAX});
    check_disk(1, 1024, {.free_bytes = UINT64_MAX, .min_free = UINT64_MAX - 100});
    check_disk(1, 1024, {.free_bytes = 99, .min_free = 0});
    check_disk(1, 1024, {.free_bytes = 100, .min_free = 0});
    check_disk(1, 1024, {.reuse = UINT32_MAX, .prefill_us = UINT64_MAX, .write_us = UINT64_MAX, .read_us = 0});
    check_disk(1, 1024, {.reuse = 1, .prefill_us = UINT64_MAX, .write_us = UINT64_MAX, .read_us = 0});
    check_disk(1, UINT64_MAX, {.bytes = UINT64_MAX, .cap = UINT64_MAX, .free_bytes = UINT64_MAX, .min_free = 0});
    std::cout << "C ABI cases passed: " << checks << '\n';
}
