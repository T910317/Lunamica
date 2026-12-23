#include "server.hpp"
#include "cors_policy.hpp"
#ifdef LUNAMICA_RUST
#include "lunamica_policy.h"
#endif
#include "short_handoff.hpp"
#include "snapshot_hold.hpp"
#include "api_schemas.hpp"
#include "http_codec.hpp"
#include "json.hpp"
#include "prefix_cache.hpp"
#include "prose_bias.hpp"
#include "fixed_digits.hpp"
#include "sampler.hpp"

#include <algorithm>
#include <arpa/inet.h>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fcntl.h>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <signal.h>
#include <sstream>
#include <stdexcept>
#if defined(__APPLE__) || defined(__FreeBSD__) || defined(__OpenBSD__) || defined(__NetBSD__)
#define MOMETAL_USE_KQUEUE 1
#include <sys/event.h>
#endif
#include <sys/socket.h>
#include <sys/time.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <utility>
#include <vector>

namespace mi {

namespace {


using namespace server_detail;

bool night_enabled(const char* key) {
    const char* v = std::getenv(key);
    return v && std::strcmp(v, "1") == 0;
}

// No thread owns another request's pointer. A single permit lives entirely
// under infer_mtx. The guest owns that same lock until its turn guard retires.
// The suspended request closes the permit before restarting its own work.
struct NightShortWait {
    ServerState& st;
    bool pending;
    const bool interactive;
    uint64_t serial = 0;
    bool watched = false;
    NightShortWait(ServerState& s, bool candidate, bool extra, bool allow_timed, int fd, bool detect_fin)
        : st(s), pending(candidate || extra), interactive(!candidate && extra) {
        const auto publish = [&] {
            if (candidate) st.night_priority_waiting.fetch_add(1, std::memory_order_relaxed);
            if (pending) st.night_short_waiting.fetch_add(1, std::memory_order_release);
        };
        const int probe = pending && night_enabled("LUNAMICA_PRUNE_CANCELLED") ? fd : -1;
        if (interactive && night_enabled("LUNAMICA_EARLY_CREDIT")) {
            serial = st.night_timed_order.publish(publish, probe, detect_fin, true);
        } else if (candidate && allow_timed) {
            serial = st.night_timed_order.publish([&] {
                st.night_timed_waiting.fetch_add(1, std::memory_order_relaxed);
                publish();
            }, probe, detect_fin, false);
        } else {
            publish();
        }
        watched = probe >= 0 && serial;
    }
    static void decrement(ServerState& st, bool interactive, bool timed) {
        st.night_short_waiting.fetch_sub(1, std::memory_order_relaxed);
        if (timed && !interactive) st.night_timed_waiting.fetch_sub(1, std::memory_order_relaxed);
        if (!interactive) st.night_priority_waiting.fetch_sub(1, std::memory_order_relaxed);
    }
    // Only the prefill owner may sweep, under infer_mtx before an offer.
    static void prune(ServerState& st) {
        if (!night_enabled("LUNAMICA_PRUNE_CANCELLED")) return;
        const int removed = st.night_timed_order.sweep(is_client_disconnected,
            [&](bool interactive) { decrement(st, interactive, true); });
        if (removed && night_enabled("MM_NIGHT_TRACE"))
            std::fprintf(stderr, "[queue-retire] cancelled=%d\n", removed);
    }
    bool withdrawn() const {
        return pending && watched && !st.night_timed_order.watching(serial);
    }
    void retire() {
        if (!pending) return;
        if (!watched || st.night_timed_order.forget(serial)) decrement(st, interactive, serial != 0);
        pending = false;
    }
    ~NightShortWait() { retire(); }
};

// Declared before infer_lk. The receipt is emitted only after releasing
// the model lock, including on early exits (zero response sequence).
struct TurnReceipt {
    bool active = false;
    uint64_t request = 0, serial = 0, through = 0;
    size_t prompt = 0;
    int limit = 0;
    bool priority = false, resumable = false, extended = false, guest = false, timed = false;
    int64_t wait_us = 0, parked_us = -1;
    ~TurnReceipt() {
        if (!active) return;
        std::fprintf(stderr, "[turn-trace] req=%llu serial=%llu prompt=%zu limit=%d "
            "priority=%d resumable=%d extended=%d guest=%d timed=%d through=%llu wait_us=%lld parked_us=%lld\n",
            (unsigned long long)request, (unsigned long long)serial, prompt, limit,
            int(priority), int(resumable), int(extended), int(guest), int(timed),
            (unsigned long long)through, (long long)wait_us, (long long)parked_us);
    }
};

struct NightTurn {
    ServerState& st;
    bool guest = false;
    bool withdrawn = false;
    bool interactive = false;
    int64_t loan_us = 0;
    SteadyClock::time_point started{};
    NightTurn(ServerState& s, ServerState::InferenceLock& lk, NightShortWait& ticket) : st(s) {
        if (st.night_invite) {
            st.night_cv.wait(lk, [&] {
                return !st.night_invite || ticket.withdrawn() ||
                    (ticket.pending && !st.night_done && ticket_matches(ticket.interactive, ticket.serial,
                        st.night_interactive, st.night_timed_through, st.night_interactive_through) &&
                        (!st.night_interactive_through || before_deadline(SteadyClock::now(), st.night_deadline)));
            });
        }
        withdrawn = ticket.withdrawn();
        if (!withdrawn) {
            guest = st.night_invite;
            interactive = guest && st.night_interactive;
            if (interactive) {
                started = st.night_interactive_through ? st.night_issued : SteadyClock::now();
                loan_us = st.night_loan_us;
            }
        }
        ticket.retire();
    }
    // Retire this permit once. Wake the prefill owner, then compete for the
    // ordinary lock, never for a second invitation. No waiter owns a KV pointer.
    void park(ServerState::InferenceLock& lk) {
        if (!interactive || !guest || !st.night_invite || !st.night_interactive || st.night_done)
            throw std::logic_error("interactive: invalid handoff");
        guest = interactive = false;
        st.night_done = true;
        st.night_cv.notify_all();
        st.night_cv.wait(lk, [&] { return !st.night_invite; });
    }
    ~NightTurn() {
        if (guest) {
            st.night_done = true;
            st.night_cv.notify_all();
        }
    }
};

bool night_handoff(ServerState& st, ServerState::InferenceLock& lk, int64_t loan_us,
                   SteadyClock::time_point priced_at, int drain_left, int spare_left,
                   const ProgressWindow& window, bool sampled, uint64_t advance_cutoff, bool& offered) {
    if (st.night_invite || !st.night_short_waiting.load(std::memory_order_acquire)) return false;
    st.urgent_requests.fetch_add(1, std::memory_order_acq_rel); // suppress prewarm/idle work
    struct Close {
        ServerState& st;
        ~Close() {
            st.night_invite = st.night_done = st.night_interactive = false;
            st.night_loan_us = 0;
            st.night_timed_through = 0;
            st.night_interactive_through = 0;
            st.urgent_requests.fetch_sub(1, std::memory_order_acq_rel);
            st.night_cv.notify_all();
        }
    } close{st};
    if (advance_cutoff) {
        // No ordinary fallback for a borrowed turn. Charge from the grant
        // decision even with a single waiter, and reject replacement tickets.
        if (!sampled || !window.advance_mode || drain_left || spare_left ||
            priced_at == SteadyClock::time_point{}) return false;
        st.night_interactive_through = st.night_timed_order.oldest_interactive(
            st.night_short_waiting, st.night_priority_waiting, advance_cutoff);
        if (!st.night_interactive_through) return false;
        st.night_interactive = true;
    } else if (spare_left) {
        const int ready = st.night_short_waiting.load(std::memory_order_acquire);
        const int priority = st.night_priority_waiting.load(std::memory_order_acquire);
        if (!spare_ready(spare_left, ready, priority)) {
            if (!window.timed_text(spare_left, ready, priority,
                                   st.night_timed_waiting.load(std::memory_order_acquire))) return false;
            st.night_timed_through = window.through;
        }
        st.night_interactive_through = window.interactive_through;
        st.night_interactive = true;
        if (night_enabled("MM_NIGHT_TRACE")) std::fprintf(stderr,
            "[%s] invite remaining=%d loan_us=%lld\n",
            st.night_timed_through ? "timed-text" : (window.backlog ? "long-queue" : "mixed-spare"),
            spare_left, (long long)loan_us);
    } else if (drain_left) {
        // Tickets can register without infer_mtx. Never switch this permit
        // to unrestricted text after validating the resumable queue.
        const int ready = st.night_short_waiting.load(std::memory_order_acquire);
        if (!drain_ready(drain_left, ready, st.night_priority_waiting.load(std::memory_order_acquire)))
            return false;
        st.night_interactive = true;
        if (night_enabled("MM_NIGHT_TRACE")) std::fprintf(stderr,
            "[mixed-drain] invite remaining=%d loan_us=%lld\n", drain_left, (long long)loan_us);
    } else {
        st.night_interactive = st.night_priority_waiting.load(std::memory_order_relaxed) == 0;
        if (sampled && st.night_interactive && priced_at != SteadyClock::time_point{} &&
            !window.backlog && !window.initial &&
            night_enabled("LUNAMICA_OLDEST_GUEST")) {
            // The existing through fence admits only the oldest live ticket.
            // Bounded by this invitation's deadline and cleared by Close.
            st.night_interactive_through = st.night_timed_order.oldest_interactive(
                st.night_short_waiting, st.night_priority_waiting);
        }
    }
    if (st.night_interactive_through) {
        st.night_issued = priced_at;
        st.night_deadline = loan_deadline(priced_at, loan_us);
        if (!before_deadline(SteadyClock::now(), st.night_deadline)) return false;
    }
    st.night_loan_us = loan_us;
    st.night_invite = true;
    offered = true;
    // A lost waiter cannot strand the owner. A running guest still holds
    // infer_mtx, so even a timeout cannot resume the model concurrently.
    if (st.night_interactive_through) {
        // Waiting and execution share one loan. The model lock still
        // serializes completion if the guest crosses the deadline.
        return st.night_cv.wait_until(lk, st.night_deadline, [&] { return st.night_done; });
    }
    return st.night_cv.wait_for(lk, std::chrono::seconds(2), [&] { return st.night_done; });
}

// Track only tokenized text requests waiting for infer_mtx. No KV or logits are
// shared here. The original state bank still checks the full token prefix on every restore.
class PrefixWaiter {
    ServerState& st;
    const std::vector<int>* ids;
    const bool lookup;
public:
    PrefixWaiter(ServerState& s, const std::vector<int>& t, bool enabled, bool document = false)
      : st(s), ids(enabled && t.size() >= 512 ? &t : nullptr), lookup(document) {
        if (!ids) return;
        std::lock_guard<std::mutex> lk(st.prefix_mtx);
        st.prefix_pending.push_back(ids);
        if (lookup) ++st.document_waiters;
        st.prefix_ready.notify_one();
    }
    PrefixWaiter(const PrefixWaiter&) = delete;
    PrefixWaiter& operator=(const PrefixWaiter&) = delete;
    void leave() {
        if (!ids) return;
        std::lock_guard<std::mutex> lk(st.prefix_mtx);
        auto& q = st.prefix_pending;
        auto it = std::find(q.begin(), q.end(), ids);
        if (it != q.end()) {
            q.erase(it);
            if (lookup) --st.document_waiters;
        }
        ids = nullptr;
    }
    ~PrefixWaiter() { leave(); }
};

// Find a true branch shared with at least one queued request. Score each
// possible cut by reusable work across the whole group, not just its length.
int night_shared_cut(ServerState& st, const std::vector<int>& tokens, int start, bool wait_for_peer = true) {
    if (int(tokens.size()) - start < 512) return 0;
    std::vector<int> candidates;
    {
        std::unique_lock<std::mutex> lk(st.prefix_mtx);
        if (wait_for_peer) st.prefix_ready.wait_for(lk, std::chrono::milliseconds(8),
                                 [&] { return !st.prefix_pending.empty(); });
        for (const auto* other : st.prefix_pending) {
            // A strict prefix is needed to produce logits on all branches.
            const int end = int(std::min(tokens.size(), other->size())) - 1;
            if (end - start < 256) continue;
            auto diff = std::mismatch(tokens.begin(), tokens.begin() + end, other->begin());
            int n = int(diff.first - tokens.begin());
            if (n - start >= 256) candidates.push_back(n);
        }
    }
    std::sort(candidates.begin(), candidates.end());
    size_t best_work = 0;
    int cut = 0;
    for (size_t i = 0; i < candidates.size(); ++i) {
        size_t work = size_t(candidates[i] - start) * (candidates.size() - i);
        if (work > best_work) { cut = candidates[i]; best_work = work; }
    }
    return cut;
}

// Only inspect the queue at a native, already completed chunk boundary. Never
// split before a real, useful common prefix or if N-1 is sufficient for all peers.
int night_first_size(const char* value) {
    if (!value) return 2304;
    for (int n : {1536, 1792, 2048, 2304, 2560, 3072})
        if (std::to_string(n) == value) return n;
    return 0; // unknown value disables the optimization
}

bool night_recent_batch(int previous, int current, int64_t age_ms) {
    return previous > 0 && std::abs(previous - current) <= 512 &&
           age_ms >= 0 && age_ms < 10000;
}

// Require an actual large, shared branch after the second checkpoint. The
// remaining span must still qualify for a triple in the original forward.
int night_second_span(int first, int end, int cut) {
#ifdef LUNAMICA_RUST
    return luna_second_v1(first, end, cut);
#else
    if (first < 1536 || first > 3072 || first % 256 != 0 ||
        end - first <= 4096 || cut < 6144 + 512 || cut >= end) return 0;
    return 6144 - first;
#endif
}

int night_late_cut(ServerState& st, const std::vector<int>& ids, int position, int window = 6144) {
    const int end = int(ids.size()) - 1;
    if (position <= 0 || end - position < 256 || end - position > window ||
        st.urgent_requests.load(std::memory_order_relaxed) == 0) return 0;
    const int cut = night_shared_cut(st, ids, position, false);
    return cut > position && cut < end ? cut : 0;
}

// No shared controller or model-mode changes. On a slow, low-yield request,
// only the original plain one-token path is selected for subsequent steps.
struct NightAuto {
    bool enabled=false, eligible=false, trace=false, bypass=false;
    bool sampled=false;
    double temperature=0, presence=0, repeat=1;
    int rounds=0, drafted=0, accepted=0, produced=0, plain_steps=0;
    int64_t spec_us=0, clipped_us=0, plain_us=0;

    bool observe(int k, int a, int n, int64_t us, int remaining) {
        if (!eligible || bypass || rounds>=32 || k<=0 || a<0 || a>k ||
            n!=a+1 || us<=0) return false;
        ++rounds;
        drafted+=k; accepted+=a; produced+=n; spec_us+=us;
        // An isolated scheduler stall cannot dominate a whole observation window.
        clipped_us+=std::min<int64_t>(us,20000);
#ifdef LUNAMICA_RUST
        bypass = luna_bypass_v1(enabled, remaining, rounds, drafted, accepted, produced, clipped_us);
#else
        if (!enabled || remaining<32 || rounds%8!=0 || drafted<8) return false;
        const bool early = rounds==8;
        const bool poor = 100*accepted <= (early ? 35 : 40)*drafted;
        const bool slow = clipped_us >= int64_t(early ? 7500 : 6650)*produced;
        const bool low_yield = 2*produced <= (early ? 3 : 4)*rounds;
        bypass = poor && slow && low_yield;
#endif
        return bypass;
    }
    void report(uint64_t id) const {
        if (!trace) return;
        std::fprintf(stderr,
            "[night-auto] {\"req\":%llu,\"enabled\":%d,\"eligible\":%d,\"fallback\":%d,"
            "\"sampled\":%d,\"temperature\":%.6g,\"presence\":%.6g,\"repeat\":%.6g,"
            "\"rounds\":%d,\"drafted\":%d,\"accepted\":%d,\"produced\":%d,"
            "\"spec_us\":%lld,\"clipped_us\":%lld,\"plain_steps\":%d,\"plain_us\":%lld}\n",
            static_cast<unsigned long long>(id), int(enabled), int(eligible), int(bypass),
            int(sampled), temperature, presence, repeat,
            rounds, drafted, accepted, produced, static_cast<long long>(spec_us),
            static_cast<long long>(clipped_us), plain_steps, static_cast<long long>(plain_us));
    }
};

struct PrefixRestoreResult {
    int start_idx = 0;
    size_t reused_images = 0;
    double restore_ms = 0.0;
    const char* src = "none";
    bool exact_live = false;
    bool from_document = false;
};

struct ResolvedImagesState {
    std::vector<ImageUrlKey> keys;
    std::vector<uint64_t> hashes;
    std::vector<bool> meta_known;
    std::vector<EncodedImage> encoded;
    std::vector<bool> has_encoded;
    bool all_meta_known = true;
};

// Looks up cached image metadata without holding infer_mtx. An image whose hash and token count are
// known does not have to be encoded again when its tokens are inside a reused prefix.
void pre_resolve_cached_image_meta(
    ServerState& st,
    const std::vector<PendingImageRef>& pending_images,
    std::vector<ChatMessage>& msgs,
    ResolvedImagesState& rs
) {
    const size_t n = pending_images.size();
    rs.keys.resize(n);
    rs.hashes.assign(n, 0);
    rs.meta_known.assign(n, false);
    rs.encoded.resize(n);
    rs.has_encoded.assign(n, false);
    rs.all_meta_known = true;
    for (size_t i = 0; i < n; ++i) {
        rs.keys[i] = compute_image_url_key(pending_images[i].url);
        uint64_t ch = 0;
        int ntoks = 0;
        if (st.lookup_image_meta(rs.keys[i], ch, ntoks)) {
            rs.hashes[i] = ch;
            rs.meta_known[i] = true;
            msgs[pending_images[i].msg_idx].parts[pending_images[i].part_idx].image_tokens = ntoks;
        } else {
            rs.all_meta_known = false;
        }
    }
}

// Encodes only the images whose metadata is not cached. The caller must hold infer_mtx when !rs.all_meta_known.
bool encode_missing_image_meta(
    ServerState& st,
    const std::vector<PendingImageRef>& pending_images,
    std::vector<ChatMessage>& msgs,
    ResolvedImagesState& rs,
    double& vis_ms,
    std::string& err_msg,
    const std::function<bool()>& cancel_fn = nullptr,
    bool* was_cancelled = nullptr
) {
    if (was_cancelled) *was_cancelled = false;
    if (pending_images.empty() || rs.all_meta_known) return true;
    if (!st.model.has_vision()) {
        err_msg = "Model does not support image inputs";
        return false;
    }
    const size_t max_tokens = static_cast<size_t>(st.model.info().max_seq_len);
    size_t new_tokens = 0;
    for (size_t i = 0; i < pending_images.size(); ++i) {
        if (rs.meta_known[i]) continue;
        if (cancel_fn && cancel_fn()) {
            if (was_cancelled) *was_cancelled = true;
            return false;
        }
        try {
            auto tv0 = std::chrono::steady_clock::now();
            EncodedImage enc_img = st.model.encode_image_url(pending_images[i].url);
            vis_ms += std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - tv0).count();
            // Stop as soon as the images alone cannot fit, instead of encoding the rest first.
            new_tokens += static_cast<size_t>(enc_img.num_tokens());
            if (new_tokens > max_tokens) {
                err_msg = "Images need more than max_seq_len (" + std::to_string(max_tokens) + ") tokens";
                return false;
            }
            st.store_image_meta(rs.keys[i], enc_img.content_hash, enc_img.num_tokens());
            msgs[pending_images[i].msg_idx].parts[pending_images[i].part_idx].image_tokens = enc_img.num_tokens();
            rs.hashes[i] = enc_img.content_hash;
            rs.meta_known[i] = true;
            rs.encoded[i] = std::move(enc_img);
            rs.has_encoded[i] = true;
        } catch (const std::exception& ex) {
            err_msg = std::string("Invalid image input: ") + ex.what();
            return false;
        }
    }
    rs.all_meta_known = true;
    return true;
}

// Builds EncodedImages only for images [reused_images, N). Images inside the reused prefix are not encoded.
bool materialize_uncached_images(
    ServerState& st,
    const std::vector<PendingImageRef>& pending_images,
    ResolvedImagesState& rs,
    size_t reused_images,
    std::vector<EncodedImage>& new_images,
    double& vis_ms,
    std::string& err_msg,
    const std::function<bool()>& cancel_fn = nullptr,
    bool* was_cancelled = nullptr
) {
    if (was_cancelled) *was_cancelled = false;
    new_images.clear();
    if (reused_images >= pending_images.size()) return true;
    if (!st.model.has_vision()) {
        err_msg = "Model does not support image inputs";
        return false;
    }
    new_images.reserve(pending_images.size() - reused_images);
    for (size_t i = reused_images; i < pending_images.size(); ++i) {
        if (rs.has_encoded[i]) {
            new_images.push_back(std::move(rs.encoded[i]));
            rs.has_encoded[i] = false;
            continue;
        }
        if (cancel_fn && cancel_fn()) {
            if (was_cancelled) *was_cancelled = true;
            return false;
        }
        try {
            auto tv0 = std::chrono::steady_clock::now();
            EncodedImage enc_img = st.model.encode_image_url(pending_images[i].url);
            vis_ms += std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - tv0).count();
            st.store_image_meta(rs.keys[i], enc_img.content_hash, enc_img.num_tokens());
            new_images.push_back(std::move(enc_img));
        } catch (const std::exception& ex) {
            err_msg = std::string("Invalid image input: ") + ex.what();
            return false;
        }
    }
    return true;
}

// Restores the longest matching prefix: the live model state first, then the RAM snapshots, then the disk cache.
// With `allow_exact_match` (/prewarm), a state that already covers the whole prompt is accepted too.
PrefixRestoreResult restore_prefix_state(
    ServerState& st,
    const std::vector<int>& prompt_ids,
    const std::vector<uint64_t>& req_image_hashes,
    bool allow_exact_match,
    bool& model_dirty,
    size_t live_floor = 0
) {
    PrefixRestoreResult out{};
    const bool live_synced = !st.state_tokens.empty() && st.state_tokens.size() >= live_floor &&
                             st.state_tokens.size() == static_cast<size_t>(st.model.position());

    if (allow_exact_match && live_synced &&
        st.state_tokens.size() == prompt_ids.size() &&
        std::equal(st.state_tokens.begin(), st.state_tokens.end(), prompt_ids.begin()) &&
        req_image_hashes == st.state_image_hashes) {
        out.start_idx = static_cast<int>(prompt_ids.size());
        out.reused_images = st.state_image_hashes.size();
        out.src = "live";
        out.exact_live = true;
        return out;
    }

    auto live_img_spans_valid = [&](size_t prefix_len) -> bool {
        const int img_tok = st.model.image_token_id();
        if (img_tok < 0 || (req_image_hashes.empty() && st.state_image_hashes.empty())) return true;
        if (prefix_len > 0 && prefix_len < prompt_ids.size() &&
            prompt_ids[prefix_len - 1] == img_tok && prompt_ids[prefix_len] == img_tok) {
            return false; // the cut would split an <|image_pad|> span
        }
        size_t spans = 0;
        for (size_t k = 0; k < prefix_len; ++k) {
            if (prompt_ids[k] == img_tok && (k == 0 || prompt_ids[k - 1] != img_tok)) ++spans;
        }
        return spans == st.state_image_hashes.size();
    };

    const bool can_reuse = live_synced &&
                           prompt_ids.size() > st.state_tokens.size() &&
                           std::equal(st.state_tokens.begin(), st.state_tokens.end(), prompt_ids.begin()) &&
                           req_image_hashes.size() >= st.state_image_hashes.size() &&
                           std::equal(st.state_image_hashes.begin(), st.state_image_hashes.end(),
                                      req_image_hashes.begin()) &&
                           live_img_spans_valid(st.state_tokens.size());

    model_dirty = true;
    if (can_reuse) {
        out.start_idx = static_cast<int>(st.state_tokens.size());
        out.reused_images = st.state_image_hashes.size();
        out.src = "live";
        return out;
    }

    // The restore calls match only states shorter than the probe. A -1 sentinel lets a full-length state match.
    std::vector<int> sentinel_probe;
    const std::vector<int>* probe_ids = &prompt_ids;
    if (allow_exact_match) {
        sentinel_probe = prompt_ids;
        sentinel_probe.push_back(-1);
        probe_ids = &sentinel_probe;
    }

    // 1) RAM snapshots, before the reset and the disk cache
    bool ram_hit = false;
    if (probe_ids->size() >= 2) {
        auto tr0 = std::chrono::steady_clock::now();
        std::vector<int> restored;
        std::vector<uint64_t> restored_imgs;
        int n_ram = st.model.restore_best_ram_snapshot(*probe_ids, restored,
                                                       req_image_hashes, &restored_imgs);
        const bool len_ok = allow_exact_match
            ? (static_cast<size_t>(n_ram) <= prompt_ids.size())
            : (static_cast<size_t>(n_ram) < prompt_ids.size());
        if (n_ram > 0 && len_ok &&
            restored.size() == static_cast<size_t>(n_ram) &&
            static_cast<int>(restored.size()) == st.model.position()) {
            out.restore_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - tr0).count();
            st.state_tokens = std::move(restored);
            st.state_image_hashes = std::move(restored_imgs);
            out.reused_images = st.state_image_hashes.size();
            out.start_idx = n_ram;
            out.src = "ram";
            out.from_document = st.model.restored_document();
            ram_hit = true;
            st.cached_position.store(st.model.position(), std::memory_order_relaxed);
            if (st.disk_cache.enabled()) {
                st.disk_cache.touch_prefix(st.model, st.state_tokens, st.state_image_hashes);
            }
        }
    }

    // 2) Otherwise reset, then try the disk prefix cache if it is enabled
    if (!ram_hit) {
        st.model.reset();
        st.state_tokens.clear();
        st.state_image_hashes.clear();
        st.cached_position.store(0, std::memory_order_relaxed);
        if (st.disk_cache.enabled()) {
            auto td0 = std::chrono::steady_clock::now();
            std::vector<int> restored;
            std::vector<uint64_t> restored_imgs;
            int n_rest = st.disk_cache.try_restore(st.model, *probe_ids, restored,
                                                   req_image_hashes, &restored_imgs);
            const bool len_ok = allow_exact_match
                ? (static_cast<size_t>(n_rest) <= prompt_ids.size())
                : (static_cast<size_t>(n_rest) < prompt_ids.size());
            if (n_rest > 0 && len_ok &&
                restored.size() == static_cast<size_t>(n_rest) &&
                static_cast<int>(restored.size()) == st.model.position()) {
                out.restore_ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - td0).count();
                st.state_tokens = std::move(restored);
                st.state_image_hashes = std::move(restored_imgs);
                out.reused_images = st.state_image_hashes.size();
                out.start_idx = n_rest;
                out.src = "disk";
                st.cached_position.store(st.model.position(), std::memory_order_relaxed);
            } else if (n_rest > 0 || st.model.position() != 0) {
                st.model.reset();
                st.cached_position.store(0, std::memory_order_relaxed);
            }
        }
    }
    return out;
}

bool is_mid_image_cut(const std::vector<int>& prompt_ids, int img_tok, int pos) {
    return img_tok >= 0 && pos > 0 && pos < static_cast<int>(prompt_ids.size()) &&
           prompt_ids[static_cast<size_t>(pos - 1)] == img_tok &&
           prompt_ids[static_cast<size_t>(pos)] == img_tok;
}

size_t count_images_in_span(const std::vector<int>& prompt_ids,
                            const std::vector<uint64_t>& req_image_hashes,
                            int img_tok, int from, int to) {
    if (req_image_hashes.empty() || img_tok < 0) return 0;
    size_t cnt = 0;
    for (int k = from; k < to; ++k) {
        if (prompt_ids[static_cast<size_t>(k)] == img_tok &&
            (k == from || prompt_ids[static_cast<size_t>(k - 1)] != img_tok)) {
            ++cnt;
        }
    }
    return cnt;
}

const float* run_prefill_segment(Model& model, const int* toks, int n,
                                 std::vector<EncodedImage>& new_images,
                                 size_t img_off, size_t img_cnt,
                                 int* out_am, StepStats* stats) {
    if (img_cnt > 0 && img_off < new_images.size()) {
        size_t avail = std::min(img_cnt, new_images.size() - img_off);
        std::vector<EncodedImage> seg_imgs;
        seg_imgs.reserve(avail);
        for (size_t k = 0; k < avail; ++k) seg_imgs.push_back(std::move(new_images[img_off + k]));
        return model.forward_multimodal(toks, n, seg_imgs, out_am, stats);
    }
    return model.forward(toks, n, out_am, stats);
}

// Text of the exception being handled. Metal and CoreML can throw Objective-C exceptions, which are not std::exception.
std::string current_exception_message() {
    try {
        throw;
    } catch (const std::exception& ex) {
        return ex.what();
    } catch (...) {
        return "unknown error";
    }
}

// After a failure part-way through a request the model state no longer matches st.state_tokens: start from empty.
void reset_model_state(ServerState& st) {
    st.model.reset();
    st.model.clear_ram_snapshots();
    st.state_tokens.clear();
    st.state_image_hashes.clear();
    st.cached_position.store(0, std::memory_order_relaxed);
}

constexpr const char* reload_message = "reload_required: ANE prefill unavailable. Restart the engine.";

// Do not lose a terminal failure (or send a second response) if cleanup also fails.
void reset_after_failure(ServerState& st) {
    try {
        reset_model_state(st);
    } catch (...) {
        if (!st.model.reload_required()) throw;
        std::fprintf(stderr, "[mometal] reload_required: model cleanup failed\n");
    }
}

// Result of a prewarm. Filled in under infer_mtx; serialized and sent after infer_mtx is released.
struct PrewarmOutcome {
    bool is_error = false;
    int err_status = 500;
    const char* err_status_text = "Internal Server Error";
    const char* err_anth_type = "api_error";
    std::string err_msg;
    const char* status = "preempted";
    int prefilled = 0;
    int cached = 0;
    int position = 0;

    static PrewarmOutcome done(const char* status, int prefilled, int cached, int position) {
        PrewarmOutcome o;
        o.status = status;
        o.prefilled = prefilled;
        o.cached = cached;
        o.position = position;
        return o;
    }
    static PrewarmOutcome error(int status, const char* status_text, const char* anth_type, std::string msg) {
        PrewarmOutcome o;
        o.is_error = true;
        o.err_status = status;
        o.err_status_text = status_text;
        o.err_anth_type = anth_type;
        o.err_msg = std::move(msg);
        return o;
    }
    static PrewarmOutcome bad_request(std::string msg) {
        return error(400, "Bad Request", "invalid_request_error", std::move(msg));
    }
};

struct PrewarmCut {
    int pos = 0;
    int pin_priority = 1;
};

// RAM snapshot positions for a prewarm that resumes at start_idx, in ascending order: sys_prefix_len with
// pin_priority=2, cache breakpoints with 1. Cuts under 64 tokens apart are merged; at most 3 are kept, to limit
// slot use.
std::vector<PrewarmCut> plan_prewarm_cuts(size_t sys_prefix_len, const std::vector<size_t>& cache_breakpoints,
                                          size_t prompt_len, int start_idx) {
    std::vector<PrewarmCut> raw_cuts;
    if (sys_prefix_len >= 128 && sys_prefix_len < prompt_len &&
        static_cast<int>(sys_prefix_len) > start_idx) {
        raw_cuts.push_back(PrewarmCut{static_cast<int>(sys_prefix_len), 2});
    }
    for (size_t bp : cache_breakpoints) {
        if (bp >= 16 && bp < prompt_len && static_cast<int>(bp) > start_idx) {
            raw_cuts.push_back(PrewarmCut{static_cast<int>(bp), 1});
        }
    }
    std::sort(raw_cuts.begin(), raw_cuts.end(),
              [](const PrewarmCut& a, const PrewarmCut& b) { return a.pos < b.pos; });
    std::vector<PrewarmCut> cut_positions;
    for (const auto& c : raw_cuts) {
        if (!cut_positions.empty() && c.pos == cut_positions.back().pos) {
            cut_positions.back().pin_priority = std::max(cut_positions.back().pin_priority, c.pin_priority);
        } else if (!cut_positions.empty() && (c.pos - cut_positions.back().pos) < 64) {
            if (c.pin_priority > cut_positions.back().pin_priority) cut_positions.back() = c;
        } else {
            cut_positions.push_back(c);
        }
    }
    if (cut_positions.size() > 3) {
        std::vector<PrewarmCut> trimmed;
        trimmed.push_back(cut_positions.front());
        trimmed.push_back(cut_positions[cut_positions.size() - 2]);
        trimmed.push_back(cut_positions.back());
        cut_positions = std::move(trimmed);
    }
    return cut_positions;
}

// Handles POST /v1/messages/prewarm (Anthropic) and POST /v1/prewarm (OpenAI). Prefills the prompt in 256-token
// chunks and stops when an inference request is waiting, the client disconnects or shutdown begins.
// The prefix reached, whole or partial, stays as the live state and is saved as a RAM snapshot.
void handle_prewarm_request(ServerState& st, int fd, const std::string& body, bool is_anthropic,
                            bool client_keep_alive, const std::string& cors, bool resp_keep_alive,
                            bool& out_conn_ok) {
    out_conn_ok = true;
    auto send_err = [&](int status, const char* status_text, const char* anth_type, const std::string& msg) {
        send_error_response(fd, is_anthropic, status, status_text, anth_type, msg, cors, resp_keep_alive);
    };

    Json req;
    try {
        req = parse_json(body, 200000u);
    } catch (const std::exception& ex) {
        send_err(400, "Bad Request", "invalid_request_error", std::string("Invalid JSON: ") + ex.what());
        return;
    }
    if (!req.is_object()) {
        send_err(400, "Bad Request", "invalid_request_error", "JSON body must be an object");
        return;
    }

    std::vector<ChatMessage> msgs;
    std::vector<PendingImageRef> pending_images;
    std::vector<std::string> tools_json;
    std::vector<size_t> tool_breakpoint_indices;
    std::string effort = "none";
    bool system_before_tools = is_anthropic;
    bool suppress_tools = false;
    std::string parse_err;

    if (is_anthropic) {
        if (!parse_anthropic_messages_payload(req, msgs, pending_images, tools_json, tool_breakpoint_indices,
                                              effort, suppress_tools, parse_err, /*allow_empty_messages=*/true)) {
            send_err(400, "Bad Request", "invalid_request_error", parse_err);
            return;
        }
    } else {
        Qwen4ToolPolicy policy;
        if (!parse_openai_chat_payload(req, msgs, pending_images, tools_json, tool_breakpoint_indices,
                                       effort, system_before_tools, suppress_tools, parse_err,
                                       /*allow_empty_messages=*/true, st.cfg.default_effort,
                                       Qwen4ToolPolicy::enabled(st.model.info().arch) ? &policy : nullptr,
                                       st.model.info().arch == "qwen38" &&
                                           night_enabled("LUNAMICA_HT36_DENSE_PARTS"))) {
            send_err(400, "Bad Request", "invalid_request_error", parse_err);
            return;
        }
    }

    // add_generation_prompt defaults to false, so the prewarmed state is a prefix both of the generation
    // request that follows and of a request with more messages appended.
    bool add_gen_prompt = false;
    if (req.contains("add_generation_prompt") && req["add_generation_prompt"].is_bool()) {
        add_gen_prompt = req["add_generation_prompt"].as_bool();
    }

    auto send_prewarm_ok = [&](const char* status, int prefilled_tokens, int cached_tokens, int position) {
        Json::Object resp;
        resp["status"] = status;
        resp["prefilled_tokens"] = static_cast<int64_t>(prefilled_tokens);
        resp["cached_tokens"] = static_cast<int64_t>(cached_tokens);
        resp["position"] = static_cast<int64_t>(position);
        out_conn_ok = send_json_response(fd, 200, "OK", Json(std::move(resp)).dump(), cors,
                                         /*head_only=*/false, /*timeout_ms=*/30000, resp_keep_alive);
    };

    auto should_cancel = [&]() -> bool {
        return st.urgent_requests.load(std::memory_order_acquire) > 0 ||
               is_client_disconnected(fd, client_keep_alive) ||
               g_shutdown_requested.load(std::memory_order_relaxed);
    };

    // Return before taking infer_mtx if an inference request is already waiting or the client has gone.
    if (st.model.reload_required()) {
        send_err(503, "Service Unavailable", "overloaded_error", reload_message);
        return;
    }
    if (should_cancel()) {
        send_prewarm_ok("preempted", 0, 0, st.cached_position.load(std::memory_order_relaxed));
        return;
    }

    // Resolve cached image metadata and tokenize outside infer_mtx, so both can overlap another request's GPU work.
    ResolvedImagesState img_state;
    pre_resolve_cached_image_meta(st, pending_images, msgs, img_state);

    size_t pre_sys_prefix_len = 0;
    std::vector<size_t> pre_cache_breakpoints;
    std::vector<int> pre_prompt_ids;
    const bool pre_tokenized = pending_images.empty() || img_state.all_meta_known;
    if (pre_tokenized) {
        pre_prompt_ids = encode_chat_cached(
            st, msgs, add_gen_prompt, effort, tools_json, &pre_sys_prefix_len,
            system_before_tools, &pre_cache_breakpoints, tool_breakpoint_indices);
        if (pre_prompt_ids.empty()) {
            send_err(400, "Bad Request", "invalid_request_error", "empty prewarm prompt");
            return;
        }
        if (pre_prompt_ids.size() > static_cast<size_t>(st.model.info().max_seq_len)) {
            send_err(400, "Bad Request", "invalid_request_error",
                     "Prompt length (" + std::to_string(pre_prompt_ids.size()) +
                     ") exceeds max_seq_len (" + std::to_string(st.model.info().max_seq_len) + ")");
            return;
        }
        if (should_cancel()) {
            send_prewarm_ok("preempted", 0, 0, st.cached_position.load(std::memory_order_relaxed));
            return;
        }
    }

    // Runs under infer_mtx. model_dirty is true while st.model and st.state_tokens may disagree.
    auto prewarm_locked = [&](bool& model_dirty) -> PrewarmOutcome {
        double vis_ms = 0.0;
        std::string img_err;
        bool img_cancelled = false;
        if (!encode_missing_image_meta(st, pending_images, msgs, img_state,
                                       vis_ms, img_err, should_cancel, &img_cancelled)) {
            if (img_cancelled) return PrewarmOutcome::done("preempted", 0, 0, st.model.position());
            return PrewarmOutcome::bad_request(std::move(img_err));
        }

        size_t sys_prefix_len = pre_sys_prefix_len;
        std::vector<size_t> cache_breakpoints = std::move(pre_cache_breakpoints);
        std::vector<int> prompt_ids;
        if (pre_tokenized) {
            prompt_ids = std::move(pre_prompt_ids);
        } else {
            prompt_ids = encode_chat_cached(
                st, msgs, add_gen_prompt, effort, tools_json, &sys_prefix_len,
                system_before_tools, &cache_breakpoints, tool_breakpoint_indices);
            if (prompt_ids.empty()) return PrewarmOutcome::bad_request("empty prewarm prompt");
            if (prompt_ids.size() > static_cast<size_t>(st.model.info().max_seq_len)) {
                return PrewarmOutcome::bad_request(
                    "Prompt length (" + std::to_string(prompt_ids.size()) +
                    ") exceeds max_seq_len (" + std::to_string(st.model.info().max_seq_len) + ")");
            }
        }

        const auto& req_image_hashes = img_state.hashes;
        const bool live_synced = !st.state_tokens.empty() &&
                                 st.state_tokens.size() == static_cast<size_t>(st.model.position());

        // If prompt_ids equals the live state or is a prefix of it, keep the live state: a prewarm
        // that arrives late must not roll back a longer conversation.
        if (live_synced &&
            prompt_ids.size() <= st.state_tokens.size() &&
            std::equal(prompt_ids.begin(), prompt_ids.end(), st.state_tokens.begin()) &&
            req_image_hashes.size() <= st.state_image_hashes.size() &&
            std::equal(req_image_hashes.begin(), req_image_hashes.end(), st.state_image_hashes.begin())) {
            if (prompt_ids.size() == st.state_tokens.size() && st.state_tokens.size() >= 16) {
                st.model.save_ram_snapshot(st.state_tokens, st.state_image_hashes, /*pin_priority=*/1);
            }
            return PrewarmOutcome::done("prewarmed", 0, static_cast<int>(prompt_ids.size()), st.model.position());
        }

        // Save the live state as a RAM snapshot (pin_priority=1) before switching branches.
        if (live_synced && st.state_tokens.size() >= 32) {
            st.model.save_ram_snapshot(st.state_tokens, st.state_image_hashes, /*pin_priority=*/1);
        }

        auto t0 = std::chrono::steady_clock::now();
        PrefixRestoreResult pr = restore_prefix_state(st, prompt_ids, req_image_hashes,
                                                      /*allow_exact_match=*/true, model_dirty);
        const int start_idx = pr.start_idx;
        const size_t reused_images = pr.reused_images;
        const char* restore_src = pr.src;

        if (start_idx == static_cast<int>(prompt_ids.size())) {
            if (st.state_tokens.size() >= 16 &&
                static_cast<int>(st.state_tokens.size()) == st.model.position()) {
                st.model.save_ram_snapshot(st.state_tokens, st.state_image_hashes, /*pin_priority=*/1);
            }
            model_dirty = false;
            return PrewarmOutcome::done("prewarmed", 0, start_idx, start_idx);
        }

        std::vector<EncodedImage> new_images;
        if (!materialize_uncached_images(st, pending_images, img_state, reused_images,
                                         new_images, vis_ms, img_err, should_cancel, &img_cancelled)) {
            // restore_prefix_state left st.model and state_tokens consistent at start_idx.
            model_dirty = false;
            if (img_cancelled) return PrewarmOutcome::done("preempted", 0, start_idx, st.model.position());
            return PrewarmOutcome::bad_request(std::move(img_err));
        }

        const int img_tok = st.model.image_token_id();
        const std::vector<PrewarmCut> cut_positions =
            plan_prewarm_cuts(sys_prefix_len, cache_breakpoints, prompt_ids.size(), start_idx);

        // The model polls should_cancel during prefill; the loop checks it between chunks.
        st.model.set_prefill_cancel_check(should_cancel);

        constexpr int PREWARM_CHUNK_TOKS = 256;
        const int target_end = static_cast<int>(prompt_ids.size());
        int cur_pos = start_idx;
        size_t img_cursor = 0;
        size_t next_cut_idx = 0;
        bool preempted = false;

        while (cur_pos < target_end) {
            if (should_cancel()) {
                preempted = true;
                break;
            }
            while (next_cut_idx < cut_positions.size() && cut_positions[next_cut_idx].pos <= cur_pos) {
                ++next_cut_idx;
            }
            int seg_limit = (next_cut_idx < cut_positions.size()) ? cut_positions[next_cut_idx].pos : target_end;
            int chunk_end = std::min(seg_limit, cur_pos + PREWARM_CHUNK_TOKS);
            // Do not end a chunk inside a run of image tokens.
            if (img_tok >= 0 && chunk_end < target_end &&
                prompt_ids[static_cast<size_t>(chunk_end)] == img_tok &&
                prompt_ids[static_cast<size_t>(chunk_end - 1)] == img_tok) {
                while (chunk_end < target_end && prompt_ids[static_cast<size_t>(chunk_end)] == img_tok) {
                    ++chunk_end;
                }
            }

            StepStats seg_stats{};
            const size_t chunk_imgs = count_images_in_span(prompt_ids, req_image_hashes, img_tok, cur_pos, chunk_end);
            run_prefill_segment(st.model, prompt_ids.data() + cur_pos, chunk_end - cur_pos,
                                new_images, img_cursor, chunk_imgs, nullptr, &seg_stats);

            const int actual_pos = std::clamp(st.model.position(), cur_pos, chunk_end);
            if (st.model.was_prefill_cancelled() || actual_pos < chunk_end) {
                cur_pos = actual_pos;
                preempted = true;
                break;
            }
            cur_pos = chunk_end;
            img_cursor += chunk_imgs;

            if (next_cut_idx < cut_positions.size() && cur_pos == cut_positions[next_cut_idx].pos) {
                std::vector<int> seg_toks(prompt_ids.begin(), prompt_ids.begin() + cur_pos);
                const size_t n_hashes = std::min(req_image_hashes.size(),
                                                 reused_images + count_images_in_span(prompt_ids, req_image_hashes, img_tok, start_idx, cur_pos));
                std::vector<uint64_t> seg_hashes(req_image_hashes.begin(), req_image_hashes.begin() + n_hashes);
                if (cur_pos == st.model.position()) {
                    st.model.save_ram_snapshot(seg_toks, seg_hashes, cut_positions[next_cut_idx].pin_priority);
                }
                ++next_cut_idx;
            }
        }

        // Keep the prefix reached, whole or partial, as the live state and a RAM snapshot
        // (pin_priority=1). A cut inside an image span is not kept; the state is reset.
        const int final_pos = std::clamp(cur_pos, 0, target_end);
        int saved_pos = 0;
        int reported_cached = start_idx;
        if (is_mid_image_cut(prompt_ids, img_tok, final_pos)) {
            st.model.reset();
            st.state_tokens.clear();
            st.state_image_hashes.clear();
            st.cached_position.store(0, std::memory_order_relaxed);
            model_dirty = false;
            reported_cached = 0;
        } else {
            const size_t final_imgs = std::min(req_image_hashes.size(),
                                               reused_images + count_images_in_span(prompt_ids, req_image_hashes, img_tok, start_idx, final_pos));
            st.state_tokens.assign(prompt_ids.begin(), prompt_ids.begin() + final_pos);
            st.state_image_hashes.assign(req_image_hashes.begin(), req_image_hashes.begin() + final_imgs);
            st.cached_position.store(st.model.position(), std::memory_order_relaxed);
            if (final_pos >= 16 && final_pos == st.model.position()) {
                st.model.save_ram_snapshot(st.state_tokens, st.state_image_hashes, /*pin_priority=*/1);
            }
            model_dirty = false;
            saved_pos = final_pos;
        }

        const int prefilled = std::max(0, saved_pos - reported_cached);
        const double ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0).count();
        std::fprintf(stderr, "[prewarm] %s prompt=%zu (cached=%d[%s], prefilled=%d, pos=%d, api=%s, %.1f ms)\n",
                     preempted ? "preempted" : "prewarmed",
                     prompt_ids.size(), reported_cached, restore_src, prefilled, saved_pos,
                     is_anthropic ? "anthropic" : "openai", ms);
        std::fflush(stderr);

        return PrewarmOutcome::done(preempted ? "preempted" : "prewarmed", prefilled, reported_cached, saved_pos);
    };

    PrewarmOutcome outcome;
    {
        auto infer_lk = st.wait_for_inference();
        if (!infer_lk.owns_lock()) {
            send_err(503, "Service Unavailable", "overloaded_error", reload_message);
            return;
        }
        struct PrewarmGuards {
            ServerState& st;
            ~PrewarmGuards() {
                st.model.set_prefill_cancel_check({});
                st.last_req_end_ns.store(std::chrono::steady_clock::now().time_since_epoch().count(),
                                         std::memory_order_relaxed);
            }
        } guards{st};

        // Check again once the lock is held, so a request that arrived in the meantime is not delayed.
        if (st.model.reload_required()) {
            outcome = PrewarmOutcome::error(503, "Service Unavailable", "overloaded_error", reload_message);
        } else if (should_cancel()) {
            outcome = PrewarmOutcome::done("preempted", 0, 0, st.model.position());
        } else {
            bool model_dirty = false;
            try {
                outcome = prewarm_locked(model_dirty);
            } catch (...) {
                if (model_dirty) reset_after_failure(st);
                outcome = st.model.reload_required()
                    ? PrewarmOutcome::error(503, "Service Unavailable", "overloaded_error", reload_message)
                    : PrewarmOutcome::error(500, "Internal Server Error", "api_error", current_exception_message());
            }
        }
    } // infer_lk is released here, before JSON serialization and the blocking send()

    if (outcome.is_error) {
        send_err(outcome.err_status, outcome.err_status_text, outcome.err_anth_type, outcome.err_msg);
    } else {
        send_prewarm_ok(outcome.status, outcome.prefilled, outcome.cached, outcome.position);
    }
}

// GET or HEAD /health
bool handle_health(ServerState& st, int fd, const std::string& method, const std::string& cors, bool keep_alive) {
    if (method != "GET" && method != "HEAD") {
        return send_json_response(fd, 405, "Method Not Allowed",
                                  make_openai_error_json("method not allowed"), cors,
                                  /*head_only=*/false, /*timeout_ms=*/30000, keep_alive);
    }
    Json::Object obj;
    const bool retired = st.model.reload_required();
    obj["status"] = retired ? "reload_required" : "ok";
    obj["arch"] = st.model.info().arch;
    obj["model"] = st.model_id;
    obj["position"] = st.cached_position.load(std::memory_order_relaxed);
    return send_json_response(fd, retired ? 503 : 200, retired ? "Service Unavailable" : "OK",
                              Json(std::move(obj)).dump(), cors,
                              /*head_only=*/(method == "HEAD"), /*timeout_ms=*/30000, keep_alive);
}

// GET or HEAD /v1/models
bool handle_models(ServerState& st, int fd, const std::string& method, const std::string& cors, bool keep_alive) {
    if (method != "GET" && method != "HEAD") {
        return send_json_response(fd, 405, "Method Not Allowed",
                                  make_openai_error_json("method not allowed"), cors,
                                  /*head_only=*/false, /*timeout_ms=*/30000, keep_alive);
    }
    Json::Object m;
    m["id"] = st.model_id;
    m["object"] = "model";
    m["owned_by"] = "mometal";
    // Advertise the same total prompt + generation budget enforced by this instance.
    // In particular, a launch cap may be much smaller than the checkpoint's window.
    const int limit = st.model.info().max_seq_len;
    if (limit > 0) {
        m["context_length"] = limit;
        m["max_model_len"] = limit;
    }
    Json::Array data;
    data.push_back(Json(std::move(m)));
    Json::Object resp;
    resp["object"] = "list";
    resp["data"] = std::move(data);
    return send_json_response(fd, 200, "OK", Json(std::move(resp)).dump(), cors,
                              /*head_only=*/(method == "HEAD"), /*timeout_ms=*/30000, keep_alive);
}

// POST /v1/messages/count_tokens. Does not take infer_mtx; images are sized from their dimensions, not encoded.
bool handle_count_tokens(ServerState& st, int fd, std::string& body, const std::string& cors, bool keep_alive) {
    Json req;
    try {
        req = parse_json(body, 200000u);
    } catch (const std::exception& ex) {
        return send_json_response(fd, 400, "Bad Request",
                                  make_anthropic_error_json(std::string("Invalid JSON: ") + ex.what()), cors,
                                  /*head_only=*/false, /*timeout_ms=*/30000, keep_alive);
    }
    body.clear();
    body.shrink_to_fit();
    if (!req.is_object()) {
        return send_json_response(fd, 400, "Bad Request", make_anthropic_error_json("JSON body must be an object"),
                                  cors, /*head_only=*/false, /*timeout_ms=*/30000, keep_alive);
    }
    std::vector<ChatMessage> cnt_msgs;
    std::vector<PendingImageRef> cnt_imgs;
    std::vector<std::string> cnt_tools;
    std::vector<size_t> cnt_tool_bps;
    std::string cnt_effort;
    bool cnt_suppress_tools = false;
    std::string cnt_err;
    if (!parse_anthropic_messages_payload(req, cnt_msgs, cnt_imgs, cnt_tools, cnt_tool_bps, cnt_effort, cnt_suppress_tools, cnt_err)) {
        return send_json_response(fd, 400, "Bad Request", make_anthropic_error_json(cnt_err), cors,
                                  /*head_only=*/false, /*timeout_ms=*/30000, keep_alive);
    }
    if (!cnt_imgs.empty()) {
        if (!st.model.has_vision()) {
            return send_json_response(fd, 400, "Bad Request",
                                      make_anthropic_error_json("Model does not support image inputs"), cors,
                                      /*head_only=*/false, /*timeout_ms=*/30000, keep_alive);
        }
        ResolvedImagesState cnt_img_state;
        pre_resolve_cached_image_meta(st, cnt_imgs, cnt_msgs, cnt_img_state);
        if (!cnt_img_state.all_meta_known) {
            // The token count comes from the image dimensions: no infer_mtx and no image encoding.
            for (size_t i = 0; i < cnt_imgs.size(); ++i) {
                if (cnt_img_state.meta_known[i]) continue;
                try {
                    int n_toks = st.model.count_image_tokens_url(cnt_imgs[i].url);
                    cnt_msgs[cnt_imgs[i].msg_idx].parts[cnt_imgs[i].part_idx].image_tokens = n_toks;
                } catch (const std::exception& ex) {
                    return send_json_response(fd, 400, "Bad Request",
                                              make_anthropic_error_json(std::string("Image decode failed: ") + ex.what()),
                                              cors, /*head_only=*/false, /*timeout_ms=*/30000, keep_alive);
                }
            }
        }
    }
    std::vector<size_t> cnt_bps;
    auto ids = encode_chat_cached(st, cnt_msgs, true, cnt_effort, cnt_tools, nullptr,
                                  /*system_before_tools=*/true, &cnt_bps, cnt_tool_bps);
    Json::Object resp;
    resp["input_tokens"] = static_cast<int64_t>(ids.size());
    return send_json_response(fd, 200, "OK", Json(std::move(resp)).dump(), cors,
                              /*head_only=*/false, /*timeout_ms=*/30000, keep_alive);
}

// Inspect the original JSON before the shared parser can normalize away
// disabled tools, unknown content blocks or conflicting thinking switches.
std::string gemma4_request_error(const Json& req) {
    const auto off = [](const Json& v) {
        return v.is_string() && normalize_effort_string(v.as_string()) == "none";
    };
    const auto plain_option = [&](const std::string& key, const Json& value) {
        return (key == "enable_thinking" && value.is_bool() && !value.as_bool()) ||
               (key == "reasoning_effort" && off(value));
    };
    if (req.contains("max_tokens") && req.contains("max_completion_tokens")) {
        return "Specify only one output limit for Gemma 4";
    }
    for (const auto& [k, v] : req.as_object()) {
        if (k == "messages" || (k == "model" && v.is_string()) || (k == "stream" && v.is_bool()) ||
            (k == "n" && v.is_int() && v.as_int() == 1) || (k == "seed" && v.is_int()) || plain_option(k, v)) continue;
        if ((k == "max_tokens" || k == "max_completion_tokens") && v.is_int() && v.as_int() > 0 &&
            v.as_int() <= std::numeric_limits<int>::max()) continue;
        if ((k == "temperature" || k == "top_p" || k == "presence_penalty" || k == "repetition_penalty") &&
            v.is_number()) continue;
        if (k == "top_k" && v.is_int() && v.as_int() >= 0) continue;
        if (k == "stop" && v.as_array().size() <= 32) continue; // types checked by the shared parser
        if (k == "stream_options" && v.is_object() && req["stream"].as_bool() &&
            std::all_of(v.as_object().begin(), v.as_object().end(), [](const auto& entry) {
                return entry.first == "include_usage" && entry.second.is_bool();
            })) continue;
        if (k == "reasoning" && v.as_object().size() == 1 && off(v["effort"])) continue;
        if (k == "chat_template_kwargs" && v.is_object() &&
            std::all_of(v.as_object().begin(), v.as_object().end(), [&](const auto& entry) {
                return plain_option(entry.first, entry.second);
            })) continue;
        return "Gemma 4 text chat does not support this parameter or value: " + k;
    }
    for (const auto& message : req["messages"].as_array()) {
        const auto& role = message["role"].as_string();
        if (message.as_object().size() != 2 ||
            (role != "system" && role != "developer" && role != "user" && role != "assistant")) {
            return "Gemma 4 accepts only role and text content, without tools, reasoning or cache controls";
        }
        const auto& content = message["content"];
        if (content.is_string()) continue;
        if (!content.is_array()) return "Gemma 4 requires text content";
        for (const auto& part : content.as_array()) {
            if (part.is_string()) continue;
            if (part.as_object().size() != 2 || part["type"].as_string() != "text" || !part["text"].is_string()) {
                return "Gemma 4 accepts only text parts, without images, tools or cache controls";
            }
        }
    }
    return {};
}

// One generation request: /v1/chat/completions, /v1/completions or /v1/messages.
// parse() runs before infer_mtx is taken, run_locked() holds it for prefill and decode, and send_response()
// serializes and sends the result after it is released. Each returns false when the request ends there.
struct GenerationRequest {
    ServerState& st;
    int& fd;
    const ApiMode api_mode;
    const bool is_chat;
    const bool is_anthropic;
    const bool client_keep_alive;
    const bool resp_keep_alive;
    const std::string& cors;

    GenerationRequest(ServerState& st_, int& fd_, ApiMode api_mode_, bool client_keep_alive_,
                      bool resp_keep_alive_, const std::string& cors_)
        : st(st_), fd(fd_), api_mode(api_mode_), is_chat(api_mode_ != ApiMode::OPENAI_COMPLETION),
          is_anthropic(api_mode_ == ApiMode::ANTHROPIC_MESSAGES), client_keep_alive(client_keep_alive_),
          resp_keep_alive(resp_keep_alive_), cors(cors_) {}

    bool parse(std::string& body);
    bool run_locked();
    bool defer_reload_if_required() {
        if (!st.model.reload_required()) return false;
        has_deferred_error = true;
        deferred_err_status = 503;
        deferred_err_status_text = "Service Unavailable";
        deferred_err_anth_type = "overloaded_error";
        deferred_err_msg = reload_message;
        return true;
    }
    bool send_response();

    void send_api_error(int status, const char* status_text, const char* anth_type, const std::string& msg) {
        const bool ka = resp_keep_alive && status >= 400 && status < 500;
        send_error_response(fd, is_anthropic, status, status_text, anth_type, msg, cors, ka);
    }

    // Terminal error event for a stream whose headers are out. Call only after sse_writer.finish().
    void send_stream_error(const char* anth_type, const std::string& msg) {
        if (is_anthropic) {
            Json::Object err_obj;
            err_obj["type"] = anth_type;
            err_obj["message"] = msg;
            Json::Object evt;
            evt["type"] = "error";
            evt["error"] = std::move(err_obj);
            send_str(fd, "event: error\ndata: " + Json(std::move(evt)).dump() + "\n\n");
        } else {
            Json::Object err_obj;
            err_obj["message"] = msg;
            err_obj["type"] = "server_error";
            Json::Object evt;
            evt["error"] = std::move(err_obj);
            send_str(fd, "data: " + Json(std::move(evt)).dump() + "\n\n");
            send_str(fd, "data: [DONE]\n\n");
        }
    }

    // A fault that escaped run_locked() or send_response() after the stream opened. The client still
    // gets one terminal error event, written only after the writer thread has drained and stopped.
    void fail_open_stream(const char* anth_type, const std::string& msg) {
        sse_writer.finish();
        if (stream && headers_sent && sse_writer.ok()) send_stream_error(anth_type, msg);
    }

    // Generation may be capped to the remaining context. An explicitly
    // prefill-only call (max_tokens=0) is still valid at the exact limit.
    // Keep token-count and cache-only APIs outside this opt-in check.
    bool no_reply_room(size_t length) const {
        return max_tokens > 0 && length == static_cast<size_t>(st.model.info().max_seq_len) &&
               (st.gemma4 || (st.model.info().arch == "qwen4" && night_enabled("LUNAMICA_REQUIRE_REPLY_ROOM")));
    }

    std::string reply_room_error(size_t length) const {
        return "Prompt length (" + std::to_string(length) +
               ") fills max_seq_len (" + std::to_string(st.model.info().max_seq_len) +
               ") with no room for a reply. Shorten the input by at least one token.";
    }

    // Request options and prompt, set by parse().
    std::string resp_model_id;
    bool stream = false;
    bool include_usage = false;
    int max_tokens = 0;
    SamplerConfig sc;
    ProseBias prose;
    FixedDigits digits;
    std::vector<std::string> stop_seqs;
    std::string effort = "none";
    std::vector<std::string> tools_json;
    std::vector<size_t> tool_breakpoint_indices;
    bool system_before_tools = false;
    bool suppress_tools = false;
    ToolSchemaMap tool_schemas;
    Qwen4ToolPolicy q4_tools;
    int tool_open_id = -1;
    std::vector<ChatMessage> msgs;
    std::vector<PendingImageRef> pending_images;
    std::vector<int> completion_prompt_ids;
    bool thinking_enabled = false;
    bool allow_tool_parsing = false;
    bool has_tool_fields = false;
    ResolvedImagesState img_state;
    size_t pre_sys_prefix_len = 0;
    size_t history_cut = 0;
    std::vector<size_t> pre_cache_breakpoints;
    std::vector<int> pre_prompt_ids;
    bool pre_tokenized = false;
    // A non-streaming keep-alive client that closes its side has gone away.
    bool detect_fin = false;

    // Anthropic content blocks in output order, so a non-streaming response keeps thinking, text and tool_use order.
    struct AnthOutBlock {
        enum class Kind { THINKING, TEXT, TOOL_USE } kind;
        std::string text;
        ToolCall tool;
    };

    // Outputs filled in under infer_mtx; serialized and sent after infer_mtx is released.
    bool has_deferred_error = false;
    int deferred_err_status = 500;
    const char* deferred_err_status_text = "Internal Server Error";
    const char* deferred_err_anth_type = "api_error";
    std::string deferred_err_msg;
    bool headers_sent = false;
    bool conn_ok = true;
    bool completed_ok = false;
    bool want_disk_save = false;
    // The writer thread is joined after infer_mtx is released (run_locked has returned) and before the
    // connection guard in handle_connection closes fd.
    AsyncSseWriter sse_writer;

    size_t prompt_len_out = 0;
    int start_idx_out = 0;
    int max_cache_created_pos_out = 0;
    int gen_count_out = 0;
    std::string req_id_out;
    int64_t created_out = 0;
    std::string finish_reason_out = "length";
    bool hit_stop_out = false;
    std::string matched_stop_seq_out;
    std::string full_reasoning_out;
    std::string full_content_out;
    std::vector<ToolCall> emitted_tools_out;
    std::vector<AnthOutBlock> anth_blocks_out;
    std::string deferred_final_sse;

    // Anthropic SSE block state, shared by decode and the final framing done after the lock is released
    enum class AnthBlock { NONE, THINKING, TEXT };
    AnthBlock anth_open_out = AnthBlock::NONE;
    int anth_block_idx_out = 0;
};

// Parses and validates the request and tokenizes the prompt when no image needs encoding. Runs outside infer_mtx,
// so a malformed request gets its 400 without waiting.
bool GenerationRequest::parse(std::string& body) {
    // Parse and validate the request JSON outside infer_mtx, so a malformed request gets its 400 without waiting.
    Json req;
    try {
        req = parse_json(body, 200000u);
    } catch (const std::exception& ex) {
        send_api_error(400, "Bad Request", "invalid_request_error", std::string("Invalid JSON: ") + ex.what());
        return false;
    }
    // Free the raw request body once it is parsed: it can be up to 64 MiB and inference does not need it.
    body.clear();
    body.shrink_to_fit();
    if (!req.is_object()) {
        send_api_error(400, "Bad Request", "invalid_request_error", "JSON body must be an object");
        return false;
    }
    if (st.gemma4) {
        const std::string err = gemma4_request_error(req);
        if (!err.empty()) {
            send_api_error(400, "Bad Request", "invalid_request_error", err);
            return false;
        }
    }

    resp_model_id = (is_anthropic && req.contains("model") && req["model"].is_string() && !req["model"].as_string().empty())
        ? req["model"].as_string() : st.model_id;
    stream = req["stream"].as_bool(false);
    if (req.contains("stream_options") && req["stream_options"].is_object() &&
        req["stream_options"].contains("include_usage")) {
        include_usage = req["stream_options"]["include_usage"].as_bool(false);
    }

    int64_t raw_max_tokens = 131072;
    if (req.contains("max_tokens") && req["max_tokens"].is_number()) {
        raw_max_tokens = req["max_tokens"].as_int(131072);
    } else if (req.contains("max_completion_tokens") && req["max_completion_tokens"].is_number()) {
        raw_max_tokens = req["max_completion_tokens"].as_int(131072);
    }
    if (raw_max_tokens < 0) {
        send_api_error(400, "Bad Request", "invalid_request_error", "max_tokens must be >= 0");
        return false;
    }
    max_tokens = static_cast<int>(std::min<int64_t>(raw_max_tokens, std::numeric_limits<int>::max()));

    const double raw_temp = req["temperature"].as_double(1.0);
    const int64_t raw_top_k = req["top_k"].as_int(20);
    const double raw_top_p = req["top_p"].as_double(0.95);
    const double raw_pres = req["presence_penalty"].as_double(0.4);
    const double raw_rep  = req["repetition_penalty"].as_double(1.0);
    sc.temperature      = static_cast<float>(std::clamp(raw_temp, 0.0, 100.0));
    sc.top_k            = static_cast<int>(std::clamp<int64_t>(raw_top_k, 0, std::numeric_limits<int>::max()));
    sc.top_p            = static_cast<float>(std::clamp(raw_top_p, 0.0, 1.0));
    sc.presence_penalty = static_cast<float>(std::clamp(raw_pres, -100.0, 100.0));
    sc.repeat_penalty   = static_cast<float>(std::clamp(raw_rep, 0.01, 100.0));
    if (req.contains("seed") && req["seed"].is_number()) {
        sc.seed = static_cast<uint64_t>(req["seed"].as_int());
    } else {
        sc.seed = static_cast<uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count());
    }

    // Stop sequences (`stop_sequences` for Anthropic, `stop` for OpenAI); at most 32 are kept.
    const char* stop_key = is_anthropic ? "stop_sequences" : "stop";
    if (req.contains(stop_key) && !req[stop_key].is_null()) {
        const Json& sv_root = req[stop_key];
        if (!is_anthropic && sv_root.is_string()) {
            const auto& s = sv_root.as_string();
            if (!s.empty()) stop_seqs.push_back(s);
        } else if (sv_root.is_array()) {
            for (const auto& sv : sv_root.as_array()) {
                if (!sv.is_string()) {
                    send_api_error(400, "Bad Request", "invalid_request_error",
                                   std::string(stop_key) + " array elements must be strings");
                    return false;
                }
                if (!sv.as_string().empty() && stop_seqs.size() < 32) {
                    stop_seqs.push_back(sv.as_string());
                }
            }
        } else {
            send_api_error(400, "Bad Request", "invalid_request_error",
                           is_anthropic ? "stop_sequences must be an array of strings"
                                        : "stop must be a string or array of strings");
            return false;
        }
    }

    system_before_tools = is_anthropic;
    tool_schemas = extract_tool_schemas(req);


    if (is_anthropic) {
        std::string parse_err;
        if (!parse_anthropic_messages_payload(req, msgs, pending_images, tools_json, tool_breakpoint_indices,
                                              effort, suppress_tools, parse_err)) {
            send_api_error(400, "Bad Request", "invalid_request_error", parse_err);
            return false;
        }
        if (suppress_tools) tool_schemas.clear();
    } else if (is_chat) {
        std::string parse_err;
        if (!parse_openai_chat_payload(req, msgs, pending_images, tools_json, tool_breakpoint_indices,
                                       effort, system_before_tools, suppress_tools, parse_err,
                                       /*allow_empty_messages=*/false, st.cfg.default_effort,
                                       Qwen4ToolPolicy::enabled(st.model.info().arch) ? &q4_tools : nullptr,
                                       st.model.info().arch == "qwen38" &&
                                           night_enabled("LUNAMICA_HT36_DENSE_PARTS"))) {
            send_api_error(400, "Bad Request", "invalid_request_error", parse_err);
            return false;
        }
        if (suppress_tools) tool_schemas.clear();
    } else {
        if (!req.contains("prompt")) {
            send_api_error(400, "Bad Request", "invalid_request_error", "prompt is required");
            return false;
        }
        const Json& jp = req["prompt"];
        if (jp.is_string()) {
            completion_prompt_ids = st.tok.encode(jp.as_string(), true);
        } else if (jp.is_array() && !jp.as_array().empty()) {
            const auto& arr = jp.as_array();
            if (arr[0].is_string()) {
                std::string joined;
                for (const auto& el : arr) {
                    if (!el.is_string()) {
                        send_api_error(400, "Bad Request", "invalid_request_error", "prompt array must be homogeneous strings or token IDs");
                        return false;
                    }
                    joined += el.as_string();
                }
                completion_prompt_ids = st.tok.encode(joined, true);
            } else if (arr[0].is_int()) {
                const int V = st.model.info().vocab_size;
                completion_prompt_ids.reserve(arr.size());
                for (const auto& el : arr) {
                    if (!el.is_int()) {
                        send_api_error(400, "Bad Request", "invalid_request_error", "prompt array must be homogeneous strings or token IDs");
                        return false;
                    }
                    int64_t tid = el.as_int();
                    if (tid < 0 || tid >= V) {
                        send_api_error(400, "Bad Request", "invalid_request_error", "prompt token ID out of range");
                        return false;
                    }
                    completion_prompt_ids.push_back(static_cast<int>(tid));
                }
            } else {
                send_api_error(400, "Bad Request", "invalid_request_error", "prompt must be a string or array");
                return false;
            }
        } else {
            send_api_error(400, "Bad Request", "invalid_request_error", "prompt must be a non-empty string or array");
            return false;
        }
        if (completion_prompt_ids.empty()) {
            send_api_error(400, "Bad Request", "invalid_request_error", "empty prompt");
            return false;
        }
    }
    effort = normalize_effort_string(effort);
    thinking_enabled = (effort != "none");
    if (st.gemma4 && thinking_enabled) {
        send_api_error(400, "Bad Request", "invalid_request_error", "Gemma 4 requires reasoning disabled");
        return false;
    }
    has_tool_fields = req.contains("tools") || req.contains("tool_choice");
    allow_tool_parsing = is_chat && !tools_json.empty() && !suppress_tools;
    if (q4_tools.required && allow_tool_parsing && night_enabled("LUNAMICA_TOOL_OPEN")) {
        // Only the OpenAI Qwen4 parser can set required. Never constrain a
        // function name or argument, and don't guess an ID from a model family.
        const auto ids = st.tok.encode("<tool_call>", true);
        if (ids.size() != 1 || ids[0] < 0 || ids[0] >= st.tok.vocab_size() ||
            ids[0] >= st.model.info().vocab_size || is_eos(ids[0], st.model.info().eos_token_ids) ||
            st.tok.decode_token(ids[0], false) != "<tool_call>") {
            send_api_error(400, "Bad Request", "invalid_request_error",
                           "Required tool decoding needs one tool opening token");
            return false;
        }
        tool_open_id = ids[0];
    }
    const bool fixed = req.contains("lunamica_digits");
    if (fixed || req.contains("lunamica_prose")) {
        // Never infer a language from the prompt or bias tool/structured output.
        const auto& raw = req["messages"].as_array();
        if (!is_chat || is_anthropic || st.model.info().arch != "qwen4" || thinking_enabled ||
            !pending_images.empty() || req.contains("tools") || req.contains("tool_choice") ||
            req.contains("response_format") || req.contains("functions") || req.contains("function_call") ||
            std::any_of(raw.begin(), raw.end(), [](const Json& m) {
                return m.contains("tool_calls") || m.contains("tool_call_id") ||
                       m.contains("function_call") || m["role"].as_string() == "function";
            }) ||
            std::any_of(msgs.begin(), msgs.end(), [](const ChatMessage& m) {
                return m.role == "tool" || !m.tool_calls.empty();
            }) ||
            (fixed ? (req.contains("lunamica_prose") || req.contains("stop") || req.contains("stop_sequences") ||
                      !digits.prepare(req["lunamica_digits"], st.tok, st.model.info().vocab_size,
                                      max_tokens, st.model.info().eos_token_ids))
                   : !prose.prepare(req["lunamica_prose"], st.tok, st.model.info().vocab_size))) {
            send_api_error(400, "Bad Request", "invalid_request_error",
                           fixed ? "lunamica_digits needs plain Qwen4 chat, reasoning off, no stop or prose, and width 1..128 within max_tokens"
                                 : "lunamica_prose needs plain Qwen4 chat, reasoning off, latin_penalty 0..20, optional keep, paired discourage_chars/char_penalty or discourage_phrase/phrase_penalty without exemptions");
            return false;
        }
    }

    // Resolve cached image metadata outside infer_mtx. An image seen before keeps its hash and token count
    // and is not encoded again when its tokens are inside a reused prefix.
    if (is_chat && !pending_images.empty()) {
        pre_resolve_cached_image_meta(st, pending_images, msgs, img_state);
    }

    // Tokenize outside infer_mtx when no image needs encoding. Tokenization then overlaps another request's
    // GPU work, and an empty or overlong prompt is rejected without waiting for the lock.
    pre_tokenized = (!is_chat || pending_images.empty() || img_state.all_meta_known);
    if (pre_tokenized) {
        if (st.gemma4) {
            // No cross-request token cache, implicit system cuts or history snapshots.
            pre_prompt_ids = st.tok.encode_chat_template(msgs, true, effort);
        } else if (is_chat) {
            // Ask the tokenizer for an exact message boundary. Never splice text or
            // reuse state across a token mismatch. Caller-supplied cuts win.
            const bool want_history = !is_anthropic && pending_images.empty() &&
                !req.contains("tools") && tools_json.empty() && tool_breakpoint_indices.empty() &&
                st.model.info().arch == "qwen4" && night_enabled("LUNAMICA_CHAT_PREFIX");
            const size_t boundary = want_history ? chat_history_boundary(msgs) : msgs.size();
            if (boundary < msgs.size()) msgs[boundary].cache_breakpoint = true;
            pre_prompt_ids = encode_chat_cached(
                st, msgs, true, effort, tools_json, &pre_sys_prefix_len,
                system_before_tools, &pre_cache_breakpoints, tool_breakpoint_indices);
            if (boundary < msgs.size()) {
                msgs[boundary].cache_breakpoint = false;
                if (pre_cache_breakpoints.size() == 1 &&
                    pre_cache_breakpoints.front() >= pre_sys_prefix_len + 1024) {
                    history_cut = pre_cache_breakpoints.front();
                }
                pre_cache_breakpoints.clear();
            }
        } else {
            pre_prompt_ids = std::move(completion_prompt_ids);
        }
        if (pre_prompt_ids.empty()) {
            send_api_error(400, "Bad Request", "invalid_request_error", "empty prompt");
            return false;
        }
        if (pre_prompt_ids.size() > static_cast<size_t>(st.model.info().max_seq_len)) {
            send_api_error(400, "Bad Request", "invalid_request_error",
                           "Prompt length (" + std::to_string(pre_prompt_ids.size()) +
                           ") exceeds max_seq_len (" + std::to_string(st.model.info().max_seq_len) + ")");
            return false;
        }
        if (no_reply_room(pre_prompt_ids.size())) {
            send_api_error(400, "Bad Request", "invalid_request_error", reply_room_error(pre_prompt_ids.size()));
            return false;
        }
    }

    if (digits.enabled() && pre_prompt_ids.size() + static_cast<size_t>(digits.remaining()) >
                            static_cast<size_t>(st.model.info().max_seq_len)) {
        send_api_error(400, "Bad Request", "invalid_request_error", "insufficient context for lunamica_digits");
        return false;
    }
    detect_fin = (!stream && client_keep_alive);
    return true;
}

// Prefill and decode under infer_mtx. Streams tokens as they are produced and leaves the final frames and the
// non-streaming response in the *_out members.
bool GenerationRequest::run_locked() {
    if (defer_reload_if_required()) return true;  // a blocked GPU may still own infer_mtx
    // Count this request as waiting before taking infer_mtx, so a running /prewarm stops and releases the lock.
    struct UrgentWaitGuard {
        std::atomic<int>& counter;
        bool active = true;
        explicit UrgentWaitGuard(std::atomic<int>& c) : counter(c) {
            counter.fetch_add(1, std::memory_order_acq_rel);
        }
        void release() {
            if (active) {
                counter.fetch_sub(1, std::memory_order_acq_rel);
                active = false;
            }
        }
        ~UrgentWaitGuard() { release(); }
    } urgent_guard(st.urgent_requests);

    const bool night_text = !st.gemma4 && pre_tokenized && pending_images.empty();
    const bool night_shared = night_text && night_enabled("MM_NIGHT_SHARED");
    const bool night_replay = night_text && night_enabled("MM_NIGHT_REPLAY");
    const bool night_late = night_text && night_enabled("MM_NIGHT_LATE");
    const bool night_yield = night_text && tools_json.empty() && night_enabled("MM_NIGHT_YIELD");
    // Leave text priority, late history, and the existing mandatory-tool path intact.
    const bool tool_sched = night_text && allow_tool_parsing && !q4_tools.selected.empty() &&
        night_enabled("LUNAMICA_TOOL_YIELD") && night_enabled("MM_NIGHT_YIELD") &&
        api_mode == ApiMode::OPENAI_CHAT && st.model.info().arch == "qwen4" &&
        !st.model.has_mtp() && !st.disk_cache.enabled();
    const auto tool_role = tool_turn(tool_sched, thinking_enabled, pre_prompt_ids.size(), max_tokens);
    const bool extended_tool = auto_guest(night_enabled("LUNAMICA_AUTO_GUEST"),
        tool_sched && !st.model.has_dflash(), thinking_enabled, q4_tools.required,
        pre_prompt_ids.size(), max_tokens);
#ifdef LUNAMICA_RUST
    const bool priority = luna_short_v1(night_yield, pre_prompt_ids.size(), max_tokens);
#else
    const bool priority = night_yield && pre_prompt_ids.size() <= 512 && max_tokens > 0 && max_tokens <= 64;
#endif
    const bool resumable = !priority && night_text && night_enabled("LUNAMICA_INTERACTIVE") &&
        night_enabled("MM_NIGHT_YIELD") && night_enabled("LUNAMICA_REPEAT_YIELD") &&
        night_enabled("LUNAMICA_LATE_SHORT8") && api_mode == ApiMode::OPENAI_CHAT &&
        !thinking_enabled && st.model.info().arch == "qwen4" && !st.model.has_mtp() &&
        !st.disk_cache.enabled() && (tool_role == 2 || extended_tool ||
            ((tools_json.empty() || q4_tools.required) &&
             interactive_candidate(tools_json.empty() ? 1 : 2, pre_prompt_ids.size(), max_tokens)));
    // A priority text must be resumable before it can borrow a bonus turn.
    // Its ordinary priority is unchanged. Only a bonus permit starts the clock.
    const bool allow_timed = priority && night_enabled("LUNAMICA_TIMED_TEXT") &&
        night_enabled("LUNAMICA_LONG_QUEUE") && night_enabled("LUNAMICA_INTERACTIVE") &&
        api_mode == ApiMode::OPENAI_CHAT && !thinking_enabled && st.model.info().arch == "qwen4" &&
        !st.model.has_mtp() && !st.model.has_dflash() && !st.disk_cache.enabled();
    const bool check_guest = resumable && tool_role == 2 && q4_tools.required &&
        night_enabled("LUNAMICA_COLD_GUEST") && !st.model.has_dflash();
    GuestPrefixes::Wait queued_prefix(st.guest_prefixes, pre_prompt_ids, check_guest ? pre_sys_prefix_len : 0);
    TurnReceipt receipt;
    const bool trace_turn = night_enabled("LUNAMICA_TURN_TRACE");
    const auto queued_at = trace_turn ? SteadyClock::now() : SteadyClock::time_point{};
    NightShortWait short_ticket(st, priority, resumable, allow_timed, fd, detect_fin);
    // Register only a count for this opt-in subset, using the existing
    // tokenized queue. No new waiter owns another request's prompt.
    const bool wave_lookup = night_enabled("LUNAMICA_DOCUMENT_WAVE") &&
        night_enabled("LUNAMICA_DOCUMENT_TAIL") && night_enabled("LUNAMICA_DOCUMENT_PARENTS") &&
        mi::document_slots(std::getenv("LUNAMICA_DOCUMENT_PAIR"), std::getenv("LUNAMICA_DOCUMENT_SLOTS"))==4 &&
        night_late && night_yield && !priority && !resumable && !thinking_enabled &&
        sc.temperature==0 && api_mode==ApiMode::OPENAI_CHAT && !history_cut &&
        mi::allow_document_tail(max_tokens) && pre_prompt_ids.size()>=8320 &&
        pre_cache_breakpoints.empty() && tool_breakpoint_indices.empty() && tools_json.empty() &&
        !has_tool_fields &&
        (msgs.size()==1 || (msgs.size()==2 && msgs.front().role=="system")) &&
        msgs.back().role=="user" && msgs.back().tool_calls.empty() &&
        st.model.info().arch=="qwen4" && !st.model.has_mtp() && !st.model.has_dflash() &&
        !st.disk_cache.enabled();
    PrefixWaiter waiter(st, pre_prompt_ids, night_shared || night_late, wave_lookup);
    // infer_mtx serializes all model, vision and state access across connections.
    auto infer_lk = st.wait_for_inference();
    if (!infer_lk.owns_lock()) return defer_reload_if_required();
    NightTurn turn(st, infer_lk, short_ticket);
    if (trace_turn) {
        receipt.wait_us = std::chrono::duration_cast<std::chrono::microseconds>(SteadyClock::now() - queued_at).count();
        receipt.active = true;
        receipt.serial = short_ticket.serial;
        receipt.through = st.night_interactive_through;
        receipt.prompt = pre_prompt_ids.size();
        receipt.limit = max_tokens;
        receipt.priority = priority;
        receipt.resumable = resumable;
        receipt.extended = extended_tool;
        receipt.guest = turn.guest;
        receipt.timed = turn.interactive;
    }
    const bool unrelated_peer = queued_prefix.take();
    if (turn.withdrawn) return false;
    if (turn.interactive && night_enabled("MM_NIGHT_TRACE"))
        std::fprintf(stderr, "[interactive] start prompt=%zu limit=%d tools=%zu loan_us=%lld\n",
                     pre_prompt_ids.size(), max_tokens, tools_json.size(),
                     static_cast<long long>(turn.loan_us));
    waiter.leave(); // pre_prompt_ids is about to be moved
    urgent_guard.release();
    if (defer_reload_if_required()) return true;
    struct ReqEndGuard {
        ServerState& st;
        ~ReqEndGuard() {
            st.model.set_prefill_cancel_check({});
            st.model.set_max_spec_tokens(0);
            st.last_req_end_ns.store(std::chrono::steady_clock::now().time_since_epoch().count(),
                                     std::memory_order_relaxed);
        }
    } req_end_guard{st};
    if (is_client_disconnected(fd, detect_fin)) {
        return false;
    }
    if (g_shutdown_requested.load(std::memory_order_relaxed)) {
        has_deferred_error = true;
        deferred_err_status = 503;
        deferred_err_status_text = "Service Unavailable";
        deferred_err_anth_type = "overloaded_error";
        deferred_err_msg = "Server shutting down";
        return true;
    }
    bool model_dirty = false;

    try {
        double vis_ms = 0.0;
        // Image encoding stops between images when the client goes away or the server shuts down.
        const auto images_cancelled = [&]() {
            return g_shutdown_requested.load(std::memory_order_relaxed) || is_client_disconnected(fd, detect_fin);
        };
        const auto defer_image_error = [&](std::string msg, bool cancelled) {
            has_deferred_error = true;
            deferred_err_status = cancelled ? 503 : 400;
            deferred_err_status_text = cancelled ? "Service Unavailable" : "Bad Request";
            deferred_err_anth_type = cancelled ? "api_error" : "invalid_request_error";
            deferred_err_msg = cancelled ? std::string("request cancelled") : std::move(msg);
        };
        {
            std::string img_err;
            bool cancelled = false;
            if (!encode_missing_image_meta(st, pending_images, msgs, img_state, vis_ms, img_err,
                                           images_cancelled, &cancelled)) {
                defer_image_error(std::move(img_err), cancelled);
            }
        }

        if (!has_deferred_error) {
            const size_t total_req_images = pending_images.size();
            size_t sys_prefix_len = pre_sys_prefix_len;
            std::vector<size_t> cache_breakpoints = std::move(pre_cache_breakpoints);
            std::vector<int> prompt_ids;
            if (pre_tokenized) {
                prompt_ids = std::move(pre_prompt_ids);
            } else {
                prompt_ids = encode_chat_cached(
                    st, msgs, true, effort, tools_json, &sys_prefix_len,
                    system_before_tools, &cache_breakpoints, tool_breakpoint_indices);
                if (prompt_ids.empty()) {
                    has_deferred_error = true;
                    deferred_err_status = 400;
                    deferred_err_status_text = "Bad Request";
                    deferred_err_anth_type = "invalid_request_error";
                    deferred_err_msg = "empty prompt";
                } else if (prompt_ids.size() > static_cast<size_t>(st.model.info().max_seq_len)) {
                    has_deferred_error = true;
                    deferred_err_status = 400;
                    deferred_err_status_text = "Bad Request";
                    deferred_err_anth_type = "invalid_request_error";
                    deferred_err_msg = "Prompt length (" + std::to_string(prompt_ids.size()) +
                                       ") exceeds max_seq_len (" + std::to_string(st.model.info().max_seq_len) + ")";
                } else if (no_reply_room(prompt_ids.size())) {
                    // Image expansion may not be known until the lock is held.
                    has_deferred_error = true;
                    deferred_err_status = 400;
                    deferred_err_status_text = "Bad Request";
                    deferred_err_anth_type = "invalid_request_error";
                    deferred_err_msg = reply_room_error(prompt_ids.size());
                }
            }

            if (!has_deferred_error) {
                const auto& req_image_hashes = img_state.hashes;
                PrefixRestoreResult pr{};
                if (st.gemma4) {
                    // This backend only supports a reset to position zero. Even a
                    // matching live prefix must be recomputed on each request.
                    model_dirty = true;
                    reset_model_state(st);
                } else {
                    pr = restore_prefix_state(st, prompt_ids, req_image_hashes, /*allow_exact_match=*/false, model_dirty);
                }
                const int start_idx = pr.start_idx;
                const size_t reused_images = pr.reused_images;
                const double restore_ms = pr.restore_ms;
                const char* restore_src = pr.src;

                // Only the images at index >= reused_images need an EncodedImage.
                std::vector<EncodedImage> new_images;
                {
                    std::string img_err;
                    bool cancelled = false;
                    if (!materialize_uncached_images(st, pending_images, img_state, reused_images,
                                                     new_images, vis_ms, img_err, images_cancelled, &cancelled)) {
                        model_dirty = false;
                        defer_image_error(std::move(img_err), cancelled);
                    }
                }

                if (!has_deferred_error) {
                    Sampler sampler(sc);
                    for (int id : prompt_ids) sampler.observe(id);
                    // The fused GPU argmax bypasses CPU logit adjustments, even for token 1.
                    const bool fast_argmax = sampler.is_greedy() && !prose.enabled() && !digits.enabled();
                    auto sample = [&](const float* values) {
                        return sampler.sample(digits.enabled() ? digits.mask(values) : prose.apply(values),
                                              st.model.info().vocab_size);
                    };

                    auto t_req = std::chrono::steady_clock::now();
                    StepStats pf_stats{};
                    int argmax_tok = 0;
                    const float* logits = nullptr;

                    // Snapshot cut points inside the prefill:
                    // (a) the leading system+tools prefix (pin_priority=2, also saved to disk when long enough)
                    // (b) explicit cache_control breakpoints (pin_priority=2)
                    struct PrefillCut {
                        int pos = 0;
                        bool save_disk = false;
                        int pin_priority = 2;
                        bool explicit_cache_control = false;
                    };
                    std::vector<PrefillCut> cuts;
                    // Don't split a pending peer's prefill or bypass the short-turn scheduler.
                    // A long prefill can instead pick a history cut at a normal yield checkpoint.
                    const size_t history_base = std::max(sys_prefix_len, static_cast<size_t>(start_idx));
                    const bool cache_history = history_cut > history_base &&
                        history_cut + 1 < prompt_ids.size() && !st.disk_cache.enabled() && !turn.guest &&
                        !st.urgent_requests.load(std::memory_order_acquire) &&
                        !st.night_short_waiting.load(std::memory_order_relaxed);
                    const bool late_history = cache_history && night_yield &&
                        prompt_ids.size() - history_base >= 4096;
                    if (cache_history && !late_history) {
                        cuts.push_back(PrefillCut{static_cast<int>(history_cut), false, 2, false});
                    }
                    if (is_chat && sys_prefix_len >= 128 && sys_prefix_len < prompt_ids.size() &&
                        static_cast<int>(sys_prefix_len) > start_idx) {
                        bool save_sys_disk = st.disk_cache.enabled() &&
                                             static_cast<int>(sys_prefix_len) >= st.cfg.min_disk_cache_tokens;
                        cuts.push_back(PrefillCut{static_cast<int>(sys_prefix_len), save_sys_disk, 2, false});
                    }
                    for (size_t bp : cache_breakpoints) {
                        if (bp >= 16 && bp < prompt_ids.size() && static_cast<int>(bp) > start_idx) {
                            cuts.push_back(PrefillCut{static_cast<int>(bp), false, 2, true});
                        }
                    }
                    std::sort(cuts.begin(), cuts.end(), [](const PrefillCut& a, const PrefillCut& b) { return a.pos < b.pos; });
                    std::vector<PrefillCut> merged_cuts;
                    for (const auto& c : cuts) {
                        if (!merged_cuts.empty() && c.pos == merged_cuts.back().pos) {
                            merged_cuts.back().save_disk = merged_cuts.back().save_disk || c.save_disk;
                            merged_cuts.back().pin_priority = std::max(merged_cuts.back().pin_priority, c.pin_priority);
                            merged_cuts.back().explicit_cache_control =
                                merged_cuts.back().explicit_cache_control || c.explicit_cache_control;
                        } else if (!merged_cuts.empty() && (c.pos - merged_cuts.back().pos) < 64) {
                            const bool merge_cc = merged_cuts.back().explicit_cache_control || c.explicit_cache_control;
                            if (c.save_disk && !merged_cuts.back().save_disk) merged_cuts.back() = c;
                            merged_cuts.back().explicit_cache_control = merge_cc;
                        } else {
                            merged_cuts.push_back(c);
                        }
                    }
                    if (merged_cuts.size() > 4) {
                        // Keep the first cut and the last 3, which bounds the RAM snapshot slots one request takes.
                        std::vector<PrefillCut> trimmed;
                        trimmed.push_back(merged_cuts.front());
                        for (size_t k = merged_cuts.size() - 3; k < merged_cuts.size(); ++k) {
                            trimmed.push_back(merged_cuts[k]);
                        }
                        merged_cuts = std::move(trimmed);
                    }

                    // Do not disturb caller-specified cache_control points.
                    const int prev_cut = merged_cuts.empty() ? start_idx : merged_cuts.back().pos;
                    // Keep short requests on the original early-match path. Long
                    // Qwen4 text prefill has natural cancellation points between ANE triples.
                    const bool use_late = night_late && st.model.info().arch == "qwen4" &&
                        !st.disk_cache.enabled() && merged_cuts.size() < 4 &&
                        int(prompt_ids.size()) - 1 - prev_cut >= 6144 + 256;
                    bool late_saved = false;
                    const int shared_cut = !use_late && night_shared && merged_cuts.size() < 4
                        ? night_shared_cut(st, prompt_ids, prev_cut) : 0;
                    if (shared_cut > prev_cut) {
                        merged_cuts.push_back(PrefillCut{shared_cut, false, 2, false});
                        if (night_enabled("MM_NIGHT_TRACE")) {
                            std::fprintf(stderr, "[night] shared_cut=%d tokens=%zu\n",
                                         shared_cut, prompt_ids.size());
                        }
                    }
                    // Move only a single implicit system cut into the existing
                    // handoff loop. Do not create another loan budget or change
                    // the position used by the next turn's prefix lookup.
                    const int img_tok = st.model.image_token_id();
                    const bool implicit_system = tool_role == 1 && !turn.guest &&
                        (img_tok < 0 || prompt_ids.back() != img_tok) &&
                        night_enabled("LUNAMICA_TOOL_PREFIX") && !shared_cut &&
                        merged_cuts.size() == 1 && !merged_cuts.front().explicit_cache_control &&
                        !merged_cuts.front().save_disk && cache_breakpoints.empty() &&
                        merged_cuts.front().pos == static_cast<int>(sys_prefix_len);
                    const int sys_cut = implicit_system ? merged_cuts.front().pos : 0;
                    const bool yield_prefix = implicit_system && !use_late &&
                        tool_prefix(1, start_idx, sys_cut, int(prompt_ids.size()));
                    const int span_cut = implicit_system && night_enabled("LUNAMICA_TOOL_SPAN") &&
                        tool_span(1, start_idx, sys_cut, int(prompt_ids.size())) ? sys_cut : 0;
                    const int scheduled_end = yield_prefix ? sys_cut : int(prompt_ids.size()) - 1;
                    if (yield_prefix || span_cut) merged_cuts.clear();

                    // A queued tool can spend most of its loan on two separate
                    // prefills. Keep all explicit cuts, shared cuts and replay
                    // snapshots. The last guest still seeds its system prefix.
                    bool join_guest = false;
                    if (turn.interactive && unrelated_peer &&
                        !use_late && !shared_cut && req_image_hashes.empty() &&
                        (img_tok < 0 || prompt_ids.back() != img_tok) &&
                        merged_cuts.size() == 1 && !merged_cuts.front().save_disk &&
                        !merged_cuts.front().explicit_cache_control &&
                        merged_cuts.front().pos == static_cast<int>(sys_prefix_len) &&
                        cache_breakpoints.empty() && tool_breakpoint_indices.empty() &&
                        std::none_of(msgs.begin(), msgs.end(), [](const auto& m) { return m.cache_breakpoint; })) {
                        const int behind = st.night_short_waiting.load(std::memory_order_acquire);
                        join_guest = cold_guest(1, start_idx, merged_cuts.front().pos, int(prompt_ids.size()), behind);
                        if (join_guest) {
                            if (night_enabled("MM_NIGHT_TRACE"))
                                std::fprintf(stderr, "[cold-guest] prompt=%zu cut=%zu behind=%d\n",
                                             prompt_ids.size(), sys_prefix_len, behind);
                            merged_cuts.clear();
                        }
                    }

                    auto salvage_prefill_prefix = [&](int done_pos) {
                        done_pos = std::clamp(done_pos, 0, static_cast<int>(prompt_ids.size()));
                        int salvaged_toks = 0;
                        // A cut inside an image span cannot be kept as state; the live state is reset instead.
                        if (st.gemma4 || is_mid_image_cut(prompt_ids, img_tok, done_pos)) {
                            st.model.reset();
                            st.state_tokens.clear();
                            st.state_image_hashes.clear();
                            st.cached_position.store(0, std::memory_order_relaxed);
                        } else {
                            const size_t done_imgs = std::min(req_image_hashes.size(),
                                                              reused_images + count_images_in_span(prompt_ids, req_image_hashes, img_tok, start_idx, done_pos));
                            st.state_tokens.assign(prompt_ids.begin(), prompt_ids.begin() + done_pos);
                            st.state_image_hashes.assign(req_image_hashes.begin(), req_image_hashes.begin() + done_imgs);
                            st.cached_position.store(st.model.position(), std::memory_order_relaxed);
                            if (done_pos >= 32 && done_pos == st.model.position()) {
                                st.model.save_ram_snapshot(st.state_tokens, st.state_image_hashes, /*pin_priority=*/1);
                            }
                            salvaged_toks = done_pos;
                        }
                        model_dirty = false;
                        std::fprintf(stderr, "[req] prefill cancelled salvaged=%d tok (prompt=%zu, cached=%d[%s], api=%s)\n",
                                     salvaged_toks, prompt_ids.size(), start_idx, restore_src,
                                     is_anthropic ? "anthropic" : (is_chat ? "openai" : "completions"));
                        std::fflush(stderr);
                    };

                    // Send the SSE headers before prefill starts; validation, tokenization and image encoding
                    // have already succeeded. The `: keep-alive` comments sent during a long prefill then fail
                    // with RST or EPIPE once the client has closed, while a client that only half-closed with
                    // SHUT_WR keeps its stream.
                    auto last_sse_send = SteadyClock::now();
                    bool prefill_aborted = false;
                    if (is_client_disconnected(fd, detect_fin) || g_shutdown_requested.load(std::memory_order_relaxed)) {
                        conn_ok = false;
                        salvage_prefill_prefix(start_idx);
                        prefill_aborted = true;
                    } else if (stream && !headers_sent) {
                        std::string sse_hdr =
                            "HTTP/1.1 200 OK\r\n"
                            "Content-Type: text/event-stream\r\n"
                            "Cache-Control: no-cache\r\n";
                        sse_hdr += cors_header_lines(cors);
                        sse_hdr += "Connection: close\r\n\r\n";
                        sse_writer.start(fd);
                        if (!sse_writer.enqueue(std::move(sse_hdr))) {
                            conn_ok = false;
                            salvage_prefill_prefix(start_idx);
                            prefill_aborted = true;
                        } else {
                            headers_sent = true;
                            last_sse_send = SteadyClock::now();
                        }
                    }

                    // The model polls this during prefill. It stops on shutdown or a lost client, and for a
                    // stream it sends a `: keep-alive` comment every 200 ms.
                    auto check_prefill_cancel = [&]() -> bool {
                        if (g_shutdown_requested.load(std::memory_order_relaxed)) return true;
                        if (is_client_disconnected(fd, detect_fin)) {
                            conn_ok = false;
                            return true;
                        }
                        if (stream && headers_sent) {
                            if (!sse_writer.ok()) {
                                conn_ok = false;
                                return true;
                            }
                            auto now = SteadyClock::now();
                            if (now - last_sse_send >= std::chrono::milliseconds(200)) {
                                if (!sse_writer.enqueue(": keep-alive\n\n")) {
                                    conn_ok = false;
                                    return true;
                                }
                                last_sse_send = now;
                            }
                        }
                        return false;
                    };
                    st.model.set_prefill_cancel_check(check_prefill_cancel);

                    int cur_pos = start_idx;
                    int max_cache_created_pos = start_idx;
                    size_t img_cursor = 0;
                    if (!prefill_aborted) {
                        const size_t new_pf_toks = prompt_ids.size() - static_cast<size_t>(start_idx);
                        std::fprintf(stderr, "[req] prefill prompt=%zu (cached=%d[%s], new=%zu, tools=%zu, stream=%d, api=%s)...\n",
                                     prompt_ids.size(), start_idx, restore_src, new_pf_toks, tools_json.size(),
                                     stream ? 1 : 0, is_anthropic ? "anthropic" : (is_chat ? "openai" : "completions"));
                        std::fflush(stderr);
                    }
                    for (const auto& cut : merged_cuts) {
                        if (prefill_aborted) break;
                        if (check_prefill_cancel()) {
                            salvage_prefill_prefix(cur_pos);
                            prefill_aborted = true;
                            break;
                        }
                        StepStats seg_stats{};
                        const size_t seg_imgs = count_images_in_span(prompt_ids, req_image_hashes, img_tok, cur_pos, cut.pos);
                        run_prefill_segment(st.model, prompt_ids.data() + cur_pos, cut.pos - cur_pos,
                                            new_images, img_cursor, seg_imgs, nullptr, &seg_stats);
                        pf_stats.gpu_ms += seg_stats.gpu_ms;
                        if (st.model.was_prefill_cancelled()) {
                            salvage_prefill_prefix(st.model.position());
                            prefill_aborted = true;
                            break;
                        }
                        img_cursor += seg_imgs;
                        cur_pos = cut.pos;

                        std::vector<int> seg_toks(prompt_ids.begin(), prompt_ids.begin() + cur_pos);
                        const size_t n_hashes = std::min(req_image_hashes.size(), reused_images + img_cursor);
                        std::vector<uint64_t> seg_hashes(req_image_hashes.begin(), req_image_hashes.begin() + n_hashes);
                        bool cut_ram_saved = st.model.save_ram_snapshot(seg_toks, seg_hashes, cut.pin_priority);
                        bool cut_disk_saved = false;
                        if (cut.save_disk) {
                            cut_disk_saved = st.disk_cache.save(st.model, seg_toks, seg_hashes,
                                                                /*min_advance_tokens=*/512, /*skip_if_busy=*/true);
                        }
                        if (cut.explicit_cache_control && (cut_ram_saved || cut_disk_saved)) {
                            max_cache_created_pos = std::max(max_cache_created_pos, cur_pos);
                        }
                    }

                    if (!prefill_aborted && check_prefill_cancel()) {
                        salvage_prefill_prefix(cur_pos);
                        prefill_aborted = true;
                    }

                    bool saved_n_minus_1 = false;
                    if (!prefill_aborted) {
                        const int tail_len = static_cast<int>(prompt_ids.size()) - cur_pos;
                        const bool last_tok_is_img = (img_tok >= 0 && !prompt_ids.empty() && prompt_ids.back() == img_tok);
                        const size_t rem_imgs = (img_cursor < new_images.size()) ? (new_images.size() - img_cursor) : 0;
                        // Keep existing peer, tool, image, chat and short-turn handling. The optional
                        // edit slot is only useful for a long document in a single user message.
                        const bool document_mode = night_enabled("LUNAMICA_DOCUMENT_TAIL") &&
                            mi::allow_document_tail(max_tokens) && night_yield && !turn.guest && !history_cut && !st.disk_cache.enabled() &&
                            api_mode == ApiMode::OPENAI_CHAT && !thinking_enabled && sc.temperature == 0 &&
                            st.model.info().arch == "qwen4" && !st.model.has_mtp() && !st.model.has_dflash() &&
                            merged_cuts.empty() && !shared_cut && !span_cut && !yield_prefix &&
                            req_image_hashes.empty() && cache_breakpoints.empty() && tools_json.empty() &&
                            tool_breakpoint_indices.empty() &&
                            (msgs.size() == 1 || (msgs.size() == 2 && msgs.front().role == "system")) &&
                            msgs.back().role == "user" && msgs.back().tool_calls.empty();
                        // After a new question has been answered, retain N-1 for its own exact
                        // replay too. Otherwise a short tail reverts to the document checkpoint.
                        const bool keep_replay = document_mode && pr.from_document && cur_pos == start_idx &&
                            tail_len >= 2 && tail_len < 256;
                        if (!st.gemma4 && !join_guest && (tail_len >= 256 || keep_replay) &&
                            prompt_ids.size() >= 256 && !last_tok_is_img) {
                            // Split a long tail into [cur_pos, N-1) and the final token, and snapshot the state
                            // at N-1. restore_best_ram_snapshot() and disk_cache.try_restore() need a state
                            // shorter than the prompt, so a replay of the same prompt restores N-1 tokens and
                            // prefills one.
                            StepStats tail_stats{};
                            int branch = 0;
                            const bool can_yield = (night_yield || tool_role == 1) &&
                                !turn.guest && tail_len >= 4096 &&
                                st.model.info().arch == "qwen4" && !st.disk_cache.enabled();
                            const bool both = use_late && can_yield && night_enabled("MM_NIGHT_BOTH");
                            // The fast two-span search assumes a single native segment.
                            const bool fast = both && !span_cut && night_enabled("MM_NIGHT_FAST");
                            const bool waiting = fast && st.urgent_requests.load(std::memory_order_acquire) > 0;
                            const auto fast_begin = fast ? SteadyClock::now() : SteadyClock::time_point{};
                            const auto age_ms = fast ? std::chrono::duration_cast<std::chrono::milliseconds>(
                                fast_begin - st.night_batch_at).count() : 0;
                            const bool recent = fast && night_recent_batch(st.night_batch_size, int(prompt_ids.size()), age_ms);
#ifdef LUNAMICA_RUST
                            // Keep the historical "recent" field for telemetry. Rust selects the actual span.
                            if (fast)
                                tail_stats.night_first_rows = luna_first_v1(
                                    waiting, st.night_batch_size, int(prompt_ids.size()), age_ms,
                                    night_first_size(std::getenv("MM_NIGHT_FAST_ROWS")));
#else
                            if (waiting || recent)
                                tail_stats.night_first_rows = night_first_size(std::getenv("MM_NIGHT_FAST_ROWS"));
#endif
                            const bool second = fast && night_enabled("MM_NIGHT_SECOND");
                            const int document_chunk = document_mode && can_yield && use_late && !fast
                                ? st.model.document_chunk_size() : 0;
                            const bool document = document_chunk > 0;
                            bool document_branch = false;
                            bool wave_branch = false;
                            // Same lock order as night_late_cut. Read counts and
                            // borrowed token spans only while prefix_mtx is held.
                            const auto wave_admitted = [&]() {
                                if (!wave_lookup) return false;
                                std::lock_guard<std::mutex> lk(st.prefix_mtx);
                                const int waiting_requests=st.urgent_requests.load(std::memory_order_acquire);
                                return mi::distinct_document_wave(prompt_ids,st.prefix_pending,waiting_requests,
                                    st.document_waiters,st.night_short_waiting.load(std::memory_order_acquire)>0,
                                    st.model.info().max_seq_len) &&
                                    st.urgent_requests.load(std::memory_order_acquire)==waiting_requests &&
                                    !st.night_short_waiting.load(std::memory_order_acquire);
                            };
                            int parked_branch = 0;
                            bool bad_second = false;
                            bool first_observed = false;
                            bool yield_now = false;
                            if (use_late || can_yield) {
                                // Ask the model to commit a partial prefix through its
                                // existing cancellation path, never take a live snapshot
                                // in the callback. Waiter pointers remain under prefix_mtx.
                                st.model.set_prefill_cancel_check([&]() {
                                    if (check_prefill_cancel()) return true;
                                    const int pos = st.model.position();
                                    // A first span of 2048 in an 8286-token tail leaves 6238.
                                    // The next native triple could otherwise pass the shared branch.
                                    const bool first_fast = tail_stats.night_used_rows > 0 &&
                                        pos - cur_pos == tail_stats.night_used_rows;
                                    const int window = first_fast && tail_len - 1 <= 9216 ? 9216 : 6144;
                                    const bool second_check = parked_branch != 0;
                                    if (second_check) {
                                        if (pos - cur_pos != 6144 || pos >= parked_branch) {
                                            bad_second = true;
                                            return true;
                                        }
                                        branch = parked_branch;
                                        parked_branch = 0;
                                    } else if (use_late && pos >= span_cut) {
                                        branch = night_late_cut(st, prompt_ids, pos, window);
                                    }
                                    yield_now = (!branch || both) && can_yield && pos > cur_pos &&
                                        scheduled_end - pos >= 512 &&
                                        st.night_short_waiting.load(std::memory_order_relaxed) > 0;
                                    if (late_history && !branch && !yield_now && !parked_branch &&
                                        !bad_second && pos > cur_pos && pos < int(history_cut) &&
                                        int(history_cut) - pos <= window &&
                                        !st.urgent_requests.load(std::memory_order_acquire)) {
                                        branch = static_cast<int>(history_cut);
                                    }
                                    if (document && !branch && !yield_now && !parked_branch && !bad_second) {
                                        const bool peer = st.urgent_requests.load(std::memory_order_acquire)>0;
                                        const bool short_wait = st.night_short_waiting.load(std::memory_order_acquire)>0;
                                        branch = mi::document_checkpoint(cur_pos, pos, int(prompt_ids.size()),
                                            peer || short_wait, document_chunk);
                                        if (peer && !short_wait && wave_lookup) {
                                            const int candidate=mi::document_checkpoint(cur_pos, pos, int(prompt_ids.size()),
                                                                                       false, document_chunk);
                                            if (candidate && wave_admitted()) {
                                                branch = candidate;
                                                wave_branch = true;
                                                if (night_enabled("MM_NIGHT_TRACE"))
                                                    std::fprintf(stderr, "[document-wave] at=%d cut=%d total=%zu\n",
                                                                 pos, branch, prompt_ids.size());
                                            }
                                        }
                                        document_branch = branch != 0;
                                    }
                                    if (fast && !first_observed) {
                                        first_observed = true;
                                        if (night_enabled("MM_NIGHT_TRACE")) {
                                            const double ms = std::chrono::duration<double, std::milli>(
                                                SteadyClock::now() - fast_begin).count();
                                            std::fprintf(stderr,
                                                "[night-fast] {\"prompt\":%zu,\"base\":%d,\"waiting\":%d,\"recent\":%d,"
                                                "\"asked\":%d,\"used\":%d,\"span\":%d,\"checkpoint\":%d,"
                                                "\"yield\":%d,\"branch\":%d,\"ms\":%.3f}\n",
                                                prompt_ids.size(), cur_pos, int(waiting), int(recent),
                                                tail_stats.night_first_rows, tail_stats.night_used_rows,
                                                pos - cur_pos, pos, int(yield_now), branch, ms);
                                        }
                                    }
                                    if (second && first_fast && !yield_now && branch > pos) {
                                        tail_stats.night_second_rows = night_second_span(
                                            pos - cur_pos, tail_len - 1, branch - cur_pos);
                                        if (tail_stats.night_second_rows > 0) {
                                            // Hold only an integer. A genuine cancellation before
                                            // the second check cannot enter finish_branch.
                                            parked_branch = branch;
                                            branch = 0;
                                            return false;
                                        }
                                    }
                                    if (second_check && night_enabled("MM_NIGHT_TRACE")) {
                                        const double ms = std::chrono::duration<double, std::milli>(
                                            SteadyClock::now() - fast_begin).count();
                                        std::fprintf(stderr, "[night-second] {\"prompt\":%zu,\"base\":%d,"
                                            "\"first\":%d,\"span\":%d,\"checkpoint\":%d,\"branch\":%d,"
                                            "\"yield\":%d,\"ms\":%.3f}\n",
                                            prompt_ids.size(), cur_pos, tail_stats.night_used_rows,
                                            pos - cur_pos - tail_stats.night_used_rows, pos, branch, int(yield_now), ms);
                                    }
                                    return branch != 0 || yield_now;
                                });
                            }
                            // Share the normal callback, admission counters and restore path
                            // across both sides of a long system cut. Never save inside a
                            // model callback. Refill after eviction may cross this cut again.
                            auto run_span = [&](int from, int to, StepStats& stats, size_t offset, size_t images) {
                                auto forward = [&](int a, int b) {
                                    run_prefill_segment(st.model, prompt_ids.data() + a, b - a,
                                                        new_images, offset, images, nullptr, &stats);
                                    if (st.model.was_prefill_cancelled()) return false;
                                    if (span_cut && st.model.position() != b)
                                        throw std::runtime_error("night: incomplete system span");
                                    return true;
                                };
                                auto pin = [&](int cut) {
                                    if (check_prefill_cancel()) {
                                        salvage_prefill_prefix(cut);
                                        prefill_aborted = true;
                                        return false;
                                    }
                                    std::vector<int> prefix(prompt_ids.begin(), prompt_ids.begin() + cut);
                                    const bool pinned = st.model.save_ram_snapshot(prefix, req_image_hashes, 2);
                                    if (cut != span_cut) late_saved = pinned;
                                    if (night_enabled("MM_NIGHT_TRACE"))
                                        std::fprintf(stderr, "[tool-span] cut=%d prompt=%zu saved=%d shared=%d\n",
                                                     cut, prompt_ids.size(), int(pinned), int(cut != span_cut));
                                    if (check_prefill_cancel()) {
                                        salvage_prefill_prefix(cut);
                                        prefill_aborted = true;
                                        return false;
                                    }
                                    if (cut < to) {
                                        pf_stats.gpu_ms += stats.gpu_ms;
                                        stats = StepStats{};
                                    }
                                    return true;
                                };
                                // A queued peer may have arrived during a short turn
                                // before we reached the system cut. Take only its
                                // matched token count, never a pointer to the peer.
                                auto segment = [&](int a, int b) {
                                    if (span_cut && a == span_cut && both && !branch && !late_saved) {
                                        const int peer = night_shared_cut(st, prompt_ids, a, false);
                                        if (peer > a && peer < b)
                                            return advance_cut(a, b, peer, forward, pin);
                                    }
                                    return forward(a, b);
                                };
                                return advance_cut(from, to, span_cut, segment, pin);
                            };
                            run_span(cur_pos, scheduled_end, tail_stats, img_cursor, rem_imgs);
                            pf_stats.gpu_ms += tail_stats.gpu_ms;
                            if (use_late || can_yield) st.model.set_prefill_cancel_check(check_prefill_cancel);
                            if (bad_second || (parked_branch && !st.model.was_prefill_cancelled()))
                                throw std::runtime_error("night: missing second checkpoint");
                            auto finish_branch = [&](int checkpoint, int resume) {
                                const int end = int(prompt_ids.size()) - 1;
                                if (checkpoint <= cur_pos || checkpoint >= branch || branch >= end ||
                                    resume < 0 || resume > checkpoint || st.model.position() != resume)
                                    throw std::runtime_error("night: invalid partial prefill boundary");
                                auto advance = [&](int from, int to) {
                                    StepStats step{};
                                    if (const auto* mode = std::getenv("LUNAMICA_ANE_CONTINUATION")) {
                                        const bool eligible = (document_branch || (late_history &&
                                            branch == static_cast<int>(history_cut))) && !cur_pos && !span_cut &&
                                            !fast && !turn.guest && !thinking_enabled && sc.temperature == 0 &&
                                            api_mode == ApiMode::OPENAI_CHAT && !st.disk_cache.enabled() &&
                                            merged_cuts.empty() && !shared_cut && !yield_prefix &&
                                            req_image_hashes.empty() && cache_breakpoints.empty() && tools_json.empty() &&
                                            tool_breakpoint_indices.empty() &&
                                            (!st.urgent_requests.load(std::memory_order_acquire) ||
                                                (wave_branch && wave_admitted())) &&
                                            !st.night_short_waiting.load(std::memory_order_acquire);
                                        step.ane_tail_parts = mi::ane_continuation(mode, from, to, checkpoint,
                                                                                  branch, max_tokens, eligible);
                                    }
                                    run_span(from, to, step, 0, 0);
                                    pf_stats.gpu_ms += step.gpu_ms;
                                    if (!prefill_aborted && !st.model.was_prefill_cancelled() && st.model.position() != to)
                                        throw std::runtime_error("night: incomplete resumed prefill");
                                };
                                advance(resume, branch);
                                if (prefill_aborted) return;
                                if (!st.model.was_prefill_cancelled() && !check_prefill_cancel()) {
                                    if (document_branch) {
                                        bool stored = false;
                                        try {
                                            if (!wave_branch || wave_admitted()) {
                                                std::vector<int> prefix(prompt_ids.begin(), prompt_ids.begin() + branch);
                                                stored = st.model.save_edit_snapshot(prefix, true);
                                            }
                                        } catch (const std::bad_alloc&) {
                                            // A discretionary copy must never prevent the original reply.
                                        }
                                        if (night_enabled("MM_NIGHT_TRACE"))
                                            std::fprintf(stderr, "[document-tail] prefix=%d prompt=%zu saved=%d\n",
                                                         branch, prompt_ids.size(), int(stored));
                                    } else {
                                        std::vector<int> prefix(prompt_ids.begin(), prompt_ids.begin() + branch);
                                        late_saved = st.model.save_ram_snapshot(prefix, req_image_hashes, 2);
                                    }
                                    if (fast && late_saved) {
                                        st.night_batch_at = SteadyClock::now();
                                        st.night_batch_size = int(prompt_ids.size());
                                    }
                                    if (!document_branch && night_enabled("MM_NIGHT_TRACE"))
                                        std::fprintf(stderr, "[night] progress=%d branch=%d tokens=%zu saved=%d\n",
                                                     checkpoint, branch, prompt_ids.size(), int(late_saved));
                                    advance(branch, end);
                                } else if (!st.model.was_prefill_cancelled()) {
                                    // A client/shutdown cancellation after advancing cannot
                                    // fall through and generate from a partial prompt.
                                    salvage_prefill_prefix(st.model.position());
                                    prefill_aborted = true;
                                }
                            };
                            const bool first_yield = yield_now;
                            int yield_round = 0;
                            const bool late8 = first_yield && night_enabled("LUNAMICA_REPEAT_YIELD") &&
                                night_enabled("LUNAMICA_LATE_SHORT8");
                            const bool renew = late8 && night_enabled("LUNAMICA_PROGRESS_YIELD");
                            // A mixed queue keeps the existing allowance. Freeze the
                            // priority count here and recheck the mixture at each loan.
                            const bool sample_queue = renew && night_enabled("LUNAMICA_BURST");
                            const bool early_credit = night_enabled("LUNAMICA_EARLY_CREDIT");
                            struct QueueSample { int waiting, priority; uint64_t through, last; };
                            const auto observe = [&](uint64_t last) {
                                const int n = st.night_short_waiting.load(std::memory_order_acquire);
                                const int p = n > 8 ? st.night_priority_waiting.load(std::memory_order_acquire) : 0;
                                const bool safe = last && p > 8 && p < n &&
                                    st.night_timed_waiting.load(std::memory_order_acquire) == p;
                                return QueueSample{n, p, safe ? last : 0, last};
                            };
                            if (sample_queue) NightShortWait::prune(st);
                            const auto queue = !sample_queue ? QueueSample{} :
                                (early_credit || night_enabled("LUNAMICA_TIMED_TEXT"))
                                    ? st.night_timed_order.sample(observe) : observe(0);
                            const int waiting_now = queue.waiting;
                            const int first_priority = queue.priority;
                            const int initial = waiting_now > 8 && first_priority == waiting_now ? waiting_now : 0;
                            const bool progress = renew && (tail_len > 65536 + 512 || initial > 8);
                            const int backlog = progress && !initial && waiting_now > 8 &&
                                night_enabled("LUNAMICA_LONG_QUEUE") ? waiting_now : 0;
                            const uint64_t through = backlog ? queue.through : 0;
                            ProgressWindow window{cur_pos, scheduled_end, initial, backlog,
                                                        first_priority, through,
                                                        backlog && early_credit ? queue.last : 0,
                                                        night_enabled("LUNAMICA_LAST_LOAN")};
                            if (progress && sample_queue && early_credit && !backlog && !initial &&
                                waiting_now > 0 && waiting_now <= 8 &&
                                night_enabled("LUNAMICA_PRUNE_CANCELLED") &&
                                night_enabled("LUNAMICA_OLDEST_GUEST") &&
                                night_enabled("LUNAMICA_ADVANCE_TURNS"))
                                window.advance_mode = night_enabled("LUNAMICA_SPLIT_TENTH") ? 2 : 1;
                            if (initial > 8 && night_enabled("MM_NIGHT_TRACE"))
                                std::fprintf(stderr, "[burst] initial=%d base=%d end=%d\n",
                                             initial, cur_pos, scheduled_end);
                            // Reuse only slack at an already scheduled handoff. Do not
                            // extend progress or burst credit or rearm for spare starts.
                            const bool spare = !progress && waiting_now > 8 &&
                                night_enabled("LUNAMICA_MIXED_SPARE");
                            int attempts = 0;
                            int64_t pause_us = 0;
                            // The old short-only allowance remains unchanged until
                            // an interactive waiter is present at an invitation.
                            bool mixed_batch = false;
                            const auto allowance = [&](int pos, int64_t total_us) -> int64_t {
                                if (progress) return window.grant(pos, attempts, total_us, mixed_batch);
                                if (mixed_batch) return mixed_loan_us(attempts, total_us);
                                return admit8(attempts, total_us) ? 2000000 : 0;
                            };
                            uint64_t round_cutoff = 0;
                            int last_sweep = cur_pos;
                            int last_checkpoint = cur_pos;
                            while (yield_now && st.model.was_prefill_cancelled() && !check_prefill_cancel()) {
                                yield_now = false;
                                ++yield_round;
                                // Qwen4 has now committed the completed chunks, truncated
                                // page tables, and clamped the DFlash ring. No live logits.
                                const int checkpoint = st.model.position();
                                const int end = scheduled_end;
                                if (checkpoint <= last_checkpoint || checkpoint >= end || !req_image_hashes.empty())
                                    throw std::runtime_error("night: invalid yield boundary");
                                last_checkpoint = checkpoint;
                                st.state_tokens.assign(prompt_ids.begin(), prompt_ids.begin() + checkpoint);
                                st.state_image_hashes.clear();
                                st.cached_position.store(checkpoint, std::memory_order_relaxed);
                                auto before = SteadyClock::now();
                                uint64_t yield_tag = 0;
                                const bool temporary = night_enabled("LUNAMICA_TRANSIENT_YIELD") &&
                                    (backlog || (window.advance_mode && window.release_small_save(
                                        night_enabled("LUNAMICA_SMALL_YIELD_SAVE"), tool_role))) &&
                                    st.model.info().arch == "qwen4" && st.state_image_hashes.empty();
                                const bool saved = temporary
                                    ? st.model.save_yield_snapshot(st.state_tokens, yield_tag)
                                    : st.model.save_ram_snapshot(st.state_tokens, st.state_image_hashes, 2);
                                const bool trace = night_enabled("MM_NIGHT_TRACE");
                                int resume = checkpoint;
                                bool handed = false;
                                bool opened = false;
                                const char* source = "retained";
                                if (saved) {
                                    // Always leave the checkpoint pinned until the lock has
                                    // returned and the host has restored or cancelled.
                                    ScopedYieldSnapshot retire(st.model, yield_tag);
                                    if (trace && temporary)
                                        std::fprintf(stderr, "[yield-snapshot] pos=%d id=%llu\n", checkpoint,
                                                     static_cast<unsigned long long>(yield_tag));
                                    st.model.set_prefill_cancel_check({});
                                    st.model.set_max_spec_tokens(0);
                                    model_dirty = false;
                                    ScopedPrefillHeartbeat heartbeat(sse_writer,
                                        stream && headers_sent && night_enabled("LUNAMICA_YIELD_PING"));
                                    // Count actual invitations, including any timed-out one.
                                    // Time spent on long-request prefill is never charged.
                                    int drain_left = 0;
                                    const auto handoff = [&] {
                                        // A peer may leave during a guest's decode. Recheck
                                        // before charging the next attempt, without changing
                                        // the original ticket cutoff or time allowance.
                                        if (sample_queue && night_enabled("LUNAMICA_PRUNE_CANCELLED")) {
                                            NightShortWait::prune(st);
                                            if (!st.night_short_waiting.load(std::memory_order_acquire)) return false;
                                        }
                                        int64_t loan_us = 2000000;
                                        int spare_left = 0;
                                        uint64_t advance_cutoff = 0;
                                        SteadyClock::time_point priced_at{};
                                        if (late8) {
                                            priced_at = SteadyClock::now();
                                            const auto elapsed = std::chrono::duration_cast<std::chrono::microseconds>(
                                                priced_at - before).count();
                                            if (st.night_short_waiting.load(std::memory_order_acquire) >
                                                st.night_priority_waiting.load(std::memory_order_relaxed))
                                                mixed_batch = true;
                                            loan_us = allowance(checkpoint, pause_us + elapsed);
                                            if (!loan_us && round_cutoff) {
                                                loan_us = window.advance(checkpoint, attempts,
                                                                         pause_us + elapsed, mixed_batch);
                                                if (loan_us) advance_cutoff = round_cutoff;
                                            }
                                            if (loan_us && backlog &&
                                                !window.ordinary(checkpoint, attempts, pause_us + elapsed, mixed_batch)) {
                                                // Reuse the interactive-only gate and its live queue check.
                                                spare_left = backlog - attempts;
                                            }
                                            if (!loan_us && spare && mixed_batch && yield_round == 2 && !drain_left) {
                                                loan_us = spare_loan_us(waiting_now, checkpoint - cur_pos,
                                                                        attempts, pause_us + elapsed);
                                                if (loan_us) spare_left = waiting_now - attempts;
                                            }
                                            if (!loan_us) return false;
                                            ++attempts;
                                        }
                                        bool offered = false;
                                        const bool done = night_handoff(st, infer_lk, loan_us, priced_at,
                                            std::exchange(drain_left, 0), spare_left, window, sample_queue,
                                            advance_cutoff, offered);
                                        opened |= offered;
                                        if (advance_cutoff && trace)
                                            std::fprintf(stderr, "[advance] cut=%d turn=%d us=%lld cutoff=%llu offered=%d done=%d\n",
                                                checkpoint, attempts, (long long)loan_us, (unsigned long long)advance_cutoff,
                                                int(offered), int(done));
                                        if ((advance_cutoff || (backlog && spare_left)) && !offered) --attempts;
                                        return done;
                                    };
                                    if (night_enabled("LUNAMICA_SHORT3")) {
                                        const int waiting = st.night_short_waiting.load(std::memory_order_relaxed);
                                        const auto start = SteadyClock::now();
                                        const bool extend = night_enabled("LUNAMICA_EXTRA_SHORT");
                                        const int prior = attempts;
                                        const bool finish_mixed = late8 && !progress && yield_round == 2 &&
                                            night_enabled("LUNAMICA_MIXED_DRAIN");
                                        // Drain stays within eight starts. All starts, including spare
                                        // turns in larger queues, share the same cumulative time budget.
                                        const auto tail = [&](int served, int64_t ms) {
                                            if (!finish_mixed || !mixed_batch ||
                                                !drain(1, yield_round, prior, waiting, served, ms))
                                                return false;
                                            const int queued = st.night_short_waiting.load(std::memory_order_acquire);
                                            const int priority = st.night_priority_waiting.load(std::memory_order_acquire);
                                            if (!drain_ready(waiting - served, queued, priority)) return false;
                                            drain_left = waiting - served;
                                            return true;
                                        };
                                        const int served = extend
                                            ? bounded_handoffs(waiting, prefill_aborted, check_prefill_cancel,
                                                handoff, [&] {
                                                    return std::chrono::duration_cast<std::chrono::milliseconds>(
                                                        SteadyClock::now() - start).count();
                                                }, tail)
                                            : short3_handoffs(waiting, prefill_aborted, check_prefill_cancel, handoff);
                                        handed = served > 0;
                                        if (trace) std::fprintf(stderr,
                                            "[night-short3] waiting=%d served=%d\n", waiting, served);
                                    } else if (late8) {
                                        // Like SHORT3, recheck the connection after saving the snapshot.
                                        handed = short3_handoffs(1, prefill_aborted, check_prefill_cancel, handoff) > 0;
                                    } else {
                                        handed = handoff();
                                    }
                                    // A guest may have retired the model while we yielded.
                                    if (defer_reload_if_required()) return true;
                                    // Never salvage from another request's live state.
                                    if (prefill_aborted || check_prefill_cancel()) {
                                        prefill_aborted = true;
                                    } else {
                                        // Cap the exact-token probe at checkpoint+1 so the next
                                        // forward always has work. Prefer RAM over shorter live.
                                        std::vector<int> probe(prompt_ids.begin(), prompt_ids.begin() + checkpoint + 1);
                                        auto restored = restore_prefix_state(st, probe, req_image_hashes,
                                            false, model_dirty, size_t(checkpoint));
                                        resume = restored.start_idx;
                                        source = restored.src;
                                        if (resume < 0 || resume > checkpoint || st.model.position() != resume ||
                                            st.state_tokens.size() != size_t(resume) || !st.state_image_hashes.empty() ||
                                            !std::equal(st.state_tokens.begin(), st.state_tokens.end(), prompt_ids.begin()))
                                            throw std::runtime_error("night: yield restore mismatch");
                                        st.model.set_prefill_cancel_check(check_prefill_cancel);
                                    }
                                }
                                if (late8) {
                                    pause_us += std::chrono::duration_cast<std::chrono::microseconds>(
                                        SteadyClock::now() - before).count();
                                    if (trace) std::fprintf(stderr, "[late8] round=%d attempts=%d pause_us=%lld\n",
                                        yield_round, attempts, static_cast<long long>(pause_us));
                                }
                                if (trace) {
                                    const double ms = std::chrono::duration<double, std::milli>(SteadyClock::now()-before).count();
                                    std::fprintf(stderr, "[night-yield] {\"prompt\":%zu,\"checkpoint\":%d,\"saved\":%d,"
                                        "\"handed\":%d,\"aborted\":%d,\"resume\":%d,\"source\":\"%s\",\"ms\":%.3f}\n",
                                        prompt_ids.size(), checkpoint, int(saved), int(handed), int(prefill_aborted),
                                        prefill_aborted ? -1 : resume, prefill_aborted ? "aborted" : source, ms);
                                }
                                if (!prefill_aborted && both && checkpoint >= span_cut) {
                                    // A peer can be queued before the last 6144 tokens or
                                    // while our guest runs. Recheck once, under prefix_mtx.
                                    // A preselected cut remains valid even if its peer left.
                                    if (!branch) {
                                        const int cut = night_shared_cut(st, prompt_ids, checkpoint, false);
                                        if (cut > checkpoint && cut < end) branch = cut;
                                    }
                                    if (trace) std::fprintf(stderr,
                                        "[night-both] checkpoint=%d resume=%d branch=%d\n",
                                        checkpoint, resume, branch);
                                }
                                if (!prefill_aborted && branch) {
                                    // The guest has relinquished the lock and our own state
                                    // has been validated. Do not rely on the guest's flag.
                                    if (check_prefill_cancel()) {
                                        salvage_prefill_prefix(resume);
                                        prefill_aborted = true;
                                    } else {
                                        finish_branch(checkpoint, resume);
                                    }
                                } else if (!prefill_aborted) {
                                    // Recompute any missing prefix if the snapshot was evicted.
                                    // Only re-arm after an exact restore. Never hand off from a
                                    // callback: request cancellation at a committed model boundary,
                                    // then re-enter the same save, lock and restore path above.
                                    // If credit is exhausted now it may return at a later
                                    // position. Look ahead only to arm the callback. Admission
                                    // always uses actual work, including after snapshot capture.
                                    // Saving may exhaust an ordinary grant and switch the same
                                    // probe to a bonus grant. Count actual offers, not the prediction.
                                    const bool skipped = window.retry(checkpoint, resume, saved && mixed_batch,
                                                                      opened, attempts);
                                    if (skipped) {
                                        --yield_round; // no permit was issued at this checkpoint
                                        // If a small queue changed while saving, use only
                                        // ordinary earned progress for the rest of this host.
                                        window.advance_mode = 0;
                                    }
                                    const bool again = (handed || skipped) && resume == checkpoint &&
                                        (progress ? window.recheck(yield_round, attempts, pause_us, mixed_batch,
                                                                  checkpoint, end - 512, std::max(1, backlog - attempts))
                                         : late8 ? (yield_round < 8 && allowance(checkpoint, pause_us) > 0)
                                                 : (yield_round < 3 && night_enabled("LUNAMICA_REPEAT_YIELD")));
                                    if (again) {
                                        st.model.set_prefill_cancel_check([&, checkpoint, end, yield_round, late8]() {
                                            if (check_prefill_cancel()) return true;
                                            const int queued = st.night_short_waiting.load(std::memory_order_relaxed);
                                            if (window.advance_mode && queued > 0) {
                                                // Decide and freeze the upper ticket under the same
                                                // gate, before yielding or saving a snapshot.
                                                const int pos = st.model.position();
                                                if (window.sweep_due(std::max(checkpoint, last_sweep), pos, attempts,
                                                        pause_us, mixed_batch, queued,
                                                        st.night_priority_waiting.load(std::memory_order_acquire))) {
                                                    NightShortWait::prune(st);
                                                    last_sweep = pos;
                                                }
                                                yield_now = st.night_timed_order.sample([&](uint64_t last) {
                                                    if (!window.recheck(yield_round, attempts, pause_us, mixed_batch,
                                                        checkpoint, pos, st.night_short_waiting.load(std::memory_order_acquire),
                                                        st.night_priority_waiting.load(std::memory_order_acquire)))
                                                        return false;
                                                    round_cutoff = last;
                                                    return true;
                                                });
                                                return yield_now;
                                            }
                                            yield_now = progress
                                                ? window.recheck(yield_round, attempts, pause_us, mixed_batch,
                                                                 checkpoint, st.model.position(), queued,
                                                                 backlog ? st.night_priority_waiting.load(
                                                                     std::memory_order_acquire) : 0,
                                                                 through ? st.night_timed_waiting.load(
                                                                     std::memory_order_acquire) : 0)
                                                : mi::server_detail::recheck_short(
                                                    yield_round, checkpoint, st.model.position(), end, queued, late8);
                                            return yield_now;
                                        });
                                    }
                                    StepStats step{};
                                    try {
                                        run_span(resume, end, step, 0, 0);
                                    } catch (...) {
                                        if (again) st.model.set_prefill_cancel_check({});
                                        throw;
                                    }
                                    if (again) st.model.set_prefill_cancel_check(check_prefill_cancel);
                                    pf_stats.gpu_ms += step.gpu_ms;
                                    if (!prefill_aborted && !st.model.was_prefill_cancelled() && st.model.position() != end)
                                        throw std::runtime_error("night: incomplete yield resumption");
                                }
                            }
                            if (!first_yield && branch && st.model.was_prefill_cancelled() && !check_prefill_cancel()) {
                                const int checkpoint = st.model.position();
                                // Only at a committed, callback-selected chat boundary. No extra
                                // interruption, no disk or multimodal state, no borrowed slots.
                                if (late_history && night_enabled("LUNAMICA_EDIT_PREFIX") &&
                                    merged_cuts.empty() && !shared_cut && !span_cut && !yield_prefix &&
                                    req_image_hashes.empty() && cache_breakpoints.empty() &&
                                    mi::edit_checkpoint(cur_pos, checkpoint, branch, history_cut, prompt_ids.size(),
                                        st.urgent_requests.load(std::memory_order_acquire) > 0 ||
                                        st.night_short_waiting.load(std::memory_order_acquire) > 0)) {
                                    std::vector<int> edit;
                                    try {
                                        edit.assign(prompt_ids.begin(), prompt_ids.begin() + checkpoint);
                                    } catch (const std::bad_alloc&) {
                                        edit.clear();  // a spare checkpoint is never required to finish prefill
                                    }
                                    const bool kept = !edit.empty() && st.model.save_edit_snapshot(edit);
                                    if (night_enabled("MM_NIGHT_TRACE"))
                                        std::fprintf(stderr, "[edit-prefix] checkpoint=%d branch=%d saved=%d\n",
                                                     checkpoint, branch, int(kept));
                                }
                                finish_branch(checkpoint, checkpoint);
                            }
                            if (yield_prefix && !prefill_aborted &&
                                (st.model.was_prefill_cancelled() || check_prefill_cancel())) {
                                salvage_prefill_prefix(st.model.position());
                                prefill_aborted = true;
                            }
                            // Keep the original short tail's single forward and N / end-of-turn snapshots.
                            const bool short_suffix = yield_prefix && int(prompt_ids.size()) - scheduled_end < 256;
                            if (yield_prefix && !prefill_aborted) {
                                if (st.model.position() != scheduled_end)
                                    throw std::runtime_error("night: incomplete tool prefix");
                                std::vector<int> prefix(prompt_ids.begin(), prompt_ids.begin() + scheduled_end);
                                const bool system_saved = st.model.save_ram_snapshot(prefix, req_image_hashes, 2);
                                if (night_enabled("MM_NIGHT_TRACE"))
                                    std::fprintf(stderr, "[tool-prefix] cut=%d prompt=%zu saved=%d\n",
                                                 scheduled_end, prompt_ids.size(), int(system_saved));
                                StepStats suffix{};
                                const int end = int(prompt_ids.size()) - (short_suffix ? 0 : 1);
                                logits = run_prefill_segment(st.model, prompt_ids.data() + scheduled_end,
                                    end - scheduled_end, new_images, 0, 0,
                                    short_suffix && fast_argmax ? &argmax_tok : nullptr, &suffix);
                                pf_stats.gpu_ms += suffix.gpu_ms;
                                if (!st.model.was_prefill_cancelled() && st.model.position() != end)
                                    throw std::runtime_error("night: incomplete tool suffix");
                            }
                            if (prefill_aborted) {
                                // Already salvaged above.
                            } else if (st.model.was_prefill_cancelled() || check_prefill_cancel()) {
                                salvage_prefill_prefix(st.model.position());
                                prefill_aborted = true;
                            } else if (!short_suffix) {
                                if (static_cast<int>(prompt_ids.size() - 1) == st.model.position()) {
                                    std::vector<int> pre_toks(prompt_ids.begin(), prompt_ids.end() - 1);
                                    const bool stored = st.model.save_ram_snapshot(pre_toks, req_image_hashes,
                                        night_replay && !shared_cut && !late_saved ? 2 : 1);
                                    if (st.disk_cache.enabled() && tail_len >= st.cfg.min_disk_cache_tokens) {
                                        (void)st.disk_cache.save(st.model, pre_toks, req_image_hashes,
                                                                 /*min_advance_tokens=*/512, /*skip_if_busy=*/true);
                                    }
                                    // A parked guest can veto this ordinary RAM write.
                                    // Keep the N fallback available in the diskless lab.
                                    saved_n_minus_1 = stored || (!keep_replay &&
                                        (!can_yield || !night_enabled("LUNAMICA_HOLD_PARKED")));
                                }
                                StepStats last_stats{};
                                logits = run_prefill_segment(
                                    st.model,
                                    &prompt_ids.back(),
                                    1,
                                    new_images,
                                    new_images.size(), 0,
                                    fast_argmax ? &argmax_tok : nullptr,
                                    &last_stats
                                );
                                pf_stats.gpu_ms += last_stats.gpu_ms;
                                if (st.model.was_prefill_cancelled()) {
                                    salvage_prefill_prefix(st.model.position());
                                    prefill_aborted = true;
                                }
                            }
                        } else {
                            StepStats tail_stats{};
                            logits = run_prefill_segment(
                                st.model,
                                prompt_ids.data() + cur_pos,
                                tail_len,
                                new_images,
                                img_cursor, rem_imgs,
                                fast_argmax ? &argmax_tok : nullptr,
                                &tail_stats
                            );
                            pf_stats.gpu_ms += tail_stats.gpu_ms;
                            if (st.model.was_prefill_cancelled() || (join_guest && check_prefill_cancel())) {
                                salvage_prefill_prefix(st.model.position());
                                prefill_aborted = true;
                            }
                        }
                    }

                    if (!prefill_aborted) {
                        st.model.set_prefill_cancel_check({});
                        st.state_tokens = prompt_ids;
                        st.state_image_hashes = req_image_hashes;
                        st.cached_position.store(st.model.position(), std::memory_order_relaxed);

                        // (c) RAM snapshot after prefill and before generation (pin_priority=1): a follow-up whose
                        // assistant turn tokenizes differently from what was generated can roll back to here.
                        // Skipped when the N-1 snapshot was saved above, to save a slot.
                        bool stored_prompt = false;
                        if (!st.gemma4 && !saved_n_minus_1 && st.state_tokens.size() >= 32 &&
                            static_cast<int>(st.state_tokens.size()) == st.model.position()) {
                            stored_prompt = st.model.save_ram_snapshot(
                                st.state_tokens, st.state_image_hashes, /*pin_priority=*/1);
                        }

                        // Clamp max_tokens to the context left, so decode cannot run past max_seq_len.
                        const int remaining_ctx = std::max(0, st.model.info().max_seq_len - st.model.position());
                        const int eff_max_tokens = std::min(max_tokens, remaining_ctx);

                        // Select exactly once, after any reasoning and before emit,
                        // observe and KV advance. Keep the ordinary sampler's RNG
                        // schedule, including when the model chose this token itself.
                        auto constrain_start = [&](int token, bool in_text) {
                            if (!in_text || tool_open_id < 0) return token;
                            return std::exchange(tool_open_id, -1);
                        };
                        int next_tok = 0;
                        if (eff_max_tokens > 0) {
                            next_tok = constrain_start(fast_argmax ? argmax_tok : sample(logits), !thinking_enabled);
                        }
                        auto t_first = std::chrono::steady_clock::now();
                        double ttft_ms = std::chrono::duration<double, std::milli>(t_first - t_req).count() + restore_ms + vis_ms;

                        const uint64_t rseq = st.req_seq.fetch_add(1, std::memory_order_relaxed) + 1;
                        if (trace_turn) receipt.request = rseq;
                        std::string req_id = (is_anthropic ? "msg_" : "chatcmpl-") +
                                             std::to_string(st.server_epoch) + "_" + std::to_string(rseq);
                        int64_t created = std::chrono::duration_cast<std::chrono::seconds>(
                            std::chrono::system_clock::now().time_since_epoch()).count();

                        conn_ok = true;
                        if (stream && !headers_sent) {
                            std::string sse_hdr =
                                "HTTP/1.1 200 OK\r\n"
                                "Content-Type: text/event-stream\r\n"
                                "Cache-Control: no-cache\r\n";
                            sse_hdr += cors_header_lines(cors);
                            sse_hdr += "Connection: close\r\n\r\n";
                            sse_writer.start(fd);
                            if (!sse_writer.enqueue(std::move(sse_hdr))) {
                                conn_ok = false;
                            } else {
                                headers_sent = true;
                                last_sse_send = SteadyClock::now();
                            }
                        }

                        // Unified output state machine: reasoning, content, tool calls, UTF-8 holdback, and stop sequences.
                        const bool is_inkling = (st.model.info().arch == "inkling2");
                        const bool parse_chat_tags = is_chat && !is_inkling && !st.gemma4;
                        mi::text::OutputFsmConfig fsm_cfg{};
                        fsm_cfg.start_in_reasoning = is_chat && thinking_enabled;
                        fsm_cfg.parse_think_tags = parse_chat_tags;
                        fsm_cfg.parse_think_open = false; // Chat template opens <think>; literal <think> in content stays text.
                        fsm_cfg.parse_tool_calls = parse_chat_tags && allow_tool_parsing;
                        fsm_cfg.strip_post_think_newlines = parse_chat_tags;
                        fsm_cfg.validate_utf8 = true;
                        fsm_cfg.stop_sequences = stop_seqs;
                        mi::text::OutputFsm fsm(std::move(fsm_cfg));
                        std::vector<mi::text::OutputEvent> fsm_events;
                        fsm_events.reserve(8);
                        std::string tool_buf;
                        bool malformed_block = false;
                        std::string full_reasoning;
                        std::string full_content;
                        std::vector<ToolCall> emitted_tools;
                        std::vector<AnthOutBlock> anth_blocks;
                        bool hit_stop = false;
                        std::string matched_stop_seq;
                        std::string finish_reason = "length";

                        // Anthropic SSE state: the open block and the next content_block index
                        AnthBlock anth_open = AnthBlock::NONE;
                        int anth_block_idx = 0;

                        // SSE output buffer. With defer_sse_flush set, the frames of one speculative batch are sent
                        // together. Text and thinking deltas are formatted into it without a Json::Object.
                        std::string sse_buf;
                        if (stream) sse_buf.reserve(4096);
                        bool defer_sse_flush = false;

                        std::string oai_prefix;
                        std::string oai_suffix;
                        if (stream && !is_anthropic) {
                            oai_prefix.reserve(64);
                            oai_prefix += "data: {\"choices\":[{\"";
                            oai_prefix += is_chat ? "delta\":" : "text\":";
                            oai_suffix.reserve(192);
                            oai_suffix += ",\"finish_reason\":null,\"index\":0}],\"created\":";
                            oai_suffix += std::to_string(created);
                            oai_suffix += ",\"id\":";
                            Json::escape_string_into(oai_suffix, req_id);
                            oai_suffix += ",\"model\":";
                            Json::escape_string_into(oai_suffix, st.model_id);
                            oai_suffix += ",\"object\":\"";
                            oai_suffix += is_chat ? "chat.completion.chunk" : "text_completion";
                            oai_suffix += "\"}\n\n";
                        }

                        auto flush_sse = [&]() -> bool {
                            if (!stream || sse_buf.empty()) return conn_ok;
                            if (!conn_ok) {
                                sse_buf.clear();
                                return false;
                            }
                            // A forced turn either returns a complete call or an explicit error.
                            // Don't leak provisional calls or a fabricated answer to streaming clients.
                            if (q4_tools.required || (!q4_tools.parallel && !emitted_tools.empty())) {
                                if (sse_buf.size() > AsyncSseWriter::MAX_QUEUED_BYTES)
                                    throw std::runtime_error("Forced tool stream exceeds buffer limit");
                                return true;
                            }
                            // Hand the frames to AsyncSseWriter; send() is not called while infer_mtx is held.
                            std::string payload;
                            payload.swap(sse_buf);
                            sse_buf.reserve(4096);
                            if (!sse_writer.enqueue(std::move(payload))) {
                                conn_ok = false;
                                return false;
                            }
                            last_sse_send = SteadyClock::now();
                            return true;
                        };

                        auto send_anth_event = [&](const char* event_name, Json::Object payload) -> bool {
                            if (!conn_ok) return false;
                            if (!stream) {
                                if (is_client_disconnected(fd, detect_fin)) {
                                    conn_ok = false;
                                    return false;
                                }
                                return true;
                            }
                            sse_buf += "event: ";
                            sse_buf += event_name;
                            sse_buf += "\ndata: ";
                            Json(std::move(payload)).dump_into(sse_buf);
                            sse_buf += "\n\n";
                            return defer_sse_flush ? true : flush_sse();
                        };

                        auto close_anth_block = [&]() {
                            if (!is_anthropic || !stream || !conn_ok || anth_open == AnthBlock::NONE) return;
                            if (anth_open == AnthBlock::THINKING) {
                                Json::Object sd;
                                sd["type"] = "signature_delta";
                                sd["signature"] = "mometal";
                                Json::Object ev;
                                ev["type"] = "content_block_delta";
                                ev["index"] = anth_block_idx;
                                ev["delta"] = std::move(sd);
                                send_anth_event("content_block_delta", std::move(ev));
                            }
                            Json::Object stop_ev;
                            stop_ev["type"] = "content_block_stop";
                            stop_ev["index"] = anth_block_idx;
                            send_anth_event("content_block_stop", std::move(stop_ev));
                            ++anth_block_idx;
                            anth_open = AnthBlock::NONE;
                        };

                        auto send_sse_delta = [&](Json::Object delta) -> bool {
                            if (!conn_ok) return false;
                            if (!stream) {
                                if (is_client_disconnected(fd, detect_fin)) {
                                    conn_ok = false;
                                    return false;
                                }
                                return true;
                            }
                            Json::Object ch;
                            ch["index"] = 0;
                            if (is_chat) ch["delta"] = std::move(delta);
                            else ch["text"] = delta.count("content") ? delta["content"].as_string() : "";
                            ch["finish_reason"] = nullptr;
                            Json::Array choices;
                            choices.push_back(Json(std::move(ch)));
                            Json::Object chunk;
                            chunk["id"] = req_id;
                            chunk["object"] = is_chat ? "chat.completion.chunk" : "text_completion";
                            chunk["created"] = created;
                            chunk["model"] = st.model_id;
                            chunk["choices"] = std::move(choices);
                            sse_buf += "data: ";
                            Json(std::move(chunk)).dump_into(sse_buf);
                            sse_buf += "\n\n";
                            return defer_sse_flush ? true : flush_sse();
                        };

                        // Anthropic cache accounting: input + cache_creation + cache_read == prompt_ids.size()
                        const int64_t anth_cache_read = static_cast<int64_t>(start_idx);
                        const int64_t anth_cache_create = std::max<int64_t>(
                            0, static_cast<int64_t>(max_cache_created_pos) - static_cast<int64_t>(start_idx));
                        const int64_t anth_uncached_in = std::max<int64_t>(
                            0, static_cast<int64_t>(prompt_ids.size()) - anth_cache_read - anth_cache_create);

                        // Emit initial SSE framing
                        if (stream && conn_ok) {
                            if (is_anthropic) {
                                Json::Object u;
                                u["input_tokens"] = anth_uncached_in;
                                u["cache_creation_input_tokens"] = anth_cache_create;
                                u["cache_read_input_tokens"] = anth_cache_read;
                                u["output_tokens"] = static_cast<int64_t>(0);
                                Json::Object msg;
                                msg["id"] = req_id;
                                msg["type"] = "message";
                                msg["role"] = "assistant";
                                msg["model"] = resp_model_id;
                                msg["content"] = Json::Array{};
                                msg["stop_reason"] = nullptr;
                                msg["stop_sequence"] = nullptr;
                                msg["usage"] = std::move(u);
                                Json::Object start_ev;
                                start_ev["type"] = "message_start";
                                start_ev["message"] = std::move(msg);
                                send_anth_event("message_start", std::move(start_ev));
                            } else if (is_chat) {
                                Json::Object init_d;
                                init_d["role"] = "assistant";
                                send_sse_delta(std::move(init_d));
                            }
                        }

                        auto emit_reasoning_final = [&](const std::string& r) {
                            if (!conn_ok || r.empty()) return;
                            full_reasoning += r;
                            if (!stream) {
                                if (is_anthropic) {
                                    if (!anth_blocks.empty() && anth_blocks.back().kind == AnthOutBlock::Kind::THINKING) {
                                        anth_blocks.back().text += r;
                                    } else {
                                        anth_blocks.push_back(AnthOutBlock{AnthOutBlock::Kind::THINKING, r, {}});
                                    }
                                }
                                return;
                            }
                            if (is_anthropic) {
                                if (anth_open != AnthBlock::THINKING) {
                                    close_anth_block();
                                    Json::Object cb;
                                    cb["type"] = "thinking";
                                    cb["thinking"] = "";
                                    Json::Object ev;
                                    ev["type"] = "content_block_start";
                                    ev["index"] = anth_block_idx;
                                    ev["content_block"] = std::move(cb);
                                    send_anth_event("content_block_start", std::move(ev));
                                    anth_open = AnthBlock::THINKING;
                                }
                                if (!conn_ok) return;
                                sse_buf += "event: content_block_delta\ndata: {\"delta\":{\"thinking\":";
                                Json::escape_string_into(sse_buf, r);
                                sse_buf += ",\"type\":\"thinking_delta\"},\"index\":";
                                sse_buf += std::to_string(anth_block_idx);
                                sse_buf += ",\"type\":\"content_block_delta\"}\n\n";
                                if (!defer_sse_flush) flush_sse();
                                return;
                            }
                            sse_buf += oai_prefix;
                            if (is_chat) {
                                sse_buf += "{\"reasoning_content\":";
                                Json::escape_string_into(sse_buf, r);
                                sse_buf += '}';
                            } else {
                                sse_buf += "\"\"";
                            }
                            sse_buf += oai_suffix;
                            if (!defer_sse_flush) flush_sse();
                        };

                        auto emit_content_final = [&](const std::string& s) {
                            if (!conn_ok || s.empty()) return;
                            full_content += s;
                            if (!stream) {
                                if (is_anthropic) {
                                    if (!anth_blocks.empty() && anth_blocks.back().kind == AnthOutBlock::Kind::TEXT) {
                                        anth_blocks.back().text += s;
                                    } else {
                                        anth_blocks.push_back(AnthOutBlock{AnthOutBlock::Kind::TEXT, s, {}});
                                    }
                                }
                                return;
                            }
                            if (is_anthropic) {
                                if (anth_open != AnthBlock::TEXT) {
                                    close_anth_block();
                                    Json::Object cb;
                                    cb["type"] = "text";
                                    cb["text"] = "";
                                    Json::Object ev;
                                    ev["type"] = "content_block_start";
                                    ev["index"] = anth_block_idx;
                                    ev["content_block"] = std::move(cb);
                                    send_anth_event("content_block_start", std::move(ev));
                                    anth_open = AnthBlock::TEXT;
                                }
                                if (!conn_ok) return;
                                sse_buf += "event: content_block_delta\ndata: {\"delta\":{\"text\":";
                                Json::escape_string_into(sse_buf, s);
                                sse_buf += ",\"type\":\"text_delta\"},\"index\":";
                                sse_buf += std::to_string(anth_block_idx);
                                sse_buf += ",\"type\":\"content_block_delta\"}\n\n";
                                if (!defer_sse_flush) flush_sse();
                                return;
                            }
                            sse_buf += oai_prefix;
                            if (is_chat) {
                                sse_buf += "{\"content\":";
                                Json::escape_string_into(sse_buf, s);
                                sse_buf += '}';
                            } else {
                                Json::escape_string_into(sse_buf, s);
                            }
                            sse_buf += oai_suffix;
                            if (!defer_sse_flush) flush_sse();
                        };

                        auto emit_tool_call = [&](const std::string& raw_name, const std::string& raw_args_json) {
                            if (!conn_ok) return;
                            std::string name = sanitize_utf8(raw_name);
                            std::string args_json = sanitize_utf8(raw_args_json);
                            int tc_idx = static_cast<int>(emitted_tools.size());
                            std::string tc_id = (is_anthropic ? "toolu_" : "call_") + std::to_string(st.server_epoch) + "_" +
                                                std::to_string(rseq) + "_" + std::to_string(tc_idx);
                            emitted_tools.push_back(ToolCall{tc_id, name, args_json});
                            if (!stream) {
                                if (is_anthropic) {
                                    anth_blocks.push_back(AnthOutBlock{AnthOutBlock::Kind::TOOL_USE, {}, emitted_tools.back()});
                                }
                                return;
                            }
                            if (is_anthropic) {
                                close_anth_block();
                                Json::Object cb;
                                cb["type"] = "tool_use";
                                cb["id"] = tc_id;
                                cb["name"] = name;
                                cb["input"] = Json::Object{};
                                Json::Object start_ev;
                                start_ev["type"] = "content_block_start";
                                start_ev["index"] = anth_block_idx;
                                start_ev["content_block"] = std::move(cb);
                                send_anth_event("content_block_start", std::move(start_ev));

                                if (!args_json.empty()) {
                                    Json::Object d;
                                    d["type"] = "input_json_delta";
                                    d["partial_json"] = args_json;
                                    Json::Object delta_ev;
                                    delta_ev["type"] = "content_block_delta";
                                    delta_ev["index"] = anth_block_idx;
                                    delta_ev["delta"] = std::move(d);
                                    send_anth_event("content_block_delta", std::move(delta_ev));
                                }

                                Json::Object stop_ev;
                                stop_ev["type"] = "content_block_stop";
                                stop_ev["index"] = anth_block_idx;
                                send_anth_event("content_block_stop", std::move(stop_ev));
                                ++anth_block_idx;
                            } else {
                                Json::Object fn;
                                fn["name"] = name;
                                fn["arguments"] = args_json;
                                Json::Object tc;
                                tc["index"] = tc_idx;
                                tc["id"] = tc_id;
                                tc["type"] = "function";
                                tc["function"] = std::move(fn);
                                Json::Array arr;
                                arr.push_back(Json(std::move(tc)));
                                Json::Object d;
                                d["tool_calls"] = std::move(arr);
                                send_sse_delta(std::move(d));
                            }
                        };

                        const auto parse_call = [&](bool closed, std::string& name, std::string& arguments) {
                            const bool guarded = !q4_tools.selected.empty();
                            if (!allow_tool_parsing || (guarded && !closed)) return false;
                            if (!parse_qwen_tool_call(tool_buf, tool_schemas, name, arguments, guarded)) return false;
                            return !guarded || (name == sanitize_utf8(name) && arguments == sanitize_utf8(arguments)
                                                && q4_tools.accepts(name, arguments));
                        };

                        auto dispatch_literal_events = [&](const std::vector<mi::text::OutputEvent>& evs) {
                            for (const auto& ev : evs) {
                                if (!conn_ok || hit_stop) break;
                                if (ev.kind == mi::text::OutputEventKind::TEXT_DELTA) {
                                    emit_content_final(ev.text);
                                } else if (ev.kind == mi::text::OutputEventKind::STOP_HIT) {
                                    hit_stop = true;
                                    matched_stop_seq = ev.text;
                                    finish_reason = "stop";
                                }
                            }
                        };

                        auto dispatch_fsm_events = [&]() {
                            for (const auto& ev : fsm_events) {
                                if (!conn_ok || hit_stop) break;
                                switch (ev.kind) {
                                    case mi::text::OutputEventKind::REASONING_DELTA:
                                        emit_reasoning_final(ev.text);
                                        break;
                                    case mi::text::OutputEventKind::TEXT_DELTA:
                                        emit_content_final(ev.text);
                                        break;
                                    case mi::text::OutputEventKind::TOOL_CALL_START:
                                        tool_buf.clear();
                                        break;
                                    case mi::text::OutputEventKind::TOOL_CALL_DELTA:
                                        tool_buf += ev.text;
                                        break;
                                    case mi::text::OutputEventKind::TOOL_CALL_END: {
                                        if (tool_buf.empty()) malformed_block = true;
                                        if (!tool_buf.empty()) {
                                            std::string fn_name, args_json;
                                            if (parse_call(true, fn_name, args_json)) {
                                                emit_tool_call(fn_name, args_json);
                                            } else {
                                                // Stop sequences may hide the literal fallback from full_content.
                                                malformed_block = true;
                                                std::string raw_fb = is_inkling
                                                    ? tool_buf
                                                    : ("<tool_call>" + tool_buf + "</tool_call>");
                                                std::vector<mi::text::OutputEvent> fb_evs;
                                                fsm.feed_literal_text(raw_fb, fb_evs, /*flush_buffers=*/false);
                                                dispatch_literal_events(fb_evs);
                                            }
                                            tool_buf.clear();
                                        }
                                        break;
                                    }
                                    case mi::text::OutputEventKind::STOP_HIT:
                                        hit_stop = true;
                                        matched_stop_seq = ev.text;
                                        finish_reason = "stop";
                                        break;
                                }
                            }
                            fsm_events.clear();
                        };

                        int gen_count = 0;
                        int mtp_acc = 0, mtp_dft = 0, pld_hits = 0;
                        auto t_dec0 = std::chrono::steady_clock::now();

                        // Guard against runaway <think> hesitation spirals (e.g. repeating the same 16-token
                        // hesitation phrase >=4x within the recent 1024-token reasoning window): cleanly
                        // inject </think>\n\n so the model immediately produces its answer or tool call.
                        const bool env_disable_think_guard =
                            (std::getenv("MOMETAL_NO_THINK_LOOP_BREAK") != nullptr &&
                             std::string(std::getenv("MOMETAL_NO_THINK_LOOP_BREAK")) == "1");
                        std::vector<int> think_close_seq;
                        if (parse_chat_tags && thinking_enabled && !env_disable_think_guard) {
                            std::vector<int> close_ids = st.tok.encode("</think>", /*parse_special=*/true);
                            if (close_ids.size() == 1) {
                                think_close_seq.push_back(close_ids[0]);
                                std::vector<int> nl_ids = st.tok.encode("\n\n", /*parse_special=*/false);
                                for (int tid : nl_ids) think_close_seq.push_back(tid);
                            }
                        }
                        bool think_loop_break_armed = !think_close_seq.empty();
                        bool think_loop_detected = false;
                        std::vector<int> think_toks;
                        if (think_loop_break_armed) think_toks.reserve(1024);

                        auto check_think_tail_loop = [&](const std::vector<int>& toks) -> bool {
                            constexpr size_t kMinToks = 256;
                            constexpr size_t kWin = 1024;
                            constexpr size_t kPatLen = 16;
                            constexpr int kNeedHits = 4;
                            const size_t n = toks.size();
                            if (n < kMinToks) return false;
                            const size_t lo = (n > kWin) ? (n - kWin) : 0;
                            if (n - lo < kPatLen * static_cast<size_t>(kNeedHits)) return false;
                            const int* pat = toks.data() + (n - kPatLen);
                            const int p0 = pat[0];
                            const int p_last = pat[kPatLen - 1];
                            int hits = 0;
                            size_t pos = n - kPatLen;
                            for (;;) {
                                if (toks[pos] == p0 && toks[pos + kPatLen - 1] == p_last &&
                                    std::memcmp(toks.data() + pos, pat, kPatLen * sizeof(int)) == 0) {
                                    if (++hits >= kNeedHits) return true;
                                    if (pos < lo + (kPatLen / 2)) break;
                                    pos -= (kPatLen / 2);
                                } else {
                                    if (pos == lo) break;
                                    --pos;
                                }
                            }
                            return false;
                        };

                        auto emit_tok = [&](int tok_id, bool& was_emitted) -> bool {
                            was_emitted = false;
                            if (is_eos(tok_id, st.model.info().eos_token_ids)) {
                                finish_reason = "stop";
                                return false;
                            }
                            ++gen_count;
                            was_emitted = true;

                            if (is_inkling && is_chat) {
                                std::string raw_sp = st.tok.decode_token(tok_id, false);
                                if (raw_sp == "<|content_model_end_sampling|>") {
                                    --gen_count;
                                    was_emitted = false;
                                    finish_reason = "stop";
                                    return false;
                                }
                                if (raw_sp == "<|content_thinking|>") {
                                    fsm.enter_reasoning(fsm_events);
                                    dispatch_fsm_events();
                                    return conn_ok && !hit_stop && (gen_count < eff_max_tokens);
                                }
                                if (raw_sp == "<|content_text|>") {
                                    fsm.enter_text(fsm_events);
                                    dispatch_fsm_events();
                                    return conn_ok && !hit_stop && (gen_count < eff_max_tokens);
                                }
                                if (raw_sp == "<|content_invoke_tool_json|>") {
                                    if (allow_tool_parsing) fsm.enter_tool_call(fsm_events);
                                    else fsm.enter_text(fsm_events);
                                    dispatch_fsm_events();
                                    return conn_ok && !hit_stop && (gen_count < eff_max_tokens);
                                }
                                if (raw_sp == "<|end_message|>") {
                                    if (fsm.state() == mi::text::OutputFsm::State::TOOL_CALL) {
                                        fsm.finish_tool_call(fsm_events);
                                    } else {
                                        fsm.enter_text(fsm_events);
                                    }
                                    dispatch_fsm_events();
                                    return conn_ok && !hit_stop && (gen_count < eff_max_tokens);
                                }
                                if (st.tok.is_special(tok_id)) return conn_ok && !hit_stop && (gen_count < eff_max_tokens);
                                std::string piece = st.tok.decode_token(tok_id, true);
                                fsm.feed(piece, fsm_events);
                                dispatch_fsm_events();
                                return conn_ok && !hit_stop && (gen_count < eff_max_tokens);
                            }

                            // Gemma 4 skips special IDs while preserving ordinary text spelling a tag.
                            std::string piece = st.tok.decode_token(tok_id, !is_chat || st.gemma4);
                            const bool digits_done = digits.enabled() && digits.consume(piece);
                            if (!piece.empty()) {
                                if (is_chat && !st.gemma4 && (piece == "<|im_start|>" || piece == "<|im_end|>" || piece == "<|endoftext|>")) {
                                    return conn_ok && !hit_stop && (gen_count < eff_max_tokens);
                                }
                                if (prose.enabled()) prose.observe(piece);
                                fsm.feed(piece, fsm_events);
                                dispatch_fsm_events();
                            }
                            if (digits_done) {
                                finish_reason = "stop";
                                return false;
                            }
                            if (think_loop_break_armed) {
                                if (fsm.state() == mi::text::OutputFsm::State::REASONING) {
                                    think_toks.push_back(tok_id);
                                    if (!think_loop_detected && check_think_tail_loop(think_toks)) {
                                        think_loop_detected = true;
                                    }
                                } else {
                                    think_loop_break_armed = false;
                                    think_loop_detected = false;
                                    think_toks.clear();
                                }
                            }
                            return conn_ok && !hit_stop && (gen_count < eff_max_tokens);
                        };

                        bool first_emitted = false;
                        if (conn_ok && is_client_disconnected(fd, detect_fin)) {
                            conn_ok = false;
                        }
                        bool keep_going = (conn_ok && eff_max_tokens > 0) ? emit_tok(next_tok, first_emitted) : false;
                        NightAuto automatic;
                        automatic.enabled = night_enabled("MM_NIGHT_AUTO");
                        automatic.trace = night_enabled("MM_NIGHT_TRACE") || automatic.enabled;
                        automatic.sampled = !sampler.is_greedy();
                        automatic.temperature = sampler.config().temperature;
                        automatic.presence = sampler.config().presence_penalty;
                        automatic.repeat = sampler.config().repeat_penalty;
                        automatic.eligible = automatic.trace && night_text && tools_json.empty() &&
                            st.model.info().arch == "qwen4" && st.model.has_dflash() &&
                            (!automatic.sampled || st.model.supports_mtp_sampled());
                        std::vector<int> mtp_batch;
                        const int spec_max_batch = std::max(8, st.model.mtp_depth() + 1);
                        bool aborted_by_shutdown = false;
                        while (keep_going) {
                            if (g_shutdown_requested.load(std::memory_order_relaxed)) {
                                aborted_by_shutdown = true;
                                break;
                            }
                            if (is_client_disconnected(fd, detect_fin) || (stream && !sse_writer.ok())) {
                                conn_ok = false;
                                break;
                            }
                            if (turn.interactive && park_guest(true, gen_count,
                                    std::chrono::duration_cast<std::chrono::microseconds>(
                                        SteadyClock::now() - turn.started).count(), turn.loan_us)) {
                                // Non-speculative decode is exactly one sampled token ahead of KV.
                                // Leave next_tok, the sampler, UTF-8/tool parser, and writer on this
                                // request's stack. Never replay a byte or resample a committed token.
                                const auto expected = st.state_tokens;
                                if (expected.size() != prompt_ids.size() + size_t(gen_count - 1) ||
                                    !std::equal(prompt_ids.begin(), prompt_ids.end(), expected.begin()) ||
                                    !st.state_image_hashes.empty() || int(expected.size()) != st.model.position())
                                    throw std::runtime_error("interactive: inconsistent decode boundary");
                                st.model.set_prefill_cancel_check({});
                                st.model.set_max_spec_tokens(0);
                                const bool saved = st.model.save_ram_snapshot(expected, {}, 1);
                                st.cached_position.store(st.model.position(), std::memory_order_relaxed);
                                if (night_enabled("MM_NIGHT_TRACE"))
                                    std::fprintf(stderr, "[interactive] park gen=%d pos=%zu saved=%d\n",
                                                 gen_count, expected.size(), int(saved));
                                model_dirty = false;
                                {
                                    mi::ScopedSnapshotHold hold(st.model,
                                        saved && night_enabled("LUNAMICA_HOLD_PARKED"));
                                    UrgentWaitGuard resume_guard(st.urgent_requests);
                                    if (stream) sse_writer.set_parked(true);
                                    const auto parked_at = trace_turn ? SteadyClock::now() : SteadyClock::time_point{};
                                    turn.park(infer_lk);
                                    if (trace_turn) {
                                        receipt.parked_us = std::chrono::duration_cast<std::chrono::microseconds>(
                                            SteadyClock::now() - parked_at).count();
                                    }
                                    if (stream) sse_writer.set_parked(false);
                                }
                                // The host or another request may now own the live prefix. Do not
                                // flush the guest's buffers or save the host's KV as guest state.
                                if (is_client_disconnected(fd, detect_fin) || (stream && !sse_writer.ok()))
                                    return false;
                                if (g_shutdown_requested.load(std::memory_order_relaxed)) {
                                    has_deferred_error = true;
                                    deferred_err_status = 503;
                                    deferred_err_status_text = "Service Unavailable";
                                    deferred_err_anth_type = "overloaded_error";
                                    deferred_err_msg = "Server shutting down";
                                    return true;
                                }
                                if (defer_reload_if_required()) return true;
                                model_dirty = true;
                                const auto p = restore_prefix_state(st, expected, {}, true, model_dirty);
                                if (p.start_idx < 0 || size_t(p.start_idx) > expected.size() ||
                                    st.model.position() != p.start_idx || !st.state_image_hashes.empty() ||
                                    st.state_tokens.size() != size_t(p.start_idx) ||
                                    !std::equal(st.state_tokens.begin(), st.state_tokens.end(), expected.begin()))
                                    throw std::runtime_error("interactive: restore mismatch");
                                // RAM capture is best-effort. Rebuild a missing prompt in bulk,
                                // then feed only the missing committed decode IDs one at a time.
                                size_t i = size_t(p.start_idx);
                                if (i < prompt_ids.size()) {
                                    st.model.forward(expected.data() + i, int(prompt_ids.size() - i));
                                    i = prompt_ids.size();
                                }
                                for (; i < expected.size(); ++i) {
                                    if (check_prefill_cancel()) break;
                                    st.model.forward(expected.data() + i, 1);
                                }
                                if (st.model.position() != int(i))
                                    throw std::runtime_error("interactive: replay mismatch");
                                st.state_tokens.assign(expected.begin(), expected.begin() + i);
                                st.cached_position.store(st.model.position(), std::memory_order_relaxed);
                                if (i != expected.size()) {
                                    model_dirty = false;
                                    if (!conn_ok) return false;
                                    aborted_by_shutdown = true;
                                    break;
                                }
                                if (night_enabled("MM_NIGHT_TRACE"))
                                    std::fprintf(stderr, "[interactive] resume gen=%d pos=%zu restored=%d via=%s\n",
                                                 gen_count, expected.size(), p.start_idx, p.src);
                                continue;
                            }
                            // A forced tool turn can hold complete SSE frames after the
                            // parser has drained. Probe with a comment, never those frames.
                            if (stream && (fsm.has_buffered_output() || !sse_buf.empty())) {
                                auto now = SteadyClock::now();
                                if (now - last_sse_send >= std::chrono::seconds(1)) {
                                    if (!sse_writer.enqueue(": keep-alive\n\n")) {
                                        conn_ok = false;
                                        break;
                                    }
                                    last_sse_send = now;
                                }
                            }
                            if (st.model.position() >= st.model.info().max_seq_len) {
                                finish_reason = "length";
                                break;
                            }
                            if (think_loop_detected && think_loop_break_armed &&
                                fsm.state() == mi::text::OutputFsm::State::REASONING) {
                                const size_t think_n = think_toks.size();
                                think_loop_break_armed = false;
                                think_loop_detected = false;
                                think_toks.clear();
                                const int inject_n = 1 + static_cast<int>(think_close_seq.size());
                                if (st.model.position() + inject_n <= st.model.info().max_seq_len &&
                                    gen_count + static_cast<int>(think_close_seq.size()) < eff_max_tokens) {
                                    std::fprintf(stderr,
                                                 "[req] thinking repetition loop detected at gen=%d (think=%zu); "
                                                 "force-closing </think>\n",
                                                 gen_count, think_n);
                                    std::vector<int> feed;
                                    feed.reserve(static_cast<size_t>(inject_n));
                                    sampler.observe(next_tok);
                                    st.state_tokens.push_back(next_tok);
                                    feed.push_back(next_tok);
                                    for (int ctok : think_close_seq) {
                                        sampler.observe(ctok);
                                        bool emitted_c = false;
                                        keep_going = emit_tok(ctok, emitted_c);
                                        st.state_tokens.push_back(ctok);
                                        feed.push_back(ctok);
                                        if (!keep_going) break;
                                    }
                                    int next_argmax = 0;
                                    const float* lg = st.model.forward(feed.data(), static_cast<int>(feed.size()), &next_argmax);
                                    if (!keep_going) break;
                                    next_tok = sampler.is_greedy()
                                        ? next_argmax
                                        : sampler.sample(lg, st.model.info().vocab_size);
                                    next_tok = constrain_start(next_tok, fsm.state() == mi::text::OutputFsm::State::TEXT);
                                    bool emitted_after = false;
                                    keep_going = emit_tok(next_tok, emitted_after);
                                    continue;
                                }
                            }
                            sampler.observe(next_tok);
                            const int rem_toks = eff_max_tokens - gen_count;
                            // Limit a speculative step to the tokens left, so it does not advance model.position()
                            // past max_tokens and leave the model state out of step with state_tokens.
                            // A multi-token step must not jump across the end of reasoning.
                            const bool allow_spec = tool_open_id < 0 && !prose.enabled() && !digits.enabled() && !automatic.bypass &&
                                (is_inkling ? (rem_toks >= spec_max_batch) : (rem_toks >= 2));
                            if (allow_spec && sampler.is_greedy() && st.model.has_mtp()) {
                                st.model.set_max_spec_tokens(rem_toks);
                                mtp_batch.clear();
                                StepStats ms{};
                                const bool measure = automatic.eligible && automatic.rounds < 32;
                                const auto tick = measure ? SteadyClock::now() : SteadyClock::time_point{};
                                st.model.forward_mtp_greedy(next_tok, mtp_batch, &ms);
                                const auto elapsed_us = measure ?
                                    std::chrono::duration_cast<std::chrono::microseconds>(SteadyClock::now()-tick).count() : 0;
                                mtp_acc += ms.mtp_accepted;
                                mtp_dft += ms.mtp_drafted;
                                pld_hits += ms.pld_hits;
                                st.state_tokens.push_back(next_tok);
                                defer_sse_flush = stream;
                                for (size_t j = 0; j < mtp_batch.size(); ++j) {
                                    int t = mtp_batch[j];
                                    if (j + 1 < mtp_batch.size()) sampler.observe(t);
                                    bool emitted_j = false;
                                    keep_going = emit_tok(t, emitted_j);
                                    if (emitted_j && !hit_stop && j + 1 < mtp_batch.size()) {
                                        st.state_tokens.push_back(t);
                                    }
                                    if (!keep_going) break;
                                }
                                defer_sse_flush = false;
                                if (!flush_sse()) keep_going = false;
                                if (mtp_batch.empty()) break;
                                next_tok = mtp_batch.back();
                                // Change only after every token in the batch has been handled.
                                if (measure && keep_going && !hit_stop &&
                                    int(st.state_tokens.size()) == st.model.position() &&
                                    ms.tokens_processed == int(mtp_batch.size()) &&
                                    automatic.observe(ms.mtp_drafted, ms.mtp_accepted,
                                        int(mtp_batch.size()), elapsed_us, eff_max_tokens-gen_count))
                                    st.model.set_max_spec_tokens(0);
                            } else if (allow_spec && !sampler.is_greedy() && st.model.supports_mtp_sampled()) {
                                st.model.set_max_spec_tokens(rem_toks);
                                mtp_batch.clear();
                                StepStats ms{};
                                const bool measure = automatic.eligible && automatic.rounds < 32;
                                const auto tick = measure ? SteadyClock::now() : SteadyClock::time_point{};
                                st.model.forward_mtp_sampled(next_tok, sampler, mtp_batch, &ms);
                                const auto elapsed_us = measure ?
                                    std::chrono::duration_cast<std::chrono::microseconds>(SteadyClock::now()-tick).count() : 0;
                                mtp_acc += ms.mtp_accepted;
                                mtp_dft += ms.mtp_drafted;
                                pld_hits += ms.pld_hits;
                                st.state_tokens.push_back(next_tok);
                                defer_sse_flush = stream;
                                for (size_t j = 0; j < mtp_batch.size(); ++j) {
                                    bool emitted_j = false;
                                    keep_going = emit_tok(mtp_batch[j], emitted_j);
                                    if (emitted_j && !hit_stop && j + 1 < mtp_batch.size()) {
                                        st.state_tokens.push_back(mtp_batch[j]);
                                    }
                                    if (!keep_going) break;
                                }
                                defer_sse_flush = false;
                                if (!flush_sse()) keep_going = false;
                                if (mtp_batch.empty()) break;
                                next_tok = mtp_batch.back();
                                // The verifier already observed all accepted drafts. The bonus
                                // is observed once by the outer loop on the next iteration.
                                if (measure && keep_going && !hit_stop &&
                                    int(st.state_tokens.size()) == st.model.position() &&
                                    ms.tokens_processed == int(mtp_batch.size()) &&
                                    automatic.observe(ms.mtp_drafted, ms.mtp_accepted,
                                        int(mtp_batch.size()), elapsed_us, eff_max_tokens-gen_count))
                                    st.model.set_max_spec_tokens(0);
                            } else if (fast_argmax) {
                                st.state_tokens.push_back(next_tok);
                                const auto single_tick = automatic.bypass ?
                                    SteadyClock::now() : SteadyClock::time_point{};
                                if (st.gemma4) st.model.set_max_spec_tokens(eff_max_tokens - gen_count);
                                next_tok = constrain_start(st.model.forward_greedy(next_tok),
                                                           fsm.state() == mi::text::OutputFsm::State::TEXT);
                                if (automatic.bypass) {
                                    ++automatic.plain_steps;
                                    automatic.plain_us += std::chrono::duration_cast<std::chrono::microseconds>(
                                        SteadyClock::now()-single_tick).count();
                                }
                                bool emitted_n = false;
                                keep_going = emit_tok(next_tok, emitted_n);
                            } else {
                                st.state_tokens.push_back(next_tok);
                                const auto single_tick = automatic.bypass ?
                                    SteadyClock::now() : SteadyClock::time_point{};
                                const float* lg = st.model.forward(&next_tok, 1);
                                next_tok = constrain_start(sample(lg), fsm.state() == mi::text::OutputFsm::State::TEXT);
                                if (automatic.bypass) {
                                    ++automatic.plain_steps;
                                    automatic.plain_us += std::chrono::duration_cast<std::chrono::microseconds>(
                                        SteadyClock::now()-single_tick).count();
                                }
                                bool emitted_n = false;
                                keep_going = emit_tok(next_tok, emitted_n);
                            }
                        }
                        st.model.set_max_spec_tokens(0);

                        // If a speculative batch advanced model.position() past the emitted tokens (EOS, stop or
                        // max_tokens inside the batch), attempt exact rewind_to() first; clear state_tokens only
                        // if exact recurrent-safe rewind is unavailable.
                        if (st.gemma4) {
                            reset_model_state(st);
                        } else if (static_cast<int>(st.state_tokens.size()) != st.model.position()) {
                            const int target_pos = static_cast<int>(st.state_tokens.size());
                            if (!(st.model.position() > target_pos && st.model.rewind_to(target_pos) &&
                                  st.model.position() == target_pos)) {
                                st.state_tokens.clear();
                                st.state_image_hashes.clear();
                            }
                        }
                        st.cached_position.store(static_cast<int>(st.state_tokens.size()), std::memory_order_relaxed);

                        // The final flush stays in sse_buf; it is sent after infer_mtx is released.
                        defer_sse_flush = stream;
                        if (!hit_stop) {
                            fsm.flush(fsm_events);
                            dispatch_fsm_events();
                            if (!hit_stop && conn_ok &&
                                fsm.state() == mi::text::OutputFsm::State::TOOL_CALL && !tool_buf.empty()) {
                                std::string fn_name, args_json;
                                if (parse_call(false, fn_name, args_json)) {
                                    emit_tool_call(fn_name, args_json);
                                } else {
                                    std::string raw_fb = is_inkling ? tool_buf : ("<tool_call>" + tool_buf);
                                    std::vector<mi::text::OutputEvent> fb_evs;
                                    fsm.feed_literal_text(raw_fb, fb_evs, /*flush_buffers=*/true);
                                    dispatch_literal_events(fb_evs);
                                }
                                tool_buf.clear();
                            }
                        }
                        defer_sse_flush = false;

                        if (!emitted_tools.empty() && finish_reason == "stop") {
                            finish_reason = "tool_calls";
                        }

                        auto t_dec1 = std::chrono::steady_clock::now();
                        automatic.report(rseq);
                        double dec_s = std::chrono::duration<double>(t_dec1 - t_dec0).count();
                        double dec_tps = (gen_count > 1 && dec_s > 0.0) ? ((gen_count - 1) / dec_s) : 0.0;
                        std::fprintf(stderr, "[req] prompt=%zu (cached=%d[%s], rest=%.1fms, vis=%.1fms, imgs=%zu) gen=%d tools=%zu ttft=%.1fms decode=%.1f tok/s",
                                     prompt_ids.size(), start_idx, restore_src, restore_ms, vis_ms, total_req_images,
                                     gen_count, emitted_tools.size(), ttft_ms, dec_tps);
                        if (mtp_dft > 0) {
                            std::fprintf(stderr, " spec=%d/%d(%.0f%%,pld=%d)", mtp_acc, mtp_dft, 100.0 * mtp_acc / mtp_dft, pld_hits);
                        }
                        std::fprintf(stderr, "\n");

                        // (d) RAM snapshot of the end-of-turn state (pin_priority=1), before infer_mtx is released
                        if (!st.gemma4 && conn_ok && static_cast<int>(st.state_tokens.size()) == st.model.position()) {
                            // Shared branch + N-1 replace the usual pair N-1 + end of turn.
                            // A parked request clears turn.interactive before releasing the lock.
                            // Only skip the extra save when the full input was actually captured.
                            bool keep_prompt = false;
                            if (turn.interactive && extended_tool) {
                                const bool plain = !shared_cut && !use_late && !history_cut &&
                                    cache_breakpoints.empty() && tool_breakpoint_indices.empty() &&
                                    std::none_of(msgs.begin(), msgs.end(),
                                        [](const auto& m) { return m.cache_breakpoint; });
                                const bool clean = !aborted_by_shutdown && !malformed_block &&
                                    fsm.state() != mi::text::OutputFsm::State::TOOL_CALL &&
                                    (finish_reason == "stop" || finish_reason == "tool_calls") &&
                                    q4_tools.valid_finish(emitted_tools.size(), finish_reason, full_content, false);
                                keep_prompt = prompt_only(night_enabled("LUNAMICA_PROMPT_ONLY"),
                                    turn.interactive, extended_tool, stored_prompt, plain, clean);
                                if (trace_turn)
                                    std::fprintf(stderr, "[prompt-save] n=%zu cached=%d stored=%d plain=%d clean=%d skip=%d\n",
                                        prompt_ids.size(), start_idx, int(stored_prompt), int(plain),
                                        int(clean), int(keep_prompt));
                            }
                            if (!late_saved && !keep_prompt && st.state_tokens.size() >= 32) {
                                st.model.save_ram_snapshot(st.state_tokens, st.state_image_hashes, /*pin_priority=*/1);
                            }
                            want_disk_save = st.disk_cache.enabled() &&
                                             static_cast<int>(st.state_tokens.size()) >= st.cfg.min_disk_cache_tokens;
                        }

                        model_dirty = false;
                        if (aborted_by_shutdown) {
                            // A decode cut short by shutdown returns 503, not a truncated 200.
                            has_deferred_error = true;
                            deferred_err_status = 503;
                            deferred_err_status_text = "Service Unavailable";
                            deferred_err_anth_type = "overloaded_error";
                            deferred_err_msg = "Server shutting down";
                        } else if (!q4_tools.valid_finish(emitted_tools.size(), finish_reason, full_content,
                                   malformed_block || fsm.state() == mi::text::OutputFsm::State::TOOL_CALL)) {
                            has_deferred_error = true;
                            deferred_err_status = 502;
                            deferred_err_status_text = "Bad Gateway";
                            deferred_err_anth_type = "api_error";
                            deferred_err_msg = "Model did not generate a valid tool call for the requested tool_choice";
                        } else {
                            completed_ok = true;
                            prompt_len_out = prompt_ids.size();
                            start_idx_out = start_idx;
                            max_cache_created_pos_out = max_cache_created_pos;
                            gen_count_out = gen_count;
                            req_id_out = std::move(req_id);
                            created_out = created;
                            finish_reason_out = std::move(finish_reason);
                            hit_stop_out = hit_stop;
                            matched_stop_seq_out = std::move(matched_stop_seq);
                            full_reasoning_out = std::move(full_reasoning);
                            full_content_out = std::move(full_content);
                            emitted_tools_out = std::move(emitted_tools);
                            anth_blocks_out = std::move(anth_blocks);
                            deferred_final_sse = std::move(sse_buf);
                            anth_open_out = anth_open;
                            anth_block_idx_out = anth_block_idx;
                        }
                    } else if (g_shutdown_requested.load(std::memory_order_relaxed) &&
                               !is_client_disconnected(fd, detect_fin)) {
                        has_deferred_error = true;
                        deferred_err_status = 503;
                        deferred_err_status_text = "Service Unavailable";
                        deferred_err_anth_type = "overloaded_error";
                        deferred_err_msg = "Server shutting down";
                    }
                }
            }
        }
    } catch (...) {
        if (model_dirty) reset_after_failure(st);
        if (defer_reload_if_required()) return true;
        has_deferred_error = true;
        deferred_err_status = 500;
        deferred_err_status_text = "Internal Server Error";
        deferred_err_anth_type = "api_error";
        deferred_err_msg = current_exception_message();
    }
    return true;
}

// Sends the deferred error or the final response. Runs after infer_mtx is released.
bool GenerationRequest::send_response() {
    // Flush and join AsyncSseWriter outside infer_mtx, before final frames or errors are written to fd directly.
    if (stream && headers_sent) {
        if (!deferred_final_sse.empty() && sse_writer.ok()) {
            sse_writer.enqueue(std::move(deferred_final_sse));
        }
        deferred_final_sse.clear();
        sse_writer.finish();
        if (!sse_writer.ok()) conn_ok = false;
    } else {
        sse_writer.finish();
    }

    if (has_deferred_error) {
        if (headers_sent) {
            send_stream_error(deferred_err_anth_type, deferred_err_msg);
        } else {
            send_api_error(deferred_err_status, deferred_err_status_text, deferred_err_anth_type, deferred_err_msg);
        }
        return false;
    }

    if (!completed_ok) {
        return false;
    }

    // The final response is serialized and sent outside infer_mtx.
    const int64_t anth_cache_read = static_cast<int64_t>(start_idx_out);
    const int64_t anth_cache_create = std::max<int64_t>(
        0, static_cast<int64_t>(max_cache_created_pos_out) - static_cast<int64_t>(start_idx_out));
    const int64_t anth_uncached_in = std::max<int64_t>(
        0, static_cast<int64_t>(prompt_len_out) - anth_cache_read - anth_cache_create);

    if (is_anthropic) {
        std::string anth_stop_reason = "end_turn";
        if (!emitted_tools_out.empty() && finish_reason_out != "length") {
            anth_stop_reason = "tool_use";
        } else if (hit_stop_out) {
            anth_stop_reason = "stop_sequence";
        } else if (finish_reason_out == "length") {
            anth_stop_reason = "max_tokens";
        }

        if (stream) {
            if (conn_ok) {
                if (anth_open_out != AnthBlock::NONE) {
                    if (anth_open_out == AnthBlock::THINKING) {
                        Json::Object sd;
                        sd["type"] = "signature_delta";
                        sd["signature"] = "mometal";
                        Json::Object ev;
                        ev["type"] = "content_block_delta";
                        ev["index"] = anth_block_idx_out;
                        ev["delta"] = std::move(sd);
                        deferred_final_sse += "event: content_block_delta\ndata: ";
                        Json(std::move(ev)).dump_into(deferred_final_sse);
                        deferred_final_sse += "\n\n";
                    }
                    Json::Object stop_ev;
                    stop_ev["type"] = "content_block_stop";
                    stop_ev["index"] = anth_block_idx_out;
                    deferred_final_sse += "event: content_block_stop\ndata: ";
                    Json(std::move(stop_ev)).dump_into(deferred_final_sse);
                    deferred_final_sse += "\n\n";
                    ++anth_block_idx_out;
                    anth_open_out = AnthBlock::NONE;
                }
                Json::Object d;
                d["stop_reason"] = anth_stop_reason;
                if (anth_stop_reason == "stop_sequence" && !matched_stop_seq_out.empty()) {
                    d["stop_sequence"] = matched_stop_seq_out;
                } else {
                    d["stop_sequence"] = nullptr;
                }
                Json::Object u;
                u["output_tokens"] = static_cast<int64_t>(gen_count_out);
                Json::Object md;
                md["type"] = "message_delta";
                md["delta"] = std::move(d);
                md["usage"] = std::move(u);
                deferred_final_sse += "event: message_delta\ndata: ";
                Json(std::move(md)).dump_into(deferred_final_sse);
                deferred_final_sse += "\n\n";

                Json::Object ms;
                ms["type"] = "message_stop";
                deferred_final_sse += "event: message_stop\ndata: ";
                Json(std::move(ms)).dump_into(deferred_final_sse);
                deferred_final_sse += "\n\n";

                conn_ok = send_str(fd, deferred_final_sse);
            }
        } else if (conn_ok && !is_client_disconnected(fd, detect_fin)) {
            Json::Array content_blocks;
            for (const auto& blk : anth_blocks_out) {
                if (blk.kind == AnthOutBlock::Kind::THINKING) {
                    if (blk.text.empty()) continue;
                    Json::Object tb;
                    tb["type"] = "thinking";
                    tb["thinking"] = blk.text;
                    tb["signature"] = "mometal";
                    content_blocks.push_back(Json(std::move(tb)));
                } else if (blk.kind == AnthOutBlock::Kind::TEXT) {
                    if (blk.text.empty()) continue;
                    Json::Object tx;
                    tx["type"] = "text";
                    tx["text"] = blk.text;
                    content_blocks.push_back(Json(std::move(tx)));
                } else {
                    Json input_obj = Json(Json::Object{});
                    if (!blk.tool.arguments_json.empty()) {
                        try {
                            Json parsed = parse_json(blk.tool.arguments_json);
                            if (parsed.is_object()) input_obj = std::move(parsed);
                        } catch (...) {}
                    }
                    Json::Object tu;
                    tu["type"] = "tool_use";
                    tu["id"] = blk.tool.id;
                    tu["name"] = blk.tool.name;
                    tu["input"] = std::move(input_obj);
                    content_blocks.push_back(Json(std::move(tu)));
                }
            }
            Json::Object u;
            u["input_tokens"] = anth_uncached_in;
            u["cache_creation_input_tokens"] = anth_cache_create;
            u["cache_read_input_tokens"] = anth_cache_read;
            u["output_tokens"] = static_cast<int64_t>(gen_count_out);

            Json::Object resp;
            resp["id"] = req_id_out;
            resp["type"] = "message";
            resp["role"] = "assistant";
            resp["model"] = resp_model_id;
            resp["content"] = std::move(content_blocks);
            resp["stop_reason"] = anth_stop_reason;
            if (anth_stop_reason == "stop_sequence" && !matched_stop_seq_out.empty()) {
                resp["stop_sequence"] = matched_stop_seq_out;
            } else {
                resp["stop_sequence"] = nullptr;
            }
            resp["usage"] = std::move(u);
            conn_ok = send_json_response(fd, 200, "OK", Json(std::move(resp)).dump(), cors,
                                         /*head_only=*/false, /*timeout_ms=*/30000, resp_keep_alive);
        } else {
            conn_ok = false;
        }
    } else {
        Json::Object usage;
        usage["prompt_tokens"] = static_cast<int64_t>(prompt_len_out);
        usage["completion_tokens"] = static_cast<int64_t>(gen_count_out);
        usage["total_tokens"] = static_cast<int64_t>(prompt_len_out + static_cast<size_t>(gen_count_out));
        if (is_chat || start_idx_out > 0) {
            Json::Object pd;
            pd["cached_tokens"] = static_cast<int64_t>(start_idx_out);
            usage["prompt_tokens_details"] = std::move(pd);
        }

        if (stream) {
            if (conn_ok) {
                Json::Object ch;
                ch["index"] = 0;
                if (is_chat) ch["delta"] = Json::Object{};
                else ch["text"] = "";
                ch["finish_reason"] = finish_reason_out;
                Json::Array choices;
                choices.push_back(Json(std::move(ch)));
                Json::Object end_chunk;
                end_chunk["id"] = req_id_out;
                end_chunk["object"] = is_chat ? "chat.completion.chunk" : "text_completion";
                end_chunk["created"] = created_out;
                end_chunk["model"] = st.model_id;
                end_chunk["choices"] = std::move(choices);
                deferred_final_sse += "data: ";
                Json(std::move(end_chunk)).dump_into(deferred_final_sse);
                deferred_final_sse += "\n\n";

                if (include_usage) {
                    Json::Object usage_chunk;
                    usage_chunk["id"] = req_id_out;
                    usage_chunk["object"] = is_chat ? "chat.completion.chunk" : "text_completion";
                    usage_chunk["created"] = created_out;
                    usage_chunk["model"] = st.model_id;
                    usage_chunk["choices"] = Json::Array{};
                    usage_chunk["usage"] = std::move(usage);
                    deferred_final_sse += "data: ";
                    Json(std::move(usage_chunk)).dump_into(deferred_final_sse);
                    deferred_final_sse += "\n\n";
                }
                deferred_final_sse += "data: [DONE]\n\n";
                conn_ok = send_str(fd, deferred_final_sse);
            }
        } else if (conn_ok && !is_client_disconnected(fd, detect_fin)) {
            Json::Object ch;
            ch["index"] = 0;
            ch["finish_reason"] = finish_reason_out;
            if (is_chat) {
                Json::Object msg;
                msg["role"] = "assistant";
                msg["content"] = (full_content_out.empty() && !emitted_tools_out.empty()) ? Json(nullptr) : Json(full_content_out);
                if (!full_reasoning_out.empty()) msg["reasoning_content"] = full_reasoning_out;
                if (!emitted_tools_out.empty()) {
                    Json::Array tcs;
                    for (const auto& tc : emitted_tools_out) {
                        Json::Object fn;
                        fn["name"] = tc.name;
                        fn["arguments"] = tc.arguments_json;
                        Json::Object jtc;
                        jtc["id"] = tc.id;
                        jtc["type"] = "function";
                        jtc["function"] = std::move(fn);
                        tcs.push_back(Json(std::move(jtc)));
                    }
                    msg["tool_calls"] = std::move(tcs);
                }
                ch["message"] = std::move(msg);
            } else {
                ch["text"] = full_content_out;
            }
            Json::Array choices;
            choices.push_back(Json(std::move(ch)));

            Json::Object resp;
            resp["id"] = req_id_out;
            resp["object"] = is_chat ? "chat.completion" : "text_completion";
            resp["created"] = created_out;
            resp["model"] = st.model_id;
            resp["choices"] = std::move(choices);
            resp["usage"] = std::move(usage);
            conn_ok = send_json_response(fd, 200, "OK", Json(std::move(resp)).dump(), cors,
                                         /*head_only=*/false, /*timeout_ms=*/30000, resp_keep_alive);
        } else {
            conn_ok = false;
        }
    }
    return true;
}

// Idle HTTP/1.1 Keep-Alive connection pool handed back to the kqueue event loop so idle
// keep-alive peers hold zero worker threads while waiting for their next request.
struct IdleKeepAlivePool {
    struct Entry {
        int fd = -1;
        int req_count = 0;
        SteadyClock::time_point idle_since{};
    };
    int kq_fd = -1;
    std::mutex mtx;
    std::vector<Entry> pending_register;
    size_t tracked_count = 0;
    bool closing = false;

    bool park(int& fd, int req_count) {
#ifdef MOMETAL_USE_KQUEUE
        if (fd < 0 || kq_fd < 0) return false;
        {
            std::lock_guard<std::mutex> lk(mtx);
            if (closing || tracked_count >= static_cast<size_t>(MAX_IDLE_KEEPALIVE_CONNS)) {
                return false;
            }
            pending_register.push_back(Entry{fd, req_count, SteadyClock::now()});
            ++tracked_count;
            fd = -1; // Ownership transferred to kqueue loop.
        }
        struct kevent ev{};
        EV_SET(&ev, 1, EVFILT_USER, 0, NOTE_TRIGGER, 0, nullptr);
        (void)kevent(kq_fd, &ev, 1, nullptr, 0, nullptr);
        return true;
#else
        (void)fd;
        (void)req_count;
        return false;
#endif
    }
};

// `slot_id` is the connection's ConnLedger entry, or 0 when the caller did not register one.
void handle_connection(ServerState& st, int fd, bool allow_keep_alive = false,
                       IdleKeepAlivePool* idle_pool = nullptr, int initial_req_count = 0, uint64_t slot_id = 0) {
    struct ConnGuard {
        ServerState& st;
        int& fd;
        uint64_t slot_id;
        ~ConnGuard() {
            // Leave the ledger before closing, so no other thread acts on a reused descriptor number.
            if (slot_id != 0) st.conn_ledger.remove(slot_id);
            if (fd >= 0) {
                close(fd);
                fd = -1;
            }
            st.active_conns.fetch_sub(1, std::memory_order_acq_rel);
        }
    } conn_guard{st, fd, slot_id};

    std::string rx_carry;
    int req_count = initial_req_count;
    bool first_head_read = false;

    while (fd >= 0 && !g_shutdown_requested.load(std::memory_order_relaxed)) {
        std::string method, path, body, err_msg;
        int err_status = 0;
        bool client_keep_alive = false;
        bool clean_eof = false;
        RequestHeaders req_hdr;
        HttpBodyState body_st;

        auto send_read_err = [&](const std::string& cors_hdr = {}) {
            if (err_status != 0) {
                const char* stxt = (err_status == 413) ? "Payload Too Large"
                                 : (err_status == 431) ? "Request Header Fields Too Large"
                                 : (err_status == 417) ? "Expectation Failed"
                                 : (err_status == 408) ? "Request Timeout"
                                 : (err_status == 503) ? "Service Unavailable"
                                 : "Bad Request";
                send_json_response(fd, err_status, stxt, make_openai_error_json(err_msg), cors_hdr);
                drain_and_halfclose_on_error(fd);
            }
        };

        const int hdr_timeout_ms = (req_count > initial_req_count) ? 5000 : 15000;
        const bool head_ok = read_http_headers(fd, rx_carry, method, path, req_hdr, body_st, err_status, err_msg,
                                               client_keep_alive, hdr_timeout_ms, &clean_eof);
        if (!first_head_read) {
            first_head_read = true;
            // The slot may have gone to another peer while this connection was silent. The descriptor is
            // then shut down and already carries a 503.
            if (slot_id != 0 && !st.conn_ledger.head_done(slot_id)) return;
        }
        if (!head_ok) {
            if (!clean_eof) send_read_err();
            return;
        }
        ++req_count;

        // Refuse web pages and unauthenticated callers before reading any request body or sending 100 Continue.
        const std::string cors = allowed_cors_origin(st.cfg, req_hdr.origin);
        if (!is_allowed_host_header(st.cfg, req_hdr.host)) {
            send_json_response(fd, 403, "Forbidden", make_openai_error_json(
                "Host header '" + req_hdr.host + "' is not allowed while the server listens on a loopback address"));
            drain_and_halfclose_on_error(fd);
            return;
        }
        if (!req_hdr.origin.empty() && cors.empty()) {
            send_json_response(fd, 403, "Forbidden", make_openai_error_json(
                "Origin '" + req_hdr.origin + "' is not allowed; start the server with --cors-origin to allow it"));
            drain_and_halfclose_on_error(fd);
            return;
        }
        if (method != "OPTIONS" && !has_valid_api_key(st.cfg, req_hdr)) {
            send_json_response(fd, 401, "Unauthorized",
                               make_openai_error_json("missing or invalid API key", "authentication_error"), cors);
            drain_and_halfclose_on_error(fd);
            return;
        }

        const bool can_keep_alive = allow_keep_alive && client_keep_alive &&
                                    (req_count < MAX_KEEPALIVE_REQUESTS) &&
                                    !g_shutdown_requested.load(std::memory_order_relaxed);

        auto finish_or_park_keepalive = [&](bool sent_ok, bool resp_ka) -> bool {
            if (!sent_ok || !resp_ka || g_shutdown_requested.load(std::memory_order_relaxed)) {
                return false; // close connection
            }
            if (!rx_carry.empty()) {
                return true; // pipelined bytes already buffered: serve next request immediately
            }
            if (idle_pool && idle_pool->park(fd, req_count)) {
                return false; // parked on kqueue; worker exits immediately
            }
            return true; // standalone keep-alive loop (e.g. serve_single_http_connection)
        };

        // Strip optional ?query string from route path
        std::string route = path;
        size_t qm = route.find('?');
        if (qm != std::string::npos) route.resize(qm);

        if (method == "OPTIONS") {
            const bool no_body = (body_st.content_len == 0 && !body_st.chunked);
            const bool ka = can_keep_alive && no_body;
            if (no_body && !body_st.initial_bytes.empty()) {
                rx_carry = std::move(body_st.initial_bytes);
            }
            std::string resp = "HTTP/1.1 204 No Content\r\n";
            if (!cors.empty()) {
                // Allow the headers the client says it will send: SDKs add their own (x-stainless-*, anthropic-*).
                const std::string allow_hdrs = sanitize_cors_request_headers(req_hdr.cors_request_headers);
                resp += cors_header_lines(cors);
                resp += "Access-Control-Allow-Headers: " +
                        (allow_hdrs.empty() ? std::string("Content-Type, Authorization, X-API-Key")
                                            : allow_hdrs) + "\r\n";
                resp += "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n";
                resp += "Access-Control-Max-Age: 600\r\n";
            }
            resp += "Content-Length: 0\r\n";
            resp += ka ? ("Connection: keep-alive\r\nKeep-Alive: timeout=" +
                          std::to_string(KEEPALIVE_IDLE_TIMEOUT_SEC) + ", max=" +
                          std::to_string(MAX_KEEPALIVE_REQUESTS) + "\r\n\r\n")
                       : "Connection: close\r\n\r\n";
            const bool ok = send_str(fd, resp);
            if (!finish_or_park_keepalive(ok, ka)) return;
            continue;
        }

        if (route == "/health") {
            const bool no_body = (body_st.content_len == 0 && !body_st.chunked);
            const bool ka = can_keep_alive && no_body;
            if (no_body && !body_st.initial_bytes.empty()) {
                rx_carry = std::move(body_st.initial_bytes);
            }
            const bool ok = handle_health(st, fd, method, cors, ka);
            if (!finish_or_park_keepalive(ok, ka)) return;
            continue;
        }

        if (route == "/v1/models") {
            const bool no_body = (body_st.content_len == 0 && !body_st.chunked);
            const bool ka = can_keep_alive && no_body;
            if (no_body && !body_st.initial_bytes.empty()) {
                rx_carry = std::move(body_st.initial_bytes);
            }
            const bool ok = handle_models(st, fd, method, cors, ka);
            if (!finish_or_park_keepalive(ok, ka)) return;
            continue;
        }

        const bool is_count_tokens = (method == "POST" && route == "/v1/messages/count_tokens");
        const bool is_prewarm = (method == "POST" && (route == "/v1/messages/prewarm" || route == "/v1/prewarm"));
        const bool is_gen = (method == "POST" &&
                             (route == "/v1/chat/completions" || route == "/v1/completions" || route == "/v1/messages"));
        if (!is_count_tokens && !is_prewarm && !is_gen) {
            send_json_response(fd, 404, "Not Found", make_openai_error_json("not found", "invalid_request_error"), cors);
            drain_and_halfclose_on_error(fd);
            return;
        }

        struct BodyBudgetGuard {
            std::atomic<size_t>& counter;
            size_t reserved = 0;
            void release() {
                if (reserved > 0) {
                    counter.fetch_sub(reserved, std::memory_order_acq_rel);
                    reserved = 0;
                }
            }
            ~BodyBudgetGuard() { release(); }
        } body_budget{st.inflight_body_bytes, 0};

        if (!read_http_body(fd, body_st, body, rx_carry, err_status, err_msg,
                            &st.inflight_body_bytes, ServerState::MAX_TOTAL_INFLIGHT_BODY_BYTES,
                            &body_budget.reserved)) {
            send_read_err(cors);
            return;
        }

        if (st.gemma4 && route != "/v1/chat/completions") {
            // Consume the body first to preserve HTTP keep-alive framing after a 400.
            send_error_response(fd, route.starts_with("/v1/messages"), 400, "Bad Request", "invalid_request_error",
                                "Gemma 4 supports only text POST /v1/chat/completions", cors, can_keep_alive);
            body_budget.release();
            if (!finish_or_park_keepalive(true, can_keep_alive)) return;
            continue;
        }

        if (is_count_tokens) {
            const bool ok = handle_count_tokens(st, fd, body, cors, can_keep_alive);
            body_budget.release();
            if (!finish_or_park_keepalive(ok, can_keep_alive)) return;
            continue;
        }

        // Prewarm endpoints (Anthropic and OpenAI request schemas)
        if (is_prewarm) {
            bool prewarm_ok = true;
            handle_prewarm_request(st, fd, body, route == "/v1/messages/prewarm", client_keep_alive,
                                   cors, can_keep_alive, prewarm_ok);
            body.clear();
            body.shrink_to_fit();
            body_budget.release();
            if (!finish_or_park_keepalive(prewarm_ok, can_keep_alive)) return;
            continue;
        }

        const ApiMode api_mode = (route == "/v1/messages") ? ApiMode::ANTHROPIC_MESSAGES
                               : ((route == "/v1/chat/completions") ? ApiMode::OPENAI_CHAT
                                                                    : ApiMode::OPENAI_COMPLETION);
        GenerationRequest gen(st, fd, api_mode, client_keep_alive, can_keep_alive, cors);
        bool parsed_ok = false;
        try {
            parsed_ok = gen.parse(body);
            body_budget.release();
            if (!parsed_ok) {
                // Validation 400 error was already sent; keep connection alive if negotiated.
                if (!finish_or_park_keepalive(true, can_keep_alive)) return;
                continue;
            }
            if (!gen.run_locked() || !gen.send_response()) return;
        } catch (const std::exception& ex) {
            body_budget.release();
            std::fprintf(stderr, "[mometal] GPU/inference fault on %s: %s (resetting model state)\n",
                         route.c_str(), ex.what());
            {
                auto lk = st.wait_for_inference();
                if (lk.owns_lock() && !st.model.reload_required()) {
                    try { reset_model_state(st); } catch (...) {}
                }
            }
            // HTTP 503 only while no headers are out. An open SSE stream gets one terminal error event instead,
            // after its writer thread has stopped, so the two never interleave.
            if (fd >= 0) {
                const std::string reason = st.model.reload_required()
                    ? reload_message : std::string("GPU inference fault: ") + ex.what();
                if (!gen.headers_sent) {
                    const std::string err_body = gen.is_anthropic
                        ? make_anthropic_error_json(reason, "overloaded_error")
                        : make_openai_error_json(reason, "server_error");
                    send_json_response(fd, 503, "Service Unavailable", err_body, cors);
                    drain_and_halfclose_on_error(fd);
                } else {
                    gen.fail_open_stream("overloaded_error", reason);
                }
            }
            return;
        }

        const bool keep_after_gen = can_keep_alive && gen.conn_ok && !gen.stream && !gen.has_deferred_error;
        bool parked_or_closed = false;
        if (keep_after_gen) {
            if (rx_carry.empty() && idle_pool && idle_pool->park(fd, req_count)) {
                parked_or_closed = true;
            }
        } else {
            // Close the client socket before the optional disk checkpoint below.
            if (fd >= 0) {
                close(fd);
                fd = -1;
            }
            parked_or_closed = true;
        }

        if (gen.want_disk_save && gen.conn_ok &&
            st.urgent_requests.load(std::memory_order_acquire) == 0 &&
            !g_shutdown_requested.load(std::memory_order_relaxed)) {
            ServerState::InferenceLock dlk(st.infer_mtx, std::try_to_lock);
            if (dlk.owns_lock() && !st.model.reload_required() &&
                st.urgent_requests.load(std::memory_order_acquire) == 0 &&
                !g_shutdown_requested.load(std::memory_order_relaxed) &&
                static_cast<int>(st.state_tokens.size()) >= st.cfg.min_disk_cache_tokens &&
                static_cast<int>(st.state_tokens.size()) == st.model.position()) {
                try {
                    st.disk_cache.save(st.model, st.state_tokens, st.state_image_hashes,
                                       /*min_advance_tokens=*/512, /*skip_if_busy=*/true);
                } catch (const std::exception& ex) {
                    std::fprintf(stderr, "[mometal] disk cache save failed: %s\n", ex.what());
                } catch (...) {}
            }
        }

        if (parked_or_closed) return;
    }
}

void validate_cors_origin_config(const ServerConfig& cfg) {
    if (cors_requires_key(cfg.cors_origin, cfg.api_key))
        throw std::runtime_error("A wildcard or null CORS origin requires an API key");
    for (unsigned char c : cfg.cors_origin) {
        if (c == '\r' || c == '\n' || c == '\0') {
            throw std::runtime_error("cors_origin must not contain CR, LF, or NUL characters");
        }
    }
}

} // namespace

void run_http_server(Model& model, const Tokenizer& tok, const ServerConfig& cfg) {
    validate_cors_origin_config(cfg);
    if (cfg.port < 0 || cfg.port > 65535) {
        throw std::runtime_error("Invalid port: " + std::to_string(cfg.port));
    }
    signal(SIGPIPE, SIG_IGN);
    g_shutdown_requested.store(false, std::memory_order_relaxed);
    struct sigaction sa{};
    sa.sa_handler = handle_shutdown_signal;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = 0; // no SA_RESTART, so kevent()/poll() returns on SIGINT/SIGTERM
    sigaction(SIGINT, &sa, nullptr);
    sigaction(SIGTERM, &sa, nullptr);

    std::string bind_host_str = cfg.host;
    if (bind_host_str.size() >= 2 && bind_host_str.front() == '[' && bind_host_str.back() == ']') {
        bind_host_str = bind_host_str.substr(1, bind_host_str.size() - 2);
    }

    addrinfo hints{};
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    hints.ai_flags = AI_PASSIVE;
    const std::string port_str = std::to_string(cfg.port);
    addrinfo* res = nullptr;
    int gai_rc = getaddrinfo(bind_host_str.empty() ? nullptr : bind_host_str.c_str(),
                             port_str.c_str(), &hints, &res);
    if (gai_rc != 0 || res == nullptr) {
        throw std::runtime_error("Invalid host '" + cfg.host + "': " + gai_strerror(gai_rc));
    }
    struct AddrInfoGuard {
        addrinfo* p = nullptr;
        ~AddrInfoGuard() { if (p != nullptr) freeaddrinfo(p); }
    } ai_guard{res};

    int srv = -1;
    int last_err = 0;
    for (addrinfo* rp = res; rp != nullptr; rp = rp->ai_next) {
        int s = socket(rp->ai_family, rp->ai_socktype, rp->ai_protocol);
        if (s < 0) {
            last_err = errno;
            continue;
        }
        int opt = 1;
        setsockopt(s, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));
        if (fcntl(s, F_SETFD, FD_CLOEXEC) != 0) {
            // Best effort
        }
        int fl = fcntl(s, F_GETFL, 0);
        if (fl >= 0) fcntl(s, F_SETFL, fl | O_NONBLOCK);
        if (bind(s, rp->ai_addr, rp->ai_addrlen) == 0) {
            srv = s;
            break;
        }
        last_err = errno;
        close(s);
    }
    if (srv < 0) {
        throw std::runtime_error("bind() failed on " + cfg.host + ":" + port_str +
                                 " (" + std::strerror(last_err) + ")");
    }
    struct SrvFdGuard {
        int& fd;
        ~SrvFdGuard() { if (fd >= 0) { close(fd); fd = -1; } }
    } srv_guard{srv};

    if (listen(srv, 64) < 0) {
        throw std::runtime_error("listen() failed (" + std::string(std::strerror(errno)) + ")");
    }

    // One token at startup, so the mmapped weights are paged in before the first request.
    {
        auto tw0 = std::chrono::steady_clock::now();
        const int warm_tok = (model.info().vocab_size > 100) ? 100 : 0;
        model.forward_greedy(warm_tok);
        model.reset();
        double w_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tw0).count();
        std::fprintf(stderr, "[mometal] GPU warmup complete in %.1f ms\n", w_ms);
    }

    std::string model_id = cfg.model_id.empty() ? model.info().model_dir : cfg.model_id;
    const bool is_ipv6_lit = (bind_host_str.find(':') != std::string::npos);
    std::fprintf(stderr, "[mometal] Serving %s (%s) on http://%s%s%s:%d\n",
                 model_id.c_str(), model.info().arch.c_str(),
                 is_ipv6_lit ? "[" : "", bind_host_str.c_str(), is_ipv6_lit ? "]" : "", cfg.port);

    struct WorkerGate {
        std::mutex mtx;
        std::condition_variable cv;
        int live_threads = 0;
    };
    auto worker_gate = std::make_shared<WorkerGate>();
    auto st = std::make_shared<ServerState>(model, tok, cfg, model_id);
    if (st->infer_mtx.arrival_order())
        std::fprintf(stderr, "[mometal] Waiting requests are served in arrival order (LUNAMICA_TURN_ORDER=1)\n");
    auto idle_pool = std::make_shared<IdleKeepAlivePool>();
    if (st->disk_cache.enabled()) {
        std::fprintf(stderr, "[mometal] Disk prefix cache enabled: %s (min %d tokens)\n",
                     cfg.cache_dir.c_str(), cfg.min_disk_cache_tokens);
    } else if (st->gemma4 && !cfg.cache_dir.empty()) {
        std::fprintf(stderr, "[mometal] Gemma 4 text chat does not support disk prefix caching. Cache disabled.\n");
    }

    int kq = -1;
#ifdef MOMETAL_USE_KQUEUE
    kq = kqueue();
    if (kq >= 0) {
        fcntl(kq, F_SETFD, FD_CLOEXEC);
        struct kevent init_evs[2]{};
        EV_SET(&init_evs[0], static_cast<uintptr_t>(srv), EVFILT_READ, EV_ADD | EV_ENABLE, 0, 0, nullptr);
        EV_SET(&init_evs[1], 1, EVFILT_USER, EV_ADD | EV_CLEAR, 0, 0, nullptr);
        if (kevent(kq, init_evs, 2, nullptr, 0, nullptr) != 0) {
            close(kq);
            kq = -1;
        }
    }
    idle_pool->kq_fd = kq;
#endif
    std::unordered_map<int, IdleKeepAlivePool::Entry> idle_map;

    struct KeepWarmControl {
        std::mutex mtx;
        std::condition_variable cv;
        bool stop = false;
    };
    auto kw_ctrl = std::make_shared<KeepWarmControl>();
    std::thread keep_warm_thread;

    // Joins the keep-warm thread, closes idle keep-alive sockets, and waits for every worker before
    // `model` and `tok` go out of scope, also when an exception unwinds out of the accept loop.
    struct ServerShutdownGuard {
        int& srv_fd;
        int& kq_fd;
        std::shared_ptr<IdleKeepAlivePool>& pool;
        std::unordered_map<int, IdleKeepAlivePool::Entry>& imap;
        std::shared_ptr<WorkerGate>& gate;
        std::shared_ptr<KeepWarmControl>& kw;
        std::thread& kw_thr;
        std::shared_ptr<ServerState>& state;
        Model& model_ref;
        bool completed = false;
        void teardown() {
            g_shutdown_requested.store(true, std::memory_order_relaxed);
            if (srv_fd >= 0) { close(srv_fd); srv_fd = -1; }
            {
                std::lock_guard<std::mutex> lk(kw->mtx);
                kw->stop = true;
            }
            kw->cv.notify_all();
            if (kw_thr.joinable()) kw_thr.join();
            {
                std::lock_guard<std::mutex> lk(pool->mtx);
                pool->closing = true;
                for (auto& e : pool->pending_register) {
                    if (e.fd >= 0) close(e.fd);
                }
                pool->pending_register.clear();
                pool->tracked_count = 0;
            }
            for (auto& kv : imap) {
                if (kv.first >= 0) close(kv.first);
            }
            imap.clear();
            {
                std::unique_lock<std::mutex> lk(gate->mtx);
                gate->cv.wait(lk, [&]() { return gate->live_threads == 0; });
            }
            if (kq_fd >= 0) { close(kq_fd); kq_fd = -1; }
            state.reset();
            try { model_ref.wait_pending_save(); } catch (...) {}
        }
        ~ServerShutdownGuard() {
            if (!completed) teardown();
        }
    } shutdown_guard{srv, kq, idle_pool, idle_map, worker_gate, kw_ctrl, keep_warm_thread, st, model};

    // Keep-warm pings run on their own thread, so the event loop does not wait on Metal or the ANE.
    if (cfg.enable_keep_warm) {
        keep_warm_thread = std::thread([st, kw_ctrl]() {
            int64_t last_keep_warm_ns = std::chrono::steady_clock::now().time_since_epoch().count();
            std::unique_lock<std::mutex> kw_lk(kw_ctrl->mtx);
            while (!kw_ctrl->stop && !g_shutdown_requested.load(std::memory_order_relaxed)) {
                const int64_t now_ns = std::chrono::steady_clock::now().time_since_epoch().count();
                const int64_t end_ns = st->last_req_end_ns.load(std::memory_order_relaxed);
                const int64_t idle_ms = std::max<int64_t>(0, (now_ns - end_ns) / 1000000ll);
                // The thread wakes every 200 ms for 60 s after the last request ended, then every 1 s. keep_warm()
                // runs at most every 750 ms in those 60 s, then every 15 s, and not at all after 15 minutes idle.
                const int sleep_ms = (idle_ms < 60000ll) ? 200 : 1000;
                kw_ctrl->cv.wait_for(kw_lk, std::chrono::milliseconds(sleep_ms), [&]() {
                    return kw_ctrl->stop || g_shutdown_requested.load(std::memory_order_relaxed);
                });
                if (kw_ctrl->stop || g_shutdown_requested.load(std::memory_order_relaxed)) break;
                if (st->urgent_requests.load(std::memory_order_acquire) > 0) continue;

                const int64_t wake_ns = std::chrono::steady_clock::now().time_since_epoch().count();
                const int64_t wake_end_ns = st->last_req_end_ns.load(std::memory_order_relaxed);
                const int64_t wake_idle_ms = (wake_ns - wake_end_ns) / 1000000ll;
                if (wake_idle_ms >= 0 && wake_idle_ms < 900000ll) {
                    const int64_t kw_period_ms = (wake_idle_ms < 60000ll) ? 750ll : 15000ll;
                    const int64_t since_kw_ms = (wake_ns - last_keep_warm_ns) / 1000000ll;
                    if (since_kw_ms >= kw_period_ms && wake_idle_ms >= kw_period_ms) {
                        kw_lk.unlock();
                        {
                            ServerState::InferenceLock lk(st->infer_mtx, std::try_to_lock);
                            if (lk.owns_lock() && !st->model.reload_required() &&
                                !g_shutdown_requested.load(std::memory_order_relaxed) &&
                                st->urgent_requests.load(std::memory_order_acquire) == 0) {
                                last_keep_warm_ns = wake_ns;
                                try {
                                    st->model.keep_warm();
                                } catch (const std::exception& ex) {
                                    std::fprintf(stderr, "[mometal] keep_warm failed: %s\n", ex.what());
                                } catch (...) {
                                    std::fprintf(stderr, "[mometal] keep_warm failed with unknown error\n");
                                }
                            }
                        }
                        kw_lk.lock();
                    }
                }
            }
        });
    }

    auto dispatch_worker = [&](int fd, int prev_reqs) {
        const PeerGroup peer = peer_group_of_fd(fd);
        if (st->active_conns.fetch_add(1, std::memory_order_acq_rel) >= MAX_ACTIVE_CONNS) {
            // Every slot is taken. The peer holding the most slots gives one up if it has a connection that
            // has sent no request head and the newcomer's peer holds fewer. That connection gets a 503 and
            // its worker returns as soon as it sees the shutdown, so the count runs over only briefly.
            const bool made_room = st->conn_ledger.make_room_for(peer, MAX_ACTIVE_CONNS, [](int silent_fd) {
                send_json_response(silent_fd, 503, "Service Unavailable",
                                   make_openai_error_json("too many active connections", "server_error"),
                                   {}, /*head_only=*/false, /*timeout_ms=*/0);
                ::shutdown(silent_fd, SHUT_RDWR);
            });
            if (!made_room) {
                // Reply 503 with a 200 ms send timeout, so the event loop is not held up.
                st->active_conns.fetch_sub(1, std::memory_order_acq_rel);
                send_json_response(fd, 503, "Service Unavailable",
                                   make_openai_error_json("too many active connections", "server_error"),
                                   {}, /*head_only=*/false, /*timeout_ms=*/200);
                close(fd);
                return;
            }
        }
        // A connection handed back by the keep-alive pool has already sent a request.
        const uint64_t slot_id = st->conn_ledger.add(peer, fd, /*awaiting_head=*/prev_reqs == 0);
        {
            std::lock_guard<std::mutex> lk(worker_gate->mtx);
            ++worker_gate->live_threads;
        }
        try {
            IdleKeepAlivePool* pool_ptr = (kq >= 0) ? idle_pool.get() : nullptr;
            std::thread([st, worker_gate, idle_pool, pool_ptr, fd, prev_reqs, slot_id]() mutable {
                struct WorkerExitGuard {
                    std::shared_ptr<ServerState>& state;
                    std::shared_ptr<WorkerGate>& gate;
                    ~WorkerExitGuard() {
                        // Release ServerState before signaling exit, so run_http_server does not return
                        // while a detached thread still holds a reference to model, tok or disk_cache.
                        state.reset();
                        std::lock_guard<std::mutex> lk(gate->mtx);
                        if (--gate->live_threads == 0) {
                            gate->cv.notify_all();
                        }
                    }
                } exit_guard{st, worker_gate};

                try {
                    handle_connection(*st, fd, /*allow_keep_alive=*/true, pool_ptr, prev_reqs, slot_id);
                } catch (const std::exception& ex) {
                    std::fprintf(stderr, "[mometal] Unhandled connection exception: %s\n", ex.what());
                } catch (...) {
                    std::fprintf(stderr, "[mometal] Unhandled unknown connection exception\n");
                }
            }).detach();
        } catch (...) {
            st->conn_ledger.remove(slot_id);
            st->active_conns.fetch_sub(1, std::memory_order_acq_rel);
            close(fd);
            std::lock_guard<std::mutex> lk(worker_gate->mtx);
            if (--worker_gate->live_threads == 0) {
                worker_gate->cv.notify_all();
            }
        }
    };

    auto accept_ready_clients = [&]() {
        while (!g_shutdown_requested.load(std::memory_order_relaxed)) {
            sockaddr_storage cli{};
            socklen_t cli_len = sizeof(cli);
            int fd = accept(srv, reinterpret_cast<sockaddr*>(&cli), &cli_len);
            if (fd < 0) {
                if (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR) break;
                if (errno == EMFILE || errno == ENFILE || errno == ENOBUFS || errno == ENOMEM) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(50));
                }
                break;
            }
            fcntl(fd, F_SETFD, FD_CLOEXEC);
            int nodelay = 1;
            setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &nodelay, sizeof(nodelay));
#ifdef SO_NOSIGPIPE
            int nosig = 1;
            setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &nosig, sizeof(nosig));
#endif
            timeval rtv{15, 0};
            timeval stv{30, 0};
            setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &rtv, sizeof(rtv));
            setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &stv, sizeof(stv));
            dispatch_worker(fd, /*prev_reqs=*/0);
        }
    };

#ifdef MOMETAL_USE_KQUEUE
    if (kq >= 0) {
        constexpr int kMaxEvents = 64;
        struct kevent events[kMaxEvents];
        const struct timespec ts{0, 250000000L}; // 250 ms tick for idle keep-alive sweeps & shutdown checks

        while (!g_shutdown_requested.load(std::memory_order_relaxed)) {
            // Register any keep-alive sockets newly parked by workers.
            {
                std::vector<IdleKeepAlivePool::Entry> to_add;
                {
                    std::lock_guard<std::mutex> lk(idle_pool->mtx);
                    to_add.swap(idle_pool->pending_register);
                }
                for (const auto& entry : to_add) {
                    struct kevent reg{};
                    EV_SET(&reg, static_cast<uintptr_t>(entry.fd), EVFILT_READ,
                           EV_ADD | EV_ENABLE | EV_ONESHOT, 0, 0, nullptr);
                    if (kevent(kq, &reg, 1, nullptr, 0, nullptr) == 0) {
                        idle_map[entry.fd] = entry;
                    } else {
                        close(entry.fd);
                        std::lock_guard<std::mutex> lk(idle_pool->mtx);
                        if (idle_pool->tracked_count > 0) --idle_pool->tracked_count;
                    }
                }
            }

            // Expire idle keep-alive sockets older than KEEPALIVE_IDLE_TIMEOUT_SEC.
            if (!idle_map.empty()) {
                const auto now = SteadyClock::now();
                for (auto it = idle_map.begin(); it != idle_map.end(); ) {
                    if (now - it->second.idle_since >= std::chrono::seconds(KEEPALIVE_IDLE_TIMEOUT_SEC)) {
                        const int exp_fd = it->first;
                        struct kevent del{};
                        EV_SET(&del, static_cast<uintptr_t>(exp_fd), EVFILT_READ, EV_DELETE, 0, 0, nullptr);
                        (void)kevent(kq, &del, 1, nullptr, 0, nullptr);
                        close(exp_fd);
                        it = idle_map.erase(it);
                        std::lock_guard<std::mutex> lk(idle_pool->mtx);
                        if (idle_pool->tracked_count > 0) --idle_pool->tracked_count;
                    } else {
                        ++it;
                    }
                }
            }

            const int nev = kevent(kq, nullptr, 0, events, kMaxEvents, &ts);
            if (g_shutdown_requested.load(std::memory_order_relaxed)) break;
            if (nev <= 0) continue;

            for (int i = 0; i < nev; ++i) {
                const struct kevent& ev = events[i];
                if (ev.filter == EVFILT_USER) continue;
                const int ev_fd = static_cast<int>(ev.ident);
                if (ev_fd == srv) {
                    accept_ready_clients();
                    continue;
                }
                auto it = idle_map.find(ev_fd);
                if (it == idle_map.end()) continue;
                const int prev_reqs = it->second.req_count;
                idle_map.erase(it);
                {
                    std::lock_guard<std::mutex> lk(idle_pool->mtx);
                    if (idle_pool->tracked_count > 0) --idle_pool->tracked_count;
                }
                if ((ev.flags & EV_EOF) && ev.data == 0) {
                    close(ev_fd);
                } else {
                    dispatch_worker(ev_fd, prev_reqs);
                }
            }
        }
    } else
#endif
    {
        while (!g_shutdown_requested.load(std::memory_order_relaxed)) {
            pollfd pfd{};
            pfd.fd = srv;
            pfd.events = POLLIN;
            int pr = poll(&pfd, 1, 250);
            if (g_shutdown_requested.load(std::memory_order_relaxed)) break;
            if (pr <= 0) continue;
            accept_ready_clients();
        }
    }

    int pending = st->active_conns.load(std::memory_order_acquire);
    std::fprintf(stderr, "\n[mometal] Shutting down gracefully (%d active connection(s))...\n", pending);
    shutdown_guard.teardown();
    shutdown_guard.completed = true;
    std::fprintf(stderr, "[mometal] Shutdown complete.\n");
}

void serve_single_http_connection(Model& model, const Tokenizer& tok, const ServerConfig& cfg,
                                  int client_fd, bool allow_keep_alive) {
    if (client_fd < 0) return;
    struct FdGuard {
        int fd = -1;
        ~FdGuard() { if (fd >= 0) close(fd); }
    } fd_guard{client_fd};
    validate_cors_origin_config(cfg);
#ifdef SO_NOSIGPIPE
    int nosig = 1;
    setsockopt(client_fd, SOL_SOCKET, SO_NOSIGPIPE, &nosig, sizeof(nosig));
#endif
    std::string model_id = cfg.model_id.empty() ? "mometal" : cfg.model_id;
    ServerState st(model, tok, cfg, model_id);
    st.active_conns.fetch_add(1, std::memory_order_acq_rel);
    fd_guard.fd = -1; // handle_connection's ConnGuard owns client_fd from here on
    handle_connection(st, client_fd, allow_keep_alive, /*idle_pool=*/nullptr, /*initial_req_count=*/0);
    model.wait_pending_save();
}

} // namespace mi
