#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>

namespace mi {

// All operations run under infer_mtx. A parked request owns only a number,
// never a slot pointer. Expiry or a higher-priority replacement is allowed.
struct SnapshotHold {
    uint64_t generation = 0;
    uint32_t readers = 0;
};

// A different split can change scores in long free-form generation. Limit
// the research hint to explicitly short requests, never truncate an output.
inline bool allow_document_tail(int output_limit) noexcept {
    return output_limit > 0 && output_limit <= 24;
}

// Scope the hint to a server-confirmed commit. A single new short
// request or the final suffix *after* the snapshot must remain unaffected.
inline int ane_continuation(const char* flag, int from, int to, int committed,
                            int branch, int limit, bool eligible) noexcept {
    if (!eligible || !flag || (flag[0]!='2' && flag[0]!='3') || flag[1]!='\0' ||
        committed<6144 || from!=committed || to!=branch || limit<=0 || limit>64 ||
        to<=from || to-from<3072 || to-from>4096) return 0;
    return flag[0]-'0';
}

// Single-message document followed by a variable question. A hint only:
// the model must still verify every token and the complete state on restore.
// Reserve at least 128 tail tokens, align to 32-token pages, and never
// schedule this cut on a hot/partial replay or in front of a waiting peer.
inline int document_checkpoint(int from, int committed, int prompt, bool waiting, int chunk) noexcept {
    if (waiting || from != 0 || committed <= 0 || prompt < 8192 + 128 ||
        committed >= prompt || chunk <= 0) return 0;
    const int cut = (prompt - 128) / 32 * 32;
    return cut > committed && cut - committed <= chunk ? cut : 0;
}

// An explicit group trial can take a document checkpoint while at most
// three *known* independent long lookups wait. The caller owns prefix_mtx
// for this entire check. No pointer or data from a peer ever leaves it.
template<class Tokens, class Queue>
bool distinct_document_wave(const Tokens& current, const Queue& queued, int urgent,
                            size_t lookups, bool has_short, int context) noexcept {
    if (has_short || urgent<=0 || urgent>3 || size_t(urgent)!=queued.size() ||
        lookups!=queued.size() || context<=0) return false;
    size_t left=static_cast<size_t>(context);
    const auto fits=[&](const auto& ids) {
        if (ids.size()<8320 || ids.size()>left || left-ids.size()<256) return false;
        left-=ids.size()+256;
        return true;
    };
    if (!fits(current)) return false;
    for (size_t i=0; i<queued.size(); ++i) {
        const auto* next=queued[i];
        if (!next || !fits(*next)) return false;
        const auto common=[&](const auto& other) {
            return std::equal(other.begin(),other.begin()+256,next->begin());
        };
        if (common(current)) return false;
        for (size_t j=0; j<i; ++j) if (common(*queued[j])) return false;
    }
    return true;
}

// Reuse a completed, naturally occurring checkpoint preceding a chat
// history cut. No extra prefill split and no change to the scheduler.
inline bool edit_checkpoint(int from, int at, int branch, size_t history, size_t prompt,
                            bool waiting) noexcept {
    return !waiting && from >= 0 && at > from && at - from >= 8192 &&
           branch > at && branch - at <= 6144 && size_t(branch) == history &&
           history < prompt && prompt - history >= 2;
}

// The edit slot is independent of the ordinary ring. Only reserve it if
// the budget covers the complete ring plus one more state buffer.
template<class Ring>
bool edit_snapshot_room(const Ring& ring, size_t ordinary_limit, size_t budget, bool pressure) noexcept {
    if (pressure || ordinary_limit == 0 || ring.size() > ordinary_limit || budget <= ordinary_limit) return false;
    for (const auto& entry : ring) {
        if (entry.hold.readers || entry.transient) return false;
    }
    return true;
}

// Even if some pages are shared, budget both prefixes in full and
// reserve 256 tokens per tail (up to 159 prompt + 24 output + page slack).
// Other live contexts still take precedence via ordinary KV eviction.
inline bool document_pair_fits(int old, int next, int context) noexcept {
    return old > 0 && next > 0 && int64_t(old) + int64_t(next) + 512 <= context;
}

// A second document may borrow another state buffer, never an ordinary
// slot or another context's edit. Subtract only after testing the bound.
inline bool keep_document_pair(const char* flag, bool next_document, bool previous_document,
                               bool parent, bool pressure, size_t ordinary, size_t budget) noexcept {
    return flag && flag[0] == '1' && flag[1] == '\0' && next_document && previous_document &&
           parent && !pressure && ordinary && budget > ordinary && budget - ordinary >= 2;
}

// Depth is an upper bound, never an entitlement. Absent the pair
// opt-in the historical single-slot implementation is unchanged.
inline int document_slots(const char* flag, const char* depth) noexcept {
    if (!flag || flag[0]!='1' || flag[1]!='\0') return 1;
    if (depth && (depth[0]=='3' || depth[0]=='4') && depth[1]=='\0') return depth[0]-'0';
    return 2;
}

struct DocumentBudget {
    int left;
    int64_t tokens;
    bool reserve(int prefix) noexcept {
        const int64_t need = int64_t(prefix) + 256;
        if (left<=0 || prefix<=0 || need>tokens) return false;
        --left;
        tokens-=need;
        return true;
    }
};

inline DocumentBudget document_budget(int depth, size_t ordinary, size_t budget,
                                      int context, int next) noexcept {
    if (depth<2 || depth>4 || !ordinary || ordinary>=budget || next<=0)
        return {0,0};
    return {static_cast<int>(std::min<size_t>(depth, budget-ordinary))-1, int64_t(context)-next-256};
}

// Rotate only the selected state to the front. Both the save and the
// restore path move the handles and their page ownership as one unit.
template<class Slot, class Array>
void promote_document(Slot& current, Array& previous, size_t i) noexcept {
    if (i >= previous.size()) return;
    for (; i>0; --i) std::swap(previous[i],previous[i-1]);
    std::swap(current,previous[0]);
}

// Only valid while a normal text snapshot still owns this exact path.
// A normal duplicate supersedes the optional copy, even if it is older.
template<class Ring, class Slot>
bool edit_has_parent(const Ring& ring, const Slot& edit) noexcept {
    if (!edit.valid || edit.position <= 0 || size_t(edit.position) != edit.tokens.size() ||
        !edit.image_hashes.empty()) return false;
    bool parent = false;
    for (const auto& s : ring) {
        if (!s.valid || s.transient || s.rope_delta != edit.rope_delta || s.position < edit.position ||
            size_t(s.position) != s.tokens.size() || !s.image_hashes.empty()) continue;
        if (parent && s.position > edit.position) continue;
        if (!std::equal(edit.tokens.begin(), edit.tokens.end(), s.tokens.begin())) continue;
        if (s.position == edit.position) return false;
        parent = true;
    }
    return parent;
}

template<class Slot, class Tokens>
bool edit_matches(const Slot& edit, const Tokens& target, bool images) noexcept {
    return edit.valid && !images && edit.position > 0 && size_t(edit.position) == edit.tokens.size() &&
           edit.tokens.size() < target.size() && std::equal(edit.tokens.begin(), edit.tokens.end(), target.begin());
}

// The oldest document can still be waiting in the same wave. For a full
// four-slot set only, prefer replacing a unique similar version when all
// three other entries would fit. This is an eviction hint only. Restores
// always check the complete prefix and parent, including all edited tokens.
template<class Ring, class Slot, class Array, class Tokens>
int revised_document_slot(const Ring& ring, const Slot& current, const Array& prior,
                          const Tokens& incoming, int rope, DocumentBudget room) noexcept {
    constexpr size_t anchor = 8192;
    if (prior.size() != 3 || room.left != 3 || incoming.size() <= anchor) return -1;
    int same = -1;
    for (int i = 0; i < 4; ++i) {
        const auto& entry = i ? prior[i - 1] : current;
        if (!entry.valid || entry.position <= 0 || size_t(entry.position) != incoming.size() ||
            entry.tokens.size() != incoming.size() || entry.rope_delta != rope ||
            !entry.image_hashes.empty() || entry.transient) return -1;
        if (!std::equal(incoming.begin(), incoming.begin() + anchor, entry.tokens.begin())) continue;
        if (same >= 0 || entry.tokens == incoming) return -1;
        same = i;
    }
    if (same < 0) return -1;
    for (int i = 0; i < 4; ++i) {
        const auto& entry = i ? prior[i - 1] : current;
        if ((i != same && !room.reserve(entry.position)) || !edit_has_parent(ring, entry)) return -1;
    }
    return same;
}

// Keep only the use sequence of a positively identified old parent.
// Touching or recycling the ordinary slot automatically invalidates it.
using SupersededParents = std::array<uint64_t, 6>;

template<class Ring, class Slot>
void remember_replaced_parents(SupersededParents& tags, const Ring& ring, const Slot& old) noexcept {
    if (ring.size() != tags.size() || !old.valid || !old.image_hashes.empty() ||
        old.position <= 0 || size_t(old.position) != old.tokens.size()) return;
    for (size_t i = 0; i < ring.size(); ++i) {
        const auto& s = ring[i];
        if (s.valid && !s.transient && !s.hold.readers && s.pin_priority == 1 &&
            s.rope_delta == old.rope_delta && s.position > old.position &&
            s.position - old.position <= 256 && size_t(s.position) == s.tokens.size() &&
            s.image_hashes.empty() && edit_matches(old, s.tokens, false))
            tags[i] = s.last_used_seq;
    }
}

// An optional tie-break for four rotating documents. Each short turn can
// have two ordinary snapshots (N-1 and post-reply), but the ring holds six.
// Only prefer a redundant parent over a sole one. Never evict unrelated
// chat or a higher-priority entry. Failure returns the original choice.
template<class Ring, class Slot, class Array, class Tokens>
size_t retain_one_parent(const Ring& ring, size_t selected, const Slot& current,
                         const Array& prior, const Tokens& incoming, int rope,
                         const SupersededParents& superseded = {}) noexcept {
    if (selected >= ring.size() || ring.size() != 6 || prior.size() != 3 ||
        ring[selected].pin_priority != 1 || !current.valid) return selected;
    for (const auto& s : prior) if (!s.valid) return selected;
    for (const auto& s : ring)
        if (!s.valid || s.transient || s.hold.readers) return selected;
    auto matches = [&](const Tokens& tokens, int delta) {
        unsigned mask = 0;
        auto test = [&](const Slot& doc, unsigned bit) {
            if (doc.rope_delta == delta && doc.image_hashes.empty() &&
                tokens.size() > doc.tokens.size() && tokens.size() - doc.tokens.size() <= 256 &&
                edit_matches(doc, tokens, false)) mask |= bit;
        };
        test(current, 1u);
        for (size_t i = 0; i < prior.size(); ++i) test(prior[i], 2u << i);
        return mask;
    };
    const unsigned writing = matches(incoming, rope);
    if (!writing) return selected;
    unsigned refs[6] = {};
    for (size_t i = 0; i < ring.size(); ++i) {
        const auto& s = ring[i];
        if (s.image_hashes.empty() && s.position > 0 && size_t(s.position) == s.tokens.size())
            refs[i] = matches(s.tokens, s.rope_delta);
    }
    auto needed = [&](size_t i) {
        unsigned rest = writing;
        for (size_t j = 0; j < ring.size(); ++j) if (i != j) rest |= refs[j];
        return (refs[i] & ~rest) != 0u;
    };
    if (!needed(selected)) return selected;
    size_t best = ring.size();
    for (size_t i = 0; i < ring.size(); ++i) {
        const bool replaced = superseded[i] && superseded[i] == ring[i].last_used_seq;
        if ((!refs[i] && !replaced) || ring[i].pin_priority != 1 || needed(i)) continue;
        if (best == ring.size() || ring[i].last_used_seq < ring[best].last_used_seq) best = i;
    }
    return best == ring.size() ? selected : best;
}

// Ordinary candidates are already sorted. Keep longer and equally long
// ordinary candidates first, with a shorter root available on blit failure.
template<class Ring, class Candidates>
void insert_edit_candidate(const Ring& ring, Candidates& ranked, int position) {
    const auto at = std::find_if(ranked.begin(), ranked.end(), [&](size_t i) {
        return ring[i].position < position;
    });
    ranked.insert(at, ring.size()); // one-past-end denotes the independent slot
}

// A host checkpoint is pinned only while the host lends out the model.
// This tag is independent of LRU touches and parked-reader generations.
// Nothing here owns a slot, a command buffer, or a KV page.
template<class Slot>
uint64_t tag_checkpoint(Slot& slot, uint64_t& serial) noexcept {
    slot.transient = serial == UINT64_MAX ? 0 : ++serial;
    return slot.transient;
}

template<class Slot>
void retain_snapshot(Slot& slot, int priority) noexcept {
    slot.transient = 0; // another save now relies on this exact prefix
    if (slot.pin_priority < priority) slot.pin_priority = priority;
}

template<class Ring>
bool retire_checkpoint(Ring& ring, uint64_t token) noexcept {
    if (!token) return false;
    for (auto& slot : ring) {
        if (slot.transient != token) continue;
        slot.transient = 0;
        if (!slot.valid || slot.pin_priority != 2 || slot.hold.readers) return false;
        slot.pin_priority = 0;
        return true;
    }
    return false;
}

template<class Model>
class ScopedYieldSnapshot {
    Model& owner;
    const uint64_t token;
public:
    ScopedYieldSnapshot(Model& model, uint64_t id) noexcept : owner(model), token(id) {}
    ScopedYieldSnapshot(const ScopedYieldSnapshot&) = delete;
    ScopedYieldSnapshot& operator=(const ScopedYieldSnapshot&) = delete;
    ~ScopedYieldSnapshot() {
        if (token) owner.finish_yield_snapshot(token);
    }
};

template<class Ring>
uint64_t hold_latest(Ring& ring, uint64_t seq) noexcept {
    if (!seq) return 0;
    for (auto& slot : ring) {
        if (!slot.valid || slot.last_used_seq != seq) continue;
        auto& hold = slot.hold;
        if (hold.readers == UINT32_MAX) return 0;
        if (!hold.readers) hold.generation = seq;
        ++hold.readers;
        return hold.generation;
    }
    return 0;
}

template<class Ring>
void release_hold(Ring& ring, uint64_t generation) noexcept {
    for (auto& slot : ring) {
        auto& hold = slot.hold;
        if (hold.readers && hold.generation == generation) {
            if (!--hold.readers) hold.generation = 0;
            return;
        }
    }
}

// Do not sacrifice a branch checkpoint to save a regular chat prefix.
// If all replaceable slots are in use, decline this optional save.
template<class Ring>
size_t avoid_parked(const Ring& ring, size_t selected, int priority) noexcept {
    if (priority >= 2 || !ring[selected].valid || !ring[selected].hold.readers) return selected;
    size_t best = ring.size();
    for (size_t i = 0; i < ring.size(); ++i) {
        const auto& slot = ring[i];
        if (!slot.valid) return i;
        if (slot.hold.readers || slot.pin_priority >= 2) continue;
        if (best == ring.size() || slot.pin_priority < ring[best].pin_priority ||
            (slot.pin_priority == ring[best].pin_priority && slot.last_used_seq < ring[best].last_used_seq))
            best = i;
    }
    return best;
}

template<class Model>
class ScopedSnapshotHold {
    Model& owner;
    uint64_t generation;
public:
    ScopedSnapshotHold(Model& model, bool enabled)
        : owner(model), generation(enabled ? owner.hold_latest_snapshot() : 0) {}
    ScopedSnapshotHold(const ScopedSnapshotHold&) = delete;
    ScopedSnapshotHold& operator=(const ScopedSnapshotHold&) = delete;
    ~ScopedSnapshotHold() {
        if (generation) owner.release_snapshot_hold(generation);
    }
};

} // namespace mi
