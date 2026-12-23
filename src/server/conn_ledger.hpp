// ConnLedger: which peer holds each connection slot, and which connections have sent no request head yet.
#pragma once

#include <compare>
#include <cstdint>
#include <cstring>
#include <map>
#include <mutex>
#include <netinet/in.h>
#include <sys/socket.h>

namespace mi::server_detail {

// Peers are grouped by IPv4 address or by IPv6 /64. An IPv4-mapped IPv6 address counts as its IPv4 address.
// Every other socket family, and a peer whose address cannot be read, share one group.
struct PeerGroup {
    uint8_t kind = 0; // 0 unknown, 4 IPv4, 6 IPv6
    uint64_t bits = 0;
    friend bool operator==(const PeerGroup&, const PeerGroup&) = default;
    friend auto operator<=>(const PeerGroup&, const PeerGroup&) = default;
};

inline PeerGroup peer_group_of(const sockaddr_storage& addr) {
    if (addr.ss_family == AF_INET) {
        sockaddr_in in4{};
        std::memcpy(&in4, &addr, sizeof(in4));
        return PeerGroup{4, ntohl(in4.sin_addr.s_addr)};
    }
    if (addr.ss_family == AF_INET6) {
        sockaddr_in6 in6{};
        std::memcpy(&in6, &addr, sizeof(in6));
        const uint8_t* a = in6.sin6_addr.s6_addr;
        static constexpr uint8_t kMapped[12] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xff, 0xff};
        if (std::memcmp(a, kMapped, sizeof(kMapped)) == 0) {
            return PeerGroup{4, (uint64_t{a[12]} << 24) | (uint64_t{a[13]} << 16) | (uint64_t{a[14]} << 8) | a[15]};
        }
        uint64_t prefix = 0;
        for (int i = 0; i < 8; ++i) prefix = (prefix << 8) | a[i];
        return PeerGroup{6, prefix};
    }
    return PeerGroup{};
}

inline PeerGroup peer_group_of_fd(int fd) {
    sockaddr_storage addr{};
    socklen_t len = sizeof(addr);
    if (::getpeername(fd, reinterpret_cast<sockaddr*>(&addr), &len) != 0) return PeerGroup{};
    return peer_group_of(addr);
}

// Each connection that holds a slot has one entry, from dispatch until its worker returns.
//
// A connection that has sent no request head costs its peer nothing, so a peer could hold every slot with
// silent connections until the header deadline. make_room_for() lets a newcomer take over one such slot when
// all are taken. Only the group holding the most slots can lose one, and only to a group holding fewer.
// A single group can never displace its own connections, so a server with one client address behaves as before.
class ConnLedger {
public:
    // Registers a connection and returns its id. `awaiting_head` is true for a connection that has sent no
    // request head yet.
    uint64_t add(const PeerGroup& group, int fd, bool awaiting_head) {
        std::lock_guard<std::mutex> lk(mtx_);
        const uint64_t id = next_id_++;
        entries_.emplace(id, Entry{group, fd, awaiting_head, false});
        ++held_[group];
        return id;
    }

    // Records that the first read of a request head has returned. Returns false when the slot was given to
    // another peer in the meantime. The descriptor is then shut down and the caller must not write to it.
    bool head_done(uint64_t id) {
        std::lock_guard<std::mutex> lk(mtx_);
        const auto it = entries_.find(id);
        if (it == entries_.end()) return true;
        it->second.awaiting_head = false;
        return !it->second.given_up;
    }

    // Removes a connection. Call it before closing the descriptor, so make_room_for() never acts on a
    // descriptor number that has been reused.
    void remove(uint64_t id) {
        std::lock_guard<std::mutex> lk(mtx_);
        const auto it = entries_.find(id);
        if (it == entries_.end()) return;
        if (it->second.given_up) --giving_up_;
        const auto held = held_.find(it->second.group);
        if (held != held_.end() && --held->second <= 0) held_.erase(held);
        entries_.erase(it);
    }

    // Gives up one slot for a newcomer from `newcomer`. The slot comes from the group that holds the most
    // slots among those with a connection still awaiting its head, and only if that group holds more than
    // the newcomer's group. The oldest such connection of that group is chosen. `give_up(fd)` runs under the
    // ledger lock and must shut the descriptor down without blocking. At most `max_handovers` given-up
    // connections may be waiting for their workers to return. Returns true when a slot was given up.
    template <typename GiveUp>
    bool make_room_for(const PeerGroup& newcomer, int max_handovers, GiveUp&& give_up) {
        std::lock_guard<std::mutex> lk(mtx_);
        if (giving_up_ >= max_handovers) return false;
        const auto mine = held_.find(newcomer);
        const int newcomer_held = (mine == held_.end()) ? 0 : mine->second;
        Entry* victim = nullptr;
        int victim_held = newcomer_held;
        for (auto& [id, entry] : entries_) { // ids ascend, so older connections come first
            (void)id;
            if (!entry.awaiting_head || entry.given_up) continue;
            const int held = held_[entry.group];
            if (held > victim_held) {
                victim = &entry;
                victim_held = held;
            }
        }
        if (!victim) return false;
        victim->given_up = true;
        victim->awaiting_head = false;
        ++giving_up_;
        give_up(victim->fd);
        return true;
    }

    int held_by(const PeerGroup& group) {
        std::lock_guard<std::mutex> lk(mtx_);
        const auto it = held_.find(group);
        return (it == held_.end()) ? 0 : it->second;
    }

private:
    struct Entry {
        PeerGroup group;
        int fd = -1;
        bool awaiting_head = false;
        bool given_up = false;
    };

    std::mutex mtx_;
    std::map<uint64_t, Entry> entries_;
    std::map<PeerGroup, int> held_;
    uint64_t next_id_ = 1;
    int giving_up_ = 0;
};

} // namespace mi::server_detail
