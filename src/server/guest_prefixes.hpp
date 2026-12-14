#pragma once

#include <cstddef>
#include <map>
#include <mutex>
#include <vector>

namespace mi::server_detail {

// Optional short-tool hint only. Own the bounded token keys, never references
// to a request. No model or scheduler calls while holding this lock.
class GuestPrefixes {
    std::mutex mutex;
    std::map<std::vector<int>, unsigned> counts;

public:
    class Wait {
        GuestPrefixes& group;
        std::vector<int> key;

    public:
        Wait(GuestPrefixes& g, const std::vector<int>& prompt, std::size_t cut) : group(g) {
            if (cut < 128 || cut >= prompt.size() || prompt.size() > 512) return;
            key.assign(prompt.begin(), prompt.begin() + cut);
            std::lock_guard<std::mutex> lock(group.mutex);
            ++group.counts[key];
        }
        Wait(const Wait&) = delete;
        Wait& operator=(const Wait&) = delete;
        // Keep the implicit cut for a same-prefix peer or the last guest.
        bool take() {
            if (key.empty()) return false;
            std::lock_guard<std::mutex> lock(group.mutex);
            auto it = group.counts.find(key);
            key.clear();
            if (--it->second != 0) return false;
            group.counts.erase(it);
            return !group.counts.empty();
        }
        ~Wait() { take(); }
    };
};

} // namespace mi::server_detail
