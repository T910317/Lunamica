#pragma once

// In-memory index of a .micache directory (issue #11).
//
// PrefixCacheManager::try_restore used to list the whole cache directory and open every file
// shorter than the prompt on each request. This index keeps two things between requests:
//
//  1. The directory listing. It is reused while the directory's mtime is unchanged and the
//     listing was taken well after that mtime (the "racily clean" guard from git: a change in the
//     same timestamp tick as the scan cannot hide a file). After any change, by this process or
//     another, every name is read again, but only new or replaced files are looked up: readdir
//     returns the inode with the name, and a cache file is always renamed into place.
//  2. A probe per file: model hash, token count and a hash of the cached token ids, keyed by
//     file name and checked against the file's inode and size. A probe is only used to *skip* a
//     file that cannot match. A file the probe does not rule out is still opened and compared
//     token by token, so a stale probe can cost a cache miss but never restore a wrong prefix.
//
// Pure C++20 and POSIX, no Model or Metal, so it builds and is tested on Linux.

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <dirent.h>
#include <filesystem>
#include <mutex>
#include <string>
#include <sys/stat.h>
#include <unordered_map>
#include <utility>
#include <vector>

namespace mi {

inline uint64_t micache_index_fnv1a(const void* data, size_t len, uint64_t h = 14695981039346656037ull) {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < len; ++i) {
        h ^= p[i];
        h *= 1099511628211ull;
    }
    return h;
}

class MicacheDirIndex {
public:
    struct File {
        std::filesystem::path path;
        std::string name;
        uint64_t size = 0;
        uint64_t ino = 0;
    };

    struct Probe {
        uint64_t size = 0;
        uint64_t ino = 0;
        uint64_t model_hash = 0;
        uint32_t pos = 0;
        uint64_t tok_hash = 0;
    };

    struct Stats {
        uint64_t scans = 0;    // times the names in the directory were read
        uint64_t reuses = 0;   // listings served from memory
        uint64_t lookups = 0;  // files looked up with lstat because they were new or replaced
    };

    // Margin between the directory mtime and the scan time before a listing is trusted.
    static constexpr std::chrono::seconds kRacyMargin{2};

    // Regular, non-symlink "*.micache" files of at least min_size bytes.
    std::vector<File> list(const std::string& dir, uint64_t min_size) {
        std::lock_guard<std::mutex> lk(mtx_);
        std::error_code ec;
        const auto dir_mtime = std::filesystem::last_write_time(dir, ec);
        const bool known = have_listing_ && dir_ == dir;
        if (known && !ec && dir_mtime == dir_mtime_ && scanned_at_ > dir_mtime_ &&
            scanned_at_ - dir_mtime_ >= kRacyMargin) {
            ++stats_.reuses;
            return filter(min_size);
        }
        // Read the clock and the mtime before the names, so a later change is never taken as covered.
        const auto scanned_at = std::filesystem::file_time_type::clock::now();
        std::unordered_map<std::string, File> before;
        if (known) {
            before.reserve(files_.size());
            for (auto& f : files_) before.emplace(f.name, std::move(f));
        }
        files_.clear();
        const bool complete = read_names(dir, before);
        ++stats_.scans;
        // Forget the probes of files that are gone.
        for (const auto& gone : before) probes_.erase(gone.first);
        dir_ = dir;
        dir_mtime_ = dir_mtime;
        scanned_at_ = scanned_at;
        // A failed mtime read or iteration error means the listing must not be reused.
        have_listing_ = !ec && complete;
        return filter(min_size);
    }

    void record(const File& f, uint64_t model_hash, uint32_t pos, const int* tokens) {
        const uint64_t th = micache_index_fnv1a(tokens, static_cast<size_t>(pos) * sizeof(int));
        std::lock_guard<std::mutex> lk(mtx_);
        probes_[f.name] = Probe{f.size, f.ino, model_hash, pos, th};
    }

    // A copy of the probe for f, if one exists for the same inode and size.
    bool probe(const File& f, Probe& out) const {
        std::lock_guard<std::mutex> lk(mtx_);
        auto it = probes_.find(f.name);
        if (it == probes_.end() || it->second.size != f.size || it->second.ino != f.ino) return false;
        out = it->second;
        return true;
    }

    Stats stats() const {
        std::lock_guard<std::mutex> lk(mtx_);
        return stats_;
    }

private:
    // Fills files_ from the directory. A name with an unchanged inode moves over from `before`, which keeps
    // the names that are gone. Returns false if the directory could not be read to the end.
    bool read_names(const std::string& dir, std::unordered_map<std::string, File>& before) {
        static const std::string kSuffix = ".micache";
        DIR* d = ::opendir(dir.c_str());
        if (!d) return false;
        bool complete = false;
        for (;;) {
            errno = 0;
            const struct dirent* e = ::readdir(d);
            if (!e) {
                complete = errno == 0;
                break;
            }
            std::string name = e->d_name;
            if (name.size() <= kSuffix.size() ||
                name.compare(name.size() - kSuffix.size(), kSuffix.size(), kSuffix) != 0) {
                continue;
            }
            const auto it = before.find(name);
            if (it != before.end() && it->second.ino == static_cast<uint64_t>(e->d_ino)) {
                files_.push_back(std::move(it->second));
                before.erase(it);
                continue;
            }
            const std::filesystem::path path = std::filesystem::path(dir) / name;
            struct stat st{};
            ++stats_.lookups;
            if (::lstat(path.c_str(), &st) != 0 || !S_ISREG(st.st_mode)) continue;
            if (it != before.end()) before.erase(it);
            files_.push_back(File{path, std::move(name), static_cast<uint64_t>(st.st_size),
                                  static_cast<uint64_t>(st.st_ino)});
        }
        ::closedir(d);
        return complete;
    }

    std::vector<File> filter(uint64_t min_size) const {
        std::vector<File> out;
        out.reserve(files_.size());
        for (const auto& f : files_) {
            if (f.size >= min_size) out.push_back(f);
        }
        return out;
    }

    mutable std::mutex mtx_;
    std::string dir_;
    std::filesystem::file_time_type dir_mtime_{};
    std::filesystem::file_time_type scanned_at_{};
    bool have_listing_ = false;
    std::vector<File> files_;
    std::unordered_map<std::string, Probe> probes_;
    Stats stats_;
};

// Hashes of prompt[0:len) for every len in lens, in one pass over the prompt.
// Matches micache_index_fnv1a(prompt.data(), len * sizeof(int)).
inline std::unordered_map<uint32_t, uint64_t> micache_prefix_hashes(const std::vector<int>& prompt,
                                                                     std::vector<uint32_t> lens) {
    std::sort(lens.begin(), lens.end());
    lens.erase(std::unique(lens.begin(), lens.end()), lens.end());
    std::unordered_map<uint32_t, uint64_t> out;
    uint64_t h = 14695981039346656037ull;
    size_t done = 0;
    for (uint32_t len : lens) {
        if (len > prompt.size()) break;
        h = micache_index_fnv1a(prompt.data() + done, (len - done) * sizeof(int), h);
        done = len;
        out[len] = h;
    }
    return out;
}

} // namespace mi
