// Clean-room Apache-2.0 header-only Two-Tier Learned Persistent Prefix Cache (LPC, C++20).
// Wire-identical to Python `flash_loop/lpc_cache.py` (`FLPC0001`/`FLPC0002`, 4 KiB-aligned):
//   [8B magic][8B uint64_le header_len][UTF-8 JSON header][int32_le token_ids][0-pad 4KiB][payload]
#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <new>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cerrno>
#endif

namespace flash_loop {

inline constexpr char kLpcMagic[8] = {'F', 'L', 'P', 'C', '0', '0', '0', '1'};
inline constexpr char kLpcMagicV2[8] = {'F', 'L', 'P', 'C', '0', '0', '0', '2'};
inline constexpr std::size_t kLpcAlign = 4096;

enum class LpcSlabKind : std::uint8_t { Unified = 0, Trunk = 1, Cortex = 2 };

[[nodiscard]] inline std::string_view lpc_slab_kind_name(LpcSlabKind kind) noexcept {
    if (kind == LpcSlabKind::Trunk) return "TRUNK_SLAB";
    if (kind == LpcSlabKind::Cortex) return "CORTEX_SLAB";
    return "UNIFIED";
}

[[nodiscard]] inline std::optional<LpcSlabKind> parse_lpc_slab_kind(std::string_view s) noexcept {
    if (s == "TRUNK_SLAB") return LpcSlabKind::Trunk;
    if (s == "CORTEX_SLAB") return LpcSlabKind::Cortex;
    if (s == "UNIFIED") return LpcSlabKind::Unified;
    return std::nullopt;
}

struct LpcConfig {
    std::filesystem::path nvme_dir;
    std::size_t nvme_budget_bytes = std::size_t{32} << 30u;
    std::size_t ram_budget_bytes = std::size_t{4} << 30u;
    std::size_t min_tokens = 512;
    int io_threads = 4;
    bool use_o_direct = true;
    std::size_t io_chunk_bytes = std::size_t{16} << 20u;
};

struct LpcTensorView {
    std::string name;
    std::string dtype;
    std::vector<std::int64_t> shape;
    const void* data = nullptr;
    void* mutable_data = nullptr;
    std::size_t nbytes = 0;
};

struct LpcStats {
    std::uint64_t ram_hits = 0;
    std::uint64_t nvme_hits = 0;
    std::uint64_t misses = 0;
    std::uint64_t saves = 0;
    std::uint64_t evictions = 0;
    std::uint64_t bytes_read_ram = 0;
    std::uint64_t bytes_read_nvme = 0;
    std::uint64_t bytes_written_nvme = 0;
    double last_read_seconds = 0.0;
    double last_write_seconds = 0.0;
};

namespace detail {

inline constexpr std::uint64_t kFnvBasis = 14695981039346656037ULL;
inline constexpr std::uint64_t kFnvPrime = 1099511628211ULL;

struct KeyMeta {
    std::string_view model;
    std::string_view kv;
    std::string_view loop;
};

[[nodiscard]] inline std::size_t align_up(std::size_t n, std::size_t a) noexcept {
    return ((n + a - 1u) / a) * a;
}
[[nodiscard]] inline std::uint64_t mix64(std::uint64_t x) noexcept {
    x = (x ^ (x >> 33u)) * 0xff51afd7ed558ccdULL;
    x = (x ^ (x >> 33u)) * 0xc4ceb9fe1a85ec53ULL;
    return x ^ (x >> 33u);
}
[[nodiscard]] inline std::uint64_t fnv_step(std::uint64_t h, std::int32_t tok) noexcept {
    return (h ^ static_cast<std::uint64_t>(static_cast<std::uint32_t>(tok))) * kFnvPrime;
}
[[nodiscard]] inline std::uint64_t hash_meta(const KeyMeta& m) noexcept {
    std::uint64_t h = kFnvBasis;
    for (const std::string_view sv : {m.model, m.kv, m.loop}) {
        for (const char c : sv) h = (h ^ static_cast<unsigned char>(c)) * kFnvPrime;
        h = (h ^ 0xFFu) * kFnvPrime;
    }
    return h;
}

// Standalone FIPS 180-4 SHA-256 (zero OpenSSL dep, bit-exact with Python hashlib.sha256).
class Sha256 {
public:
    Sha256() noexcept = default;
    void update(const void* data, std::size_t len) noexcept {
        const auto* p = static_cast<const std::uint8_t*>(data);
        for (std::size_t i = 0; i < len; ++i) {
            buf_[buflen_++] = p[i];
            if (buflen_ == 64u) {
                transform(buf_.data());
                bitlen_ += 512u;
                buflen_ = 0;
            }
        }
    }
    void update(std::string_view sv) noexcept { update(sv.data(), sv.size()); }

    [[nodiscard]] std::string hex(std::size_t max_chars = 64u) noexcept {
        std::size_t i = buflen_;
        buf_[i++] = 0x80u;
        if (buflen_ >= 56u) {
            while (i < 64u) buf_[i++] = 0;
            transform(buf_.data());
            i = 0;
        }
        while (i < 56u) buf_[i++] = 0;
        bitlen_ += static_cast<std::uint64_t>(buflen_) * 8u;
        for (int b = 0; b < 8; ++b) {
            buf_[63 - b] = static_cast<std::uint8_t>((bitlen_ >> (b * 8)) & 0xffu);
        }
        transform(buf_.data());
        static constexpr char kHex[] = "0123456789abcdef";
        std::string s;
        s.reserve(std::min<std::size_t>(64u, max_chars));
        for (std::size_t j = 0; j < 8u && s.size() < max_chars; ++j) {
            for (int sh = 28; sh >= 0 && s.size() < max_chars; sh -= 4) {
                s.push_back(kHex[(state_[j] >> sh) & 0xfu]);
            }
        }
        return s;
    }

private:
    [[nodiscard]] static std::uint32_t rotr(std::uint32_t x, std::uint32_t n) noexcept {
        return (x >> n) | (x << (32u - n));
    }
    void transform(const std::uint8_t block[64]) noexcept {
        static constexpr std::array<std::uint32_t, 64> k = {
            0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u,
            0x923f82a4u, 0xab1c5ed5u, 0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
            0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u, 0xe49b69c1u, 0xefbe4786u,
            0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
            0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u,
            0x06ca6351u, 0x14292967u, 0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
            0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u, 0xa2bfe8a1u, 0xa81a664bu,
            0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
            0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au,
            0x5b9cca4fu, 0x682e6ff3u, 0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
            0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};
        std::array<std::uint32_t, 64> m{};
        for (std::size_t i = 0; i < 16u; ++i) {
            m[i] = (static_cast<std::uint32_t>(block[i * 4u]) << 24u) |
                   (static_cast<std::uint32_t>(block[i * 4u + 1u]) << 16u) |
                   (static_cast<std::uint32_t>(block[i * 4u + 2u]) << 8u) |
                   static_cast<std::uint32_t>(block[i * 4u + 3u]);
        }
        for (std::size_t i = 16u; i < 64u; ++i) {
            const std::uint32_t s0 =
                rotr(m[i - 15u], 7u) ^ rotr(m[i - 15u], 18u) ^ (m[i - 15u] >> 3u);
            const std::uint32_t s1 =
                rotr(m[i - 2u], 17u) ^ rotr(m[i - 2u], 19u) ^ (m[i - 2u] >> 10u);
            m[i] = m[i - 16u] + s0 + m[i - 7u] + s1;
        }
        std::array<std::uint32_t, 8> w = state_;
        for (std::size_t i = 0; i < 64u; ++i) {
            const std::uint32_t s1 = rotr(w[4], 6u) ^ rotr(w[4], 11u) ^ rotr(w[4], 25u);
            const std::uint32_t ch = (w[4] & w[5]) ^ ((~w[4]) & w[6]);
            const std::uint32_t t1 = w[7] + s1 + ch + k[i] + m[i];
            const std::uint32_t s0 = rotr(w[0], 2u) ^ rotr(w[0], 13u) ^ rotr(w[0], 22u);
            const std::uint32_t maj = (w[0] & w[1]) ^ (w[0] & w[2]) ^ (w[1] & w[2]);
            w = {t1 + s0 + maj, w[0], w[1], w[2], w[3] + t1, w[4], w[5], w[6]};
        }
        for (std::size_t i = 0; i < 8u; ++i) state_[i] += w[i];
    }

    std::array<std::uint32_t, 8> state_ = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
                                           0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
    std::array<std::uint8_t, 64> buf_{};
    std::uint64_t bitlen_ = 0;
    std::size_t buflen_ = 0;
};

// C++20 over-aligned RAII slab buffer (portable Linux ARM64 + Windows MSVC, zero std::free).
struct AlignedDeleter {
    void operator()(std::uint8_t* p) const noexcept {
        ::operator delete(p, std::align_val_t{kLpcAlign});
    }
};

struct AlignedBuffer {
    std::unique_ptr<std::uint8_t[], AlignedDeleter> ptr;
    std::size_t cap = 0;
    std::size_t size = 0;

    AlignedBuffer() = default;
    explicit AlignedBuffer(std::size_t bytes)
        : cap(align_up(std::max<std::size_t>(bytes, kLpcAlign), kLpcAlign)), size(bytes) {
        ptr.reset(static_cast<std::uint8_t*>(::operator new(cap, std::align_val_t{kLpcAlign})));
    }
    [[nodiscard]] std::uint8_t* data() const noexcept { return ptr.get(); }
};

[[nodiscard]] inline std::string json_escape(std::string_view s) {
    std::string out;
    out.reserve(s.size() + 4u);
    for (const char c : s) {
        if (c == '"' || c == '\\') {
            out.push_back('\\');
            out.push_back(c);
        } else if (c == '\n')
            out += "\\n";
        else if (c == '\r')
            out += "\\r";
        else if (c == '\t')
            out += "\\t";
        else
            out.push_back(c);
    }
    return out;
}

// String-literal-aware JSON header scanner for FLPC0001/FLPC0002 manifests.
struct JsonScanner {
    [[nodiscard]] static bool is_ws(char c) noexcept {
        return c == ' ' || c == '\t' || c == '\n' || c == '\r';
    }
    static void skip_ws(std::string_view sv, std::size_t& p) noexcept {
        while (p < sv.size() && is_ws(sv[p])) ++p;
    }
    [[nodiscard]] static bool parse_escape(std::string_view sv, std::size_t& p, std::string* out) {
        if (p >= sv.size()) return false;
        const char e = sv[p++];
        static constexpr std::string_view kIn = "\"\\/bfnrt";
        static constexpr std::string_view kOut = "\"\\/\b\f\n\r\t";
        if (const std::size_t idx = kIn.find(e); idx != std::string_view::npos) {
            if (out != nullptr) out->push_back(kOut[idx]);
            return true;
        }
        if (e != 'u' || p + 4u > sv.size()) return false;
        p += 4u;
        if (out != nullptr) out->push_back('?');
        return true;
    }
    [[nodiscard]] static bool parse_quoted(std::string_view sv, std::size_t& p, std::string* out) {
        if (p >= sv.size() || sv[p] != '"') return false;
        ++p;
        if (out != nullptr) out->clear();
        while (p < sv.size()) {
            const char c = sv[p++];
            if (c == '"') return true;
            if (c == '\\') {
                if (!parse_escape(sv, p, out)) return false;
            } else if (out != nullptr) {
                out->push_back(c);
            }
        }
        return false;
    }
    [[nodiscard]] static bool skip_bracketed(std::string_view sv, std::size_t& p) {
        int depth = 0;
        while (p < sv.size()) {
            const char c = sv[p];
            if (c == '"') {
                if (!parse_quoted(sv, p, nullptr)) return false;
                continue;
            }
            ++p;
            if (c == '{' || c == '[')
                ++depth;
            else if (c == '}' || c == ']') {
                if (--depth == 0) return true;
            }
        }
        return false;
    }
    [[nodiscard]] static bool skip_value(std::string_view sv, std::size_t& p) {
        skip_ws(sv, p);
        if (p >= sv.size()) return false;
        if (sv[p] == '"') return parse_quoted(sv, p, nullptr);
        if (sv[p] == '{' || sv[p] == '[') return skip_bracketed(sv, p);
        while (p < sv.size() && sv[p] != ',' && sv[p] != '}' && sv[p] != ']' && !is_ws(sv[p])) ++p;
        return true;
    }
    [[nodiscard]] static std::size_t find_field(std::string_view obj, std::string_view field) {
        std::size_t p = 0;
        skip_ws(obj, p);
        if (p >= obj.size() || obj[p] != '{') return std::string_view::npos;
        ++p;
        std::string key;
        while (p < obj.size()) {
            skip_ws(obj, p);
            if (p >= obj.size() || obj[p] == '}' || !parse_quoted(obj, p, &key)) break;
            skip_ws(obj, p);
            if (p >= obj.size() || obj[p] != ':') break;
            ++p;
            skip_ws(obj, p);
            if (key == field) return p;
            if (!skip_value(obj, p)) break;
            skip_ws(obj, p);
            if (p < obj.size() && obj[p] == ',') ++p;
        }
        return std::string_view::npos;
    }
    [[nodiscard]] static bool extract_str(std::string_view obj, std::string_view field,
                                          std::string& out) {
        std::size_t p = find_field(obj, field);
        return p != std::string_view::npos && parse_quoted(obj, p, &out);
    }
    [[nodiscard]] static bool extract_u64(std::string_view obj, std::string_view field,
                                          std::uint64_t& out) noexcept {
        std::size_t p = find_field(obj, field);
        if (p == std::string_view::npos || p >= obj.size() || obj[p] < '0' || obj[p] > '9') {
            return false;
        }
        std::uint64_t val = 0;
        while (p < obj.size() && obj[p] >= '0' && obj[p] <= '9') {
            const auto d = static_cast<std::uint64_t>(obj[p++] - '0');
            if (val > (std::numeric_limits<std::uint64_t>::max() - d) / 10u) return false;
            val = val * 10u + d;
        }
        out = val;
        return true;
    }
};

inline void hash_key_tail(Sha256& sha, const std::int32_t* token_ids, std::size_t num_tokens,
                          const KeyMeta& m) noexcept {
    constexpr char kNul = '\0';
    for (const std::string_view sv : {m.model, m.kv, m.loop}) {
        sha.update(sv);
        sha.update(&kNul, 1u);
    }
    const auto n = static_cast<std::uint64_t>(num_tokens);
    sha.update(&n, sizeof(n));
    if (num_tokens > 0u) sha.update(token_ids, num_tokens * sizeof(std::int32_t));
}

}  // namespace detail

// Content-addressed key matching Python `flash_loop.lpc_cache.compute_prefix_key` bit-for-bit.
[[nodiscard]] inline std::string compute_lpc_prefix_key(const std::int32_t* token_ids,
                                                        std::size_t num_tokens,
                                                        std::string_view model_fingerprint,
                                                        std::string_view kv_dtype,
                                                        std::string_view loop_fingerprint = {}) {
    detail::Sha256 sha;
    detail::hash_key_tail(sha, token_ids, num_tokens,
                          {model_fingerprint, kv_dtype, loop_fingerprint});
    return sha.hex(32u);
}

[[nodiscard]] inline std::string compute_lpc_trunk_key(const std::int32_t* token_ids,
                                                       std::size_t num_tokens,
                                                       std::string_view model_fingerprint,
                                                       std::string_view kv_dtype,
                                                       std::string_view loop_fingerprint = {}) {
    detail::Sha256 sha;
    constexpr char kNul = '\0';
    sha.update("TRUNK_SLAB");
    sha.update(&kNul, 1u);
    detail::hash_key_tail(sha, token_ids, num_tokens,
                          {model_fingerprint, kv_dtype, loop_fingerprint});
    return sha.hex(32u);
}

[[nodiscard]] inline std::string compute_lpc_cortex_key(
    const std::int32_t* token_ids, std::size_t num_tokens, std::string_view model_fingerprint,
    std::string_view kv_dtype, std::string_view loop_fingerprint = {}, std::uint32_t organ_id = 0) {
    detail::Sha256 sha;
    constexpr char kNul = '\0';
    sha.update("CORTEX_SLAB");
    sha.update(&kNul, 1u);
    sha.update(&organ_id, sizeof(organ_id));
    sha.update(&kNul, 1u);
    detail::hash_key_tail(sha, token_ids, num_tokens,
                          {model_fingerprint, kv_dtype, loop_fingerprint});
    return sha.hex(32u);
}

inline bool evict_lpc_page_cache(const std::filesystem::path& p) noexcept {
#ifdef _WIN32
    (void)p;
    return false;
#else
    const int fd = ::open(p.c_str(), O_RDONLY);
    if (fd < 0) return false;
    const int rc = ::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
    ::close(fd);
    return rc == 0;
#endif
}

class LpcPrefixStore {
public:
    struct TensorOffset {
        std::string name;
        std::size_t offset = 0;
        std::size_t nbytes = 0;
    };

    struct EntryMeta {
        std::string key;
        std::filesystem::path slab_path;
        std::string model_fingerprint;
        std::string kv_dtype;
        std::string loop_fingerprint;
        std::vector<std::int32_t> tokens;
        std::size_t payload_start = 0;
        std::size_t payload_bytes = 0;
        std::size_t file_bytes = 0;
        std::vector<TensorOffset> tensor_offsets;
        std::uint64_t reuse_count = 0;
        std::uint64_t last_access_step = 0;
        std::string role = "session";
        int format_version = 1;
        LpcSlabKind slab_kind = LpcSlabKind::Unified;
        std::uint32_t organ_id = 0;
    };

    struct SplitSaveResult {
        std::string trunk_key;
        std::string cortex_key;
    };

    struct SplitLookupHit {
        std::string trunk_key;
        std::string cortex_key;
        std::size_t trunk_tokens = 0;
        std::size_t cortex_tokens = 0;
    };

    explicit LpcPrefixStore(LpcConfig cfg) : cfg_(std::move(cfg)) {
        if (cfg_.nvme_budget_bytes == 0u) return;
        if (cfg_.nvme_dir.empty()) {
            throw std::invalid_argument(
                "LpcPrefixStore requires non-empty nvme_dir when nvme_budget_bytes > 0");
        }
        std::filesystem::create_directories(cfg_.nvme_dir);
#ifndef _WIN32
        (void)::chmod(cfg_.nvme_dir.c_str(), 0700);
#endif
        scan_existing_slabs();
    }

    std::string save_state(const std::vector<std::int32_t>& token_ids,
                           const std::vector<LpcTensorView>& tensors,
                           std::string_view model_fingerprint, std::string_view kv_dtype,
                           std::string_view loop_fingerprint = {},
                           std::string_view role = "session", bool force = false) {
        if (!force && token_ids.size() < cfg_.min_tokens) return {};
        const detail::KeyMeta km{model_fingerprint, kv_dtype, loop_fingerprint};
        return save_slab_internal(
            {1, LpcSlabKind::Unified, 0u,
             slab_key_for(LpcSlabKind::Unified, 0u, token_ids.data(), token_ids.size(), km), km,
             role},
            token_ids, tensors);
    }

    std::string save_slab_v2(const std::vector<std::int32_t>& token_ids,
                             const std::vector<LpcTensorView>& tensors, LpcSlabKind slab_kind,
                             std::uint32_t organ_id, std::string_view model_fingerprint,
                             std::string_view kv_dtype, std::string_view loop_fingerprint = {},
                             std::string_view role = "session", bool force = false) {
        if (!force && token_ids.size() < cfg_.min_tokens) return {};
        const std::uint32_t eff_organ = (slab_kind == LpcSlabKind::Trunk) ? 0u : organ_id;
        const detail::KeyMeta km{model_fingerprint, kv_dtype, loop_fingerprint};
        std::string key =
            slab_key_for(slab_kind, eff_organ, token_ids.data(), token_ids.size(), km);
        if (!force) {
            std::lock_guard<std::mutex> lk(mu_);
            if (entries_.contains(key)) return key;
        }
        return save_slab_internal({2, slab_kind, eff_organ, std::move(key), km, role}, token_ids,
                                  tensors);
    }

    SplitSaveResult save_split_state(const std::vector<std::int32_t>& token_ids,
                                     const std::vector<LpcTensorView>& trunk_tensors,
                                     const std::vector<LpcTensorView>& cortex_tensors,
                                     std::uint32_t organ_id, std::string_view model_fingerprint,
                                     std::string_view kv_dtype,
                                     std::string_view loop_fingerprint = {},
                                     std::string_view role = "session", bool force = false) {
        SplitSaveResult out;
        if (!force && token_ids.size() < cfg_.min_tokens) return out;
        if (!trunk_tensors.empty()) {
            out.trunk_key =
                save_slab_v2(token_ids, trunk_tensors, LpcSlabKind::Trunk, 0u, model_fingerprint,
                             kv_dtype, loop_fingerprint, role, force);
        }
        if (!cortex_tensors.empty()) {
            out.cortex_key =
                save_slab_v2(token_ids, cortex_tensors, LpcSlabKind::Cortex, organ_id,
                             model_fingerprint, kv_dtype, loop_fingerprint, role, force);
        }
        return out;
    }

    [[nodiscard]] bool has_exact_prefix(const std::int32_t* token_ids, std::size_t num_tokens,
                                        std::string_view model_fingerprint,
                                        std::string_view kv_dtype,
                                        std::string_view loop_fingerprint = {}) const {
        return has_exact_slab(token_ids, num_tokens, LpcSlabKind::Unified, 0u, model_fingerprint,
                              kv_dtype, loop_fingerprint);
    }

    [[nodiscard]] bool has_exact_slab(const std::int32_t* token_ids, std::size_t num_tokens,
                                      LpcSlabKind slab_kind, std::uint32_t organ_id,
                                      std::string_view model_fingerprint, std::string_view kv_dtype,
                                      std::string_view loop_fingerprint = {}) const {
        if (num_tokens < cfg_.min_tokens) return false;
        const std::string key = slab_key_for(slab_kind, organ_id, token_ids, num_tokens,
                                             {model_fingerprint, kv_dtype, loop_fingerprint});
        std::lock_guard<std::mutex> lk(mu_);
        return entries_.contains(key);
    }

    [[nodiscard]] std::string find_longest_prefix(const std::vector<std::int32_t>& prompt_ids,
                                                  std::string_view model_fingerprint,
                                                  std::string_view kv_dtype,
                                                  std::string_view loop_fingerprint = {},
                                                  bool strict_proper_prefix = true) const {
        const std::size_t max_len =
            prompt_ids.empty()
                ? 0u
                : (strict_proper_prefix ? prompt_ids.size() - 1u : prompt_ids.size());
        if (max_len == 0u) return {};
        const detail::KeyMeta km{model_fingerprint, kv_dtype, loop_fingerprint};
        std::lock_guard<std::mutex> lk(mu_);
        const auto buckets = probe_buckets_locked(prompt_ids, max_len, km);
        for (auto it = buckets.rbegin(); it != buckets.rend(); ++it) {
            if (std::string k = match_unified_locked(*it->second, it->first, prompt_ids, km);
                !k.empty()) {
                return k;
            }
        }
        return {};
    }

    [[nodiscard]] SplitLookupHit find_longest_split_prefix(
        const std::vector<std::int32_t>& prompt_ids, std::uint32_t organ_id,
        std::string_view model_fingerprint, std::string_view kv_dtype,
        std::string_view loop_fingerprint = {}, bool strict_proper_prefix = true) const {
        SplitLookupHit hit;
        const std::size_t max_len =
            prompt_ids.empty()
                ? 0u
                : (strict_proper_prefix ? prompt_ids.size() - 1u : prompt_ids.size());
        if (max_len == 0u) return hit;
        const detail::KeyMeta km{model_fingerprint, kv_dtype, loop_fingerprint};
        std::lock_guard<std::mutex> lk(mu_);
        const auto buckets = probe_buckets_locked(prompt_ids, max_len, km);
        for (auto it = buckets.rbegin(); it != buckets.rend(); ++it) {
            if (!hit.trunk_key.empty() && !hit.cortex_key.empty()) break;
            match_split_locked(*it->second, it->first, prompt_ids, organ_id, km, hit);
        }
        return hit;
    }

    std::string load_state(const std::string& key, const std::vector<LpcTensorView>& dst) {
        const auto t0 = std::chrono::steady_clock::now();
        EntryMeta meta_copy;
        {
            std::lock_guard<std::mutex> lk(mu_);
            const auto it = entries_.find(key);
            if (it == entries_.end()) {
                stats_.misses++;
                return {};
            }
            meta_copy = it->second;
            it->second.reuse_count++;
            it->second.last_access_step = ++step_;
            if (const auto rit = ram_map_.find(key); rit != ram_map_.end()) {
                ram_lru_.splice(ram_lru_.begin(), ram_lru_, rit->second);
                scatter_payload_to_dst(rit->second->second.data(), meta_copy.tensor_offsets, dst);
                stats_.ram_hits++;
                stats_.bytes_read_ram += meta_copy.payload_bytes;
                stats_.last_read_seconds = elapsed_since(t0);
                return "ram";
            }
            if (meta_copy.slab_path.empty()) {
                stats_.misses++;
                return {};
            }
        }
        detail::AlignedBuffer buf(meta_copy.payload_bytes);
        const std::string tier = read_nvme_parallel(meta_copy.slab_path, meta_copy.payload_start,
                                                    meta_copy.payload_bytes, buf);
        scatter_payload_to_dst(buf.data(), meta_copy.tensor_offsets, dst);
        const double dt = elapsed_since(t0);
        std::lock_guard<std::mutex> lk(mu_);
        if (const auto it = entries_.find(key);
            it != entries_.end() && it->second.payload_bytes == meta_copy.payload_bytes &&
            it->second.payload_start == meta_copy.payload_start) {
            put_ram_tier_locked(key, std::move(buf));
        }
        stats_.nvme_hits++;
        stats_.bytes_read_nvme += meta_copy.payload_bytes;
        stats_.last_read_seconds = dt;
        return tier;
    }

    void clear_ram_tier() {
        std::lock_guard<std::mutex> lk(mu_);
        ram_map_.clear();
        ram_lru_.clear();
        ram_bytes_ = 0;
    }

    [[nodiscard]] bool evict_page_cache(const std::string& key) const {
        std::filesystem::path p;
        {
            std::lock_guard<std::mutex> lk(mu_);
            const auto it = entries_.find(key);
            if (it == entries_.end() || it->second.slab_path.empty()) return false;
            p = it->second.slab_path;
        }
        return evict_lpc_page_cache(p);
    }

    [[nodiscard]] std::size_t entry_count() const {
        std::lock_guard<std::mutex> lk(mu_);
        return entries_.size();
    }
    [[nodiscard]] std::size_t token_count(const std::string& key) const {
        return query_entry(key, [](const EntryMeta& m) { return m.tokens.size(); }, std::size_t{0});
    }
    [[nodiscard]] int format_version(const std::string& key) const {
        return query_entry(key, [](const EntryMeta& m) { return m.format_version; }, 0);
    }
    [[nodiscard]] LpcSlabKind slab_kind(const std::string& key) const {
        return query_entry(
            key, [](const EntryMeta& m) { return m.slab_kind; }, LpcSlabKind::Unified);
    }
    [[nodiscard]] std::uint32_t organ_id(const std::string& key) const {
        return query_entry(key, [](const EntryMeta& m) { return m.organ_id; }, std::uint32_t{0});
    }
    [[nodiscard]] LpcStats stats() const {
        std::lock_guard<std::mutex> lk(mu_);
        return stats_;
    }

private:
    struct SlabSpec {
        int format_version = 1;
        LpcSlabKind slab_kind = LpcSlabKind::Unified;
        std::uint32_t organ_id = 0;
        std::string key;
        detail::KeyMeta km;
        std::string_view role;
    };

    template <typename Fn, typename R>
    [[nodiscard]] R query_entry(const std::string& key, Fn&& fn, R def) const {
        std::lock_guard<std::mutex> lk(mu_);
        const auto it = entries_.find(key);
        return (it != entries_.end()) ? fn(it->second) : def;
    }

    [[nodiscard]] static double elapsed_since(std::chrono::steady_clock::time_point t0) noexcept {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    }

    [[nodiscard]] static std::string slab_key_for(LpcSlabKind kind, std::uint32_t organ_id,
                                                  const std::int32_t* toks, std::size_t n,
                                                  const detail::KeyMeta& km) {
        if (kind == LpcSlabKind::Trunk)
            return compute_lpc_trunk_key(toks, n, km.model, km.kv, km.loop);
        if (kind == LpcSlabKind::Cortex) {
            return compute_lpc_cortex_key(toks, n, km.model, km.kv, km.loop, organ_id);
        }
        return compute_lpc_prefix_key(toks, n, km.model, km.kv, km.loop);
    }

    [[nodiscard]] static std::uint64_t entry_bucket_key(const EntryMeta& m) noexcept {
        std::uint64_t th = detail::kFnvBasis;
        for (const std::int32_t tok : m.tokens) th = detail::fnv_step(th, tok);
        return detail::mix64(
            th ^ detail::hash_meta({m.model_fingerprint, m.kv_dtype, m.loop_fingerprint}));
    }

    void index_insert_locked(const EntryMeta& m) {
        prefix_index_[entry_bucket_key(m)].push_back(m.key);
        len_counts_[m.tokens.size()] += 1u;
    }

    void index_erase_locked(const EntryMeta& m) {
        if (const auto bit = prefix_index_.find(entry_bucket_key(m)); bit != prefix_index_.end()) {
            auto& v = bit->second;
            v.erase(std::remove(v.begin(), v.end(), m.key), v.end());
            if (v.empty()) prefix_index_.erase(bit);
        }
        if (const auto lit = len_counts_.find(m.tokens.size()); lit != len_counts_.end()) {
            if (lit->second <= 1u)
                len_counts_.erase(lit);
            else
                lit->second -= 1u;
        }
    }

    using BucketHits = std::vector<std::pair<std::size_t, const std::vector<std::string>*>>;

    [[nodiscard]] BucketHits probe_buckets_locked(const std::vector<std::int32_t>& prompt_ids,
                                                  std::size_t max_len,
                                                  const detail::KeyMeta& km) const {
        BucketHits hits;
        const std::uint64_t mh = detail::hash_meta(km);
        std::uint64_t th = detail::kFnvBasis;
        std::size_t hashed = 0;
        for (const auto& [len, cnt] : len_counts_) {
            if (len > max_len) break;
            if (len == 0u || cnt == 0u) continue;
            while (hashed < len) th = detail::fnv_step(th, prompt_ids[hashed++]);
            if (const auto bit = prefix_index_.find(detail::mix64(th ^ mh));
                bit != prefix_index_.end()) {
                hits.emplace_back(len, &bit->second);
            }
        }
        return hits;
    }

    [[nodiscard]] static bool entry_matches(const EntryMeta& m,
                                            const std::vector<std::int32_t>& prompt_ids,
                                            std::size_t len, const detail::KeyMeta& km) noexcept {
        return m.tokens.size() == len && m.model_fingerprint == km.model && m.kv_dtype == km.kv &&
               m.loop_fingerprint == km.loop &&
               std::memcmp(m.tokens.data(), prompt_ids.data(), len * sizeof(std::int32_t)) == 0;
    }

    [[nodiscard]] std::string match_unified_locked(const std::vector<std::string>& keys,
                                                   std::size_t len,
                                                   const std::vector<std::int32_t>& prompt_ids,
                                                   const detail::KeyMeta& km) const {
        for (const std::string& ek : keys) {
            const EntryMeta& m = entries_.at(ek);
            if (m.slab_kind == LpcSlabKind::Unified && entry_matches(m, prompt_ids, len, km)) {
                return m.key;
            }
        }
        return {};
    }

    void match_split_locked(const std::vector<std::string>& keys, std::size_t len,
                            const std::vector<std::int32_t>& prompt_ids, std::uint32_t organ_id,
                            const detail::KeyMeta& km, SplitLookupHit& hit) const {
        for (const std::string& ek : keys) {
            const EntryMeta& m = entries_.at(ek);
            const bool want_t = hit.trunk_key.empty() && m.slab_kind == LpcSlabKind::Trunk;
            const bool want_c = hit.cortex_key.empty() && m.slab_kind == LpcSlabKind::Cortex &&
                                m.organ_id == organ_id;
            if ((!want_t && !want_c) || !entry_matches(m, prompt_ids, len, km)) continue;
            if (want_t) {
                hit.trunk_key = m.key;
                hit.trunk_tokens = len;
            } else {
                hit.cortex_key = m.key;
                hit.cortex_tokens = len;
            }
        }
    }

    static std::size_t plan_tensors(const std::vector<LpcTensorView>& tensors,
                                    std::vector<const LpcTensorView*>& ordered,
                                    std::vector<TensorOffset>& offsets) {
        ordered.reserve(tensors.size());
        for (const auto& tv : tensors) ordered.push_back(&tv);
        std::sort(ordered.begin(), ordered.end(),
                  [](const LpcTensorView* a, const LpcTensorView* b) { return a->name < b->name; });
        offsets.reserve(ordered.size());
        std::size_t rel_off = 0;
        for (const auto* tv : ordered) {
            rel_off = detail::align_up(rel_off, 64u);
            offsets.push_back(TensorOffset{tv->name, rel_off, tv->nbytes});
            rel_off += tv->nbytes;
        }
        return rel_off;
    }

    static detail::AlignedBuffer pack_payload(const std::vector<const LpcTensorView*>& ordered,
                                              const std::vector<TensorOffset>& offsets,
                                              std::size_t rel_off, bool zero_tail) {
        detail::AlignedBuffer payload(rel_off);
        std::uint8_t* dst = payload.data();
        std::size_t prev_end = 0;
        for (std::size_t i = 0; i < ordered.size(); ++i) {
            const std::size_t off = offsets[i].offset;
            const std::size_t nb = ordered[i]->nbytes;
            if (off > prev_end) std::memset(dst + prev_end, 0, off - prev_end);
            if (nb > 0u && ordered[i]->data != nullptr)
                std::memcpy(dst + off, ordered[i]->data, nb);
            else if (nb > 0u)
                std::memset(dst + off, 0, nb);
            prev_end = off + nb;
        }
        if (zero_tail && payload.cap > prev_end)
            std::memset(dst + prev_end, 0, payload.cap - prev_end);
        return payload;
    }

    [[nodiscard]] static std::string build_header_json(
        const SlabSpec& spec, const std::vector<std::int32_t>& token_ids,
        const std::vector<const LpcTensorView*>& ordered,
        const std::vector<TensorOffset>& offsets) {
        detail::Sha256 tok_sha;
        const std::size_t tok_bytes = token_ids.size() * sizeof(std::int32_t);
        if (tok_bytes > 0u) tok_sha.update(token_ids.data(), tok_bytes);
        std::string hdr =
            "{\"version\":" + std::to_string(spec.format_version) + ",\"key\":\"" + spec.key + "\"";
        if (spec.format_version >= 2) {
            hdr += ",\"slab_kind\":\"" + std::string(lpc_slab_kind_name(spec.slab_kind)) +
                   "\",\"organ_id\":" + std::to_string(spec.organ_id);
        }
        hdr += ",\"model_fingerprint\":\"" + detail::json_escape(spec.km.model) +
               "\",\"kv_dtype\":\"" + detail::json_escape(spec.km.kv) +
               "\",\"loop_fingerprint\":\"" + detail::json_escape(spec.km.loop) +
               "\",\"num_tokens\":" + std::to_string(token_ids.size()) + ",\"token_ids_hash\":\"" +
               tok_sha.hex(64u) + "\",\"token_bytes_len\":" + std::to_string(tok_bytes) +
               ",\"metadata\":{},\"tensors\":[";
        for (std::size_t i = 0; i < ordered.size(); ++i) {
            if (i > 0u) hdr.push_back(',');
            const auto* tv = ordered[i];
            hdr += "{\"name\":\"" + detail::json_escape(tv->name) + "\",\"dtype\":\"" +
                   detail::json_escape(tv->dtype) + "\",\"shape\":[";
            for (std::size_t d = 0; d < tv->shape.size(); ++d) {
                if (d > 0u) hdr.push_back(',');
                hdr += std::to_string(tv->shape[d]);
            }
            hdr += "],\"offset\":" + std::to_string(offsets[i].offset) +
                   ",\"nbytes\":" + std::to_string(offsets[i].nbytes) + "}";
        }
        return hdr + "]}";
    }

    static void write_tmp_file(const std::filesystem::path& tmp_path, int fmt_ver,
                               const std::string& hdr, const std::vector<std::int32_t>& token_ids,
                               const detail::AlignedBuffer& payload, std::size_t payload_start,
                               std::size_t disk_payload) {
        std::ofstream out(tmp_path, std::ios::binary | std::ios::trunc);
        if (!out) throw std::runtime_error("LpcPrefixStore: failed to open temp slab");
        const std::size_t tok_bytes = token_ids.size() * sizeof(std::int32_t);
        const std::size_t prefix_len = 16u + hdr.size() + tok_bytes;
        const auto hlen = static_cast<std::uint64_t>(hdr.size());
        out.write(fmt_ver >= 2 ? kLpcMagicV2 : kLpcMagic, 8);
        out.write(reinterpret_cast<const char*>(&hlen), 8);
        out.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
        if (tok_bytes > 0u) {
            out.write(reinterpret_cast<const char*>(token_ids.data()),
                      static_cast<std::streamsize>(tok_bytes));
        }
        if (payload_start > prefix_len) {
            const std::vector<char> pad(payload_start - prefix_len, '\0');
            out.write(pad.data(), static_cast<std::streamsize>(pad.size()));
        }
        if (disk_payload > 0u) {
            out.write(reinterpret_cast<const char*>(payload.data()),
                      static_cast<std::streamsize>(disk_payload));
        }
        out.flush();
        if (!out) throw std::runtime_error("LpcPrefixStore: write failed");
    }

    std::filesystem::path write_nvme_slab(const SlabSpec& spec, const std::string& hdr,
                                          const std::vector<std::int32_t>& token_ids,
                                          const detail::AlignedBuffer& payload,
                                          std::size_t payload_start, std::size_t disk_payload) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            evict_nvme_for_space_locked(payload_start + disk_payload, spec.key);
        }
        const std::filesystem::path slab_path = cfg_.nvme_dir / (spec.key + ".lpc.bin");
        const std::uint64_t nonce = tmp_nonce_.fetch_add(1u, std::memory_order_relaxed);
        const std::filesystem::path tmp_path =
            cfg_.nvme_dir / ("." + spec.key + "." + std::to_string(nonce) + ".tmp");
        try {
            write_tmp_file(tmp_path, spec.format_version, hdr, token_ids, payload, payload_start,
                           disk_payload);
#ifndef _WIN32
            (void)::chmod(tmp_path.c_str(), 0600);
#endif
            std::filesystem::rename(tmp_path, slab_path);
            (void)evict_lpc_page_cache(slab_path);
        } catch (...) {
            std::error_code ec;
            std::filesystem::remove(tmp_path, ec);
            throw;
        }
        return slab_path;
    }

    std::string save_slab_internal(const SlabSpec& spec, const std::vector<std::int32_t>& token_ids,
                                   const std::vector<LpcTensorView>& tensors) {
        const auto t0 = std::chrono::steady_clock::now();
        std::vector<const LpcTensorView*> ordered;
        std::vector<TensorOffset> offsets;
        const std::size_t rel_off = plan_tensors(tensors, ordered, offsets);
        const bool persist_nvme = (cfg_.nvme_budget_bytes > 0u && !cfg_.nvme_dir.empty());
        if (!persist_nvme &&
            (cfg_.ram_budget_bytes == 0u || rel_off == 0u || rel_off > cfg_.ram_budget_bytes)) {
            return {};
        }

        detail::AlignedBuffer payload = pack_payload(ordered, offsets, rel_off, persist_nvme);
        std::size_t payload_start = 0;
        std::size_t file_bytes = 0;
        std::filesystem::path slab_path;
        if (persist_nvme) {
            const std::string hdr = build_header_json(spec, token_ids, ordered, offsets);
            payload_start = detail::align_up(16u + hdr.size() + token_ids.size() * 4u, kLpcAlign);
            const std::size_t disk_pay = (rel_off > 0u) ? detail::align_up(rel_off, kLpcAlign) : 0u;
            file_bytes = payload_start + disk_pay;
            slab_path = write_nvme_slab(spec, hdr, token_ids, payload, payload_start, disk_pay);
        }

        const double elapsed = elapsed_since(t0);
        std::lock_guard<std::mutex> lk(mu_);
        EntryMeta meta{spec.key,
                       std::move(slab_path),
                       std::string(spec.km.model),
                       std::string(spec.km.kv),
                       std::string(spec.km.loop),
                       token_ids,
                       payload_start,
                       rel_off,
                       file_bytes,
                       std::move(offsets),
                       0u,
                       ++step_,
                       std::string(spec.role),
                       spec.format_version,
                       spec.slab_kind,
                       spec.organ_id};
        if (const auto old = entries_.find(spec.key); old != entries_.end()) {
            index_erase_locked(old->second);
        }
        auto [ins_it, inserted] = entries_.insert_or_assign(spec.key, std::move(meta));
        (void)inserted;
        index_insert_locked(ins_it->second);
        put_ram_tier_locked(spec.key, std::move(payload));
        stats_.saves++;
        if (persist_nvme) stats_.bytes_written_nvme += payload_start + rel_off;
        stats_.last_write_seconds = elapsed;
        return spec.key;
    }

    static void scatter_payload_to_dst(const std::uint8_t* payload_ptr,
                                       const std::vector<TensorOffset>& offsets,
                                       const std::vector<LpcTensorView>& dst) {
        std::unordered_map<std::string_view, const TensorOffset*> off_map;
        off_map.reserve(offsets.size());
        for (const auto& o : offsets) off_map.emplace(o.name, &o);
        for (const auto& tv : dst) {
            const auto it = off_map.find(tv.name);
            if (it == off_map.end()) {
                throw std::runtime_error("LpcPrefixStore: missing tensor in slab: " + tv.name);
            }
            if (it->second->nbytes != tv.nbytes) {
                throw std::runtime_error("LpcPrefixStore: tensor byte size mismatch for " +
                                         tv.name);
            }
            if (tv.nbytes > 0u && tv.mutable_data != nullptr) {
                std::memcpy(tv.mutable_data, payload_ptr + it->second->offset, tv.nbytes);
            }
        }
    }

#ifdef _WIN32
    static bool read_chunk_os(HANDLE h, std::uint8_t* base, std::size_t payload_start,
                              std::size_t payload_bytes, std::size_t off,
                              std::size_t want) noexcept {
        std::size_t done = 0;
        while (done < want) {
            const std::uint64_t foff = payload_start + off + done;
            OVERLAPPED ov{};
            ov.Offset = static_cast<DWORD>(foff & 0xFFFFFFFFull);
            ov.OffsetHigh = static_cast<DWORD>(foff >> 32u);
            ov.hEvent = ::CreateEventW(nullptr, TRUE, FALSE, nullptr);
            if (ov.hEvent == nullptr) return false;
            DWORD got = 0;
            const auto req = static_cast<DWORD>(std::min<std::size_t>(want - done, 1u << 29u));
            BOOL ok = ::ReadFile(h, base + off + done, req, &got, &ov);
            DWORD err = (ok != 0) ? ERROR_SUCCESS : ::GetLastError();
            if (ok == 0 && err == ERROR_IO_PENDING) {
                ok = ::GetOverlappedResult(h, &ov, &got, TRUE);
                err = (ok != 0) ? ERROR_SUCCESS : ::GetLastError();
            }
            ::CloseHandle(ov.hEvent);
            if (ok == 0) return err == ERROR_HANDLE_EOF && (off + done + got) >= payload_bytes;
            if (got == 0u) return (off + done) >= payload_bytes;
            done += got;
        }
        return true;
    }
#else
    static bool read_chunk_os(int fd, std::uint8_t* base, std::size_t payload_start,
                              std::size_t payload_bytes, std::size_t off,
                              std::size_t want) noexcept {
        std::size_t done = 0;
        while (done < want) {
            const ssize_t got = ::pread(fd, base + off + done, want - done,
                                        static_cast<off_t>(payload_start + off + done));
            if (got < 0) {
                if (errno == EINTR) continue;
                return false;
            }
            if (got == 0) return (off + done) >= payload_bytes;
            done += static_cast<std::size_t>(got);
        }
        return true;
    }
#endif

    template <typename ChunkFn>
    void run_parallel_reads(std::size_t total, std::size_t chunk, ChunkFn&& read_chunk,
                            std::atomic<bool>& failed) const {
        std::atomic<std::size_t> next_off{0};
        auto worker = [&]() {
            while (!failed.load(std::memory_order_relaxed)) {
                const std::size_t off = next_off.fetch_add(chunk, std::memory_order_relaxed);
                if (off >= total) break;
                if (!read_chunk(off, std::min(chunk, total - off))) failed.store(true);
            }
        };
        const int workers = std::min<int>(std::max(1, cfg_.io_threads),
                                          static_cast<int>((total + chunk - 1u) / chunk));
        std::vector<std::thread> pool;
        for (int i = 1; i < workers; ++i) pool.emplace_back(worker);
        worker();
        for (auto& th : pool) th.join();
    }

    [[nodiscard]] std::string read_nvme_parallel(const std::filesystem::path& path,
                                                 std::size_t payload_start,
                                                 std::size_t payload_bytes,
                                                 detail::AlignedBuffer& out) const {
        if (payload_bytes == 0u) return "nvme_buffered";
        const std::size_t aligned_len = detail::align_up(payload_bytes, kLpcAlign);
        const std::size_t chunk =
            detail::align_up(std::max(cfg_.io_chunk_bytes, kLpcAlign), kLpcAlign);
        std::atomic<bool> failed{false};
        bool direct = cfg_.use_o_direct;
#ifdef _WIN32
        constexpr DWORD kShare = FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE;
        constexpr DWORD kFlags = FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OVERLAPPED;
        HANDLE h = ::CreateFileW(path.c_str(), GENERIC_READ, kShare, nullptr, OPEN_EXISTING,
                                 kFlags | (direct ? FILE_FLAG_NO_BUFFERING : 0u), nullptr);
        if (h == INVALID_HANDLE_VALUE && direct) {
            direct = false;
            h = ::CreateFileW(path.c_str(), GENERIC_READ, kShare, nullptr, OPEN_EXISTING, kFlags,
                              nullptr);
        }
        if (h == INVALID_HANDLE_VALUE) {
            throw std::runtime_error("LpcPrefixStore: CreateFileW failed for " + path.string());
        }
        run_parallel_reads(
            direct ? aligned_len : payload_bytes, chunk,
            [&](std::size_t o, std::size_t w) {
                return read_chunk_os(h, out.data(), payload_start, payload_bytes, o, w);
            },
            failed);
        ::CloseHandle(h);
#else
        int fd = -1;
#ifdef O_DIRECT
        if (direct) fd = ::open(path.c_str(), O_RDONLY | O_DIRECT);
#endif
        if (fd < 0) {
            direct = false;
            fd = ::open(path.c_str(), O_RDONLY);
        }
        if (fd < 0) throw std::runtime_error("LpcPrefixStore: open failed for " + path.string());
        run_parallel_reads(
            direct ? aligned_len : payload_bytes, chunk,
            [&](std::size_t o, std::size_t w) {
                return read_chunk_os(fd, out.data(), payload_start, payload_bytes, o, w);
            },
            failed);
        ::close(fd);
#endif
        if (failed.load()) throw std::runtime_error("LpcPrefixStore: parallel NVMe read failed");
        return direct ? "nvme_odirect" : "nvme_buffered";
    }

    void evict_one_ram_locked() {
        const std::string victim = ram_lru_.back().first;
        ram_bytes_ -= ram_lru_.back().second.size;
        ram_map_.erase(victim);
        ram_lru_.pop_back();
        if (cfg_.nvme_budget_bytes != 0u) return;
        if (const auto eit = entries_.find(victim); eit != entries_.end()) {
            index_erase_locked(eit->second);
            entries_.erase(eit);
            stats_.evictions++;
        }
    }

    void put_ram_tier_locked(const std::string& key, detail::AlignedBuffer&& slab) {
        const std::size_t sz = slab.size;
        if (cfg_.ram_budget_bytes == 0u || sz == 0u || sz > cfg_.ram_budget_bytes) return;
        if (const auto it = ram_map_.find(key); it != ram_map_.end()) {
            ram_bytes_ -= it->second->second.size;
            ram_lru_.erase(it->second);
            ram_map_.erase(it);
        }
        while (!ram_lru_.empty() && ram_bytes_ + sz > cfg_.ram_budget_bytes) evict_one_ram_locked();
        ram_lru_.emplace_front(key, std::move(slab));
        ram_map_[key] = ram_lru_.begin();
        ram_bytes_ += sz;
    }

    [[nodiscard]] double score_entry_locked(const EntryMeta& m) const noexcept {
        double rp = 0.65;
        if (m.role == "system")
            rp = 1.00;
        else if (m.role == "checkpoint")
            rp = 0.92;
        else if (m.role == "tool_schema")
            rp = 0.88;
        else if (m.role == "ephemeral")
            rp = 0.25;
        const double age = -std::log1p(
            static_cast<double>(step_ > m.last_access_step ? step_ - m.last_access_step : 0u));
        return 1.25 * rp + 0.85 * std::log1p(static_cast<double>(m.reuse_count)) +
               0.90 * std::log1p(static_cast<double>(m.tokens.size()) / 512.0) + 0.22 * age;
    }

    [[nodiscard]] std::string pick_nvme_victim_locked(const std::string& protect_key) const {
        std::string victim;
        double min_sc = 1e30;
        for (const auto& [k, m] : entries_) {
            if (k == protect_key) continue;
            if (const double sc = score_entry_locked(m); victim.empty() || sc < min_sc) {
                min_sc = sc;
                victim = k;
            }
        }
        return victim;
    }

    void evict_nvme_for_space_locked(std::size_t needed, const std::string& protect_key) {
        std::size_t used = 0;
        for (const auto& [k, m] : entries_) used += m.file_bytes;
        while (!entries_.empty() && used + needed > cfg_.nvme_budget_bytes) {
            const std::string victim = pick_nvme_victim_locked(protect_key);
            if (victim.empty()) break;
            const auto it = entries_.find(victim);
            used = (used >= it->second.file_bytes) ? (used - it->second.file_bytes) : 0u;
            std::error_code ec;
            std::filesystem::remove(it->second.slab_path, ec);
            if (const auto rit = ram_map_.find(victim); rit != ram_map_.end()) {
                ram_bytes_ -= rit->second->second.size;
                ram_lru_.erase(rit->second);
                ram_map_.erase(rit);
            }
            index_erase_locked(it->second);
            entries_.erase(it);
            stats_.evictions++;
        }
    }

    [[nodiscard]] static bool parse_tensors_manifest(std::string_view hdr, EntryMeta& m) {
        std::size_t p = detail::JsonScanner::find_field(hdr, "tensors");
        if (p == std::string_view::npos || p >= hdr.size() || hdr[p] != '[') return true;
        ++p;
        std::size_t max_end = 0;
        while (p < hdr.size()) {
            detail::JsonScanner::skip_ws(hdr, p);
            if (p >= hdr.size() || hdr[p] == ']') break;
            if (hdr[p] == ',') {
                ++p;
                continue;
            }
            const std::size_t obj_start = p;
            if (hdr[p] != '{' || !detail::JsonScanner::skip_bracketed(hdr, p)) return false;
            const std::string_view sl = hdr.substr(obj_start, p - obj_start);
            TensorOffset to;
            std::uint64_t off = 0;
            std::uint64_t nb = 0;
            if (!detail::JsonScanner::extract_str(sl, "name", to.name) || to.name.empty() ||
                !detail::JsonScanner::extract_u64(sl, "offset", off) ||
                !detail::JsonScanner::extract_u64(sl, "nbytes", nb)) {
                return false;
            }
            to.offset = static_cast<std::size_t>(off);
            to.nbytes = static_cast<std::size_t>(nb);
            if (to.offset > m.file_bytes || to.nbytes > m.file_bytes - to.offset) return false;
            max_end = std::max(max_end, to.offset + to.nbytes);
            m.tensor_offsets.push_back(std::move(to));
        }
        m.payload_bytes = max_end;
        return m.payload_bytes <= (m.file_bytes - m.payload_start);
    }

    [[nodiscard]] static bool parse_header_meta(std::string_view hdr, bool is_v2, EntryMeta& m) {
        m.format_version = is_v2 ? 2 : 1;
        if (!detail::JsonScanner::extract_str(hdr, "key", m.key) || m.key.empty()) return false;
        (void)detail::JsonScanner::extract_str(hdr, "model_fingerprint", m.model_fingerprint);
        (void)detail::JsonScanner::extract_str(hdr, "kv_dtype", m.kv_dtype);
        (void)detail::JsonScanner::extract_str(hdr, "loop_fingerprint", m.loop_fingerprint);
        if (!is_v2) return true;
        std::string ks;
        if (!detail::JsonScanner::extract_str(hdr, "slab_kind", ks)) return false;
        const auto kind_opt = parse_lpc_slab_kind(ks);
        if (!kind_opt.has_value()) return false;
        m.slab_kind = *kind_opt;
        std::uint64_t oid = 0;
        if (detail::JsonScanner::extract_u64(hdr, "organ_id", oid)) {
            m.organ_id = static_cast<std::uint32_t>(oid);
        }
        return true;
    }

    [[nodiscard]] static bool load_slab_meta(const std::filesystem::path& path,
                                             std::size_t file_bytes, EntryMeta& m) {
        std::ifstream in(path, std::ios::binary);
        char magic[8]{};
        std::uint64_t hlen = 0;
        in.read(magic, 8);
        in.read(reinterpret_cast<char*>(&hlen), 8);
        const bool is_v1 = static_cast<bool>(in) && std::memcmp(magic, kLpcMagic, 8) == 0;
        const bool is_v2 = static_cast<bool>(in) && std::memcmp(magic, kLpcMagicV2, 8) == 0;
        if ((!is_v1 && !is_v2) || hlen == 0u || hlen > (16u << 20u)) return false;

        std::string hdr(static_cast<std::size_t>(hlen), '\0');
        in.read(hdr.data(), static_cast<std::streamsize>(hlen));
        std::uint64_t tb_u64 = 0;
        if (!in || !detail::JsonScanner::extract_u64(hdr, "token_bytes_len", tb_u64)) return false;
        const auto tok_bytes = static_cast<std::size_t>(tb_u64);
        const std::size_t hdr_prefix = 16u + static_cast<std::size_t>(hlen);
        if (tok_bytes % 4u != 0u || tok_bytes > file_bytes || hdr_prefix > file_bytes - tok_bytes) {
            return false;
        }
        m.file_bytes = file_bytes;
        m.slab_path = path;
        m.payload_start = detail::align_up(hdr_prefix + tok_bytes, kLpcAlign);
        if (m.payload_start > file_bytes || !parse_header_meta(hdr, is_v2, m)) return false;

        m.tokens.resize(tok_bytes / sizeof(std::int32_t));
        if (tok_bytes > 0u) {
            in.read(reinterpret_cast<char*>(m.tokens.data()),
                    static_cast<std::streamsize>(tok_bytes));
        }
        detail::Sha256 tok_sha;
        if (tok_bytes > 0u) tok_sha.update(m.tokens.data(), tok_bytes);
        std::string hdr_th;
        if (!in || !detail::JsonScanner::extract_str(hdr, "token_ids_hash", hdr_th) ||
            hdr_th != tok_sha.hex(64u)) {
            return false;
        }
        const detail::KeyMeta km{m.model_fingerprint, m.kv_dtype, m.loop_fingerprint};
        return m.key ==
                   slab_key_for(m.slab_kind, m.organ_id, m.tokens.data(), m.tokens.size(), km) &&
               parse_tensors_manifest(hdr, m);
    }

    void scan_existing_slabs() {
        std::error_code ec;
        for (const auto& dir_ent : std::filesystem::directory_iterator(cfg_.nvme_dir, ec)) {
            if (!dir_ent.is_regular_file()) continue;
            const std::string name = dir_ent.path().filename().string();
            if (name.size() < 9u || name.substr(name.size() - 8u) != ".lpc.bin") continue;
            try {
                const auto fsz = static_cast<std::size_t>(dir_ent.file_size(ec));
                EntryMeta m;
                if (ec || !load_slab_meta(dir_ent.path(), fsz, m)) continue;
                const std::string key = m.key;
                auto [it, ins] = entries_.insert_or_assign(key, std::move(m));
                if (ins) index_insert_locked(it->second);
            } catch (...) {
                continue;
            }
        }
    }

    LpcConfig cfg_;
    mutable std::mutex mu_;
    std::atomic<std::uint64_t> tmp_nonce_{0};
    std::uint64_t step_ = 0;
    std::unordered_map<std::string, EntryMeta> entries_;
    std::map<std::size_t, std::size_t> len_counts_;
    std::unordered_map<std::uint64_t, std::vector<std::string>> prefix_index_;
    std::list<std::pair<std::string, detail::AlignedBuffer>> ram_lru_;
    std::unordered_map<std::string,
                       std::list<std::pair<std::string, detail::AlignedBuffer>>::iterator>
        ram_map_;
    std::size_t ram_bytes_ = 0;
    LpcStats stats_;
};

}  // namespace flash_loop
