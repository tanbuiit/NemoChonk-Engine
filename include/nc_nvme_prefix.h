#pragma once
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>
namespace nc::nvme_prefix {
inline constexpr size_t HEADER_BYTES = 4096;
inline constexpr size_t BOUNCE_BYTES = 16ULL * 1024 * 1024;
inline constexpr uint64_t DEFAULT_KV_PAGE_BYTES = 135168;
inline constexpr uint64_t DEFAULT_IDX_PAGE_BYTES = 33792;
inline constexpr uint64_t DEFAULT_HIDDEN_BYTES = 11264;
inline constexpr uint64_t MAGIC = 0x4e43565052464931ULL; // "NCVPRFI1"
inline constexpr uint32_t VERSION = 1;
struct ImageSpan {
    uint64_t start_pos = 0, end_pos = 0, num_tokens = 0, hash = 0;
    bool operator==(const ImageSpan& o) const {
        return start_pos == o.start_pos && end_pos == o.end_pos &&
               num_tokens == o.num_tokens && hash == o.hash;
    }
};
struct Snapshot {
    std::vector<int32_t> tokens;
    std::vector<ImageSpan> image_spans;
    uint64_t num_pages = 0;
    bool mtp_valid = false;
};
struct Config {
    std::string directory; // NC_NVME_PREFIX_DIR; unset/empty disables the cache.
    uint64_t max_bytes = 100ULL << 30;       // NC_NVME_PREFIX_MAX_GB
    uint64_t min_free_bytes = 20ULL << 30;   // NC_NVME_PREFIX_MIN_FREE_GB
    uint64_t min_tokens = 32768;             // NC_NVME_PREFIX_MIN_LEN
    uint64_t min_delta = 32768;              // NC_NVME_PREFIX_MIN_DELTA
    uint64_t model_config_hash = 0;
    uint32_t numeric_mode_tag = 0, rank = 0, world = 1, num_layers = 0;
    uint64_t kv_page_bytes = DEFAULT_KV_PAGE_BYTES;
    uint64_t idx_page_bytes = DEFAULT_IDX_PAGE_BYTES;
    uint64_t conv_bytes = 0, ssm_bytes = 0;
    uint64_t hidden_bytes = DEFAULT_HIDDEN_BYTES;
    bool allow_milestones = false;           // NC_NVME_PREFIX_MILESTONES
    bool test_inject_direct_einval = false; // Deterministic O_DIRECT fallback test hook.
    static Config from_env();
};
// All offsets below are byte offsets. Callback offsets are relative to the packed
// stream (KV=0), not to the file or to the token/span metadata preceding it.
// Copies must complete before a callback returns; direct-I/O fallback may replay them.
struct Metadata {
    uint64_t model_config_hash = 0;
    uint32_t numeric_mode_tag = 0, rank = 0, world = 0, num_layers = 0;
    uint64_t kv_page_bytes = 0, idx_page_bytes = 0, conv_bytes = 0;
    uint64_t ssm_bytes = 0, hidden_bytes = 0;
    uint64_t num_tokens = 0, num_pages = 0, token_seq_hash = 0;
    uint32_t image_span_count = 0;
    uint64_t image_span_hash = 0;
    uint64_t token_bytes = 0, span_bytes = 0, stream_payload_offset = 0;
    uint64_t kv_bytes = 0, indexer_bytes = 0, stream_bytes = 0, payload_bytes = 0;
    uint32_t mtp_valid = 0; // Persisted state flag; must be 0 or 1 on disk.
};
struct LookupResult {
    bool found = false;
    std::string path;
    Metadata metadata;
    explicit operator bool() const { return found; }
};
bool should_skip_save(uint64_t existing_tokens, uint64_t new_tokens, uint64_t min_delta);
bool should_skip_save(const Snapshot& snapshot, const Metadata& local_meta,
                      const LookupResult& exact_hit, const LookupResult& longest_hit,
                      const Config& config, uint64_t page_tokens);
using StreamWriteCallback = std::function<bool(uint64_t offset, void* host_dst, size_t bytes)>;
using StreamReadCallback = std::function<bool(uint64_t offset, const void* host_src, size_t bytes)>;
// Fixed little-endian-file-format header. The host implementation explicitly
// encodes token/span payloads little-endian as well. header_crc32 covers every
// header byte except its own four-byte field; payload_crc32 covers exact payload
// bytes only (never O_DIRECT padding).
struct alignas(HEADER_BYTES) Header {
    uint64_t magic;
    uint32_t version, header_bytes;
    uint64_t model_config_hash;
    uint32_t numeric_mode_tag, rank, world, num_layers;
    uint64_t kv_page_bytes, idx_page_bytes, conv_bytes, ssm_bytes, hidden_bytes;
    uint64_t num_tokens, num_pages, token_seq_hash, image_span_hash;
    uint64_t payload_bytes, stream_bytes;
    uint32_t image_span_count, payload_crc32, header_crc32, mtp_valid;
    std::array<uint8_t, HEADER_BYTES - 144> reserved;
};
static_assert(sizeof(Header) == HEADER_BYTES && alignof(Header) == HEADER_BYTES);
uint32_t compute_header_crc32(const Header& header);
uint64_t hash_tokens(const std::vector<int32_t>& tokens);
uint64_t hash_image_spans(const std::vector<ImageSpan>& spans);

static constexpr uint64_t NVME_PARTIAL_HIT_MIN_GAIN = 8192ULL;

inline bool should_check_nvme_prefix(
    int ram_best_global_idx,
    int ram_best_len,
    size_t req_len,
    uint64_t min_upgrade_gain = NVME_PARTIAL_HIT_MIN_GAIN) noexcept
{
    if (ram_best_global_idx < 0 || ram_best_len <= 0) return true;
    if (req_len <= static_cast<size_t>(ram_best_len)) return false;
    return (req_len - static_cast<size_t>(ram_best_len)) >= min_upgrade_gain;
}

inline bool should_use_nvme_hit(
    int ram_best_global_idx,
    int ram_best_len,
    uint64_t nvme_hit_tokens,
    uint64_t min_upgrade_gain = NVME_PARTIAL_HIT_MIN_GAIN) noexcept
{
    if (nvme_hit_tokens == 0ULL) return false;
    if (ram_best_global_idx < 0 || ram_best_len <= 0) return true;
    if (nvme_hit_tokens <= static_cast<uint64_t>(ram_best_len)) return false;
    return (nvme_hit_tokens - static_cast<uint64_t>(ram_best_len)) >= min_upgrade_gain;
}
class Cache {
public:
    explicit Cache(Config config = Config::from_env());
    ~Cache();
    Cache(const Cache&) = delete;
    Cache& operator=(const Cache&) = delete;
    bool enabled() const;
    bool startup(); // Create directory, remove orphan .tmp files, scan and enforce cap.
    bool scan();    // Rescan; valid other-rank/identity files are left untouched.
    LookupResult longest_prefix(const Snapshot& request);
    LookupResult exact(const Metadata& key); // Stable milestone key; uses this cache's local rank.
    bool save(const Snapshot& snapshot, const StreamWriteCallback& copy_to_host,
              LookupResult* saved = nullptr);
    bool load(const LookupResult& hit, const StreamReadCallback& copy_from_host);
    bool invalidate(const LookupResult& hit);
    uint64_t direct_io_fallbacks() const;
    bool last_io_was_direct() const;
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
} // namespace nc::nvme_prefix
