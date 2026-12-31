#undef NDEBUG
#include "nc_nvme_prefix.h"
#include <cassert>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>
#include <fcntl.h>
#include <unistd.h>

using namespace nc::nvme_prefix;
namespace fs = std::filesystem;

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "CHECK failed at line %d: %s\n", __LINE__, #x); std::exit(1); } } while (0)

struct TempDir {
    fs::path path;
    TempDir() {
        std::string pattern = (fs::temp_directory_path() / "nc-nvme-prefix-XXXXXX").string();
        std::vector<char> p(pattern.begin(), pattern.end());
        p.push_back('\0');
        CHECK(mkdtemp(p.data()) != nullptr);
        path = p.data();
    }
    ~TempDir() { fs::remove_all(path); }
};

Config config(const fs::path& dir) {
    Config c;
    c.directory = dir.string(); c.max_bytes = 16ULL << 20; c.min_free_bytes = 0; c.min_tokens = 1;
    c.model_config_hash = 0x12345678; c.numeric_mode_tag = 77; c.rank = 0; c.world = 2;
    c.num_layers = 1; c.conv_bytes = 3; c.ssm_bytes = 5; // Deliberately unaligned tail sections.
    return c;
}
Snapshot snapshot(std::vector<int32_t> tokens, std::vector<ImageSpan> spans = {}) {
    return Snapshot{std::move(tokens), std::move(spans), 1};
}
Metadata metadata_for(const Config& c, const Snapshot& s) {
    Metadata m{};
    m.model_config_hash = c.model_config_hash; m.numeric_mode_tag = c.numeric_mode_tag;
    m.rank = c.rank; m.world = c.world; m.num_layers = c.num_layers;
    m.kv_page_bytes = c.kv_page_bytes; m.idx_page_bytes = c.idx_page_bytes;
    m.conv_bytes = c.conv_bytes; m.ssm_bytes = c.ssm_bytes; m.hidden_bytes = c.hidden_bytes;
    m.num_tokens = s.tokens.size(); m.num_pages = s.num_pages;
    m.token_seq_hash = hash_tokens(s.tokens); m.image_span_count = s.image_spans.size();
    m.image_span_hash = hash_image_spans(s.image_spans); m.mtp_valid = s.mtp_valid ? 1 : 0;
    return m;
}
std::vector<uint8_t> stream_bytes(const Config& c, const Snapshot& s, unsigned seed = 0) {
    size_t n = static_cast<size_t>(c.num_layers * s.num_pages * (c.kv_page_bytes + c.idx_page_bytes) +
                                   c.conv_bytes + c.ssm_bytes + c.hidden_bytes);
    std::vector<uint8_t> out(n);
    for (size_t i = 0; i < n; ++i) out[i] = static_cast<uint8_t>(i * 37 + seed);
    return out;
}
LookupResult save_ok(Cache& cache, const Snapshot& s, const std::vector<uint8_t>& stream) {
    LookupResult hit;
    bool ok = cache.save(s, [&](uint64_t off, void* dst, size_t n) {
        if (off + n > stream.size()) return false;
        std::memcpy(dst, stream.data() + off, n); return true;
    }, &hit);
    CHECK(ok && hit.found); return hit;
}
void load_ok(Cache& cache, const LookupResult& hit, const std::vector<uint8_t>& expected) {
    std::vector<uint8_t> out(expected.size(), 0);
    bool ok = cache.load(hit, [&](uint64_t off, const void* src, size_t n) {
        if (off + n > out.size()) return false;
        std::memcpy(out.data() + off, src, n); return true;
    });
    CHECK(ok && out == expected);
}
bool no_tmp(const fs::path& dir) {
    for (const auto& e : fs::directory_iterator(dir))
        if (e.path().filename().string().find(".tmp") != std::string::npos) return false;
    return true;
}
void flip_byte(const fs::path& path, uint64_t off) {
    int fd = open(path.c_str(), O_RDWR); CHECK(fd >= 0);
    uint8_t b = 0; CHECK(pread(fd, &b, 1, static_cast<off_t>(off)) == 1);
    b ^= 0x80; CHECK(pwrite(fd, &b, 1, static_cast<off_t>(off)) == 1);
    CHECK(fsync(fd) == 0); CHECK(close(fd) == 0);
}

void test_env_and_disabled() {
    unsetenv("NC_NVME_PREFIX_DIR"); unsetenv("NC_NVME_PREFIX_MAX_GB");
    unsetenv("NC_NVME_PREFIX_MIN_FREE_GB"); unsetenv("NC_NVME_PREFIX_MIN_LEN");
    unsetenv("NC_NVME_PREFIX_MIN_DELTA"); unsetenv("NC_NVME_PREFIX_MILESTONES");
    Config defaults = Config::from_env();
    CHECK(defaults.directory.empty() && defaults.max_bytes == (100ULL << 30));
    CHECK(defaults.min_free_bytes == (20ULL << 30) && defaults.min_tokens == 32768);
    CHECK(defaults.min_delta == 32768 && !defaults.allow_milestones);
    CHECK(defaults.kv_page_bytes == 135168 && defaults.idx_page_bytes == 33792 && defaults.hidden_bytes == 11264);
    Cache disabled(defaults); CHECK(!disabled.enabled() && disabled.startup());
    CHECK(!disabled.save(snapshot({1}), [](uint64_t, void*, size_t) { return true; }));
    TempDir d;
    setenv("NC_NVME_PREFIX_DIR", d.path.c_str(), 1);
    setenv("NC_NVME_PREFIX_MAX_GB", "1", 1);
    setenv("NC_NVME_PREFIX_MIN_FREE_GB", "0", 1);
    setenv("NC_NVME_PREFIX_MIN_LEN", "7", 1);
    setenv("NC_NVME_PREFIX_MIN_DELTA", "9", 1);
    setenv("NC_NVME_PREFIX_MILESTONES", "1", 1);
    Config c = Config::from_env(); c.num_layers = 1; c.conv_bytes = 3; c.ssm_bytes = 5;
    CHECK(c.max_bytes == (1ULL << 30) && c.min_free_bytes == 0 && c.min_tokens == 7);
    CHECK(c.min_delta == 9 && c.allow_milestones);
    Cache cache(c); CHECK(cache.enabled() && cache.startup());
    auto small = snapshot({1, 2, 3, 4, 5, 6});
    CHECK(!cache.save(small, [](uint64_t, void*, size_t) { return true; }));
    auto seven = snapshot({1, 2, 3, 4, 5, 6, 7});
    auto bytes = stream_bytes(c, seven); save_ok(cache, seven, bytes);
    unsetenv("NC_NVME_PREFIX_DIR"); unsetenv("NC_NVME_PREFIX_MAX_GB");
    unsetenv("NC_NVME_PREFIX_MIN_FREE_GB"); unsetenv("NC_NVME_PREFIX_MIN_LEN");
    unsetenv("NC_NVME_PREFIX_MIN_DELTA"); unsetenv("NC_NVME_PREFIX_MILESTONES");
}

void test_roundtrip_and_longest_prefix() {
    TempDir d; Config c = config(d.path); Cache cache(c); CHECK(cache.startup());
    auto s = snapshot({11, 22, 33, 44}, {{1, 3, 2, 0xabc}});
    auto bytes = stream_bytes(c, s, 9); LookupResult saved = save_ok(cache, s, bytes);
    CHECK(saved.metadata.idx_page_bytes == 33792 && saved.metadata.hidden_bytes == 11264);
    CHECK(saved.metadata.stream_payload_offset == 4 * 4 + 32 && no_tmp(d.path));
    CHECK(fs::file_size(saved.path) == HEADER_BYTES + saved.metadata.payload_bytes);
    auto request = s; request.tokens.push_back(55);
    LookupResult hit = cache.longest_prefix(request);
    CHECK(hit.found && hit.path == saved.path); load_ok(cache, hit, bytes);
    auto shorter = snapshot({11, 22, 33}, {{1, 3, 2, 0xabc}});
    save_ok(cache, shorter, stream_bytes(c, shorter, 10));
    hit = cache.longest_prefix(request); CHECK(hit.found && hit.path == saved.path);
    auto wrong_image = request; wrong_image.image_spans[0].hash ^= 1;
    hit = cache.longest_prefix(wrong_image); CHECK(!hit.found || hit.path != saved.path);
}

void test_should_skip_save() {
    CHECK(!should_skip_save(100, 149, 0));
    CHECK(should_skip_save(100, 149, 50));
    CHECK(!should_skip_save(100, 150, 50));
    CHECK(!should_skip_save(100, 151, 50));
    CHECK(!should_skip_save(11, 10, 1));
    CHECK(should_skip_save(UINT64_MAX - 5, UINT64_MAX, 10));
    CHECK(!should_skip_save(UINT64_MAX - 10, UINT64_MAX, 10));
    CHECK(should_skip_save(UINT64_MAX, UINT64_MAX, UINT64_MAX));

    TempDir d;
    Config c = config(d.path);
    c.min_delta = 4;
    Cache cache(c);
    CHECK(cache.startup());
    auto base = snapshot({1, 2, 3, 4, 5, 6, 7, 8}, {{2, 4, 2, 0xabc}});
    base.num_pages = 2;
    base.mtp_valid = true;
    LookupResult saved = save_ok(cache, base, stream_bytes(c, base, 3));
    const Metadata base_meta = metadata_for(c, base);
    LookupResult exact = cache.exact(base_meta);
    CHECK(exact.found && exact.metadata.num_pages == saved.metadata.num_pages);
    CHECK(should_skip_save(base, base_meta, exact, {}, c, 4));

    auto extended = base;
    extended.tokens.insert(extended.tokens.end(), {9, 10, 11, 12});
    extended.num_pages = 3;
    const Metadata extended_meta = metadata_for(c, extended);
    CHECK(!cache.exact(extended_meta).found);
    LookupResult best = cache.longest_prefix(extended);
    CHECK(best.found && best.metadata.num_tokens == base.tokens.size());
    c.min_delta = 5;
    CHECK(should_skip_save(extended, extended_meta, {}, best, c, 4));
    c.min_delta = 4;
    CHECK(!should_skip_save(extended, extended_meta, {}, best, c, 4));
    c.min_delta = 0;
    CHECK(!should_skip_save(extended, extended_meta, {}, best, c, 4));
    CHECK(!should_skip_save(extended, extended_meta, {}, {}, c, 4));

    auto wrong_mtp = extended;
    wrong_mtp.mtp_valid = false;
    const Metadata wrong_mtp_meta = metadata_for(c, wrong_mtp);
    best = cache.longest_prefix(wrong_mtp);
    CHECK(best.found);
    c.min_delta = 5;
    CHECK(!should_skip_save(wrong_mtp, wrong_mtp_meta, {}, best, c, 4));
    LookupResult incompatible_exact = exact;
    auto wrong_base = base;
    wrong_base.mtp_valid = false;
    c.min_delta = 0;
    CHECK(!should_skip_save(wrong_base, metadata_for(c, wrong_base), incompatible_exact, {}, c, 4));

    best = cache.longest_prefix(extended);
    c.min_delta = 5;
    Config wrong_tag = c;
    wrong_tag.numeric_mode_tag++;
    CHECK(!should_skip_save(extended, extended_meta, {}, best, wrong_tag, 4));
    auto wrong_image = extended;
    wrong_image.image_spans[0].hash ^= 1;
    CHECK(!should_skip_save(wrong_image, metadata_for(c, wrong_image), {}, best, c, 4));
    auto crossing_image = extended;
    crossing_image.image_spans.push_back({6, 10, 2, 0xdef});
    CHECK(!should_skip_save(crossing_image, metadata_for(c, crossing_image), {}, best, c, 4));
    LookupResult wrong_pages = best;
    wrong_pages.metadata.num_pages = 1;
    CHECK(!should_skip_save(extended, extended_meta, {}, wrong_pages, c, 4));
}

void test_forced_direct_fallback() {
    TempDir d; Config c = config(d.path); c.test_inject_direct_einval = true;
    Cache cache(c); CHECK(cache.startup());
    auto s = snapshot({5, 6, 7, 8}); auto bytes = stream_bytes(c, s, 4);
    LookupResult hit = save_ok(cache, s, bytes);
    CHECK(cache.direct_io_fallbacks() == 1 && !cache.last_io_was_direct());
    load_ok(cache, hit, bytes);
    CHECK(cache.direct_io_fallbacks() == 2 && !cache.last_io_was_direct());
}

void test_corruption_and_truncation() {
    TempDir d; Config c = config(d.path); Cache cache(c); CHECK(cache.startup());
    auto s = snapshot({9, 8, 7, 6}); auto bytes = stream_bytes(c, s);
    LookupResult hit = save_ok(cache, s, bytes);
    flip_byte(hit.path, offsetof(Header, numeric_mode_tag));
    CHECK(cache.scan() && !cache.longest_prefix(s).found && !fs::exists(hit.path));
    hit = save_ok(cache, s, bytes); hit = cache.longest_prefix(s);
    flip_byte(hit.path, fs::file_size(hit.path) - 1);
    CHECK(!cache.load(hit, [](uint64_t, const void*, size_t) { return true; }) && !fs::exists(hit.path));
    hit = save_ok(cache, s, bytes); hit = cache.longest_prefix(s);
    CHECK(truncate(hit.path.c_str(), fs::file_size(hit.path) - 1) == 0);
    CHECK(!cache.load(hit, [](uint64_t, const void*, size_t) { return true; }) && !fs::exists(hit.path));
}

void test_identity_and_rank_separation() {
    TempDir d; Config c = config(d.path); Cache original(c); CHECK(original.startup());
    auto s = snapshot({1, 3, 5, 7}); s.mtp_valid = true; auto a = stream_bytes(c, s, 1);
    LookupResult ah = save_ok(original, s, a); CHECK(ah.metadata.mtp_valid == 1);
    Config wrong = c; wrong.numeric_mode_tag++; Cache wrong_tag(wrong); CHECK(wrong_tag.startup());
    CHECK(!wrong_tag.longest_prefix(s).found);
    CHECK(!wrong_tag.load(ah, [](uint64_t, const void*, size_t) { return true; }));
    wrong = c; wrong.world++; Cache wrong_world(wrong); CHECK(wrong_world.startup());
    CHECK(!wrong_world.longest_prefix(s).found);
    wrong = c; wrong.rank = 1; wrong.conv_bytes = 7; wrong.ssm_bytes = 11; wrong.hidden_bytes = 11265;
    Cache rank1(wrong); CHECK(rank1.startup()); CHECK(!rank1.longest_prefix(s).found);
    auto b = stream_bytes(wrong, s, 2); LookupResult bh = save_ok(rank1, s, b);
    CHECK(bh.path != ah.path && fs::exists(ah.path) && fs::exists(bh.path));
    Cache local(wrong); CHECK(local.startup()); // Rank 0's key must select rank 1's local file.
    Metadata key = ah.metadata; LookupResult hit = local.exact(key);
    CHECK(hit.found && hit.path == bh.path && hit.metadata.rank == 1);
    CHECK(hit.metadata.conv_bytes == 7 && hit.metadata.mtp_valid == 1); load_ok(local, hit, b);
    auto bad = key; bad.num_tokens++; CHECK(!local.exact(bad).found);
    bad = key; bad.token_seq_hash ^= 1; CHECK(!local.exact(bad).found);
    bad = key; bad.numeric_mode_tag++; CHECK(!local.exact(bad).found);
    bad = key; bad.mtp_valid = 0; CHECK(!local.exact(bad).found);
    load_ok(original, original.longest_prefix(s), a);
}

void test_atomic_cleanup() {
    TempDir d; Config c = config(d.path); Cache cache(c); CHECK(cache.startup());
    auto s = snapshot({2, 4, 6, 8}); save_ok(cache, s, stream_bytes(c, s)); CHECK(no_tmp(d.path));
    auto other = snapshot({8, 7, 6, 5});
    CHECK(!cache.save(other, [](uint64_t, void*, size_t) { return false; }) && no_tmp(d.path));
    fs::path orphan = d.path / "ncprefix-orphan.tmp.123"; std::ofstream(orphan) << "partial";
    Cache restarted(c); CHECK(restarted.startup() && !fs::exists(orphan) && no_tmp(d.path));
}

void test_lru_and_free_floor() {
    TempDir d; Config c = config(d.path);
    auto a = snapshot({1, 2, 3, 4}), b = snapshot({2, 3, 4, 5}), dsnap = snapshot({3, 4, 5, 6});
    size_t file_bytes = HEADER_BYTES + a.tokens.size() * 4 + stream_bytes(c, a).size();
    c.max_bytes = 2 * file_bytes; Cache cache(c); CHECK(cache.startup());
    LookupResult ah = save_ok(cache, a, stream_bytes(c, a, 1)); save_ok(cache, b, stream_bytes(c, b, 2));
    CHECK(cache.exact(ah.metadata).found); // Exact lookup makes A newer than B.
    save_ok(cache, dsnap, stream_bytes(c, dsnap, 3));
    CHECK(cache.longest_prefix(a).found && !cache.longest_prefix(b).found && cache.longest_prefix(dsnap).found);
    TempDir full; Config floor = config(full.path); floor.min_free_bytes = UINT64_MAX;
    Cache skipped(floor); CHECK(skipped.startup());
    CHECK(!skipped.save(a, [](uint64_t, void*, size_t) { return true; }) && no_tmp(full.path));
    CHECK(fs::directory_iterator(full.path) == fs::directory_iterator{});
}

void test_multi_evict_and_large_multichunk() {
    // 1. Multi-entry eviction: saving one file larger than free cap must evict 2+ entries.
    {
        TempDir d; Config c = config(d.path);
        auto a = snapshot({10, 20, 30, 40}), b = snapshot({11, 21, 31, 41}), e1 = snapshot({12, 22, 32, 42});
        size_t fb = HEADER_BYTES + a.tokens.size() * 4 + stream_bytes(c, a).size();
        auto big = snapshot({13, 23, 33, 43}); big.num_pages = 3;
        size_t big_fb = HEADER_BYTES + big.tokens.size() * 4 + stream_bytes(c, big).size();
        c.max_bytes = 3 * fb;
        Cache cache(c); CHECK(cache.startup());
        save_ok(cache, a, stream_bytes(c, a, 1));
        save_ok(cache, b, stream_bytes(c, b, 2));
        save_ok(cache, e1, stream_bytes(c, e1, 3));
        CHECK(big_fb > fb && big_fb <= c.max_bytes);
        save_ok(cache, big, stream_bytes(c, big, 4));
        CHECK(!cache.longest_prefix(a).found && !cache.longest_prefix(b).found && cache.longest_prefix(big).found);
    }
    // 2. >16 MiB multi-chunk save/load crossing BOUNCE_BYTES with unaligned tail.
    {
        TempDir d; Config c = config(d.path);
        c.num_layers = 1;
        c.kv_page_bytes = 4 * 1024 * 1024;
        c.idx_page_bytes = 33792;
        c.conv_bytes = 12345;
        c.ssm_bytes = 6789;
        c.hidden_bytes = 11264;
        c.max_bytes = 128ULL << 20;
        auto s = snapshot({5, 6, 7, 8}); s.num_pages = 5; // >20 MiB stream, crosses 16 MiB bounce boundary
        auto data = stream_bytes(c, s, 77);
        CHECK(data.size() > (16ULL << 20));
        Cache cache(c); CHECK(cache.startup());
        auto hit = save_ok(cache, s, data);
        load_ok(cache, hit, data);
    }
}


static void test_partial_ram_hit_upgrade_policy() {
    CHECK(NVME_PARTIAL_HIT_MIN_GAIN == 8192ULL);

    // No RAM hit -> always check NVMe and accept any non-empty NVMe hit.
    CHECK(should_check_nvme_prefix(-1, 0, 1024));
    CHECK(should_check_nvme_prefix(0, 0, 1024));
    CHECK(!should_use_nvme_hit(-1, 0, 0));
    CHECK(should_use_nvme_hit(-1, 0, 32768));
    CHECK(should_use_nvme_hit(2, 0, 4096));

    // Warm turn (small uncached tail < 8192) -> skip NVMe lookup completely.
    CHECK(!should_check_nvme_prefix(1, 200000, 200000));
    CHECK(!should_check_nvme_prefix(1, 200000, 200512));
    CHECK(!should_check_nvme_prefix(1, 9216, 9216 + 8191));

    // Shared system prompt hit with >= 8192 uncached tokens -> check NVMe.
    CHECK(should_check_nvme_prefix(1, 9216, 9216 + 8192));
    CHECK(should_check_nvme_prefix(1, 9216, 254827));

    // Only upgrade from RAM hit when NVMe snapshot gains >= 8192 tokens.
    CHECK(!should_use_nvme_hit(1, 9216, 0));
    CHECK(!should_use_nvme_hit(1, 9216, 4096));
    CHECK(!should_use_nvme_hit(1, 9216, 9216));
    CHECK(!should_use_nvme_hit(1, 9216, 9216 + 8191));
    CHECK(should_use_nvme_hit(1, 9216, 9216 + 8192));
    CHECK(should_use_nvme_hit(1, 9216, 250000));

    // Explicit custom threshold override.
    CHECK(!should_check_nvme_prefix(1, 1000, 2000, 2048));
    CHECK(should_check_nvme_prefix(1, 1000, 3048, 2048));
    CHECK(!should_use_nvme_hit(1, 1000, 3047, 2048));
    CHECK(should_use_nvme_hit(1, 1000, 3048, 2048));
}

int main() {
    test_env_and_disabled();
    test_roundtrip_and_longest_prefix();
    test_should_skip_save();
    test_forced_direct_fallback();
    test_corruption_and_truncation();
    test_identity_and_rank_separation();
    test_atomic_cleanup();
    test_lru_and_free_floor();
    test_multi_evict_and_large_multichunk();
    test_partial_ram_hit_upgrade_policy();
    std::puts("nvme_prefix: all tests passed");
}
