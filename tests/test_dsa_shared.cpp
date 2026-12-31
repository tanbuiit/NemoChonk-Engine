#include "nc_dsa_shared.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

struct FakeBatch {
    int num_lanes = 0;
    int row0[32] = {};
    int rows[32] = {};
    int start_pos[32] = {};
    const uint32_t* page_table[32] = {};
    const uint8_t* idx_cache[32] = {};
};

int failures = 0;

void check(bool ok, const char* name) {
    std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", name);
    if (!ok) ++failures;
}

FakeBatch make_batch(const std::vector<int>& rows, int start = 9 * 256 + 1) {
    FakeBatch sb;
    sb.num_lanes = static_cast<int>(rows.size());
    int row0 = 0;
    for (int l = 0; l < sb.num_lanes; ++l) {
        sb.row0[l] = row0;
        sb.rows[l] = rows[l];
        sb.start_pos[l] = start + l * 3;
        sb.page_table[l] = reinterpret_cast<const uint32_t*>(0x10000 + l * 0x1000);
        sb.idx_cache[l] = reinterpret_cast<const uint8_t*>(0x80000);
        row0 += rows[l];
    }
    return sb;
}

std::vector<std::vector<uint32_t>> make_pages(
    const FakeBatch& sb, int shared_pages = 9)
{
    std::vector<std::vector<uint32_t>> pages(sb.num_lanes);
    for (int l = 0; l < sb.num_lanes; ++l) {
        const int needed = (sb.start_pos[l] + sb.rows[l] + 255) / 256;
        pages[l].reserve(needed);
        for (int p = 0; p < needed; ++p) {
            pages[l].push_back(p < shared_pages
                ? static_cast<uint32_t>(p + 1)
                : static_cast<uint32_t>(1000 + l * 100 + p));
        }
    }
    return pages;
}

std::vector<int> make_sids(int n) {
    std::vector<int> sids(n);
    for (int i = 0; i < n; ++i) sids[i] = i;
    return sids;
}

nc::DsaSharedPlan8 build(
    const FakeBatch& sb, const std::vector<int>& sids,
    const std::vector<std::vector<uint32_t>>& pages,
    bool enabled = true, bool paged = true, int page_tokens = 256)
{
    nc::DsaSharedPlan8 out;
    std::memset(&out, 0xa5, sizeof(out));
    nc::build_dsa_shared_plan8_host(sb, sids.data(), 2048, pages,
                                    enabled, paged, page_tokens, out);
    return out;
}

bool is_zero(const nc::DsaSharedPlan8& plan) {
    nc::DsaSharedPlan8 zero{};
    return std::memcmp(&plan, &zero, sizeof(plan)) == 0;
}

void expect_zero(
    const FakeBatch& sb, const std::vector<int>& sids,
    const std::vector<std::vector<uint32_t>>& pages, const char* name,
    bool enabled = true, bool paged = true, int page_tokens = 256)
{
    check(is_zero(build(sb, sids, pages, enabled, paged, page_tokens)), name);
}

bool valid_coverage(const FakeBatch& sb, const nc::DsaSharedPlan8& plan) {
    if (plan.use_shared != 1 || plan.num_spans <= 0 ||
        plan.num_spans > nc::DsaSharedPlan8::MAX_SPANS || plan.total_tiles <= 0) {
        return false;
    }
    int cumulative = 0;
    for (int s = 0; s < plan.num_spans; ++s) {
        const auto& span = plan.spans[s];
        if (span.n_q <= 0 || span.n_q > nc::DSA_SHARED8_MAX_Q ||
            span.tile_begin < 0 || span.tile_end <= span.tile_begin) {
            return false;
        }
        cumulative += span.tile_end - span.tile_begin;
        if (span.tile_prefix_end != cumulative) return false;
    }
    if (cumulative != plan.total_tiles) return false;

    for (int l = 0; l < sb.num_lanes; ++l) {
        int first = std::max(0, 2048 - sb.start_pos[l]);
        if (first >= sb.rows[l]) continue;
        const int aq = sb.rows[l] - first;
        const int expected_end = (sb.start_pos[l] + sb.rows[l] + 31) >> 5;
        std::vector<std::pair<int, int>> intervals;
        for (int s = 0; s < plan.num_spans; ++s) {
            const auto& span = plan.spans[s];
            int count = 0;
            for (int q = 0; q < span.n_q; ++q) {
                for (int t = first; t < sb.rows[l]; ++t) {
                    if (span.q_row[q] == sb.row0[l] + t) {
                        if (span.q_lim[q] != sb.start_pos[l] + t) return false;
                        ++count;
                        break;
                    }
                }
            }
            if (count == 0) continue;
            if (count != aq) return false;
            intervals.push_back({span.tile_begin, span.tile_end});
        }
        std::sort(intervals.begin(), intervals.end());
        int cur = 0;
        for (const auto& interval : intervals) {
            if (interval.first != cur || interval.second <= interval.first ||
                interval.second > expected_end) {
                return false;
            }
            cur = interval.second;
        }
        if (cur != expected_end) return false;
    }
    return true;
}

} // namespace

int main() {
    using nc::DsaSharedPlan8;
    check(sizeof(nc::DsaSharedSpan8) == 160, "DsaSharedSpan8 is 160 bytes");
    check(sizeof(DsaSharedPlan8) == 3856 && sizeof(DsaSharedPlan8) <= 4112,
          "DsaSharedPlan8 fits the existing 4112-byte allocation");
    check(nc::DSA_PLAN8_SLOTS == 5 && DsaSharedPlan8::MAX_SPANS == 24,
          "five slots and 24 spans");

    for (int B : {2, 4, 8}) {
        FakeBatch sb = make_batch(std::vector<int>(B, 1));
        auto pages = make_pages(sb);
        auto sids = make_sids(B);
        auto plan = build(sb, sids, pages);
        check(plan.use_shared == 1 && plan.num_spans == B + 1 &&
              plan.spans[0].n_q == B && plan.spans[0].tile_end == 72 &&
              valid_coverage(sb, plan), "shared prefix plus COW tails");
    }

    {
        FakeBatch sb = make_batch(std::vector<int>(4, 4));
        auto pages = make_pages(sb);
        auto sids = make_sids(4);
        auto plan = build(sb, sids, pages);
        check(plan.use_shared == 1 && plan.spans[0].n_q == 16 &&
              valid_coverage(sb, plan), "16 queries share one prefix span");
    }

    {
        FakeBatch sb = make_batch(std::vector<int>(4, 1));
        sb.idx_cache[2] = reinterpret_cast<const uint8_t*>(0x90000);
        sb.idx_cache[3] = sb.idx_cache[2];
        auto pages = make_pages(sb);
        auto sids = make_sids(4);
        auto plan = build(sb, sids, pages);
        bool separate = plan.use_shared == 1 && plan.num_spans == 6 &&
            plan.spans[0].n_q == 2 && plan.spans[1].n_q == 2 &&
            plan.spans[0].q_row[0] == 0 && plan.spans[0].q_row[1] == 1 &&
            plan.spans[1].q_row[0] == 2 && plan.spans[1].q_row[1] == 3;
        check(separate && valid_coverage(sb, plan), "mixed idx_cache bases never cross-group");
    }

    {
        FakeBatch sb = make_batch(std::vector<int>(2, 1));
        auto pages = make_pages(sb);
        auto sids = make_sids(2);
        expect_zero(sb, sids, pages, "enabled=false clears the entire plan", false);
        expect_zero(sb, sids, pages, "paged_kv=false clears the entire plan", true, false);
        expect_zero(sb, sids, pages, "unaligned page_tokens clears the plan", true, true, 255);
        expect_zero(sb, sids, pages, "zero page_tokens clears the plan", true, true, 0);

        FakeBatch one = make_batch(std::vector<int>(1, 1));
        auto one_pages = make_pages(one);
        auto one_sids = make_sids(1);
        expect_zero(one, one_sids, one_pages, "B=1 falls back");

        FakeBatch too_many = make_batch(std::vector<int>(2, 1));
        too_many.num_lanes = 33;
        auto many_sids = make_sids(33);
        std::vector<std::vector<uint32_t>> many_pages(33);
        expect_zero(too_many, many_sids, many_pages, "B>32 falls back");

        auto short_pages = pages;
        short_pages[1].resize(2);
        expect_zero(sb, sids, short_pages, "pg.size() below pages_needed falls back");

        auto bad_sid = sids;
        bad_sid[1] = -1;
        expect_zero(sb, bad_sid, pages, "negative slot_id falls back");
        bad_sid[1] = 2;
        expect_zero(sb, bad_sid, pages, "out-of-bounds slot_id falls back");

        FakeBatch null_pt = sb;
        null_pt.page_table[1] = nullptr;
        expect_zero(null_pt, sids, pages, "null page_table falls back");
        FakeBatch null_idx = sb;
        null_idx.idx_cache[0] = nullptr;
        expect_zero(null_idx, sids, pages, "null idx_cache falls back");

        nc::DsaSharedPlan8 null_sids_plan;
        nc::build_dsa_shared_plan8_host(sb, nullptr, 2048, pages,
                                        true, true, 256, null_sids_plan);
        check(is_zero(null_sids_plan), "null lane_slot_ids falls back");
    }

    {
        FakeBatch sb = make_batch(std::vector<int>(2, 1));
        auto pages = make_pages(sb, 7);
        auto sids = make_sids(2);
        expect_zero(sb, sids, pages, "lcp=7 cannot form a shared span");
    }

    {
        FakeBatch sb = make_batch(std::vector<int>{17, 1});
        auto pages = make_pages(sb);
        auto sids = make_sids(2);
        expect_zero(sb, sids, pages, "aq>16 falls back");
    }

    {
        FakeBatch sb = make_batch(std::vector<int>(32, 1));
        std::vector<std::vector<uint32_t>> pages(32);
        for (int l = 0; l < 32; ++l) {
            const int needed = (sb.start_pos[l] + sb.rows[l] + 255) / 256;
            for (int p = 0; p < needed; ++p) {
                const int pair = l / 2;
                pages[l].push_back(p < 8
                    ? static_cast<uint32_t>(pair * 16 + p)
                    : static_cast<uint32_t>(1000 + l * 16 + p));
            }
        }
        auto sids = make_sids(32);
        expect_zero(sb, sids, pages, "span overflow above MAX_SPANS clears the plan");
    }

    std::printf("test_dsa_shared: %s (%d failures)\n",
                failures == 0 ? "PASS" : "FAIL", failures);
    return failures == 0 ? 0 : 1;
}
