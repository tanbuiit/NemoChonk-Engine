#include "nc_dsa_split.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <tuple>
#include <vector>

namespace {

struct HostBatch {
    int num_lanes = 0;
    int max_rows = 0;
    int total_rows = 0;
    int score_stride = 0;
    int row0[32] = {};
    int rows[32] = {};
    int start_pos[32] = {};
};

struct alignas(16) HostPlan {
    uint32_t owner_mask;
    int32_t rank;
    int32_t valid;
    int32_t num_lanes;
    int32_t total_rows;
    int32_t xfer_rows;
    int32_t count[2];
    int32_t rows[2][32];
};

static_assert(sizeof(HostPlan) == 288, "DsaLaneSplitPlan layout");

uint32_t reference_mask(const std::vector<uint64_t>& lengths) {
    const int B = static_cast<int>(lengths.size());
    uint64_t total = 0;
    for (uint64_t L : lengths) total += L;
    auto best = std::make_tuple(~0ULL, ~0ULL, 0u);
    const uint32_t num_masks = 1u << B;
    for (uint32_t mask = 0; mask < num_masks; ++mask) {
        uint64_t sum1 = 0;
        for (int l = 0; l < B; ++l) {
            if ((mask & (1u << l)) != 0u) sum1 += lengths[l];
        }
        const uint64_t sum0 = total - sum1;
        const auto candidate =
            std::make_tuple(std::max(sum0, sum1),
                            (sum0 >= sum1) ? sum0 - sum1 : sum1 - sum0,
                            mask);
        if (candidate < best) best = candidate;
    }
    return std::get<2>(best);
}

HostBatch make_batch(const std::vector<int>& rows,
                     const std::vector<uint64_t>& lengths,
                     int score_stride = 1000000) {
    HostBatch b;
    b.num_lanes = static_cast<int>(rows.size());
    b.score_stride = score_stride;
    int row = 0;
    for (size_t l = 0; l < rows.size(); ++l) {
        b.row0[l] = row;
        b.rows[l] = rows[l];
        b.start_pos[l] = static_cast<int>(lengths[l]) - rows[l];
        b.max_rows = std::max(b.max_rows, rows[l]);
        row += rows[l];
    }
    b.total_rows = row;
    return b;
}

} // namespace

int main() {
    int failures = 0;
    auto expect = [&](bool ok, const char* what) {
        if (!ok) {
            std::printf("FAIL: %s\n", what);
            ++failures;
        }
    };

    auto check_valid = [&](const std::vector<int>& rows,
                           const std::vector<uint64_t>& lengths,
                           const char* name) {
        HostBatch b = make_batch(rows, lengths);
        HostPlan p0{};
        HostPlan p1{};
        const bool ok0 = nc::dsa_lane_split_build(&b, &p0, 0, 2048, 32768, 1);
        const bool ok1 = nc::dsa_lane_split_build(&b, &p1, 1, 2048, 32768, 1);
        expect(ok0 && ok1 && p0.valid == 1 && p1.valid == 1, name);
        if (!ok0 || !ok1) return;
        const uint32_t ref = reference_mask(lengths);
        expect(p0.owner_mask == ref && p1.owner_mask == ref, "deterministic optimal mask");
        expect(p0.count[0] == p1.count[0] && p0.count[1] == p1.count[1] &&
               p0.xfer_rows == p1.xfer_rows, "rank-invariant wire shape");
        expect(p0.xfer_rows == std::max(p0.count[0], p0.count[1]), "xfer_rows max(counts)");
        expect(p0.xfer_rows <= 32 && p0.xfer_rows * 8192 <= 256 * 1024, "wire budget");

        std::vector<int> seen(b.total_rows, 0);
        for (int rank = 0; rank < 2; ++rank) {
            const HostPlan& p = rank == 0 ? p0 : p1;
            expect(p.rank == rank, "local rank");
            int previous = -1;
            for (int i = 0; i < p.count[rank]; ++i) {
                const int row = p.rows[rank][i];
                expect(row > previous && row >= 0 && row < b.total_rows,
                       "ascending global compact rows");
                previous = row;
                ++seen[row];
            }
        }
        for (int row : seen) expect(row == 1, "exact compact-row bijection");
        for (int l = 0; l < b.num_lanes; ++l) {
            const int owner = static_cast<int>((p0.owner_mask >> l) & 1u);
            const HostPlan& p = owner == 0 ? p0 : p1;
            for (int t = 0; t < b.rows[l]; ++t) {
                const int row = b.row0[l] + t;
                bool found = false;
                for (int i = 0; i < p.count[owner]; ++i) {
                    if (p.rows[owner][i] == row) found = true;
                }
                expect(found, "whole-lane ownership");
            }
        }
    };

    check_valid({2, 3}, {40000, 42000}, "B=2 uneven rows");
    check_valid({1, 2, 3, 4, 5}, {32768, 40000, 50000, 65536, 80000}, "B=5 uneven L");
    check_valid({1, 2, 1, 3, 2, 4, 1},
                {70000, 32768, 90000, 40000, 120000, 50000, 60000}, "B=7 mixed R");
    check_valid({1, 2, 3, 4, 5, 4, 3, 2},
                {40000, 50000, 60000, 70000, 80000, 90000, 100000, 110000}, "B=8 mixed R");
    check_valid({1, 1}, {40000, 40000}, "equal-L complementary tie");
    check_valid({1, 1, 1, 1, 1}, {200000, 32768, 32769, 32770, 32771}, "dominant lane");

    uint32_t rng = 0x12345678u;
    auto next_u32 = [&]() {
        rng = rng * 1664525u + 1013904223u;
        return rng;
    };
    for (int trial = 0; trial < 256; ++trial) {
        const int B = 2 + static_cast<int>(next_u32() % 7u);
        std::vector<int> rows(B);
        std::vector<uint64_t> lengths(B);
        int total = 0;
        for (int l = 0; l < B; ++l) {
            rows[l] = 1 + static_cast<int>(next_u32() % 4u);
            total += rows[l];
            lengths[l] = 32768u + (next_u32() % 160001u);
        }
        expect(total <= 32, "random row cap");
        check_valid(rows, lengths, "random exhaustive comparison");
    }

    auto expect_invalid = [&](HostBatch b, int rank, int topk, int min_l, int host_ok,
                              const char* name) {
        HostPlan p{};
        p.valid = 77;
        const bool ok = nc::dsa_lane_split_build(&b, &p, rank, topk, min_l, host_ok);
        expect(!ok && p.valid == 0, name);
    };

    HostBatch base = make_batch({1, 1}, {40000, 40000});
    expect_invalid(base, 0, 2048, 32768, 0, "host_ok=0");
    expect_invalid(base, -1, 2048, 32768, 1, "negative rank");
    expect_invalid(base, 2, 2048, 32768, 1, "rank=2");
    expect_invalid(base, 0, 1024, 32768, 1, "Top-K != 2048");
    expect_invalid(base, 0, 2048, -1, 1, "negative min_l");
    expect_invalid(make_batch({1}, {40000}), 0, 2048, 32768, 1, "B=1 fallback");
    expect_invalid(make_batch({1, 1, 1, 1, 1, 1, 1, 1, 1},
                              {40000, 40000, 40000, 40000, 40000, 40000, 40000, 40000, 40000}),
                   0, 2048, 32768, 1, "B=9 fallback");
    expect_invalid(make_batch({8, 8, 8, 8, 2},
                              {40000, 40000, 40000, 40000, 40000}),
                   0, 2048, 32768, 1, "total_rows>32");
    HostBatch bad = base;
    bad.max_rows = 0;
    expect_invalid(bad, 0, 2048, 32768, 1, "max_rows=0");
    bad = base; bad.max_rows = 9;
    expect_invalid(bad, 0, 2048, 32768, 1, "max_rows>8");
    bad = base; bad.rows[0] = 0;
    expect_invalid(bad, 0, 2048, 32768, 1, "zero lane rows");
    bad = base; bad.rows[0] = 9; bad.total_rows = 10; bad.row0[1] = 9;
    expect_invalid(bad, 0, 2048, 32768, 1, "lane rows>8");
    bad = base; bad.row0[1] = 2;
    expect_invalid(bad, 0, 2048, 32768, 1, "noncontiguous rows");
    bad = base; bad.total_rows = 3;
    expect_invalid(bad, 0, 2048, 32768, 1, "row-sum mismatch");
    bad = base; bad.start_pos[0] = -1;
    expect_invalid(bad, 0, 2048, 32768, 1, "negative start_pos");
    expect_invalid(make_batch({1, 1}, {2048, 40000}), 0, 2048, 0, 1, "L<=Top-K");
    expect_invalid(make_batch({1, 1}, {30000, 40000}), 0, 2048, 32768, 1, "L<min_l");
    expect_invalid(make_batch({1, 1}, {40000, 40000}, 30000),
                   0, 2048, 32768, 1, "L>score_stride");

    HostPlan null_plan{};
    expect(!nc::dsa_lane_split_build(static_cast<const HostBatch*>(nullptr),
                                     &null_plan, 0, 2048, 32768, 1) &&
           null_plan.valid == 0, "null batch");
    expect(!nc::dsa_lane_split_build(&base, static_cast<HostPlan*>(nullptr),
                                     0, 2048, 32768, 1), "null plan");

    if (failures != 0) {
        std::printf("test_dsa_split: %d failure(s)\n", failures);
        return 1;
    }
    std::printf("test_dsa_split: all checks passed\n");
    return 0;
}
