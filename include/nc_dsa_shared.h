#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace nc {

constexpr int DSA_SHARED8_MAX_Q = 16;
constexpr int DSA_PLAN8_SLOTS = 5;

struct DsaSharedSpan8 {
    const uint32_t* page_table;
    const uint8_t* idx_cache;
    int32_t tile_begin, tile_end, tile_prefix_end, n_q;
    int32_t q_row[DSA_SHARED8_MAX_Q];
    int32_t q_lim[DSA_SHARED8_MAX_Q];
};

struct DsaSharedPlan8 {
    static constexpr int MAX_SPANS = 24;
    int32_t use_shared, num_spans, total_tiles, _pad;
    DsaSharedSpan8 spans[MAX_SPANS];
};

static_assert(sizeof(DsaSharedSpan8) == 160, "DsaSharedSpan8 must remain 160 bytes");
static_assert(sizeof(DsaSharedPlan8) == 3856, "DsaSharedPlan8 must remain 3856 bytes");

inline bool dsa_shared_prefix_enabled() {
    static const bool enabled = []() {
        const char* e = std::getenv("NC_DSA_SHARED_PREFIX");
        return (!e || !*e) ? true : (std::atoi(e) != 0);
    }();
    return enabled;
}

template <typename BasePlan>
inline const DsaSharedPlan8* dsa_plan8_slot_ptr(const BasePlan* base, int slot) {
    static_assert(sizeof(BasePlan) >= sizeof(DsaSharedPlan8), "base slot too small for DsaSharedPlan8");
    static_assert(sizeof(BasePlan) % alignof(DsaSharedPlan8) == 0, "base slot stride misaligned");
    return reinterpret_cast<const DsaSharedPlan8*>(
        reinterpret_cast<const uint8_t*>(base) + static_cast<size_t>(slot) * sizeof(BasePlan));
}

template <typename LaneBatch>
inline void build_dsa_shared_plan8_host(
    const LaneBatch& sb, const int* lane_slot_ids, int topk,
    const std::vector<std::vector<uint32_t>>& slot_pages,
    bool enabled, bool paged_kv_enabled, int page_tokens,
    DsaSharedPlan8& out)
{
    std::memset(&out, 0, sizeof(out));
    auto fail = [&]() {
        std::memset(&out, 0, sizeof(out));
    };

    const int B = sb.num_lanes;
    if (!enabled || !paged_kv_enabled || B < 2 || B > 32 ||
        lane_slot_ids == nullptr || page_tokens <= 0 || (page_tokens & 31) != 0) {
        return;
    }

    bool eligible[32] = {};
    int act_q[32] = {};
    int full_pages[32] = {};
    int first_active[32] = {};
    int64_t expected_end[32] = {};
    int n_active = 0;

    for (int l = 0; l < B; ++l) {
        const int64_t R = sb.rows[l];
        const int64_t sp = sb.start_pos[l];
        if (R <= 0) continue;
        const int64_t end = sp + R;
        const int64_t first = std::max<int64_t>(0, static_cast<int64_t>(topk) - sp);
        const int64_t aq = first < R ? R - first : 0;
        if (aq <= 0) continue;
        ++n_active;
        if (aq > DSA_SHARED8_MAX_Q || sp < 0 || end > 0x7fffffffLL ||
            sb.row0[l] < 0 || static_cast<int64_t>(sb.row0[l]) + R > 0x7fffffffLL ||
            sb.page_table[l] == nullptr || sb.idx_cache[l] == nullptr) {
            fail();
            return;
        }
        const int sid = lane_slot_ids[l];
        if (sid < 0 || sid >= static_cast<int>(slot_pages.size())) {
            fail();
            return;
        }
        const auto& pg = slot_pages[static_cast<size_t>(sid)];
        const int64_t pages_needed = (end + page_tokens - 1) / page_tokens;
        if (pages_needed < 0 || pg.size() < static_cast<size_t>(pages_needed)) {
            fail();
            return;
        }
        eligible[l] = true;
        act_q[l] = static_cast<int>(aq);
        first_active[l] = static_cast<int>(first);
        expected_end[l] = (end + 31) >> 5;
        const int64_t complete_pages = end / page_tokens;
        full_pages[l] = static_cast<int>(std::min<int64_t>(
            static_cast<int64_t>(pg.size()), complete_pages));
    }
    if (n_active < 2) return;

    bool grouped[32] = {};
    int shared_pages[32] = {};
    bool any_shared = false;
    const int tiles_per_page = page_tokens >> 5;

    for (int i = 0; i < B; ++i) {
        if (!eligible[i] || grouped[i] || full_pages[i] < 8) continue;
        const auto& p_i = slot_pages[static_cast<size_t>(lane_slot_ids[i])];
        int grp[32];
        int grp_n = 1;
        grp[0] = i;
        int grp_q = act_q[i];
        int grp_lcp = full_pages[i];
        for (int j = i + 1; j < B; ++j) {
            if (!eligible[j] || grouped[j] || full_pages[j] < 8 ||
                grp_q + act_q[j] > DSA_SHARED8_MAX_Q ||
                sb.idx_cache[j] != sb.idx_cache[i]) {
                continue;
            }
            const auto& p_j = slot_pages[static_cast<size_t>(lane_slot_ids[j])];
            if (p_j.empty() || p_i.empty() || p_j[0] != p_i[0]) continue;
            const int lim = std::min(grp_lcp, full_pages[j]);
            int lcp = 1;
            while (lcp < lim && p_i[lcp] == p_j[lcp]) ++lcp;
            if (lcp < 8) continue;
            grp[grp_n++] = j;
            grp_q += act_q[j];
            grp_lcp = lcp;
        }
        if (grp_n < 2) continue;
        if (out.num_spans >= DsaSharedPlan8::MAX_SPANS) {
            fail();
            return;
        }
        DsaSharedSpan8& span = out.spans[out.num_spans++];
        span.page_table = sb.page_table[i];
        span.idx_cache = sb.idx_cache[i];
        span.tile_begin = 0;
        span.tile_end = grp_lcp * tiles_per_page;
        span.n_q = 0;
        for (int g = 0; g < grp_n; ++g) {
            const int l = grp[g];
            grouped[l] = true;
            shared_pages[l] = grp_lcp;
            for (int t = first_active[l]; t < sb.rows[l]; ++t) {
                if (span.n_q >= DSA_SHARED8_MAX_Q) {
                    fail();
                    return;
                }
                span.q_row[span.n_q] = sb.row0[l] + t;
                span.q_lim[span.n_q] = sb.start_pos[l] + t;
                ++span.n_q;
            }
        }
        any_shared = true;
    }
    if (!any_shared) {
        fail();
        return;
    }

    for (int l = 0; l < B; ++l) {
        if (!eligible[l]) continue;
        const int tile_begin = shared_pages[l] * tiles_per_page;
        const int tile_end = static_cast<int>(expected_end[l]);
        if (tile_begin >= tile_end) continue;
        if (out.num_spans >= DsaSharedPlan8::MAX_SPANS) {
            fail();
            return;
        }
        DsaSharedSpan8& span = out.spans[out.num_spans++];
        span.page_table = sb.page_table[l];
        span.idx_cache = sb.idx_cache[l];
        span.tile_begin = tile_begin;
        span.tile_end = tile_end;
        span.n_q = 0;
        for (int t = first_active[l]; t < sb.rows[l]; ++t) {
            if (span.n_q >= DSA_SHARED8_MAX_Q) {
                fail();
                return;
            }
            span.q_row[span.n_q] = sb.row0[l] + t;
            span.q_lim[span.n_q] = sb.start_pos[l] + t;
            ++span.n_q;
        }
    }

    // Every query must belong to an active lane, and each lane's intervals must
    // cover [0, expected_end) exactly once without gaps or overlaps.
    for (int s = 0; s < out.num_spans; ++s) {
        const DsaSharedSpan8& span = out.spans[s];
        if (span.n_q <= 0 || span.n_q > DSA_SHARED8_MAX_Q ||
            span.tile_begin < 0 || span.tile_end <= span.tile_begin) {
            fail();
            return;
        }
        for (int q = 0; q < span.n_q; ++q) {
            bool owner_found = false;
            for (int l = 0; l < B && !owner_found; ++l) {
                if (!eligible[l]) continue;
                const int64_t t = static_cast<int64_t>(span.q_row[q]) - sb.row0[l];
                if (t < first_active[l] || t >= sb.rows[l]) continue;
                if (span.q_lim[q] != sb.start_pos[l] + t) {
                    fail();
                    return;
                }
                owner_found = true;
            }
            if (!owner_found) {
                fail();
                return;
            }
            for (int q0 = 0; q0 < q; ++q0) {
                if (span.q_row[q0] == span.q_row[q]) {
                    fail();
                    return;
                }
            }
        }
    }

    for (int l = 0; l < B; ++l) {
        if (!eligible[l]) continue;
        int ib[DsaSharedPlan8::MAX_SPANS];
        int ie[DsaSharedPlan8::MAX_SPANS];
        int n_iv = 0;
        for (int s = 0; s < out.num_spans; ++s) {
            const DsaSharedSpan8& span = out.spans[s];
            int cnt = 0;
            for (int q = 0; q < span.n_q; ++q) {
                for (int t = first_active[l]; t < sb.rows[l]; ++t) {
                    if (span.q_row[q] == sb.row0[l] + t) {
                        ++cnt;
                        break;
                    }
                }
            }
            if (cnt == 0) continue;
            if (cnt != act_q[l] || n_iv >= DsaSharedPlan8::MAX_SPANS) {
                fail();
                return;
            }
            ib[n_iv] = span.tile_begin;
            ie[n_iv] = span.tile_end;
            ++n_iv;
        }
        if (n_iv == 0) {
            fail();
            return;
        }
        for (int a = 1; a < n_iv; ++a) {
            const int b0 = ib[a], e0 = ie[a];
            int k = a - 1;
            while (k >= 0 && ib[k] > b0) {
                ib[k + 1] = ib[k];
                ie[k + 1] = ie[k];
                --k;
            }
            ib[k + 1] = b0;
            ie[k + 1] = e0;
        }
        int64_t cur = 0;
        for (int a = 0; a < n_iv; ++a) {
            if (ib[a] != cur || ie[a] <= ib[a] || ie[a] > expected_end[l]) {
                fail();
                return;
            }
            cur = ie[a];
        }
        if (cur != expected_end[l]) {
            fail();
            return;
        }
    }

    int64_t cum = 0;
    for (int s = 0; s < out.num_spans; ++s) {
        const int64_t len = static_cast<int64_t>(out.spans[s].tile_end) - out.spans[s].tile_begin;
        if (len <= 0) {
            fail();
            return;
        }
        cum += len;
        if (cum > 0x7fffffffLL) {
            fail();
            return;
        }
        out.spans[s].tile_prefix_end = static_cast<int32_t>(cum);
    }
    if (out.num_spans <= 0 || cum <= 0) {
        fail();
        return;
    }
    out.total_tiles = static_cast<int32_t>(cum);
    out.use_shared = 1;
}

} // namespace nc
