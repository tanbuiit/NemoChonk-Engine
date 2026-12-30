#pragma once

#include <cstdint>

#if defined(__CUDACC__)
#define NC_DSA_SPLIT_HD __host__ __device__ __forceinline__
#else
#define NC_DSA_SPLIT_HD inline
#endif

#if defined(__CUDA_ARCH__)
#define NC_DSA_SPLIT_UNROLL _Pragma("unroll")
#else
#define NC_DSA_SPLIT_UNROLL
#endif

namespace nc {

// Shared by the device plan builder and host tests. Batch and Plan are templates
// so this header remains usable without CUDA headers in host-only test builds.
template <typename Batch, typename Plan>
NC_DSA_SPLIT_HD bool dsa_lane_split_validate_and_balance(
    const Batch* batch,
    Plan* out,
    int rank,
    int topk,
    int min_l,
    int host_ok)
{
    if (out == nullptr) return false;
    out->owner_mask = 0u;
    out->rank = rank;
    out->valid = 0;
    out->num_lanes = 0;
    out->total_rows = 0;
    out->xfer_rows = 0;
    out->count[0] = 0;
    out->count[1] = 0;

    if (batch == nullptr || host_ok == 0 || (rank != 0 && rank != 1) ||
        topk != 2048 || min_l < 0) {
        return false;
    }
    const int B = batch->num_lanes;
    if (B < 2 || B > 8 || batch->total_rows < 2 || batch->total_rows > 32 ||
        batch->max_rows < 1 || batch->max_rows > 8) {
        return false;
    }

    uint64_t lane_l[8] = {};
    uint64_t total = 0u;
    int expected_row = 0;
    NC_DSA_SPLIT_UNROLL
    for (int l = 0; l < 8; ++l) {
        if (l < B) {
            const int rows = batch->rows[l];
            if (rows < 1 || rows > 8 || rows > batch->max_rows ||
                batch->row0[l] != expected_row || batch->start_pos[l] < 0) {
                return false;
            }
            expected_row += rows;
            const int64_t L = static_cast<int64_t>(batch->start_pos[l]) +
                              static_cast<int64_t>(rows);
            if (L <= static_cast<int64_t>(topk) ||
                L < static_cast<int64_t>(min_l) ||
                L > static_cast<int64_t>(batch->score_stride)) {
                return false;
            }
            lane_l[l] = static_cast<uint64_t>(L);
            total += static_cast<uint64_t>(L);
        }
    }
    if (expected_row != batch->total_rows || expected_row > 32) return false;

    uint64_t best_max = ~0ULL;
    uint64_t best_diff = ~0ULL;
    uint32_t best_mask = 0u;
    const uint32_t num_masks = 1u << B;
    for (uint32_t mask = 0u; mask < num_masks; ++mask) {
        uint64_t sum1 = 0u;
        NC_DSA_SPLIT_UNROLL
        for (int l = 0; l < 8; ++l) {
            if (l < B && (mask & (1u << l)) != 0u) sum1 += lane_l[l];
        }
        const uint64_t sum0 = total - sum1;
        const uint64_t candidate_max = (sum0 >= sum1) ? sum0 : sum1;
        const uint64_t diff = (sum0 >= sum1) ? (sum0 - sum1) : (sum1 - sum0);
        if (candidate_max < best_max ||
            (candidate_max == best_max && diff < best_diff) ||
            (candidate_max == best_max && diff == best_diff && mask < best_mask)) {
            best_max = candidate_max;
            best_diff = diff;
            best_mask = mask;
        }
    }

    out->owner_mask = best_mask;
    out->num_lanes = B;
    out->total_rows = batch->total_rows;
    return true;
}

template <typename Batch, typename Plan>
NC_DSA_SPLIT_HD bool dsa_lane_split_emit_rows(const Batch* batch, Plan* out) {
    if (batch == nullptr || out == nullptr || out->num_lanes < 2 ||
        out->num_lanes > 8 || out->total_rows < 2 || out->total_rows > 32) {
        return false;
    }
    int count0 = 0;
    int count1 = 0;
    NC_DSA_SPLIT_UNROLL
    for (int l = 0; l < 8; ++l) {
        if (l < out->num_lanes) {
            const int owner = static_cast<int>((out->owner_mask >> l) & 1u);
            NC_DSA_SPLIT_UNROLL
            for (int t = 0; t < 8; ++t) {
                if (t < batch->rows[l]) {
                    const int row = batch->row0[l] + t;
                    if (owner == 0) {
                        if (count0 >= 32) return false;
                        out->rows[0][count0++] = row;
                    } else {
                        if (count1 >= 32) return false;
                        out->rows[1][count1++] = row;
                    }
                }
            }
        }
    }
    if (count0 + count1 != out->total_rows) return false;
    out->count[0] = count0;
    out->count[1] = count1;
    out->xfer_rows = (count0 >= count1) ? count0 : count1;
    return out->xfer_rows <= 32;
}

template <typename Batch, typename Plan>
NC_DSA_SPLIT_HD bool dsa_lane_split_build(
    const Batch* batch,
    Plan* out,
    int rank,
    int topk,
    int min_l,
    int host_ok)
{
    if (out == nullptr) return false;
    out->valid = 0;
    if (!dsa_lane_split_validate_and_balance(batch, out, rank, topk, min_l, host_ok) ||
        !dsa_lane_split_emit_rows(batch, out)) {
        out->valid = 0;
        return false;
    }
    out->valid = 1;
    return true;
}

} // namespace nc

#undef NC_DSA_SPLIT_UNROLL
#undef NC_DSA_SPLIT_HD
