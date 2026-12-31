#pragma once

#include <atomic>
#include <condition_variable>
#include <cublasLt.h>
#include <cuda_runtime.h>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>

#include "nc_config.h"
#include "nc_kernels.cuh"
#include "nc_nvme_prefix.h"
#include "nc_think_budget.h"
#include "nc_time_accounting.h"
#include "nc_tool_choice.h"
#include "nc_json_constraint.h"
#include "nc_tp.h"
#include "nc_types.h"
#include "nc_prefill_chunk.h"
#include "nc_upload_ring.h"
#include "nc_vision.h"

namespace nc {

struct GenerationStats {
    int prompt_tokens        = 0;
    int cached_tokens        = 0;
    int generated_tokens     = 0;
    int mtp_cycles           = 0;
    int mtp_drafted          = 0;
    int mtp_accepted         = 0;
    int copy_draft_proposed  = 0;
    int copy_draft_accepted  = 0;
    int copy_len_prop[4]     = {0, 0, 0, 0}; // match len buckets: 3, 4, 5, 6+
    int copy_len_acc[4]      = {0, 0, 0, 0};
    double prefill_ms        = 0.0;
    double decode_ms         = 0.0;
    const char* error        = nullptr; // set: the session ended without a complete reply
    double prefill_tok_s() const {
        int uncached = prompt_tokens - cached_tokens;
        int eff = (uncached > 0) ? uncached : prompt_tokens;
        return prefill_ms > 0 ? (eff * 1000.0 / prefill_ms) : 0.0;
    }
    double decode_tok_s()  const { return decode_ms  > 0 ? (generated_tokens * 1000.0 / decode_ms) : 0.0; }
    double mtp_accept_rate() const {
        int tot_d = mtp_drafted + copy_draft_proposed;
        int tot_a = mtp_accepted + copy_draft_accepted;
        return tot_d > 0 ? (100.0 * tot_a / tot_d) : 0.0;
    }
};

struct EngineMetricsSnapshot {
    int max_slots                    = 0;
    int active_sessions              = 0;
    int pending_requests             = 0;
    int max_seq_len                  = 0;
    int64_t kv_used_tokens           = 0;
    int64_t kv_capacity_tokens       = 0; // Round 7: total physical pool capacity (paged) or max_slots*max_seq_len (flat)
    int kv_used_pages                = 0;
    int kv_total_pages               = 0;
    bool kv_paged                    = false;
    uint64_t prompt_tokens_total     = 0;
    uint64_t cached_tokens_total     = 0;
    uint64_t generation_tokens_total = 0;
    uint64_t prefix_cache_hits       = 0;
    uint64_t prefix_cache_queries    = 0;
    uint64_t mtp_drafted_total       = 0;
    uint64_t mtp_accepted_total      = 0;
    uint64_t copy_draft_accepted     = 0;
    uint64_t gpu_prefill_us_total    = 0;
    uint64_t gpu_decode_us_by_b[GPU_DECODE_BUCKETS] = {};
    uint64_t gpu_idle_us_total       = 0;
    uint64_t gpu_overhead_us_total   = 0;
    uint64_t graph_capture_us_total  = 0;
    uint64_t graph_capture_count_total = 0;
    uint64_t mtp_cycles_total        = 0;
    uint64_t copy_draft_proposed     = 0;
    uint64_t decode_steps_total      = 0;
    uint64_t decode_rows_total       = 0;
    uint64_t decode_gpu_us_total     = 0;
    uint64_t decode_step_us_total    = 0;
    // Cancellation telemetry: distinguishes a missing HUP (no dead peer), a
    // slow scheduler boundary (rule sees a dead waiter but has not polled yet)
    // and a dead waiter reaching admission (rejected at the admission point).
    uint64_t scheduler_boundaries    = 0;
    int64_t  last_boundary_age_ms    = -1;
    uint64_t max_boundary_gap_ms     = 0;
    uint64_t pending_prune_runs      = 0;
    uint64_t pending_prune_removed   = 0;
    uint64_t active_cancel_removed   = 0;
    uint64_t admission_rechecks      = 0;
    uint64_t admission_rejected      = 0;
    bool deterministic               = false;
    bool prefix_cache                = true;
};

struct SpecLane {
    int slot_id   = 0;
    int row0      = 0; // starting row offset in packed [total_rows, ...] activation buffer
    int rows      = 1; // 1..4 verify/draft tokens for this lane
    int start_pos = 0; // slot starting position (cur_pos for trunk, mtp_pos for MTP)
};

struct ConcurrentRequest {
    ToolHeader tool_header;
    ThinkBudget think_budget;
    JsonConstraint json_constraint;
    std::vector<int> prompt_ids;
    std::vector<int> prediction_ids; // Optional OpenAI "prediction" tokens for instant copy-drafting!
    std::vector<ImageInput> images;
    SamplingParams params;
    std::function<bool(int)> on_token;
    std::function<void(const GenerationStats&)> on_done;
    // Optional nonblocking disconnect poll. on_cancel is invoked by the
    // scheduler after releasing queue_mu_, never from the pruning helper.
    std::function<bool()> is_cancelled;
    std::function<void()> on_cancel;
    int cache_before_suffix = 0;  // Transient assistant prefix, still part of prompt_ids.
};

inline bool concurrent_request_is_cancelled(const ConcurrentRequest& req) {
    return req.is_cancelled && req.is_cancelled();
}

// Remove disconnected requests before any slot/KV admission work. Live FIFO
// order is preserved; moved-out callbacks are deferred to the caller so it can
// invoke them after releasing the queue mutex.
inline size_t prune_cancelled_requests(
    std::deque<ConcurrentRequest>& queue,
    std::vector<ConcurrentRequest>& cancelled) {
    size_t removed = 0;
    for (auto it = queue.begin(); it != queue.end();) {
        if (concurrent_request_is_cancelled(*it)) {
            cancelled.push_back(std::move(*it));
            it = queue.erase(it);
            ++removed;
        } else {
            ++it;
        }
    }
    return removed;
}

// Pop the next live request for admission. Canceled entries found at the
// front are removed even if their disconnect landed after the boundary prune,
// so a dead waiter can never be admitted or counted as prompt work. Canceled
// requests are moved out for callbacks deferred by the caller.
inline bool pop_next_live_request(
    std::deque<ConcurrentRequest>& queue,
    ConcurrentRequest& out,
    std::vector<ConcurrentRequest>& cancelled) {
    while (!queue.empty()) {
        if (concurrent_request_is_cancelled(queue.front())) {
            cancelled.push_back(std::move(queue.front()));
            queue.pop_front();
            continue;
        }
        out = std::move(queue.front());
        queue.pop_front();
        return true;
    }
    return false;
}

class NemoChonkEngine {
public:
    NemoChonkEngine() = default;
    ~NemoChonkEngine();

    NemoChonkEngine(const NemoChonkEngine&) = delete;
    NemoChonkEngine& operator=(const NemoChonkEngine&) = delete;

    // Initialize hardware handles, load checkpoint weights, allocate KV/GDP states & scratchpads.
    bool init(const RuntimeConfig& rt);

    // Run prefill on prompt_ids (with optional multimodal images) and autoregressively generate (slot 0).
    // Calls on_token(token_id) as each token is committed; return false from callback to abort early.
    GenerationStats generate(
        const std::vector<int>& prompt_ids,
        const SamplingParams& params,
        const std::function<bool(int)>& on_token,
        const std::vector<ImageInput>& images = {});

    // Multi-slot continuous-batching server API (thread-safe enqueue + single-GPU-thread scheduler loop)
    void enqueue_request(ConcurrentRequest req);
    void run_concurrent_scheduler(std::atomic<bool>& stop_flag);
    // TP worker follower loop (ranks 1..tp_world-1)
    void run_tp_worker_loop();
    int tp_world() const { return tp_.world(); }
    int tp_rank() const { return tp_.rank(); }
    bool tp_active() const { return tp_.active(); }
    int max_slots() const { return static_cast<int>(slots_.size()); }
    int active_sessions() const { return active_sessions_.load(std::memory_order_relaxed); }
    EngineMetricsSnapshot metrics_snapshot() const;

    // Expose low-level forward pass for testing / verification
    // Runs main 40-block trunk for tokens[0..T-1] on `slot_idx` starting at slots_[slot_idx].cur_pos.
    // Writes final normalized hidden states [T, 3072] into out_final_hidden and updates cur_pos += T.
    // If record_spec_snapshots=true (T <= 4), records per-step GDP snapshots for rollback!
    void forward_trunk(
        const int* d_token_ids,
        int T,
        bool record_spec_snapshots,
        __nv_bfloat16* out_final_hidden,
        const int* d_img_embed_idx = nullptr,
        const __nv_bfloat16* d_image_embeds = nullptr,
        int slot_idx = 0);

    // Round 9 W1B: Block-range resumable forward_trunk for PrefillCursor (bitwise identical to forward_trunk!).
    // Runs blocks [start_block, end_block) on `wide_buf` (private 36 MiB cursor_wide_streams or scratch_.wide_streams).
    // When start_block == 0, initializes embeddings; when end_block == n_blocks, writes out_final_hidden & advances cur_pos += T.
    void forward_trunk_range(
        const int* d_token_ids,
        int T,
        int start_block,
        int end_block,
        __nv_bfloat16* wide_buf,
        bool record_spec_snapshots,
        __nv_bfloat16* out_final_hidden,
        const int* d_img_embed_idx = nullptr,
        const __nv_bfloat16* d_image_embeds = nullptr,
        int slot_idx = 0,
        int v5_seq_override = -1);

    // Batched 1-token-per-slot decode across B >= 2 concurrent slots simultaneously!
    // Shares EVERY dense weight matrix read (GDP, Sparse MQA, MoE, Dense FFN) across all B slots!
    void forward_trunk_batched(
        const int* d_token_ids,
        const int* slot_ids,
        int B,
        __nv_bfloat16* out_final_hidden);

    // Ragged multi-stream speculative verify OR packed short prefill pass across `num_lanes` concurrent sessions!
    void forward_trunk_lanes(
        const int* d_token_ids,
        const SpecLane* lanes,
        int num_lanes,
        int total_rows,
        bool record_spec_snapshots,
        __nv_bfloat16* out_final_hidden,
        bool allow_graph = true);

    // Runs 1-layer MTP drafter for T tokens on `slot_idx`
    void forward_mtp_layer(
        const int* d_token_ids,
        const __nv_bfloat16* d_prev_hidden,
        int T,
        int mtp_start_pos,
        __nv_bfloat16* out_mtp_hidden,
        const int* d_img_embed_idx = nullptr,
        const __nv_bfloat16* d_image_embeds = nullptr,
        int slot_idx = 0);

    // Batched multi-stream 1-layer MTP pass (shared drafting & post-verify KV catch-up across lanes!)
    void forward_mtp_lanes(
        const int* d_token_ids,
        const __nv_bfloat16* d_prev_hidden,
        const SpecLane* lanes,
        int num_lanes,
        int total_rows,
        __nv_bfloat16* out_mtp_hidden);

    // Round 2: Cache-Only MTP Layer (populates smqa_kv_cache[8] & smqa_idx_cache[8] bit-identically,
    // skipping Q[0..4095], DSA scoring, SMQA attention, wo, shared expert, and MTP routed MoE!)
    void forward_mtp_cache_only_layer(
        const int* d_token_ids,
        const __nv_bfloat16* d_prev_hidden,
        int T,
        int mtp_start_pos,
        const int* d_img_embed_idx = nullptr,
        const __nv_bfloat16* d_image_embeds = nullptr,
        int slot_idx = 0,
        int row_par_override = -1,
        bool worker_mm_slice_bcast = false);

    void forward_mtp_cache_only_lanes(
        const int* d_token_ids,
        const __nv_bfloat16* d_prev_hidden,
        const SpecLane* lanes,
        int num_lanes,
        int total_rows,
        bool allow_graph = true);

    const DeviceProfile& device() const { return device_; }
    const ModelWeights& weights() const { return weights_; }
    bool has_vision() const { return has_vision_; }

private:
    void allocate_scratchpads();
    void free_scratchpads();
    void prepare_prefill_dense_weights();

    // Round 3 Bet 1B helper: dispatches cuBLASLt MXFP8 (with optional pre-quantized X_fp8/X_sf_lt)
    // when enabled for family_bit & M > 16, else falls back cleanly to strict BF16 launch_linear!
    void run_prefill_dense_linear(
        const __nv_bfloat16* X_bf16,
        const uint8_t* opt_X_fp8,
        const uint8_t* opt_X_sf_lt,
        const LinearWeight& W,
        int family_bit,
        __nv_bfloat16* Y,
        int M,
        bool accumulate_y,
        cudaStream_t stream);

    void run_gdp_layer(
        const GdpLayerWeights& gdp,
        int gdp_idx,
        const __nv_bfloat16* normed_in,
        int T,
        bool record_spec_snapshots,
        __nv_bfloat16* out,
        int slot_idx,
        bool defer_allreduce = false,
        bool precomputed_qkv_db = false,
        bool skip_wo = false,
        const uint8_t* opt_normed_fp8 = nullptr,
        const uint8_t* opt_normed_sf_lt = nullptr);

    void run_gdp_layer_lanes(
        const GdpLayerWeights& gdp,
        int gdp_idx,
        const __nv_bfloat16* normed_in,
        const SpecLane* lanes,
        int num_lanes,
        int total_rows,
        bool record_spec_snapshots,
        __nv_bfloat16* out,
        bool defer_allreduce = false);

    void run_sparse_mqa_layer(
        const SparseMqaLayerWeights& smqa,
        int cache_layer_idx,
        const __nv_bfloat16* normed_in,
        int T,
        int start_pos,
        __nv_bfloat16* out,
        int slot_idx,
        bool defer_allreduce = false,
        bool precomputed_qkv = false,
        const uint8_t* opt_normed_fp8 = nullptr,
        const uint8_t* opt_normed_sf_lt = nullptr);

    // Round 20 Bet 3: Query-Parallel 32-head SMQA on compact RDMA owner rows (ZERO normed_a AG / topk AG / wo RS!)
    void run_sparse_mqa_layer_qp(
        const SparseMqaLayerWeights& smqa,
        int cache_layer_idx,
        const __nv_bfloat16* normed_owned,
        int T_full,
        int start_pos,
        __nv_bfloat16* out_owned,
        int slot_idx);

    void run_sparse_mqa_layer_lanes(
        const SparseMqaLayerWeights& smqa,
        int cache_layer_idx,
        const __nv_bfloat16* normed_in,
        const SpecLane* lanes,
        int num_lanes,
        int total_rows,
        __nv_bfloat16* out,
        bool defer_allreduce = false);

    void run_routed_moe_pre_ar(
        const MoeLayerWeights& moe,
        const __nv_bfloat16* shortcut_normed,
        int T,
        cudaStream_t stream,
        bool* out_deferred_og10 = nullptr);

    void run_routed_moe_pre_ar_sharded_post(
        const MoeLayerWeights& moe,
        const __nv_bfloat16* shortcut_normed,
        int T,
        cudaStream_t stream);

    void run_routed_moe_pre_ar_sharded_finish(
        const MoeLayerWeights& moe,
        int T,
        cudaStream_t stream,
        bool skip_f32_to_bf16 = false,
        cudaEvent_t after_unpack_ev = nullptr);

    void run_routed_moe_post_ar(
        const MoeLayerWeights& moe,
        int T,
        __nv_bfloat16* out,
        cudaStream_t stream);

    void run_routed_moe_post_ar_sharded(
        const MoeLayerWeights& moe,
        int T,
        __nv_bfloat16* out_local,
        cudaStream_t stream);

    void run_routed_moe(
        const MoeLayerWeights& moe,
        const __nv_bfloat16* shortcut_normed,
        int T,
        __nv_bfloat16* out,
        cudaStream_t stream);

    void run_shared_expert(
        const MoeLayerWeights& moe,
        const __nv_bfloat16* ffn_normed,
        int T,
        __nv_bfloat16* out,
        bool defer_allreduce = false,
        cudaStream_t stream = nullptr);

    // Unified LM head helper: runs local full-vocab on Nano/TP=1, or 4-rank TP-sharded LM head
    // + Direct-RDMA Row AllGather (4x bandwidth, -1.67 GiB rank 0 VRAM, 100% bit-exact logits!) on Flash TP>1.
    void run_lm_head_logits(
        const __nv_bfloat16* hidden,
        int T,
        bool use_draft,
        int src_buf_id,
        int row_offset = 0);

    // Distributed sharded greedy argmax: computes exact global argmax across TP ranks using only
    // 8*T bytes/worker inline RDMA (32,000x less traffic than gathering [T, 65536] FP32 logits!).
    // Returns false if unsharded/RDMA unavailable (caller falls back to run_lm_head_logits).
    bool run_lm_head_argmax(
        const __nv_bfloat16* hidden,
        int T,
        bool use_draft,
        int src_buf_id,
        int row_offset,
        int32_t* out_argmax);

    // P4: Distributed T > 0 sharded stochastic draft sampling & block-verify (eliminates 5.25 MiB/cycle logit gather!)
    bool run_lm_head_draft_dist(
        int B_d,
        bool use_draft,
        int draft_depth,
        int active_props,
        int max_local_k,
        const DraftLaneDesc* h_descs,
        DraftLaneDesc* d_descs,
        bool use_pca = false);

    bool run_lm_head_verify_dist(
        int R,
        int B,
        bool use_block_verify,
        const ParallelVerifyRowDesc* h_rows,
        const ParallelVerifyLaneDesc* h_lanes,
        const int32_t* h_copy_win,
        uint32_t copy_lane_mask,
        bool want_oracle);

    // Roll back GDP conv/ssm states to snapshot slot `accepted_idx` (0..T-1)
    void emit_trunk_dev_kernels(int num_lanes, int max_rows, int total_rows, bool long_ctx,
                                const SmqaLaneBatch* d_smqa_batch,
                                const DsaSharedPlan* d_dsa_plan = nullptr);
    void emit_trunk_dev_kernels_flash_tp(int num_lanes, int max_rows, int total_rows, bool long_ctx,
                                         const SmqaLaneBatch* d_smqa_batch,
                                         const DsaSharedPlan8* d_dsa_plan8 = nullptr,
                                         DsaLaneSplitPlan* d_lane_split = nullptr);
    void emit_mtp_dev_kernels_flash_tp(int B_d, bool long_ctx, const SmqaLaneBatch* d_smqa_batch,
                                       bool use_pca = false,
                                       const DsaSharedPlan8* d_dsa_plan8 = nullptr,
                                       DsaLaneSplitPlan* d_lane_split = nullptr);
    bool run_mtp_step_flash_graph(
        int B_d, int draft_depth, bool use_draft, bool all_greedy, bool long_ctx,
        bool skip_bcast_h, bool skip_bcast_tok, int active_props, int max_local_k,
        const SpecLane* lanes, const int32_t* h_map_d, int32_t* d_map_d,
        const DraftLaneDesc* h_descs, DraftLaneDesc* d_descs,
        bool use_pca = false);
    bool run_mtp_chain_flash_graph(
        int B_d, int K_chain, bool use_draft, bool all_greedy, bool long_ctx,
        bool skip_bcast_h, int active_props, int max_local_k,
        const SpecLane* lanes, const int32_t* h_init_toks,
        const int32_t* h_maps_all, const DraftLaneDesc* h_descs_all,
        bool use_pca, int start_depth = 0);
    bool run_trunk_verify_flash_graph(
        const SpecLane* lanes, int B, int total_rows, bool record_spec_snapshots,
        bool all_greedy, bool use_block_verify, bool skip_bcast_tok,
        uint32_t gpu_draft_synced_mask,
        const int32_t* h_pack_map, int32_t* d_pack_map,
        const int32_t* h_win,
        const ParallelVerifyRowDesc* h_pv_rows,
        const ParallelVerifyLaneDesc* h_pv_lanes);
    // Round 6 + Round 13: Zero-sync CUDA 13 Conditional Super-Graph (MTP d=0..4 + GPU IF/SWITCH gate + TRUNK+VERIFY R=2..6)
    bool run_fused_spec_flash_graph(
        int slot_id, int pos_before, int mtp_base_pos, int32_t init_tok,
        bool long_ctx, bool use_draft, int max_local_k,
        const FusedSpecCondCfg& cond_cfg,
        const DraftLaneDesc h_draft_descs[5],
        const ParallelVerifyRowDesc h_pv_rows[6],
        const ParallelVerifyLaneDesc* h_pv_lane0);
    // Round 7 Bet C + Round 18 D4: Multi-lane (B=2..8) 4-Rank CUDA 13 Conditional Super-Graph
    //   Compact GPU-only MTP waves (m_gpu) -> SWITCH(d=1/2) -> TRUNK+VERIFY (R=r_min..r_max_branch);
    //   copy lanes are fixed total-K Dirac rows in the same trunk graph with pre-uploaded windows.
    bool run_fused_multi_spec_flash_graph(
        int B, const int32_t slot_ids[8], const int32_t pos_before[8], const int32_t init_toks[8],
        const int32_t* h_win_all, bool long_ctx, bool use_draft, int max_local_k,
        const FusedMultiSpecCfg& multi_cfg);
    void emit_mtp_dev_kernels(int B_d, bool long_ctx, const SmqaLaneBatch* d_smqa_batch,
                              const DsaSharedPlan* d_dsa_plan = nullptr);
    void emit_mtp_cache_only_dev_kernels(int num_lanes, int max_rows, int total_rows,
                                         const SmqaLaneBatch* d_smqa_batch);
    void instantiate_fitq2_tp4_trunk_graph(cudaGraph_t graph, int total_rows, cudaGraphExec_t* out_exec);
    void instantiate_nano_trunk_graph(cudaGraph_t graph, int total_rows, int prio_mode, cudaGraphExec_t* out_exec,
                                      int w1_prio_hi = 0, int w2_prio_hi = 0,
                                      int main_prio_ovr = 0, int moe_chain_hi = 0);
    void build_dsa_shared_plan(const SmqaLaneBatch& sb, const int* lane_slot_ids,
                               int topk, DsaSharedPlan& out) const;
    void upload_dsa_shared_plan8_slot(int slot, const SmqaLaneBatch& sb, const int* lane_slot_ids,
                                      int topk, cudaStream_t stream);

    void commit_gdp_spec_snapshot(int accepted_idx, int slot_idx, bool broadcast = true);
    void flush_gdp_pending(int slot_idx);
    void tp_sync_slot_table(int slot_idx, int from_page, cudaStream_t stream);
    void reset_slot_state(int slot_idx);

    // Round 7 Frontier 1: Dynamic Paged KV + Cross-Slot Global Prefix Pool helpers
    bool ensure_slot_kv_pages(int slot_idx, int needed_tokens, cudaStream_t stream);
    bool cow_slot_last_page_checked(int slot_idx, int cur_pos, cudaStream_t stream,
                                    int protected_idx = -1, int* out_cow_lp = nullptr);
    int global_prefix_reclaimable_pages(const PrefixCheckpoint& e) const;
    int count_reclaimable_unprotected_pages(int protected_idx = -1) const;
    std::vector<nc::PrefixEvictCandidate> build_prefix_evict_candidates(int protected_idx = -1) const;
    void pin_prefix_for_slot(int slot_idx, int prefix_idx);
    void unpin_prefix_for_slot(int slot_idx, int prefix_idx = -1);
    bool evict_one_global_prefix(int protected_idx = -1);
    void clear_global_prefix_entry(PrefixCheckpoint& e);
    void publish_global_prefix(int slot_idx, const std::vector<int>& toks,
                               const std::vector<ImageSpanKey>& img_spans,
                               const __nv_bfloat16* d_last_hidden, bool mtp_valid,
                               bool will_continue_writing, uint64_t lru_seq, cudaStream_t stream,
                               bool allow_nvme = true);

    // Optional rank-local NVMe prefix cache. All hooks are inert when nvme_cache_ is null.
    void init_nvme_prefix_cache();
    bool nvme_check_prefix(const std::vector<int>& toks,
                           const std::vector<ImageSpanKey>& img_spans,
                           nvme_prefix::LookupResult& hit,
                           int ram_best_global_idx = -1,
                           int ram_best_len = 0);
    bool nvme_load_prefix(int slot_idx, int& target_idx,
                          const nvme_prefix::LookupResult& hit,
                          const std::vector<int>& toks,
                          const std::vector<ImageSpanKey>& img_spans,
                          uint64_t lru_seq);
    void nvme_save_global_prefix(int slot_idx, int target_idx,
                                 const __nv_bfloat16* d_last_hidden,
                                 cudaStream_t stream);
    bool nvme_load_stream_chunk(int slot_idx, int target_idx,
                                const nvme_prefix::Metadata& meta,
                                uint64_t offset, const void* host_src, size_t bytes);
    bool nvme_save_stream_chunk(int target_idx,
                                const nvme_prefix::Metadata& meta,
                                uint64_t offset, void* host_dst, size_t bytes,
                                const uint8_t* canonical_hidden);
    void nvme_rollback_load(int slot_idx, int target_idx);
    bool nvme_broadcast_and_collect(TpCmdHeader hdr,
                                    const std::vector<uint8_t>& payload,
                                    const nvme_prefix::Metadata& key);
    bool nvme_broadcast_send(TpCmdHeader& hdr,
                             const std::vector<uint8_t>& payload,
                             std::vector<int>& sent);
    bool nvme_collect_acks(const TpCmdHeader& hdr,
                           const nvme_prefix::Metadata& key,
                           const std::vector<int>& sent);
    void nvme_send_ack(const TpCmdHeader& hdr, bool success,
                       const nvme_prefix::Metadata& meta);
    void nvme_worker_check(const TpCmdHeader& hdr, const std::vector<uint8_t>& payload);
    void nvme_worker_load(const TpCmdHeader& hdr, const std::vector<uint8_t>& payload);
    void nvme_worker_save(const TpCmdHeader& hdr, const std::vector<uint8_t>& payload);

    bool encode_vision_image(const ImageInput& img, __nv_bfloat16* d_dst, cudaStream_t stream);

    DeviceProfile device_;
    TpCommunicator tp_;
    ModelWeights weights_;
    bool has_vision_    = false;
    bool remote_vision_ = false;
    VisionConfig vision_cfg_{};
    std::vector<SequenceState> slots_;
    bool paged_kv_enabled_ = false;
    bool deterministic_    = false;
    bool use_prefix_cache_ = true;
    KvPagePool kv_pool_;
    std::vector<PrefixCheckpoint> global_prefixes_;
    std::vector<int> prefix_pin_counts_;
    std::vector<int> slot_pinned_prefix_;
    nvme_prefix::Config nvme_config_{};
    std::unique_ptr<nvme_prefix::Cache> nvme_cache_;
    uint32_t nvme_transaction_ = 1;
    bool mtp_cache_only_graph_enabled_ = true;
    bool tp4_trunk_graph_enabled_      = false;
    bool tp4_mtp_graph_enabled_        = false;
    bool tp4_graph_dedup_warmed_       = false;
    bool enable_sharded_moe_up_        = false;
    bool enable_sharded_moe_pre_       = false;
    bool enable_sharded_mtp_linear_    = false;
    bool enable_dist_stoch_verify_     = false;
    uint32_t rdma_l2pf_bytes_          = 0;
    int      pf_plan_ctas_             = 0;
    uint32_t pf_plan_kib_              = 4096;

    std::mutex queue_mu_;
    std::condition_variable queue_cv_;
    std::deque<ConcurrentRequest> pending_queue_;
    std::atomic<int> active_sessions_{0};
    std::atomic<int> pending_requests_{0};
    std::atomic<int64_t> kv_used_tokens_{0};
    std::atomic<uint64_t> prompt_tokens_total_{0};
    std::atomic<uint64_t> cached_tokens_total_{0};
    std::atomic<uint64_t> generation_tokens_total_{0};
    std::atomic<uint64_t> prefix_cache_hits_{0};
    std::atomic<uint64_t> prefix_cache_queries_{0};
    std::atomic<uint64_t> mtp_drafted_total_{0};
    std::atomic<uint64_t> mtp_accepted_total_{0};
    std::atomic<uint64_t> copy_draft_accepted_total_{0};
    std::atomic<uint64_t> gpu_prefill_us_total_{0};
    std::atomic<uint64_t> gpu_decode_us_by_b_[GPU_DECODE_BUCKETS] = {};
    std::atomic<uint64_t> gpu_idle_us_total_{0};
    std::atomic<uint64_t> gpu_overhead_us_total_{0};
    std::atomic<uint64_t> graph_capture_us_total_{0};
    std::atomic<uint64_t> graph_capture_count_total_{0};
    std::atomic<uint64_t> mtp_cycles_total_{0};
    std::atomic<uint64_t> copy_draft_proposed_total_{0};
    std::atomic<uint64_t> decode_steps_total_{0};
    std::atomic<uint64_t> decode_rows_total_{0};
    std::atomic<uint64_t> decode_gpu_us_total_{0};
    std::atomic<uint64_t> decode_step_us_total_{0};
    std::atomic<uint64_t> scheduler_boundaries_{0};
    std::atomic<int64_t>  last_boundary_steady_ns_{0};
    std::atomic<uint64_t> max_boundary_gap_ms_{0};
    std::atomic<uint64_t> pending_prune_runs_{0};
    std::atomic<uint64_t> pending_prune_removed_{0};
    std::atomic<uint64_t> active_cancel_removed_{0};
    std::atomic<uint64_t> admission_rechecks_{0};
    std::atomic<uint64_t> admission_rejected_{0};

    cudaStream_t main_stream_ = nullptr;
    cudaStream_t moe_stream_  = nullptr;
    cudaStream_t rdma_stream_ = nullptr;
    PinnedUploadRing upload_ring_;
    JsonVocab json_vocab_;
    std::string model_dir_;
    uint32_t* d_json_mask_ = nullptr;
    size_t d_json_mask_words_ = 0;
    std::vector<uint32_t> h_json_mask_;
    bool ensure_json_vocab();
    void constrain_json_row(const JsonConstraint& jc, float* row, int vocab);
    cudaEvent_t shortcut_ready_ev_    = nullptr;
    cudaEvent_t moe_done_ev_          = nullptr;
    cudaEvent_t ffn_local_ready_ev_   = nullptr;
    cudaEvent_t stripe0_ready_ev_     = nullptr;
    cudaEvent_t stripe0_early_ev_ = nullptr; // Round 16: first 1024 rows of an RS+AG stripe landed
    cudaEvent_t stripe0_gemm_done_ev_ = nullptr;
    cudaEvent_t rdma_done_ev_         = nullptr;
    cudaEvent_t dsa_local_ready_ev_   = nullptr;
    cudaEvent_t dsa_ag_done_ev_       = nullptr;
    // Round 19: Dedicated events for FITQ2 TP=4 Stage 2/3 prefill pipelining (zero event-in-flight reuse)
    cudaEvent_t pf_s2_in_ev_          = nullptr;
    cudaEvent_t pf_s2_ar_ev_          = nullptr;
    cudaEvent_t pf_s2_sh0_ev_         = nullptr;
    cudaEvent_t pf_s2_sh1_ev_         = nullptr;
    cudaEvent_t pf_s2_sh2_ev_         = nullptr;
    cudaEvent_t pf_s2_l0_ev_          = nullptr;
    cudaEvent_t pf_s2_l1_ev_          = nullptr;
    cudaEvent_t pf_s2_l2_ev_          = nullptr;
    cudaEvent_t pf_s2_ru_ev_          = nullptr;
    cudaEvent_t pf_s2_s1_ev_          = nullptr;
    cudaEvent_t pf_s2_s2a_ev_         = nullptr;
    cudaEvent_t pf_s2_s2_ev_          = nullptr;
    cudaEvent_t pf_s2_exp_wq_ev_      = nullptr;
    cudaEvent_t pf_s2_wq_ev_          = nullptr;
    // Round 23 Bet 3a: Per-stripe events for Stage 3 A8 AG -> wqkv_gate train + last-pack event for decay_beta/shortcut
    static constexpr int PF_S3_MAX_STRIPES = 12;
    cudaEvent_t pf_s3_stripe_ev_[PF_S3_MAX_STRIPES] = {};
    cudaEvent_t pf_s3_last_pack_ev_   = nullptr;
    // Round 24 Bet 1: Dedicated decode Split-AR#1 events (safe across CUDA graphs & eager)
    cudaEvent_t dec_unpack_ev_        = nullptr;
    cudaEvent_t dec_mix_ar_ev_        = nullptr;
    cudaEvent_t plan8_done_ev_[DSA_PLAN8_SLOTS] = {};
    bool plan8_ev_recorded_[DSA_PLAN8_SLOTS] = {};
    cublasLtHandle_t lt_handle_    = nullptr;

    // Round 3 Prefill Dense controls (Track A shadow default ON; Track B MX8 default OFF!)
    int dense_prefill_mx8_mask_       = 0;
    int dense_prefill_fuse_mask_      = 0;
    uint32_t prefill_numeric_mode_tag_ = 0;

    // Round 4 P-B + Round 5 v5.4: Device-Resident Trunk+LM+PV & Static MTP Draft CUDA Graphs
    bool trunk_graph_enabled_         = false;
    bool mtp_graph_enabled_           = false;
    bool moe_small_dedup_warmed_      = false;
    std::unordered_map<uint64_t, cudaGraphExec_t> trunk_graphs_;
    std::unordered_map<uint64_t, cudaGraphExec_t> ext_trunk_graphs_;
    std::unordered_map<uint64_t, cudaGraphExec_t> mtp_draft_graphs_;
    std::unordered_map<uint64_t, cudaGraphExec_t> fused_spec_graphs_;
    // Split-trunk static TRUNK+VERIFY graphs shared across roots, keyed by (B, R, long_ctx).
    std::unordered_map<uint64_t, cudaGraphExec_t> fused_spec_trunk_graphs_;
    std::unordered_map<uint64_t, cudaGraphExec_t> mtp_cache_only_graphs_;

    // Reusable device scratchpads (allocated once at init, zero dynamic malloc during inference!)
    struct Scratch {
        int* d_tokens                = nullptr; // [max_batch]
        __nv_bfloat16* wide_streams  = nullptr; // [max_batch, 3, 3072]
        __nv_bfloat16* normed_a      = nullptr; // [max_batch, 3072]
        __nv_bfloat16* normed_a_owned = nullptr; // [max_owned, 5632] (Round 20 Bet 1/3 compact owner normed_a)
        __nv_bfloat16* normed_b      = nullptr; // [max_batch, 3072] (shortcut_moe input)
        __nv_bfloat16* normed_b_owned = nullptr; // [max_owned, 5632] (Round 5 P7A/P7B owned shortcut_moe input)
        __nv_bfloat16* normed_ffn    = nullptr; // [max_batch, 3072]
        __nv_bfloat16* normed_ffn_owned = nullptr; // [max_owned, 5632] (Round 20 Bet 2 compact owner normed_ffn)
        __nv_bfloat16* moe_latent_o_owned = nullptr; // [max_owned, 1536] (Round 20 Bet 2 compact RS-only latent_o)
        __nv_bfloat16* gdp_dec_beta_owned = nullptr; // [max_owned, 160] (Round 20 Bet 1 owner decay_beta)
        __nv_bfloat16* mixer_out     = nullptr; // [max_batch, 3072]
        __nv_bfloat16* routed_out    = nullptr; // [max_batch, 3072]
        __nv_bfloat16* shared_out    = nullptr; // [max_batch, 3072]
        __nv_bfloat16* final_hidden  = nullptr; // [max_batch, 3072]

        // GDP scratch
        __nv_bfloat16* gdp_qkv_gate  = nullptr; // [max_batch, 18432]
        __nv_bfloat16* gdp_qkv_conv  = nullptr; // [max_batch, 16896]
        __nv_bfloat16* gdp_dec_beta  = nullptr; // [max_batch, 96]
        __nv_bfloat16* gdp_attn_out  = nullptr; // [max_batch, 1536]
        __nv_bfloat16* gdp_norm_out  = nullptr; // [max_batch, 1536]

        // Sparse MQA + DSA Indexer scratch
        __nv_bfloat16* smqa_qkv      = nullptr; // [max_batch, 4608]
        __nv_bfloat16* smqa_attn_out = nullptr; // [max_batch, 4096]
        __nv_bfloat16* idx_q_norm    = nullptr; // [max_batch, 3072]
        __nv_bfloat16* idx_q_raw     = nullptr; // [max_batch, 512]
        __nv_bfloat16* idx_kw_raw    = nullptr; // [max_batch, 132]
        __nv_bfloat16* idx_k_norm    = nullptr; // [max_batch, 128]
        uint8_t* idx_q_fp8           = nullptr; // [max_batch, 512]
        float* idx_weights           = nullptr; // [max_batch, 4]
        float* idx_scores            = nullptr; // [max_score_rows, max_seq_len]
        int32_t* idx_topk            = nullptr; // [max_batch, 2048]

        // MoE & Dense FFN scratch (dedicated buffers so moe_stream never aliases main_stream!)
        float* moe_router_logits     = nullptr; // [max_batch, 512]
        int32_t* moe_topk_ids        = nullptr; // [max_batch, 10]
        float* moe_topk_weights      = nullptr; // [max_batch, 10]
        __nv_bfloat16* moe_latent_in = nullptr; // [max_batch, 768]
        __nv_bfloat16* moe_latent_in_owned = nullptr; // [max_owned, 1536] (Round 5 P7B)
        int32_t* moe_topk_ids_owned        = nullptr; // [max_owned, 10]
        float* moe_topk_weights_owned      = nullptr; // [max_owned, 10]
        __nv_bfloat16* moe_inter     = nullptr; // [max_batch * 10, 4096]
        float* moe_accum_f32         = nullptr; // [max_batch, 768]
        __nv_bfloat16* moe_latent_o  = nullptr; // [max_batch, 768]
        __nv_bfloat16* moe_latent_n  = nullptr; // [max_batch, 768]
        __nv_bfloat16* moe_x_grouped = nullptr; // [max_batch * 10, 768]
        __nv_bfloat16* moe_o_grouped = nullptr; // [max_batch * 10, 768]
        int32_t* moe_gather_idx      = nullptr; // [max_batch * 10]
        float* moe_gather_wt         = nullptr; // [max_batch * 10]
        __nv_bfloat16* ffn_inter     = nullptr; // [ffn_inter_rows, max_ffn_d]
        int ffn_inter_rows           = 0;

        // Dequant tile workspace for cuBLAS prefill GEMM (128 MiB -> fits wqkv_gate [18432,3072] in 1 tile!)
        __nv_bfloat16* w_dequant     = nullptr;
        size_t w_dequant_bytes       = 0;

        // Round 3 Bet 1B: Optional MXFP8 activation scratch (allocated ONLY when NC_DENSE_PREFILL_MX8 != 0)
        uint8_t* act_fp8             = nullptr; // [max_batch * act_k]
        uint8_t* act_scale_lt        = nullptr; // mxfp8_lt_scale_bytes(max_batch, act_k)
        size_t act_fp8_bytes         = 0;
        size_t act_scale_lt_bytes    = 0;
        size_t gdp_qkv_gate_elems    = 0;

        // MTP & LM Head & PCA draft scratch
        __nv_bfloat16* mtp_embed     = nullptr; // [max_batch, 3072]
        __nv_bfloat16* mtp_concat    = nullptr; // [max_batch, 6144]
        __nv_bfloat16* mtp_x         = nullptr; // [max_batch, 3072]
        __nv_bfloat16* mtp_res       = nullptr; // [max_batch, 3072]
        __nv_bfloat16* mtp_hidden    = nullptr; // [max_batch, 3072]
        __nv_bfloat16* mtp_prev_h    = nullptr; // [max_logits_rows, 3072] (batched multi-stream MTP input)
        __nv_bfloat16* prev_chunk_h  = nullptr; // [3072] (cross-chunk MTP boundary hidden)
        float* logits_f32            = nullptr; // [max_logits_rows, vocab_size]
        float* logits_local_f32      = nullptr; // [max_logits_rows, vocab_size / tp] for sharded LM head
        float* mtp_draft_probs       = nullptr; // [max_draft_prob_rows=4, 262144] (B=1 synchronous path only; B>=2 uses DraftRowStats/arena)
        float* pca_h_proj            = nullptr; // [128]
        float* pca_approx            = nullptr; // [262144]
        int32_t* pca_short_ids       = nullptr; // [4096]
        float* pca_short_logits      = nullptr; // [4096]
        uint32_t* dense_w2_mask      = nullptr; // [384] union-nz mask for sparse dense_w2
        float* dense_w2_part         = nullptr; // [4 * 32 * 3072] FP32 partials for bit-exact sparse dense_w2
        int32_t* d_sampled_tok       = nullptr; // [max_logits_rows]
        int32_t* d_spec_accepted     = nullptr; // [max_logits_rows]
        float* d_sampled_prob        = nullptr; // [max_logits_rows]
        int32_t* d_verify_window     = nullptr; // [max_win_slots] (GPU-resident multi-draft window, stride WIN_STRIDE)
        int32_t* d_idx_map           = nullptr; // [6 * max_win_slots] (maps: d=0..3, pack slot4, B1 d4 slot5)
        int32_t* h_pin_win           = nullptr; // pinned [max_win_slots]
        int32_t* h_pin_map           = nullptr; // pinned [6 * max_win_slots] (MTP d=0..3, pack slot4, B1 d4 slot5)
        int32_t* h_pin_toks          = nullptr; // pinned [max_win_slots]
        int32_t* h_pin_acc           = nullptr; // pinned [max_win_slots]
        static constexpr int WIN_STRIDE        = DRAFT_WIN_STRIDE;     // root + up to K=6 drafts + terminal row (8 tokens)
        static constexpr int PROP_STRIDE       = DRAFT_PROP_STRIDE;    // 6 proposal slots per lane (K<=6)
        static constexpr int PACK_MAP_SLOT     = 4;  // idx_map slot for pack_verify_tokens (slots 0..3=MTP d0..3, 5=B1 d4)
        static constexpr int MTP_D4_MAP_SLOT   = 5;  // dedicated d=4 gather map slot (zero collision; no GPU d5 wave)
        static constexpr int SMQA_TRUNK_SLOT   = 4;  // d_smqa_lane_batch[4]=Trunk, [5]=MTP catchup, [6]=B1 MTP d=4
        static constexpr int SMQA_CATCHUP_SLOT = 5;
        static constexpr int SMQA_MTP_D4_SLOT  = 6;
        int max_logits_rows          = 32; // max verify rows (<= 32; TP2 FITQ2 8H decode row cap 64)
        int max_win_slots            = 64; // max(32, max_slots * WIN_STRIDE); 48 at MAX_SLOTS=6

        // P0.1 & P0.2: Sparse Draft Arena + Parallel Block Verify Scratch
        SparseDraftArena draft_arena;
        ParallelVerifyScratch pv_scratch;
        // P4: Distributed T > 0 sampling & block-verify scratch (~1 MiB total)
        RdmaSparsePair*    dist_local_pairs   = nullptr; // [max_logits_rows * 1024]
        int32_t*           dist_local_cnts    = nullptr; // [max_logits_rows]
        int32_t*           dist_row_prop_slots= nullptr; // [max_logits_rows]
        RdmaVerifySummary* dist_summaries     = nullptr; // [max_logits_rows]
        int32_t*           dist_single_owner  = nullptr; // [max_logits_rows]
        int32_t*           dist_pair_cnt      = nullptr; // [1]
        float*             dist_single_lgt    = nullptr; // [max_logits_rows]
        float*             dist_target_lgt    = nullptr; // [max_props * SPARSE_DRAFT_MAX_K]
        int                dist_max_pairs_cap = 0;
        DraftLaneDesc* d_draft_descs          = nullptr; // [max_props] (6*max_slots capacity; d-wave stride max_slots)
        DraftLaneDesc* h_pin_draft_descs      = nullptr; // pinned [max_props]
        ParallelVerifyRowDesc* d_pv_rows      = nullptr; // [max_logits_rows]
        ParallelVerifyRowDesc* h_pin_pv_rows  = nullptr; // pinned [max_logits_rows]
        ParallelVerifyLaneDesc* d_pv_lanes    = nullptr; // [max_slots]
        ParallelVerifyLaneDesc* h_pin_pv_lanes= nullptr; // pinned [max_slots]
        int32_t* d_pv_accepted                = nullptr; // [max_slots]
        int32_t* d_pv_next_tok                = nullptr; // [max_slots]
        float*   d_pv_sw                      = nullptr; // [max_props] exact per-lane s_w[0..5] keyed by logical b*6+d
        DraftRowStats* d_draft_stats          = nullptr; // [max_props] per-proposal stats keyed by logical prop_slot
        float*   d_pv_sw_rb                   = nullptr; // [max_slots * 4] Round 7 exact Rao-Blackwellized E[w_{j+1}]=w_j-D_j
        FusedSpecCondCfg*    d_cond_cfg       = nullptr; // [1] Round 6 GPU conditional super-graph config
        int32_t*             d_chosen_k       = nullptr; // [MAX_LANES] Round 6/7 GPU-chosen K per lane
        FusedSpecCondCfg*    h_pin_cond_cfg   = nullptr; // pinned [1]
        int32_t*             h_pin_chosen_k   = nullptr; // pinned [MAX_LANES]
        FusedMultiSpecCfg*   d_multi_cfg      = nullptr; // [1] Round 7 Bet C multi-lane conditional config
        FusedMultiSpecCfg*   h_pin_multi_cfg  = nullptr; // pinned [1]
        FusedMultiSpecState* d_multi_state    = nullptr; // [1] Round 7 Bet C device scratch state
        PvOracleStats* d_pv_oracle            = nullptr; // [max_slots] Round 4 Step 0 oracle telemetry
        int32_t* d_moe_uniq_sum               = nullptr; // [1] Round 4 Step 0 GPU unique-expert counter
        GdpRingLaneBatch* d_gdp_lane_batch    = nullptr; // [1] Round 4 P-B device-resident GDP batch desc
        SmqaLaneBatch*    d_smqa_lane_batch   = nullptr; // [7] MTP d0..3, trunk, catchup, B1 d4
        DsaLaneSplitPlan* d_dsa_lane_split    = nullptr; // [7] same slot indices as d_smqa_lane_batch
        DsaSharedPlan*    d_dsa_shared_plan   = nullptr; // [5] Round 10 P1-C shared-prefix DSA plan
        int32_t* h_pin_pv_accepted            = nullptr; // pinned [max_slots]
        int32_t* h_pin_pv_next_tok            = nullptr; // pinned [max_slots]
        float*   h_pin_pv_sw                  = nullptr; // pinned [max_props]
        DraftRowStats* h_pin_draft_stats      = nullptr; // pinned [max_props]
        float*   h_pin_pv_sw_rb               = nullptr; // pinned [max_slots * 4] Round 7 exact w_j-D_j
        PvOracleStats* h_pin_pv_oracle        = nullptr; // pinned [max_slots]
        int32_t* h_pin_moe_uniq_sum           = nullptr; // pinned [1]
        GdpRingLaneBatch* h_pin_gdp_lane_batch = nullptr; // pinned [1]
        SmqaLaneBatch*    h_pin_smqa_lane_batch= nullptr; // pinned [7]
        DsaSharedPlan*    h_pin_dsa_shared_plan= nullptr; // pinned [5] Round 10 P1-C

        int max_score_rows           = 16;
        // Round 9 W1B: Zero admission cudaMalloc + Resumable PrefillCursor (36 MiB) + Persistent Vision Embed Slab
        __nv_bfloat16* slot_mtp_hidden     = nullptr; // [max_slots, dim]
        __nv_bfloat16* slot_prev_chunk_h   = nullptr; // [max_slots, dim]
        __nv_bfloat16* cursor_wide_streams = nullptr; // [cursor_max_t, 3, dim] private resumable prefill state
        int*           cursor_d_tokens     = nullptr; // [cursor_max_t]
        int            cursor_max_t        = 0;
        __nv_bfloat16* vision_embed_slab   = nullptr; // [vision_embed_cap, dim] (17.72 MiB persistent 1540px slab)
        int            vision_embed_cap    = 0;
        int*           vision_img_idx_buf  = nullptr; // [vision_img_idx_cap]
        int            vision_img_idx_cap  = 0;
        MoeDeterministicWorkspace moe_det_ws{};
        std::vector<void*> allocs;
        std::vector<void*> host_allocs;
        size_t total_bytes           = 0;
    } scratch_;
    using Scratchpad = Scratch;
};

} // namespace nc
