#pragma once

#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>

#include "nc_dsa_shared.h"
#include "nc_types.h"
#include "nc_dsa_split.h"

namespace nc {

// ============================================================================
// 1. Wide Residual + RMSNorm + Dynamic Quantization (src/kernels/wide_residual.cu)
// ============================================================================

// Initialize 3 wide residual streams from token embeddings: streams[t, s, d] = embed[tok[t], d]
void launch_embed_wide_init(
    const int* token_ids,
    const __nv_bfloat16* tok_embeddings,
    __nv_bfloat16* wide_streams, // [T, 3, D]
    int T, int D, int num_streams,
    cudaStream_t stream);

// Fused wide-residual read + RMSNorm (for block 0 start or standalone read)
void launch_wide_read_rmsnorm(
    const __nv_bfloat16* wide_streams, // [T, 3, D]
    const __nv_bfloat16* read_logit,   // [3]
    const __nv_bfloat16* norm_weight,  // [D]
    __nv_bfloat16* out_normed,         // [T, D]
    int T, int D, int num_streams, float eps,
    cudaStream_t stream);

// Fused wide-residual write (with optional extra_update for routed+shared)
// + simultaneous read of 1 or 2 targets (e.g., next mixer + next shortcut_moe) + RMSNorm!
void set_wide_residual_vec4_opt(bool enable);
void set_wide_residual_vec4_nano_override(int mode); // -1=env(default on), 0=scalar, 1=vec4 for D=3072
void set_w1_nano_fast_override(int mode);            // -1=env(default on), 0=legacy, 1=M4 swizzled LB5
void set_w2_wc_override(int mode);                   // -1=env(default on), 0=serial+L2::256B, 1=warp-ballot+L2::128B
void set_rdma_wide_vec4_opt(bool enable);

void launch_wide_write_dual_read_rmsnorm(
    __nv_bfloat16* wide_streams,            // [T, 3, D] (updated in-place)
    const __nv_bfloat16* update,            // [T, D] (required)
    const __nv_bfloat16* extra_update,      // [T, D] (nullable)
    const __nv_bfloat16* write_logit,       // [3]
    const __nv_bfloat16* retention_logit,   // [3]
    float max_forget,
    const __nv_bfloat16* read1_logit,       // [3] (nullable -> write-only)
    const __nv_bfloat16* norm1_weight,      // [D]
    __nv_bfloat16* out1_normed,             // [T, D]
    const __nv_bfloat16* read2_logit,       // [3] (nullable -> single read)
    const __nv_bfloat16* norm2_weight,      // [D]
    __nv_bfloat16* out2_normed,             // [T, D]
    int T, int D, int num_streams, float eps,
    cudaStream_t stream);

// Standard RMSNorm (used for routed_expert_norm [768], MTP norms, etc.)
void launch_rmsnorm(
    const __nv_bfloat16* x,
    const __nv_bfloat16* weight,
    __nv_bfloat16* out,
    int T, int D, float eps,
    cudaStream_t stream);

// Residual add + RMSNorm (used in MTP single-stream decoder layer)
void launch_add_rmsnorm(
    const __nv_bfloat16* x,
    __nv_bfloat16* residual, // residual += x; out = rmsnorm(residual)
    const __nv_bfloat16* weight,
    __nv_bfloat16* out,
    int T, int D, float eps,
    cudaStream_t stream);

// Fused dual residual add + RMSNorm (residual += x1 + x2; out = rmsnorm(residual))
void launch_add2_rmsnorm(
    const __nv_bfloat16* x1,
    const __nv_bfloat16* x2,
    __nv_bfloat16* residual,
    const __nv_bfloat16* weight,
    __nv_bfloat16* out,
    int T, int D, float eps,
    cudaStream_t stream);

// LayerNorm with weight + bias (used by DSA Indexer q_input_norm [3072] and k_norm [128])
// Optional in_stride > 0 reads rows from x + t * in_stride (eliminates cudaMemcpy2DAsync for 132->128!)
void launch_layernorm(
    const __nv_bfloat16* x,
    const __nv_bfloat16* weight,
    const __nv_bfloat16* bias,
    __nv_bfloat16* out,
    int T, int D, float eps,
    cudaStream_t stream,
    int in_stride = 0);

// Clamped squared-ReLU: out = (scale * tanh(max(0, x) / scale))^2
void launch_clamped_relu2(
    const __nv_bfloat16* x,
    __nv_bfloat16* out,
    int64_t numel,
    float clamp_scale,
    cudaStream_t stream);

// Round 3 Opus #1 diagnostic: count live union columns after clamped_relu2 across T rows of width K
void launch_count_relu2_union_nz(
    const __nv_bfloat16* x,
    int T, int K,
    unsigned long long* d_stats4, // [live_union_sum, total_cols_sum, per_row_nz_sum, calls]
    cudaStream_t stream);

// Round 3 Bet 1B Producer Fusion:
// Fused ClampedReLU2 -> exact BF16 round -> E4M3 + 128x4 cuBLASLt UE8M0 scales (zero-fills padded rows!)
void launch_clamped_relu2_to_mxfp8_lt(
    const __nv_bfloat16* x,   // [M, K] (K % 128 == 0)
    uint8_t* dst_fp8,         // [M, K]
    uint8_t* dst_scale_lt,    // [sf_rows * (K/32)]
    int M, int K,
    float clamp_scale,
    cudaStream_t stream);

// Fused Wide-Residual Write + Read1 RMSNorm -> E4M3 + 128x4 UE8M0 (optional BF16 out1_bf16 & Read2 BF16)
void launch_wide_write_read_rmsnorm_to_mxfp8_lt(
    __nv_bfloat16* wide_streams,
    const __nv_bfloat16* update,
    const __nv_bfloat16* extra_update,
    const __nv_bfloat16* write_logit,
    const __nv_bfloat16* retention_logit,
    float max_forget,
    const __nv_bfloat16* read1_logit,
    const __nv_bfloat16* norm1_weight,
    __nv_bfloat16* out1_bf16, // nullable (pass non-null for dual-emit e.g. normed_a!)
    uint8_t* out1_fp8,        // [T, D]
    uint8_t* out1_scale_lt,   // [sf_rows * (D/32)]
    const __nv_bfloat16* read2_logit,
    const __nv_bfloat16* norm2_weight,
    __nv_bfloat16* out2_normed,
    int T, int D, int num_streams, float eps,
    cudaStream_t stream,
    bool defer_write = false);

// Round 5: Apply deferred mixer wide-residual write followed by FFN write (exact BF16 rounding!) + read(s)
void launch_wide_write_deferred_mixer_ffn_dual_read_rmsnorm(
    __nv_bfloat16* wide_streams,
    const __nv_bfloat16* mixer_update,
    const __nv_bfloat16* mixer_write_logit,
    const __nv_bfloat16* mixer_retention_logit,
    const __nv_bfloat16* ffn_update,
    const __nv_bfloat16* ffn_extra_update,
    const __nv_bfloat16* ffn_write_logit,
    const __nv_bfloat16* ffn_retention_logit,
    float max_forget,
    const __nv_bfloat16* read1_logit,
    const __nv_bfloat16* norm1_weight,
    __nv_bfloat16* out1_normed,
    const __nv_bfloat16* read2_logit,
    const __nv_bfloat16* norm2_weight,
    __nv_bfloat16* out2_normed,
    int T, int D, int num_streams, float eps,
    cudaStream_t stream,
    uint8_t* out1_fp8 = nullptr,
    uint8_t* out1_scale_lt = nullptr);

// ============================================================================
// 2. Quantization & Linear Projections (src/kernels/quant_gemm.cu)
// ============================================================================

// Quantize BF16 weight matrix [N, K] on GPU into MXFP8 (block-32 UE8M0) or MXFP4 (block-32 UE8M0)
// Optional checkpoint_qscale_f32 [N, K/32] uses exact checkpoint scales when provided!
void launch_quantize_bf16_to_mxfp8(
    const __nv_bfloat16* src_bf16,
    const float* opt_qscale_f32, // nullable
    uint8_t* dst_fp8,            // [N, K]
    uint8_t* dst_ue8m0,          // [N, K/32]
    int N, int K,
    cudaStream_t stream);

void launch_quantize_bf16_to_mxfp4(
    const __nv_bfloat16* src_bf16,
    uint8_t* dst_fp4_packed, // [N, K/2]
    uint8_t* dst_ue8m0,      // [N, K/32]
    int N, int K,
    cudaStream_t stream);

// Round 8 W3A: Opt-In E32-class MSE-clipped asymmetric INT4-g32 / INT4-g16 quantizer & dequantizer
void launch_quantize_bf16_to_int4(
    const __nv_bfloat16* src_bf16,
    uint8_t* dst_int4_packed, // [N, K/2] row-major packed unsigned 4-bit codes (lo=even, hi=odd)
    uint8_t* dst_meta_bf162,  // [N, K/group_size] __nv_bfloat162 (scale, bias)
    int N, int K, int group_size,
    cudaStream_t stream);

void launch_dequant_int4_rows(
    const uint8_t* W_data,
    const uint8_t* W_meta_bf162,
    __nv_bfloat16* dst_bf16,
    int rows, int K, int group_size,
    cudaStream_t stream);

// Round 8 W1B: Certify per-tensor that all MXFP8 UE8M0 scales are in {0} U [10, 142] and all E4M3 codes are finite
// so PTX 9.0 BF16x2 exponent-rebasing (`cvt.rn.f16x2.e4m3x2` + shift + `mul.rn.bf16x2`) is 100% bit-exact.
bool launch_certify_mxfp8_rebase(
    LinearWeight& W,
    cudaStream_t stream);

// Unified high-speed Linear projection: Y[M, N] = X[M, K] @ W[N, K]^T
// Automatically dispatches:
//   - M <= 8 : custom warp-specialized vectorized GEMV (MXFP4 / MXFP8 / BF16) tuned for SM120/SM121
//   - M > 8  : cached cuBLAS Tensor Core GEMM (with 128-row-aligned on-the-fly dequant for MXFP4/MXFP8)
void warmup_quant_gemm_kernels();

void launch_linear(
    cublasLtHandle_t lt_handle,
    const __nv_bfloat16* X, // [M, K]
    const LinearWeight& W,  // [N, K]
    __nv_bfloat16* Y,       // [M, N]
    __nv_bfloat16* scratch_w_bf16, // Workspace for dequantizing tiles when M > 8
    size_t scratch_bytes,
    int M,
    bool accumulate_y,
    cudaStream_t stream);

// Bitwise-exact non-split-K BF16 decode GEMV (M <= 32, K % 16 == 0) for output-sharded
// weights (e.g. routed_down_proj N=384) so K-reduction matches full N=1536 identically!
void launch_linear_bf16_nosplitk(
    const __nv_bfloat16* X,
    const LinearWeight& W,
    __nv_bfloat16* Y,
    int M,
    cudaStream_t stream);

// Round 5 Decode Roofline: Fused Dual K-Cooperative BF16 GEMV (router_gate [N_gate x K] -> FP32
// + routed_down_proj [N_down x K] -> BF16 in ONE single 512-CTA kernel, bit-exact to separate kernels!)
void launch_linear_bf16_dual_kcoop(
    const __nv_bfloat16* X,
    const __nv_bfloat16* W_gate,
    float* Y_gate_f32,
    int N_gate,
    const __nv_bfloat16* W_down,
    __nv_bfloat16* Y_down_bf16,
    int N_down,
    int M, int K,
    cudaStream_t stream);

// Strictly lossless K-sliced BF16 cuBLAS GEMM accumulating (beta=1.0) into Y[M, N].
// Used on Flash TP=4 prefill to K-shard routed_up_proj (K_full=1536, K_slice=384) directly
// into shared_out before its mandatory AllReduce (4x less FLOPs, 0 extra RDMA bytes!).
void launch_linear_bf16_kslice_accum(
    const __nv_bfloat16* X,
    const __nv_bfloat16* W,
    __nv_bfloat16* Y,
    int M, int N, int K_full, int k_offset, int K_slice,
    cudaStream_t stream);

// Round 3 Bet 1B: Native Blackwell cuBLASLt MXFP8 (VEC32_UE8M0, exact-M, 128x4 tiled scales)
inline size_t mxfp8_lt_scale_bytes(int outer, int K) {
    return ((static_cast<size_t>(outer) + 127ULL) / 128ULL) * static_cast<size_t>(K / 128) * 512ULL;
}

void launch_pack_mxfp8_scales_lt(
    const uint8_t* src_flat_scale, // [N, K/32]
    uint8_t* dst_scale_lt,         // mxfp8_lt_scale_bytes(N, K)
    int N, int K,
    cudaStream_t stream);

void launch_quantize_bf16_to_mxfp8_lt(
    const __nv_bfloat16* src_bf16, // [M, K] (K % 128 == 0)
    uint8_t* dst_fp8,              // [M, K]
    uint8_t* dst_scale_lt,         // mxfp8_lt_scale_bytes(M, K) (padded rows zeroed!)
    int M, int K,
    cudaStream_t stream);

bool check_mxfp8_lt_plan(
    cublasLtHandle_t lt_handle,
    int M, int N, int K,
    bool accumulate_y);

bool launch_cublaslt_mxfp8_gemm(
    cublasLtHandle_t lt_handle,
    const uint8_t* X_fp8,       // [M, K] E4M3
    const uint8_t* X_scale_lt,  // 128x4 tiled UE8M0
    const LinearWeight& W,      // MXFP8 with valid W.scale_lt
    __nv_bfloat16* Y,           // [M, N] BF16
    int M,
    bool accumulate_y,
    cudaStream_t stream);

// Fast dequantization helper + Tensor Core BF16 GEMM (used by grouped MoE prefill & Bet 1A shadow init)
void launch_dequant_mxfp8_rows(
    const uint8_t* W_data,
    const uint8_t* W_scale,
    __nv_bfloat16* dst_bf16,
    int rows, int K,
    cudaStream_t stream);

void launch_dequant_mxfp4_rows(
    const uint8_t* W_data,
    const uint8_t* W_scale,
    __nv_bfloat16* dst_bf16,
    int rows, int K,
    cudaStream_t stream);

// Batch-dequantize `num_experts_batch` active experts into contiguous BF16 scratch in 1 kernel launch!
void launch_dequant_mxfp4_experts_batch(
    const uint8_t* W_data_base,
    const uint8_t* W_scale_base,
    const int32_t* d_expert_ids,
    __nv_bfloat16* dst_bf16_base,
    int num_experts_batch, int rows, int K,
    cudaStream_t stream);

void launch_cublas_bf16_gemm(
    const __nv_bfloat16* X, // [M, K]
    const __nv_bfloat16* W, // [N, K]
    __nv_bfloat16* Y,       // [M, ldy]
    int M, int N, int K, int ldy,
    bool accumulate_y,
    cudaStream_t stream);

// FP32 output linear (used for MoE router gate [512, 3072] and FP32 LM head logits!)
void launch_linear_f32_out(
    const __nv_bfloat16* X, // [M, K]
    const LinearWeight& W,  // [N, K] (BF16, MXFP8, MXFP4, INT4, or FITQ2)
    float* Y_f32,           // [M, N]
    int M,
    cudaStream_t stream);

// ============================================================================
// 2B. Native FITQ 2.0 Kernels (src/kernels/fitq_kernels.cu)
// ============================================================================
void warmup_fitq_workspace();

void launch_fitq_dequant_unrotate_rows(
    const LinearWeight& W,  // FITQ2 weight with rot_out == 1 (e.g. output.weight)
    int n0, int nr,
    __nv_bfloat16* dst_bf16,
    cudaStream_t stream);

void launch_fitq_build_fq6_u8_shadow(
    const LinearWeight& W,  // FITQ2 FQ6 weight [N, K]
    uint8_t* dst_u8,        // [N, K] row-contiguous uint8_t r_i in [0, 240]
    cudaStream_t stream);

void launch_fitq_expand_optc_s8(
    const LinearWeight& W,  // FITQ2 weight [N, K] (N % 128 == 0, K % 128 == 0)
    uint4* dst_optc,        // [N/128, K/64, 512] uint4 (exact N*K bytes)
    cudaStream_t stream);

// Round 17: Expand a K-column slice [k_off, k_off + k_slice) (both multiples of 128) into contiguous Option-C INT8!
void launch_fitq_expand_optc_s8_kslice(
    const LinearWeight& W,  // FITQ2 weight [N, K_full]
    uint4* dst_optc,        // [N/128, k_slice/64, 512] uint4 (exact N*k_slice bytes)
    int k_off, int k_slice,
    cudaStream_t stream);

void launch_fitq_linear_preexpanded(
    const __nv_bfloat16* X,
    const LinearWeight& W,
    const uint4* W_optc,    // Pre-expanded Option-C INT8 buffer (resident or transient scratch_.w_dequant)
    __nv_bfloat16* Y,
    int M,
    bool accumulate_y,
    cudaStream_t stream);

// Round 20 Bet 1: Dispatch FITQ2 prefill GEMM directly from pre-quantized A8 (A_q, A_scale, A_sum)
void launch_fitq_linear_prequant(
    const uint32_t* A_q,
    const float* A_scale,
    const float* A_sum,
    const LinearWeight& W,
    const uint4* W_optc,
    __nv_bfloat16* Y,
    int M,
    bool accumulate_y,
    cudaStream_t stream);

void launch_fitq_pca_rerank(
    const __nv_bfloat16* h_sub,
    const LinearWeight& lm_head,
    const int32_t* short_ids,
    float* short_logits,
    int B_d, int K_short,
    cudaStream_t stream);

void launch_fitq_linear(
    const __nv_bfloat16* X,
    const LinearWeight& W,
    __nv_bfloat16* Y,
    __nv_bfloat16* scratch_w_bf16,
    size_t scratch_bytes,
    int M,
    bool accumulate_y,
    cudaStream_t stream);

void launch_fitq_linear_f32_out(
    const __nv_bfloat16* X,
    const LinearWeight& W,
    float* Y_f32,
    int M,
    cudaStream_t stream);

// Fused decode FFN pair (M <= 32): X -> W1(fq5) -> WHT -> clamped_relu2 -> WHT -> A8 -> W2(fq5) -> WHT -> Y
// Eliminates clamped_relu2 + intermediate rot_quant_a8 launches and ffn_inter BF16 global roundtrips!
void launch_fitq_ffn_pair(
    const __nv_bfloat16* X,
    const LinearWeight& W1,
    const LinearWeight& W2,
    __nv_bfloat16* Y,
    int M,
    float clamp_scale,
    cudaStream_t stream,
    void* optc_scratch = nullptr,
    size_t optc_scratch_bytes = 0);

// Round 17: Expose stream workspace A8 buffers + pre-quantized FFN pair launcher for fused AR+Wide+RMSNorm->A8!
void get_fitq_a8_buffers(
    cudaStream_t stream,
    uint32_t*& a8_q,
    float*& a8_scale,
    float*& a8_sum,
    float*& a8_sum2);

void launch_fitq_ffn_pair_prequant(
    const LinearWeight& W1,
    const LinearWeight& W2,
    __nv_bfloat16* Y,
    int M,
    float clamp_scale,
    cudaStream_t stream);

// Round 14 Bet 2 (+ Round 31 Bet 2b lazy write_streams): Fused Prefill Wide-Residual Write + Read1 RMSNorm -> FITQ2 A8 -> FFN Pair (W1 + W2)!
void launch_fitq_wide_write_read_rmsnorm_ffn_pair(
    __nv_bfloat16* wide_streams,
    const __nv_bfloat16* update,
    const __nv_bfloat16* write_logit,
    const __nv_bfloat16* retention_logit,
    float max_forget,
    const __nv_bfloat16* read1_logit,
    const __nv_bfloat16* norm1_weight,
    int num_streams,
    float eps,
    const LinearWeight& W1,
    const LinearWeight& W2,
    __nv_bfloat16* Y,
    int M,
    float clamp_scale,
    cudaStream_t stream,
    void* optc_scratch = nullptr,
    size_t optc_scratch_bytes = 0,
    bool write_streams = true);

// Round 31 Bet 2a + 2b: Fused Wide-Residual (optional lazy u1 + u2 + extra_update) + Dual RMSNorm ->
// optional BF16 out1 (for L2-hot small aux BF16 GEMM) + FITQ2 A8 (in stream's FitqStreamWorkspace) + optional BF16 out2!
void launch_fitq_get_pf_a8_ptrs(
    cudaStream_t stream,
    int K, int max_m,
    uint32_t*& out_aq,
    float*& out_asc,
    float*& out_asum,
    int& out_max_chunk);

void launch_fitq_wide_write_dual_read_rmsnorm_a8(
    __nv_bfloat16* wide_streams,
    const __nv_bfloat16* u1,               // nullable (Round 31 Bet 2b lazy mixer_out flush)
    const __nv_bfloat16* w1_logit,
    const __nv_bfloat16* ret1_logit,
    const __nv_bfloat16* u2,               // required (shared_out / mixer_out)
    const __nv_bfloat16* extra_u2,         // nullable (routed_out)
    const __nv_bfloat16* w2_logit,
    const __nv_bfloat16* ret2_logit,
    float max_forget,
    const __nv_bfloat16* read1_logit,      // nullable -> skip read1 & A8
    const __nv_bfloat16* norm1_weight,
    const uint32_t* sign_in_a8,
    uint32_t* A_q,
    float* A_scale,
    float* A_sum,                          // nullable (only needed for FQ5 code==2)
    __nv_bfloat16* out1_bf16,              // nullable (L2-hot BF16 normed_a tile)
    const __nv_bfloat16* read2_logit,      // nullable -> skip read2
    const __nv_bfloat16* norm2_weight,
    __nv_bfloat16* out2_normed,
    int M, int D, int num_streams, float eps,
    cudaStream_t stream);

// Fused GDP Gated-RMSNorm -> sign_in + WHT-128 + A8 -> FITQ2 linear (Decode & Prefill!)
void launch_fitq_gdp_gated_rmsnorm_linear(
    const __nv_bfloat16* x,
    const __nv_bfloat16* gate,
    int gate_stride,
    const __nv_bfloat16* norm_weight,
    int n_heads, int head_dim, float eps,
    const LinearWeight& W,
    __nv_bfloat16* Y,
    int M,
    cudaStream_t stream,
    void* optc_scratch = nullptr,
    size_t optc_scratch_bytes = 0);

// Fused RMSNorm -> sign_in + WHT-128 + A8 -> FITQ2 linear (Decode & Prefill, e.g. routed_norm + routed_up!)
void launch_fitq_rmsnorm_linear(
    const __nv_bfloat16* x,
    const __nv_bfloat16* norm_weight,
    float eps,
    const LinearWeight& W,
    __nv_bfloat16* Y,
    int M,
    cudaStream_t stream,
    void* optc_scratch = nullptr,
    size_t optc_scratch_bytes = 0);

// Round 17 + R24 Bet 5: K-sliced RMSNorm -> A8 -> Option-C K128 FITQ2 linear (accumulate_y=true or overwrite false)
void launch_fitq_rmsnorm_linear_kslice_accum(
    const __nv_bfloat16* x,          // [M, K_full]
    const __nv_bfloat16* norm_weight,// [K_full]
    float eps,
    const LinearWeight& W,           // Full [N, K_full] weight (uses fitq_sign_in, fitq_s_row, fitq_sign_out)
    const uint4* W_optc_kslice,      // Pre-expanded K-slice [N/128, k_slice/64, 512]
    __nv_bfloat16* Y_accum,          // [M, N] accumulated in-place or overwritten
    int M,
    int k_off, int k_slice,
    cudaStream_t stream,
    bool accumulate_y = true);

// Fused Decode Dual BF16 gate + FITQ2 routed_down (single launch, saturated waves, fused WHT-128!)
void launch_fitq_dual_gate_down(
    const __nv_bfloat16* X,
    const __nv_bfloat16* W_gate_bf16,
    float* Y_gate_f32,
    int N_gate,
    const LinearWeight& W_down,
    __nv_bfloat16* Y_down_bf16,
    int M,
    cudaStream_t stream);

// Test-only views of the existing stream workspace; no hybrid-specific allocation is added.
struct FitqMoeTestChunkMeta {
    int32_t expert_id;
    int32_t start;
    int32_t count;
    int32_t pad;
};

struct FitqMoeTestWorkspace {
    FitqMoeTestChunkMeta* chunks8 = nullptr;
    int32_t* num_chunks8 = nullptr;
    FitqMoeTestChunkMeta* chunks16 = nullptr;
    int32_t* num_chunks16 = nullptr;
    uint32_t* a8_q = nullptr;
    float* a8_scale = nullptr;
    float* inter_scale = nullptr;
    float* slot_partial = nullptr;
    int32_t* tok_to_slot = nullptr;
};

void get_fitq_moe_test_workspace(cudaStream_t stream, FitqMoeTestWorkspace* out);

void launch_moe_fitq2_latent(
    const __nv_bfloat16* x_latent,
    const int32_t* topk_ids,
    const float* topk_weights,
    const MoeRoutedWeights& experts,
    __nv_bfloat16* inter_scratch,
    float* out_accum_f32,
    __nv_bfloat16* out_latent,
    int T,
    float clamp_scale,
    cudaStream_t stream,
    __nv_bfloat16* x_grouped_scratch,
    __nv_bfloat16* o_grouped_scratch,
    int32_t* gather_idx_scratch,
    float* gather_wt_scratch,
    bool skip_f32_to_bf16 = false,
    bool* out_deferred_og10 = nullptr);

// Round 27 Prefill Bet 4: Persistent 1-warp/token SM-capped og10 reduce (0 barriers, 0 SMEM, 0 bit diffs)
// so reduce_og10 + RS_moe_lat on rdma_stream_ overlap with shared_w1+w2 on moe_stream_.
void launch_moe_fitq2_reduce_og10(
    const void* o_grouped_scratch,
    const int32_t* tok_to_slot,
    const int32_t* topk_ids,
    const MoeRoutedWeights& experts,
    __nv_bfloat16* out_latent,
    int T,
    int persist_grid,
    cudaStream_t stream);

// ============================================================================
// 3. Gated DeltaProduct (GDP, Rank-3 Householder) (src/kernels/gdp_kernels.cu)
// ============================================================================

// Causal depthwise conv1d (kernel=4, no bias) + SiLU over [T, CONV_DIM=16896]
// Updates conv_state [CONV_DIM, 3] and optionally writes per-token snapshots [T, CONV_DIM, 3] for MTP rollback.
void launch_gdp_causal_conv1d_silu(
    const __nv_bfloat16* qkv_in,     // [T, 16896] (stride = row_stride, e.g. 18432 if sliced from qkv_gate!)
    int in_row_stride,
    const __nv_bfloat16* conv_w,     // [16896, 4]
    __nv_bfloat16* conv_state,       // [16896, 3] (in/out)
    __nv_bfloat16* conv_snapshots,   // nullable: [T, 16896, 3] for MTP verify rollback
    __nv_bfloat16* qkv_out,          // [T, 16896] contiguous output
    int T, int conv_dim,
    cudaStream_t stream);

// Fused single-pass Rank-3 Householder Gated DeltaProduct recurrence!
// Handles single-token decode (T=1), speculative verify (T=2..4 with per-step snapshots), AND prefill (any T).
// Keeps [V=64, K=128] FP32 state per head in registers across all 3 Householder updates per token!
void warmup_gdp_wy_workspace();
void set_gdp_wy_persist_default(bool enable);

// Round 5 Bet 1: Fused causal_conv1d_silu -> gdp_wy_prep_chunk16 + scan + 66-CTA conv_state epilogue!
// Eliminates 8.474 GB/4K DRAM round-trip of gdp_qkv_conv (0 bit diffs vs unfused conv + WY!).
void launch_gdp_fused_conv_wy(
    const __nv_bfloat16* qkv_in,     // [T, in_row_stride]
    int in_row_stride,
    const __nv_bfloat16* conv_w,     // [conv_dim, 4]
    __nv_bfloat16* conv_state,       // [conv_dim, 3] (read-only during WY, updated by epilogue)
    const __nv_bfloat16* decay_beta, // [T, n_heads * 4]
    const __nv_bfloat16* A_log,      // [n_heads]
    const __nv_bfloat16* dt_bias,    // [n_heads]
    float* ssm_state,                // [n_heads, 64, 128]
    __nv_bfloat16* out,              // [T, n_heads * 64]
    int T,
    cudaStream_t stream,
    int macro_chunks_override = 0,
    int persist_l2_override   = -1,  // -1 = auto, 0 = off, 1 = on
    int n_heads               = 24,
    float decay_lower_bound   = -1e9f);

void launch_gdp_householder3_recurrent(
    const __nv_bfloat16* qkv_conv,     // [T, conv_dim] = [q | k | v]
    const __nv_bfloat16* decay_beta,   // [T, n_heads * 4]
    const __nv_bfloat16* A_log,        // [n_heads]
    const __nv_bfloat16* dt_bias,      // [n_heads]
    float* ssm_state,                  // [n_heads, 64, 128] FP32 (in/out)
    float* ssm_snapshots,              // nullable: [T, n_heads, 64, 128] FP32 for MTP verify rollback
    __nv_bfloat16* out,                // [T, n_heads * 64]
    int T,
    cudaStream_t stream,
    int n_heads = 24,
    float decay_lower_bound = -1e9f);

// Round 3 Bet 2A/2B: Explicit WY variant launcher for bitwise parity & A/B microbenchmarking
void launch_gdp_householder3_wy_explicit(
    const __nv_bfloat16* qkv_conv,
    const __nv_bfloat16* decay_beta,
    const __nv_bfloat16* A_log,
    const __nv_bfloat16* dt_bias,
    float* ssm_state,
    __nv_bfloat16* out,
    int T,
    bool use_8w_scan,
    bool use_col_prep,
    cudaStream_t stream);

// Round 4 Bet 1 explicit variant dispatcher for strict bit-exactness verification & microbenchmarking:
//   inv_mode  : 0 = ref (94 barriers), 1 = col (R3), 2 = warp (R4 col-packed 1-warp/col right-looking)
//   vec_io    : false = scalar, true = uint2 QKV + float2 d_W/d_M_attn + bf16x2 V loads
//   ubar_mode : 0 = U0 legacy, 1 = U1 float2 scan loads, 2 = U2 blocked [chunk,4,48,16] + 6-warp float4 transpose
void launch_gdp_householder3_wy_v4_explicit(
    const __nv_bfloat16* qkv_conv,
    const __nv_bfloat16* decay_beta,
    const __nv_bfloat16* A_log,
    const __nv_bfloat16* dt_bias,
    float* ssm_state,
    __nv_bfloat16* out,
    int T,
    int inv_mode,
    bool vec_io,
    int ubar_mode,
    cudaStream_t stream);

// Fused RMSNormGated with norm_before_gate=False:
//   out[t, h, d] = RMSNorm(x[t, h, d] * silu(gate[t, h, d])) * weight[h, d]
// Reads gate directly from qkv_gate + 16896 (stride 18432) to avoid extra copy!
void launch_gdp_gated_rmsnorm(
    const __nv_bfloat16* x,         // [T, 1536]
    const __nv_bfloat16* gate,      // [T, 1536] with stride gate_stride
    int gate_stride,
    const __nv_bfloat16* weight,    // [1536]
    __nv_bfloat16* out,             // [T, 1536]
    int T, int n_heads, int head_dim, float eps,
    cudaStream_t stream);

// Round 3 Bet 1B Producer Fusion: RMSNormGated -> exact BF16 round -> E4M3 + 128x4 UE8M0 scales!
void launch_gdp_gated_rmsnorm_to_mxfp8_lt(
    const __nv_bfloat16* x,         // [T, 1536]
    const __nv_bfloat16* gate,      // [T, 1536] with stride gate_stride
    int gate_stride,
    const __nv_bfloat16* weight,    // [1536]
    uint8_t* dst_fp8,               // [T, 1536]
    uint8_t* dst_scale_lt,          // mxfp8_lt_scale_bytes(T, 1536)
    int T, int n_heads, int head_dim, float eps,
    cudaStream_t stream);

// Single-launch vectorized rollback of all 32 GDP layers' conv + SSM states from snapshot `accepted_idx`!
void launch_gdp_commit_snapshot(
    __nv_bfloat16* conv_state,       // [32, conv_layer_elems]
    const __nv_bfloat16* conv_snaps, // [32, 4, conv_layer_elems]
    float* ssm_state,                // [32, ssm_layer_elems]
    const float* ssm_snaps,          // [32, 4, ssm_layer_elems]
    int num_layers,
    size_t conv_layer_bytes,
    size_t ssm_layer_bytes,
    int accepted_idx,
    cudaStream_t stream);

// P1.1 + Round 5 Bet 3 + Round 7 Frontier 1 + Round 9 W1A: 32-Lane Batched GDP Conv1d+SiLU & Anchored Deferred Exact B1 SSM Replay!
struct GdpRingLaneBatch {
    static constexpr int MAX_LANES = 32;
    int num_lanes;
    int n_gdp_layers = 32;
    int n_gdp_heads  = 24;
    int conv_dim     = SequenceState::CONV_DIM;
    float decay_lower_bound = -1e9f;
    int row0[MAX_LANES];
    int rows[MAX_LANES];
    int committed_buf[MAX_LANES];      // 0..7 (for conv_ring)
    int write_ring[MAX_LANES];         // 1 = speculative (anchor after t=0 + B1 replay t=1..T-1); 0 = in-place
    int pending_tau[MAX_LANES];        // 0..6 accepted spec rows pending replay from read_bank before t=0
    int read_bank[MAX_LANES];          // 0 or 1 (write_bank = read_bank ^ 1)
    __nv_bfloat16* conv_ring[MAX_LANES];  // [8, n_gdp_layers, conv_layer_elems]
    float*         ssm_anchor[MAX_LANES]; // [n_gdp_layers, ssm_layer_elems]
    float*         ssm_replay[MAX_LANES]; // [2, 6, n_gdp_layers, ssm_replay_layer_floats] (GDP_SPEC_MAX=6)
};

// Flush pending_tau (1..6) B1 replay records across all GDP layers into canonical ssm_anchor!
void launch_gdp_flush_pending_ssm(
    float* ssm_anchor,
    const float* ssm_replay,
    int read_bank,
    int pending_tau,
    cudaStream_t stream,
    int n_heads = 24,
    int n_gdp_layers = 32);

void launch_gdp_causal_conv1d_silu_lanes(
    const __nv_bfloat16* qkv_in, // [total_rows, in_row_stride]
    int in_row_stride,
    const __nv_bfloat16* conv_w, // [conv_dim, 4]
    const GdpRingLaneBatch& batch,
    int gdp_idx,
    __nv_bfloat16* qkv_out,      // [total_rows, conv_dim]
    int conv_dim,
    cudaStream_t stream);

void launch_gdp_householder3_recurrent_lanes(
    const __nv_bfloat16* qkv_conv,   // [total_rows, conv_dim]
    const __nv_bfloat16* decay_beta, // [total_rows, n_heads * 4]
    const __nv_bfloat16* A_log,      // [n_heads]
    const __nv_bfloat16* dt_bias,    // [n_heads]
    const GdpRingLaneBatch& batch,
    int gdp_idx,
    __nv_bfloat16* out,              // [total_rows, n_heads * 64]
    cudaStream_t stream);

// Round 4 Parallel Track P-B: Device-resident descriptor overloads for CUDA Graph capture!
void launch_gdp_causal_conv1d_silu_lanes_dev(
    const __nv_bfloat16* qkv_in,
    int in_row_stride,
    const __nv_bfloat16* conv_w,
    const GdpRingLaneBatch* d_batch,
    int num_lanes,
    int gdp_idx,
    __nv_bfloat16* qkv_out,
    int conv_dim,
    cudaStream_t stream);

void launch_gdp_householder3_recurrent_lanes_dev(
    const __nv_bfloat16* qkv_conv,
    const __nv_bfloat16* decay_beta,
    const __nv_bfloat16* A_log,
    const __nv_bfloat16* dt_bias,
    const GdpRingLaneBatch* d_batch,
    int num_lanes,
    int gdp_idx,
    __nv_bfloat16* out,
    cudaStream_t stream,
    int n_heads = 24);

// ============================================================================
// 4. DSA Lightning Indexer + FP8 Sparse MQA (src/kernels/sparse_mqa_kernels.cu)
// ============================================================================
void set_smqa_fitq2_r13_opt(bool enable);
void set_gdp_wy_prep_v2_h10(bool enable);
void set_gdp_wy_prep_v2_opt_override(int mode); // Round 21 Bet 2a: -1=env(default on), 0=off, 1=on
void set_gdp_wy_r2_override(int tf32_mode, int overlap_mode); // Round 2: -1=env(default on), 0=off, 1=on
void set_gdp_wy_scan_2vt_override(int mode); // Round 3 Astra #5: 512T 2-V-tile shared-B WY scan (-1=env/default on, 0=off, 1=on)
void set_gdp_wy_scan_pipe_override(int mode); // Round 6 Astra #5: 89.9KB cp.async phase-pipelined scan (-1=env/default on)
void set_gdp_wy_macro_override(int nc);       // Round 6: override GDP WY macro_chunks (0=auto)
void set_smqa_h16_v2_default(int mode);       // Round 6: default NC_SMQA_H16_V2 for Nano TP=1 (-1=legacy, 2=H4)
void set_fitq_moe_m64(bool enable);
void set_fitq_moe_m64_l2_mode(int mode);
void set_fitq_moe_og10(bool enable); // Round 24 Bet 3: planar pre-WHT 10-bit o_grouped (FITQ2 TP=4)
void set_fitq_ws_max_rows(int max_rows); // call before the first FITQ2 launch
void set_fitq_optc_256x128_override(int mode); // -1=auto/env, 0=force 128x128, 1=force 256x128
void set_fitq_optc_256x128_tail_override(int mode); // -1=auto/env, 0=legacy, 1=width_m=5 + dead-mp skip
void set_fitq_moe_m64_ldsm_override(int w1_mode, int w2_mode); // Round 26 Bet 1: -1=auto/env, 0=legacy, 1=1x8 3-stage LDSM
void set_fitq_moe_w2_noatomic_override(int mode); // -1=env(default 0), 0=atomicAdd, 1=no-atomic slot partial + reduce
void set_fitq_moe_m128_override(int mode); // 128-row 2-stage 1x8 LDSM MoE prefill: -1=auto/env, 0=M64, 1=M128

// Quantize indexer K [T, 128] (after k_norm) into FP8 cache [start_pos..start_pos+T-1] (132 B/tok)
// and quantize indexer Q [T, 4, 128] into FP8 + combined weights [T, 4]
void launch_dsa_indexer_prep_and_cache(
    const __nv_bfloat16* q_raw,       // [T, dsa_n_heads * 128]
    const __nv_bfloat16* k_normed,    // [T, 128]
    const __nv_bfloat16* weights_raw, // [T, dsa_n_heads] (strided by kw_stride)
    int weights_stride,
    uint8_t* q_fp8_out,               // [T, dsa_n_heads, 128]
    float* weights_out,               // [T, dsa_n_heads]
    uint8_t* idx_k_cache,             // [max_seq_len, 132] or paged pool layer base
    int T, int start_pos,
    cudaStream_t stream,
    const uint32_t* page_table = nullptr,
    int dsa_n_heads = 4);

// Round 7 Bet B: Quantize ONLY indexer Q [T, dsa_n_heads, 128] -> FP8 + scaled weights (K cache already written)
void launch_dsa_indexer_prep_q_only(
    const __nv_bfloat16* q_raw,       // [T, dsa_n_heads * 128]
    const __nv_bfloat16* weights_raw, // [T, dsa_n_heads] (strided by kw_stride)
    int weights_stride,
    uint8_t* q_fp8_out,               // [T, dsa_n_heads, 128]
    float* weights_out,               // [T, dsa_n_heads]
    int T,
    cudaStream_t stream,
    int dsa_n_heads = 8);

// Score all causal keys j <= start_pos + t using FP8 ReLU indexer and select Top-2048 indices!
// When total_len <= topk, writes 0..pos directly (zero wasted scan!).
void launch_dsa_indexer_score_topk(
    const uint8_t* q_fp8,       // [T, dsa_n_heads, 128]
    const float* weights,       // [T, dsa_n_heads]
    const uint8_t* idx_k_cache, // [max_seq_len, 132] or paged pool layer base
    float* score_scratch,       // [T, max_seq_len] (used only when total_len > topk)
    int32_t* topk_indices,      // [T, 2048] (-1 padded)
    int T, int start_pos, int topk, int max_seq_len,
    cudaStream_t stream,
    const uint32_t* page_table = nullptr,
    int dsa_n_heads = 4);

// Round 6 Frontier 2A + Round 7 Paged KV: Persistent-K Native FP8 TC DSA Scorer + Certified Streaming Top-2048 Prefill!
// Uses 52 MiB context-independent arena (up to 1M ctx) + scratch_.idx_scores (64 MiB) for pilot/repair.
void launch_dsa_indexer_score_topk_prefill(
    const uint8_t* q_fp8,       // [T, dsa_n_heads, 128] FP8 E4M3
    const float* weights,       // [T, dsa_n_heads] FP32
    const uint8_t* idx_k_cache, // planar IndexPage (flat or paged pool layer base)
    float* score_scratch,       // >= 32 MiB scratch (reused for Stage A pilot & rare exact repair)
    int64_t score_cap_floats,   // total float capacity of score_scratch
    int32_t* topk_indices,      // [T, 2048] (-1 padded)
    int T, int start_pos, int topk,
    cudaStream_t stream,
    bool use_native_fp8 = true,
    int force_bad_tau_mode = 0, // 0=normal, 1=force underflow repair test, 2=force overflow repair test
    const uint32_t* page_table = nullptr,
    int dsa_n_heads = 4);

// Write K [T, 256] and V [T, 256] into exact 528-byte FP8 Sparse MQA cache rows!
void launch_sparse_mqa_write_fp8_kv(
    const __nv_bfloat16* qkv, // [T, 4608] -> K at +4096, V at +4352
    uint8_t* kv_cache,        // [max_seq_len, 528] or paged pool layer base
    int T, int start_pos,
    cudaStream_t stream,
    const uint32_t* page_table = nullptr);

// Sparse MQA forward: n_heads Q heads, 1 FP8 KV head, head_dim=256, NoPE, scale=1/16, Top-2048 selected rows
void launch_sparse_mqa_fp8_attn(
    const __nv_bfloat16* qkv,      // [T, n_heads*256 + 512] -> Q at +0 [T, n_heads, 256]
    const uint8_t* kv_cache,       // [max_seq_len, 528] or paged pool layer base
    const int32_t* topk_indices,   // [T, 2048]
    __nv_bfloat16* out,            // [T, n_heads*256]
    int T, int start_pos, int topk,
    cudaStream_t stream,
    const uint32_t* page_table = nullptr,
    int n_heads = 16);

// Round 20 Bet 3: 32-head Query-Parallel SMQA attention on compact RDMA owner rows
void set_smqa_h32_a2_override(int mode); // Round 21 Bet 2b: -1=env(default on), 0=off, 1=on
void launch_sparse_mqa_fp8_attn_h32_owned(
    const __nv_bfloat16* qkv_owned,    // [T_own, 32*256 + 512]
    const uint8_t* kv_cache,
    const int32_t* topk_indices_owned, // [T_own, topk]
    __nv_bfloat16* out_owned,          // [T_own, 32*256]
    int T_own, int T_full, int start_pos, int topk,
    int rank, int n_full_macros, int q_tail,
    cudaStream_t stream,
    const uint32_t* page_table = nullptr);

// Round 2 + Round 7 Frontier 1 + Round 9 W1A: 32-Lane Paged-Aware Batched Sparse MQA / DSA Descriptor!
struct SmqaLaneBatch {
    static constexpr int MAX_LANES = 32;
    int num_lanes;
    int max_rows;
    int total_rows;            // sum(rows[0..num_lanes-1]) <= 32
    int score_stride;          // used by graph-safe _dev overload
    int kv_layer_stride_rows;  // max_seq_len (flat) OR page_capacity * 256 (paged)
    int row0[MAX_LANES];
    int rows[MAX_LANES];
    int start_pos[MAX_LANES];
    uint8_t* kv_cache[MAX_LANES];         // layer ptr (value overload) OR base ptr (dev overload)
    uint8_t* idx_cache[MAX_LANES];        // layer ptr (value overload) OR base ptr (dev overload)
    const uint32_t* page_table[MAX_LANES]; // nullptr (flat) OR device [table_stride] table (paged)
};

struct alignas(16) DsaLaneSplitPlan {
    uint32_t owner_mask;       // bit l: 0 -> rank 0 owns lane l, 1 -> rank 1
    int32_t  rank;             // local rank, 0 or 1
    int32_t  valid;            // 1 only if scoring + AG may use owner path; otherwise replicated fallback
    int32_t  num_lanes;        // validated active lane count
    int32_t  total_rows;       // validated sum(rows), <= 32
    int32_t  xfer_rows;        // max(count[0], count[1]); common padded wire rows
    int32_t  count[2];         // valid compact rows owned by each rank
    int32_t  rows[2][SmqaLaneBatch::MAX_LANES]; // global row IDs, ascending within each rank
};
static_assert(sizeof(DsaLaneSplitPlan) == 288, "DsaLaneSplitPlan layout");

// Round 7 Frontier 1: Single-launch multi-layer COW physical page clone (9L Nano / 13L Flash)
void launch_kv_idx_copy_page(
    uint8_t* kv_base,
    uint8_t* idx_base,
    int page_capacity,
    uint32_t src_phys,
    uint32_t dst_phys,
    cudaStream_t stream,
    int num_layers = 9);

// Write ONLY indexer K [T, 128] into FP8 idx_k_cache (used by cache-only MTP prefill & catch-up!)
void launch_dsa_indexer_cache_k_only(
    const __nv_bfloat16* k_normed, // [T, 128]
    uint8_t* idx_k_cache,          // [max_seq_len, 132] or paged pool layer base
    int T, int start_pos,
    cudaStream_t stream,
    const uint32_t* page_table = nullptr);

// Write K|V from a strided buffer (e.g., 512-row KV slice with row_stride=512, kv_col_offset=0)
void launch_sparse_mqa_write_fp8_kv_strided(
    const __nv_bfloat16* kv_buf,
    int row_stride,
    int kv_col_offset,
    uint8_t* kv_cache,
    int T, int start_pos,
    cudaStream_t stream,
    const uint32_t* page_table = nullptr);

void launch_dsa_indexer_cache_k_only_lanes(
    const __nv_bfloat16* k_normed, // [total_rows, 128]
    const SmqaLaneBatch& batch,
    cudaStream_t stream);

void launch_sparse_mqa_write_fp8_kv_strided_lanes(
    const __nv_bfloat16* kv_buf,   // [total_rows, row_stride]
    int row_stride,
    int kv_col_offset,
    const SmqaLaneBatch& batch,
    cudaStream_t stream);

void launch_dsa_indexer_prep_and_cache_lanes(
    const __nv_bfloat16* q_raw,       // [total_rows, dsa_n_heads * 128]
    const __nv_bfloat16* k_normed,    // [total_rows, 128]
    const __nv_bfloat16* weights_raw, // [total_rows, weights_stride] (offset +128)
    int weights_stride,
    uint8_t* q_fp8_out,               // [total_rows, dsa_n_heads * 128]
    float* weights_out,               // [total_rows, dsa_n_heads]
    const SmqaLaneBatch& batch,
    cudaStream_t stream,
    int dsa_n_heads = 4);

void launch_dsa_indexer_score_topk_lanes(
    const uint8_t* q_fp8,             // [total_rows, dsa_n_heads * 128]
    const float* weights,             // [total_rows, dsa_n_heads]
    const SmqaLaneBatch& batch,
    float* score_scratch,             // [score_cap]
    int64_t score_cap,
    int32_t* topk_indices,            // [total_rows, topk]
    int topk,
    cudaStream_t stream,
    int dsa_n_heads = 4);

void launch_sparse_mqa_fp8_attn_lanes(
    const __nv_bfloat16* qkv,         // [total_rows, n_heads*256 + 512]
    const SmqaLaneBatch& batch,
    const int32_t* topk_indices,      // [total_rows, topk]
    __nv_bfloat16* out,               // [total_rows, n_heads*256]
    int topk,
    cudaStream_t stream,
    int n_heads = 16);

// Round 4 Parallel Track P-B: Device-resident SmqaLaneBatch overloads for CUDA Graph capture!
void warmup_sparse_mqa_kernels();

void launch_dsa_indexer_cache_k_only_lanes_dev(
    const __nv_bfloat16* k_normed,
    const SmqaLaneBatch* d_batch,
    int num_lanes, int max_rows, int cache_layer_idx,
    cudaStream_t stream);

void launch_dsa_indexer_prep_and_cache_lanes_dev(
    const __nv_bfloat16* q_raw,
    const __nv_bfloat16* k_normed,
    const __nv_bfloat16* weights_raw,
    int weights_stride,
    uint8_t* q_fp8_out,
    float* weights_out,
    const SmqaLaneBatch* d_batch,
    int num_lanes, int max_rows, int cache_layer_idx,
    cudaStream_t stream,
    int dsa_n_heads = 4);

// Round 10 P1-C: CUDA-Graph-Safe Flattened-Queue Shared-Prefix DSA Plan (4.0 KiB, 0 re-captures!)
struct DsaSharedSpan {
    const uint32_t* page_table; // authoritative page table for physical pages in [tile_begin, tile_end)
    const uint8_t*  idx_cache;  // base idx_cache pointer (pool.idx_base)
    int32_t tile_begin;         // inclusive 32-key tile index
    int32_t tile_end;           // exclusive 32-key tile index
    int32_t tile_prefix_end;    // cumulative sum of (tile_end - tile_begin) including this span
    int32_t n_q;                // 1..4 active query rows packed into s_Q[16][128]
    int32_t q_row[4];           // global row index (0..31) in q_fp8 / weights / scores
    int32_t q_lim[4];           // inclusive max valid key j (= start_pos + t) or -1
};

struct DsaSharedPlan {
    static constexpr int MAX_SPANS = 64;
    int32_t use_shared;         // 1 = flattened shared-prefix queue; 0 = exact legacy per-lane wide path
    int32_t num_spans;          // 0 .. MAX_SPANS
    int32_t total_tiles;        // sum of (tile_end - tile_begin) across all spans
    int32_t _pad;
    DsaSharedSpan spans[MAX_SPANS];
};

static_assert(sizeof(DsaSharedPlan8) <= sizeof(DsaSharedPlan),
              "DsaSharedPlan8 must fit in the existing plan allocation");
static_assert(alignof(DsaSharedPlan8) <= alignof(DsaSharedPlan),
              "DsaSharedPlan8 must fit the existing plan alignment");

void launch_dsa_lane_split_build(
    const SmqaLaneBatch* d_batch,
    DsaLaneSplitPlan* d_plan,
    int rank,
    int topk,
    int min_l,
    int host_ok,
    cudaStream_t stream);

void launch_dsa_indexer_score_topk_lanes_dev(
    const uint8_t* q_fp8,
    const float* weights,
    const SmqaLaneBatch* d_batch,
    int num_lanes, int max_rows, int cache_layer_idx,
    bool long_ctx,
    float* score_scratch,
    int32_t* topk_indices,
    int topk,
    cudaStream_t stream,
    int total_rows = 0,
    const DsaSharedPlan* d_shared_plan = nullptr,
    int dsa_n_heads = 4,
    const DsaSharedPlan8* d_shared_plan8 = nullptr,
    DsaLaneSplitPlan* d_lane_split = nullptr,
    int lane_split_rank = -1);

void launch_sparse_mqa_write_fp8_kv_strided_lanes_dev(
    const __nv_bfloat16* kv_buf,
    int row_stride,
    int kv_col_offset,
    const SmqaLaneBatch* d_batch,
    int num_lanes, int max_rows, int cache_layer_idx,
    cudaStream_t stream);

void launch_sparse_mqa_fp8_attn_lanes_dev(
    const __nv_bfloat16* qkv,
    const SmqaLaneBatch* d_batch,
    int num_lanes, int max_rows, int cache_layer_idx,
    const int32_t* topk_indices,
    __nv_bfloat16* out,
    int topk,
    cudaStream_t stream,
    bool long_ctx = false,
    int total_rows = 0,
    int n_heads = 16);

// ============================================================================
// 5. Latent Shortcut MoE (512 Experts, Top-10, MXFP4) (src/kernels/moe_kernels.cu)
// ============================================================================

// Exact sigmoid + score-space bias + top-10 renormalization * routed_scale (3.16)
void warmup_moe_prefill_workspace(int max_batch_tokens = 4096);

void launch_sigmoid_bias_topk(
    const float* logits,       // [T, 512] FP32
    const float* router_bias,  // [512] FP32
    int32_t* topk_ids,         // [T, 10]
    float* topk_weights,       // [T, 10]
    int T, int num_experts, int top_k, float routed_scale,
    cudaStream_t stream,
    bool bias_in_logit_space = false);

// Fused MXFP4 Latent Routed Experts:
//   x_latent [T, 768] -> w1 [E, 4096, 768] (MXFP4) -> clamped_relu2(16.0) -> w2 [E, 768, 4096] (MXFP4)
//   -> weighted sum over top_k=10 -> out_latent [T, 768]
// Dispatches:
//   - T <= 8 : native Blackwell cvt.rn.f16x2.e2m1x2 warp-specialized GEMV
//   - T > 8  : token-sorted grouped MXFP4 -> cuBLAS Tensor Core GEMM (reads each active expert ONCE!)
// Engine/stream-owned workspace for opt-in deterministic MoE W2 reduction.
// Allocate once BEFORE CUDA graph capture and free only AFTER all capturing graphs
// are destroyed and using streams are synchronized. Never resized during dispatch.
struct MoeDeterministicWorkspace {
    float*   d_det_split_f32   = nullptr;
    int32_t* d_slot_to_pos     = nullptr; // [512] allocated only when deterministic mode is enabled
    void*    dedup_buf         = nullptr; // Engine/stream-owned GpuSmallDedupBuf (T=1, T=2..32)
    void*    prefill_cbuf      = nullptr; // Engine/stream-owned GpuPrefillCohortBuf (T>32 v4)
    void*    prefill_pbuf      = nullptr; // Engine/stream-owned GpuPrefillBucketBuf (T>32 bucket)
    size_t   cap_floats        = 0;
    size_t   allocated_bytes   = 0;
    int      max_tokens        = 0;       // Max T supported across all paths without resize
    int      cap_prefill_slots = 0;       // Max T*10 preallocated for grouped prefill
    int      cap_prefill_tiles = 0;       // Max tiles preallocated for grouped prefill
    int      cap_cohorts       = 0;       // Max cohorts preallocated for v4 prefill
    int      device_id         = -1;
    bool     enabled           = false;
};

// Pure checked capacity calculation (host-testable, overflow-safe).
bool moe_deterministic_required_floats(
    int max_T_small, int max_T_rowmajor, int top_k, int latent_dim, int max_split_k,
    size_t* out_floats);

// Allocate engine/stream-owned deterministic workspace (split + dedup + prefill) before CUDA graph capture.
bool alloc_moe_deterministic_workspace(
    MoeDeterministicWorkspace& ws,
    int max_T_small, int max_T_rowmajor, int max_T_prefill,
    int top_k, int latent_dim, int max_split_k);

void free_moe_deterministic_workspace(MoeDeterministicWorkspace& ws);

void launch_moe_mxfp4_latent(
    const __nv_bfloat16* x_latent,   // [T, 768]
    const int32_t* topk_ids,         // [T, 10]
    const float* topk_weights,       // [T, 10]
    const MoeRoutedWeights& experts,
    __nv_bfloat16* inter_scratch,    // [T * 10, 4096] BF16
    float* out_accum_f32,            // [T, 768] FP32
    __nv_bfloat16* out_latent,       // [T, 768] BF16
    int T,
    float clamp_scale,
    cudaStream_t stream,
    __nv_bfloat16* w_dequant_scratch = nullptr, // >= 16 MiB (128 MiB enables 16-expert batch dequant!)
    size_t w_dequant_bytes           = 0,
    __nv_bfloat16* x_grouped_scratch = nullptr, // [T * 10, 768]
    __nv_bfloat16* o_grouped_scratch = nullptr, // [T * 10, 768]
    int32_t* gather_idx_scratch      = nullptr, // [T * 10]
    float* gather_wt_scratch         = nullptr, // [T * 10]
    bool skip_f32_to_bf16            = false,
    bool* out_deferred_og10          = nullptr,
    const MoeDeterministicWorkspace* det_ws = nullptr
);

// Round 2 Bet 1A: Exhaustive 256x256 GPU parity check for FP4x2->BF16x2 LUT + HMUL2.BF16_V2
int launch_test_fp4_bf16_lut_parity(cudaStream_t stream);

// Round 2 Bet 1B: Mandatory Single-Warp QMMA.SF.16832 (E4M3 x E2M1) Impulse Test
int launch_test_qmma_mxf8f4_impulse(cudaStream_t stream);

// Round 10 P0-A: Repack one expert's row-major W2 [768, 2048] + scale [768, 128] into [128, 3] W2StripeK32
void repack_w2_to_kmajor_host(
    const uint8_t* w2_src,
    const uint8_t* s2_src,
    W2StripeK32* dst,
    int hidden_dim,
    int latent_dim);

// Round 10 P0-A: Exhaustive single-warp ldmatrix.m16n16.x2.trans.b8 W2StripeK32 impulse test (BF16 + QMMA!)
int launch_test_w2_kmajor_impulse(cudaStream_t stream);

// Round 4 Step 0: Optional GPU-side counter hook accumulating num_uniq across small-batch decode MoE layers
void set_moe_small_uniq_counter(int32_t* d_counter);

// Round 2: W2 lean128 paired-output + live-row queue + ca.L2::128B override (-1=env/default on, 0=legacy, 1=on)
void set_moe_w2_lean128_override(int mode);
// Round 2: Track B QMMA W2 contiguous n_live==128 fast path override (-1=env/default on, 0=legacy, 1=on)
void set_moe_w2_qmma_ctg_override(int mode);
// Round 2: Optional 6-element uint64 GPU telemetry [nu, t4, cnt_le4, slots, nrows, calls]
void set_moe_decode_stats_ptr(unsigned long long* d_stats6);
// Round 2: Bitwise per-split parity test for W2 lean128 (returns mismatch count; 0 = exact)
int launch_test_w2_lean128_parity(cudaStream_t stream);
// Round 3: Packed UE8M0 scale + bounded W1 grid-stride overrides (-1=env/default, 0=off, 1=on)
void set_moe_w1_sc2_override(int mode);
void set_moe_w1_grid_y_override(int grid_y); // <=0 = full (total_slots), >0 = min(grid_y, total_slots)
void set_moe_w2_sc4_override(int mode);
// Round 3: Bitwise parity tests for W2 sc4, W1 sc2+bounded, and GDP 512T 2-V-tile scan
int launch_test_r3_w2_sc4_parity(cudaStream_t stream);
int launch_test_r3_w1_sc2_parity(cudaStream_t stream);
int launch_test_r3_gdp_scan2vt_parity(cudaStream_t stream);
// Round 4: Overrides, sidecar builders, sparse dense W2, and Suite 65 parity tests
void set_moe_w1_pair_pref_override(int mode); // -1=env/default(1=pair+pref), 0=base, 1=pair+pref, 2=pref, 3=pair
void set_pca_swz_xgrp_override(int mode);     // -1=env/default(1=swz+xgrp), 0=base, 1=swz+xgrp, 2=swz_only
void set_mx8_sb_override(int mode);           // -1=env/default(1=on), 0=off, 1=on
void set_dense_w2_sp_override(int mode);      // -1=env/default(1=on), 0=off, 1=on
void set_gdp_wy_scan_regs_override(int mode); // -1=env/default(1=regS), 0=base, 1=regS
size_t mx8_sb3072_tiles_bytes(int N);
size_t mx8_sb3072_meta_bytes(int N);
void launch_build_mx8_sb3072(const LinearWeight& W, void* d_tiles, uint8_t* d_meta, cudaStream_t stream);
void launch_build_mx8_kmajor_w2(const LinearWeight& W, uint8_t* d_w_kmaj, uint8_t* d_s_kmaj, cudaStream_t stream);
void launch_sparse_dense_w2_mxfp8(
    const __nv_bfloat16* X, const LinearWeight& W, __nv_bfloat16* Y,
    int M, uint32_t* d_mask, float* d_part, cudaStream_t stream);
int launch_test_r4_w1_pair_pref_parity(cudaStream_t stream);
int launch_test_r4_pca_swz_xgrp_parity(cudaStream_t stream);
int launch_test_r4_mx8_sb_parity(cudaStream_t stream);
int launch_test_r4_dense_w2_sp_parity(cudaStream_t stream);
int launch_test_r4_gdp_scan_regs_parity(cudaStream_t stream);
// Round 5: W2 SMEM-staged inter_in, lossless 12-bit BF16 SoA (+ fused gate+down), deferred wide write
void set_moe_w2_sx_override(int mode);   // -1=env/default(1=on), 0=off, 1=on
void set_bf16_p12_override(int mode);    // -1=env/default(2=dual), 0=raw, 1=p12_sep, 2=p12_dual
size_t bf16_p12_tiles_bytes(int N, int K);
size_t bf16_p12_meta_bytes(int N);
void launch_build_bf16_p12(
    const __nv_bfloat16* W_bf16, void* d_tiles, uint8_t* d_meta, int N, int K, cudaStream_t stream);
bool launch_linear_bf16_p12_f32_out(
    const __nv_bfloat16* X, const void* W_tiles, const uint8_t* W_meta,
    const __nv_bfloat16* W_raw_fb, float* Y_f32, int M, int N, int K, cudaStream_t stream);
bool launch_linear_bf16_p12_dual(
    const __nv_bfloat16* X,
    const void* Wg_tiles, const uint8_t* Wg_meta, const __nv_bfloat16* Wg_raw_fb, float* Yg_f32, int Ng,
    const void* Wd_tiles, const uint8_t* Wd_meta, const __nv_bfloat16* Wd_raw_fb, __nv_bfloat16* Yd_bf16, int Nd,
    int M, int K, cudaStream_t stream);
int launch_test_r5_w2_sx_parity(cudaStream_t stream);
int launch_test_r5_bf16_p12_parity(cudaStream_t stream);
int launch_test_r5_wide_defer_parity(cudaStream_t stream);
int launch_test_r5_mx8_sb_slice_parity(cudaStream_t stream);

// Round 6 Nano Optimizations: Stage B lane-native no-s_W + fused ReLU2, W1 2np, QMMA indirect A, GDP cp.async pipe
void set_mx8_sb_ln_override(int mode);     // -1=env/default(1=lane-native no-s_W), 0=legacy R4 SbTileK128
void set_mx8_sb_m24_tc_override(int mode); // -1=default(1=TC for M=2..4 BF16), 0=scalar
void set_lm_m5_tc_override(int mode);      // -1=default(1=TC for M=5 F32), 0=scalar
void set_bf16_p12_up_override(int mode);   // -1=default(1=p12 on 3072x768), 0=raw BF16 on routed_up_proj
bool launch_linear_mx8_sb_relu2(
    const __nv_bfloat16* X, const LinearWeight& W, __nv_bfloat16* Y,
    int M, float clamp_scale, cudaStream_t stream);
void set_moe_w1_npw_override(int npw);     // -1=env/default(2=2 neurons/warp), 1=legacy 1n
void set_moe_w1_ind_a_override(int mode);  // -1=env/default(1=indirect A gather), 0=explicit gather kernel
void set_mx8_sb_sc4_override(int mode);    // -1=env/default(1=s_sc[32][96]+sc4+!any_fb), 0=legacy n_fb loop
void set_moe_w2_qmma_bn_override(int bn);  // 0=env/default(128 on sm<=96), 64, 128
void set_moe_w1_2x4_override(int mode);    // -1=env/default(1=2x4_int on BM=96), 0=legacy 1x8
void set_dsa_dense_fast_override(int mode);// -1=default, 0=compact+certify, 1=dense+3-pass reg radix
// Round 9 hot-reloadable overrides & parity tests:
void set_moe_pf_pingpong_override(int mode);      // 0=serial (default), 1=two-stream ping-pong
void set_moe_pf_cohort_rows_override(int rows);   // 0=auto/arg, >0=override cohort rows
void set_moe_pf_fast_glue_override(int mode);     // -1=default(1=par bucket + vec8 combine), 0=legacy
void set_moe_pf_r10_fast_override(int mode);      // -1=default(1=R10 trans_sc + W2 fast128 + gy48), 0=R9
void set_dsa_target_surv_override(int surv);      // 0=default(5120), >0=override (e.g. 3584)
void set_dsa_r9_fast_override(int mode);          // -1=default(1=512t dense radix + 512t certify_reg), 0=legacy
void set_gdp_inv3_override(int mode);             // -1=default(1=3-col interleaved inv), 0=legacy 1-col
void set_gdp_trim_tri_override(int mode);         // -1=default(1=skip upper-tri zeros in wy_prep), 0=full 6xks
void set_mx8_sb_exc4_override(int mode);          // 0=legacy s_exc (default), 1=lane-packed s_exc4+sc4_t
int launch_test_r6_mx8_sb_ln_parity(cudaStream_t stream);
int launch_test_r8_w1_2np_parity(cudaStream_t stream);
int launch_test_r8_w1_2x4_parity(cudaStream_t stream);
int launch_test_r8_dsa_dense_parity(cudaStream_t stream);
int launch_test_r8_wide_mx8_parity(cudaStream_t stream);
int launch_test_r9_moe_glue_parity(cudaStream_t stream);
int launch_test_r9_w2_det_oracle(cudaStream_t stream);
int launch_test_r10_moe_pf_fast_parity(cudaStream_t stream);
int launch_test_r9_dsa_radix_parity(cudaStream_t stream);
int launch_test_r9_gdp_inv3_parity(cudaStream_t stream);
int launch_test_r10_gdp_trim_tri_parity(cudaStream_t stream);
int launch_test_r9_sb_exc4_parity(cudaStream_t stream);
int launch_test_r6_w1_2np_parity(cudaStream_t stream);
int launch_test_r6_qmma_ind_a_parity(cudaStream_t stream);
int launch_test_r6_gdp_scan_pipe_parity(cudaStream_t stream);
int launch_test_r7_mx8_sb_254_parity(cudaStream_t stream);
int launch_test_r7_w2_bn128_parity(cudaStream_t stream);

// Round 7 Wave 2 Policy A: control persisting L2 pinning during mixed serving (prefill + active decode)
void set_moe_prefill_allow_persist_l2(bool allow);

// Model-profile default override for native Blackwell QMMA.SF.16832 MoE prefill (env NC_MOE_PREFILL_QMMA still overrides)
void set_moe_prefill_qmma_default(bool enable);

// Strictly lossless Track A BF16 MoE persisting-L2 cohort rows default (0 = uncohorted, e.g. 3584 on Flash TP=4)
void set_moe_prefill_track_a_cohort_default(int rows);

// Round 4 Bet 2 + Round 7 Bet C explicit prefill benchmark/parity dispatcher:
//   qmma_mode    : false = Track A BF16 TC v2, true = Track B QMMA.SF.16832
//   pair_epi     : true = 2-barrier paired-warp QMMA W1 epilogue (Track B only)
//   compact_tile : true = compact GPU MoeCohortTile schedule (eliminates dead CTAs)
//   cohort_rows  : 0 = global inter_scratch (P0); >0 = fixed-budget row cohorts H (P1/P2)
//   persist_l2   : true = pin cohort inter_scratch via cudaAccessPropertyPersisting (P2)
//   w2_bn_override: 0 = auto (64 on GB10, 128 on RTX), 64 = BN=64 (128T), 128 = BN=128 (256T)
void launch_moe_mxfp4_prefill_v4_explicit(
    const __nv_bfloat16* x_latent,
    const int32_t* topk_ids,
    const float* topk_weights,
    const MoeRoutedWeights& experts,
    __nv_bfloat16* inter_scratch,
    __nv_bfloat16* out_latent,
    __nv_bfloat16* x_grouped_scratch,
    __nv_bfloat16* o_grouped_scratch,
    int32_t* gather_idx_scratch,
    float* gather_wt_scratch,
    int T,
    float clamp_scale,
    bool qmma_mode,
    bool pair_epi,
    bool compact_tile,
    int cohort_rows,
    bool persist_l2,
    cudaStream_t stream,
    int w2_bn_override = 0);

// ============================================================================
// 6. Fast Draft PCA LM Head + MTP Concat + Sampler (src/kernels/lm_head_mtp.cu)
// ============================================================================

// Concat [RMSNorm(embed, norm_e), RMSNorm(hidden, norm_h)] -> [T, 6144]
void launch_mtp_concat_norms(
    const __nv_bfloat16* embeds, // [T, 3072]
    const __nv_bfloat16* hidden, // [T, 3072]
    const __nv_bfloat16* norm_e, // [3072]
    const __nv_bfloat16* norm_h, // [3072]
    __nv_bfloat16* out_concat,   // [T, 6144]
    int T, int D, float eps,
    cudaStream_t stream);

// Two-stage PCA Draft LM Head (cuts MTP draft LM head traffic from 1.61 GB -> 0.023 GB per step!)
// Stage 1: h[3072] -> h_r[rank] = h @ V_r^T -> approx_scores[V] = U_r_fp8 @ h_r -> top-K_short vocab IDs
// Stage 2: exact dot product on ONLY those K_short rows of full lm_head ->
//   - greedy: argmax draft token
//   - stochastic: sample from exact top-K_short filtered softmax + scatter probs into optional draft_full_probs [V]!
void launch_pca_draft_lm_head(
    const __nv_bfloat16* h,         // [1, 3072]
    const PcaDraftHead& pca,
    const LinearWeight& lm_head,    // [262144, 3072] (BF16 or MXFP8)
    float* h_proj_scratch,          // [rank]
    float* approx_scores_scratch,   // [vocab_size]
    int32_t* shortlist_ids_scratch, // [K_short]
    float* shortlist_logits_scratch,// [K_short]
    int32_t* out_draft_token,       // [1] on device
    int K_short,
    cudaStream_t stream,
    float temperature = 0.0f,
    float min_p = 0.0f,
    bool greedy = true,
    uint64_t rng_seed = 0,
    float* out_draft_full_probs = nullptr, // nullable [vocab_size] for exact speculative rejection sampling
    bool deterministic = false
);

// Exact lossless speculative rejection step on GPU:
// Given target logits [V], draft token d, and draft probabilities p_draft[V]:
//   - computes exact target distribution p_target[V] (with temperature + min_p)
//   - accepts d with probability min(1, p_target(d) / p_draft(d))
//   - if rejected, samples exact replacement token from norm(max(0, p_target - p_draft))!
void launch_spec_verify_token(
    const float* target_logits_f32, // [vocab_size]
    const float* draft_probs_f32,   // [vocab_size]
    int32_t draft_token,
    int vocab_size,
    float temperature,
    float min_p,
    uint64_t rng_seed,
    int32_t* out_accepted,          // [1]: 1 if draft accepted, 0 if rejected
    int32_t* out_token_id,          // [1]: draft_token if accepted, else exact residual sample
    cudaStream_t stream);

// Zero-sync device-pointer overload: reads draft token directly from GPU memory!
void launch_spec_verify_token_dev(
    const float* target_logits_f32,
    const float* draft_probs_f32,
    const int32_t* d_draft_token,   // [1] on device
    int vocab_size,
    float temperature,
    float min_p,
    uint64_t rng_seed,
    int32_t* out_accepted,
    int32_t* out_token_id,
    cudaStream_t stream);

// Zero-sync GPU helpers for multi-step MTP drafting & ragged verify packing (< 1 us!)
void launch_gather_draft_tokens(
    const int32_t* d_verify_window, // [max_win_slots]
    const int32_t* d_slot_offsets,  // [B_d]: index into d_verify_window
    int32_t* d_tokens_out,          // [B_d]
    int B_d,
    cudaStream_t stream);

void launch_pack_verify_tokens(
    const int32_t* d_verify_window, // [max_win_slots]
    const int32_t* d_pack_map,      // [total_rows]: index into d_verify_window
    int32_t* d_tokens_out,          // [total_rows]
    int total_rows,
    cudaStream_t stream);

// Exact full-vocab GPU sampler (greedy OR temperature + min_p + top_p)
void launch_sample_token(
    const float* logits_f32, // [vocab_size]
    int vocab_size,
    float temperature,
    float top_p,
    float min_p,
    bool greedy,
    uint64_t rng_seed,
    int32_t* out_token_id,   // [1] on device
    float* out_token_prob,   // [1] on device (for speculative rejection sampling)
    cudaStream_t stream,
    float* out_full_probs = nullptr); // optional [vocab_size] normalized draft probs for lossless spec verify!

// ============================================================================
// 7. P0.1 & P0.2: Sparse Draft Arena + Fused Multi-Lane PCA-64 Shortlist
//    + 3-Kernel Parallel Sampler & Exact k=1..6 Block Verification
// ============================================================================
static constexpr int SPARSE_DRAFT_MAX_K     = 4096;
static constexpr int SPARSE_BITSET_U32      = (262144 + 31) / 32; // 8192 uint32 = 32 KiB
static constexpr int PARALLEL_VERIFY_TILES  = 64;

struct SparseDraftArena {
    int32_t* ids       = nullptr; // [max_proposals * SPARSE_DRAFT_MAX_K]
    double*  probs     = nullptr; // [max_proposals * SPARSE_DRAFT_MAX_K] (FP64 exact!)
    int32_t* counts    = nullptr; // [max_proposals]
    double*  sampled_q = nullptr; // [max_proposals] q(x_d) for O(1) proposal lookup
    uint32_t* bitsets  = nullptr; // [max_proposals * SPARSE_BITSET_U32]
    int max_proposals  = 0;
};

struct ParallelVerifyScratch {
    float*   tile_max      = nullptr; // [max_rows * 64]
    int32_t* tile_argmax   = nullptr; // [max_rows * 64]
    double*  tile_z_in     = nullptr; // [max_rows * 64]
    double*  tile_z_out    = nullptr; // [max_rows * 64]
    double*  tile_best_key = nullptr; // [max_rows * 64]
    int32_t* tile_best_id  = nullptr; // [max_rows * 64]
    int max_rows           = 0;
};

struct ParallelVerifyLaneDesc {
    int32_t  row0;
    int32_t  k;           // 0..6 drafted tokens (lane owns rows row0 .. row0 + k)
    int32_t  prop_mode;   // 0=greedy/standalone, 1=Dirac copy (q=delta_c), 2=Sparse proposal (or hybrid if k_sparse < k)
    int32_t  prop_base;   // base proposal slot in SparseDraftArena (prop_base + 0..k_sparse-1)
    int32_t  win_base;    // base index in d_verify_window (draft tokens at win_base + 1..k)
    float    temperature;
    float    min_p;
    int32_t  greedy;
    uint64_t rng_key;
    uint64_t rng_step;
    int32_t  k_sparse = -1; // Round 5 Bet 2: prefix depth using SparseDraftArena (<0 => prop_mode==2 ? k : 0; 2 for MTP-anchored copy!)
};

struct ParallelVerifyRowDesc {
    int32_t  lane_idx;
    int32_t  row_pos;       // 0..k
    int32_t  prop_slot;     // proposal slot if prop_mode==2 && row_pos<k, else -1
    int32_t  prop_mode;     // 0=standalone/bonus/greedy, 1=Dirac copy, 2=Sparse
    int32_t  draft_win_idx; // index into d_verify_window for draft token (when row_pos < k)
    float    temperature;
    float    min_p;
    int32_t  greedy;
    uint64_t rng_key;
    uint64_t rng_step;
};

struct DraftLaneDesc {
    int32_t  prop_slot;      // proposal slot in SparseDraftArena (if stochastic)
    int32_t  out_win_idx;    // index in d_verify_window to write sampled draft token
    int32_t  logical_lane;   // lane index for Philox counter
    int32_t  draft_depth;    // 0..5 for Philox counter
    float    temperature;
    float    min_p;
    int32_t  greedy;
    uint64_t rng_key;
    uint64_t rng_step;
};

struct DraftRowStats {
    float   p_max;
    float   top12_gap;
    float   entropy;
    float   log_q_sampled;
    int32_t support_cnt;
};

// P0.2: Fused Multi-Lane PCA-64/128 Shortlist (K_short=2048 or 4096) + Coalesced Exact MXFP8 Gathered Rerank
//       -> Emits sparse positive (id, q) + 32 KiB bitset + sampled draft token + optional DraftRowStats directly on GPU!
void launch_pca_draft_batched(
    const __nv_bfloat16* h_batch,         // [B_d, dim]
    int B_d,                              // 1..4
    const PcaDraftHead& pca,
    const LinearWeight& lm_head,          // exact target lm_head (MXFP8 or BF16)
    const DraftLaneDesc* d_draft_descs,   // [B_d] on device
    int K_short,                          // 2048 or 4096
    float* d_pca_h_proj,                  // [B_d * 128]
    int32_t* d_pca_short_ids,             // [B_d * K_short]
    float* d_pca_short_logits,            // [B_d * K_short]
    SparseDraftArena& arena,
    int32_t* d_verify_window,
    cudaStream_t stream,
    DraftRowStats* out_stats = nullptr,
    bool deterministic = false);

// Fast parallel multi-block full-vocab logits -> SparseDraftArena + sampled draft token (when using lm_head_draft)
void launch_dense_logits_to_sparse_draft(
    const float* logits_f32,              // [B_d, V]
    int B_d, int vocab_size,
    const DraftLaneDesc* d_draft_descs,   // [B_d] on device
    ParallelVerifyScratch& pv_scratch,    // reuses tile_max / tile_argmax
    SparseDraftArena& arena,
    int32_t* d_verify_window,
    cudaStream_t stream,
    bool deterministic = false);

struct PvOracleStats {
    float w1;          // exact s_w[1] (-1 if unattempted)
    float w2;          // exact s_w[2] (-1 if unattempted)
    float w3;          // exact s_w[3] (-1 if unattempted)
    float d0;          // root residual mass D_0 = Din[0] + Dout[0] (-1 if non-sparse)
    float d0_out;      // outside root residual mass Dout[0]
    float g_top2;      // exact Rao-Blackwellized E[rescue] for top-2 sibling s(a)
    float g_oracle_in; // max_{x in S} [p_0(x) - q_0(x)]_+
    float g_cond_s;    // realized (1 - w_1(a)) * [p_0(s(a)) - q_0(s(a))]_+ / D_0
};

// P0.1: 3-Kernel Static-Topology Parallel Sampler & Exact k=1..6 Block Verifier!
// Outputs per-lane `out_accepted[b]` (tau in 0..k), `out_next_tok[b]`, and optional Rao-Blackwellized `out_sw[b*sw_stride + 0..sw_stride-1]`.
void launch_parallel_block_verify(
    const float* logits_f32,                  // [R, vocab_size]
    int R, int B, int vocab_size,
    const ParallelVerifyRowDesc* d_row_descs, // [R] on device
    const ParallelVerifyLaneDesc* d_lane_descs,// [B] on device
    const SparseDraftArena& arena,
    const int32_t* d_verify_window,
    ParallelVerifyScratch& pv_scratch,
    int32_t* out_accepted,                    // [B]
    int32_t* out_next_tok,                    // [B]
    bool use_block_verify,                    // true = exact Sun et al. 2025 Block Verification; false = token-by-token
    cudaStream_t stream,
    float* out_sw = nullptr,                  // optional [B * sw_stride] exact s_w[1..sw_stride] (-1.0f if unattempted)
    PvOracleStats* out_oracle = nullptr,      // optional [B] Round 4 Step 0 counterfactual oracle stats
    int sw_stride = 3,
    float* out_sw_rb = nullptr);              // optional [B * sw_stride] exact Rao-Blackwellized E[w_{j+1}]=w_j-D_j (-1.0f if unavailable)

// Standalone fast parallel single-row sampler (for prefill first token & k=0 decode, replaces 1-SM sample_token)
void launch_parallel_sample_one(
    const float* logits_f32,
    int vocab_size,
    float temperature,
    float min_p,
    bool greedy,
    uint64_t rng_key,
    uint64_t rng_step,
    ParallelVerifyScratch& pv_scratch,
    int32_t* out_token_id,
    cudaStream_t stream);

// Fast greedy scatter/verify companions for distributed sharded RDMA argmax (zero 3 MiB logit gather!)
void launch_scatter_greedy_draft_tokens(
    const int32_t* d_argmax,
    int B_d,
    const DraftLaneDesc* d_draft_descs,
    int32_t* d_verify_window,
    cudaStream_t stream);

void launch_greedy_verify_from_argmax(
    const int32_t* d_argmax,
    int B,
    const ParallelVerifyLaneDesc* d_lane_descs,
    const int32_t* d_verify_window,
    int32_t* out_accepted,
    int32_t* out_next_tok,
    float* out_sw,
    PvOracleStats* out_oracle,
    cudaStream_t stream,
    int sw_stride = 3);

// --- P4: Distributed T > 0 Sharded Stochastic Sampling & Block-Verify Kernels ---
struct RdmaSparsePair;
struct RdmaVerifySummary;

void launch_dist_draft_local_compact(
    const float* logits_local_f32,
    int B_d, int cols_local, int global_col_offset, int max_local_k,
    const DraftLaneDesc* d_draft_descs,
    const float* tile_max,
    RdmaSparsePair* out_local_pairs,
    int32_t* out_local_cnts,
    int32_t* out_row_prop_slots,
    cudaStream_t stream,
    bool deterministic = false);

void launch_dist_draft_finalize(
    const DraftLaneDesc* d_draft_descs,
    int B_d,
    const float* tile_max,
    const int32_t* tile_argmax,
    SparseDraftArena& arena,
    int32_t* d_verify_window,
    cudaStream_t stream);

// Round 3 P1: TP=4 Sharded PCA-256 Local Shortlist + Exact MXFP8 Rerank + Pair Pack + Single-Hop Global Finalize!
void launch_pca_draft_dist_local(
    const __nv_bfloat16* h_batch,
    int B_d,
    const PcaDraftHead& pca,
    const LinearWeight& lm_head_local,
    const DraftLaneDesc* d_draft_descs,
    int K_local,
    float* d_pca_h_proj,
    int32_t* d_pca_short_ids,
    float* d_pca_short_logits,
    RdmaSparsePair* out_local_pairs,
    int32_t* out_local_cnts,
    int32_t* out_row_prop_slots,
    cudaStream_t stream);

void launch_dist_pca_draft_finalize(
    const DraftLaneDesc* d_draft_descs,
    int B_d,
    SparseDraftArena& arena,
    int32_t* d_verify_window,
    cudaStream_t stream,
    DraftRowStats* out_stats = nullptr);

void launch_dist_pv_k2_local(
    const float* logits_local_f32,
    int R, int cols_local, int global_col_offset, int max_pairs_cap,
    const ParallelVerifyRowDesc* d_row_descs,
    const SparseDraftArena& arena,
    const int32_t* d_verify_window,
    ParallelVerifyScratch& pv_scratch,
    RdmaVerifySummary* out_summaries,
    RdmaSparsePair* out_pairs,
    int32_t* out_pair_cnt,
    int32_t* out_single_owner,
    cudaStream_t stream);

void launch_dist_pv_k3_verify(
    int B, int world,
    const ParallelVerifyLaneDesc* d_lane_descs,
    const SparseDraftArena& arena,
    const int32_t* d_verify_window,
    const ParallelVerifyScratch& pv_scratch,
    const float* dist_single_lgt,
    const float* dist_target_lgt,
    int32_t* out_accepted,
    int32_t* out_next_tok,
    bool use_block_verify,
    cudaStream_t stream,
    float* out_sw = nullptr,
    PvOracleStats* out_oracle = nullptr,
    int sw_stride = 3);

} // namespace nc
