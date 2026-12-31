#include "nc_kernels.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <cuda_bf16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cfloat>
#include <type_traits>
#include <vector>

namespace nc {

namespace {

// Native Blackwell (SM120/SM121) 1-instruction FP4x2 -> float2 hardware decode (`cvt.rn.f16x2.e2m1x2`)
__device__ __forceinline__ float2 decode_fp4x2_hw(uint8_t byte) {
    __half2_raw h2r = __nv_cvt_fp4x2_to_halfraw2(byte, __NV_E2M1);
    return __half22float2(*reinterpret_cast<__half2*>(&h2r));
}

__device__ __forceinline__ uint32_t decode_fp4x2_to_bf162_u32(uint8_t byte, float sc) {
    float2 wf = decode_fp4x2_hw(byte);
    __nv_bfloat162 b2 = __floats2bfloat162_rn(wf.x * sc, wf.y * sc);
    return *reinterpret_cast<uint32_t*>(&b2);
}

// L2 cache streaming hints: weights stream without thrashing L2; activations stay cached
__device__ __forceinline__ uint4 ld_cs_u4(const uint4* ptr) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint4 ld_ca_u4(const uint4* ptr) {
    uint4 v;
    asm volatile("ld.global.ca.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint8_t ld_cs_u8(const uint8_t* ptr) {
    uint32_t v;
    asm volatile("ld.global.cs.u8 %0, [%1];" : "=r"(v) : "l"(ptr));
    return static_cast<uint8_t>(v);
}

__device__ __forceinline__ uint32_t ld_cs_u32(const void* ptr) {
    uint32_t v;
    asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(v) : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint16_t ld_cs_u16(const void* ptr) {
    uint16_t v;
    asm volatile("ld.global.cs.u16 %0, [%1];" : "=h"(v) : "l"(ptr));
    return v;
}

template <int L2_BYTES = 128>
__device__ __forceinline__ void cp_async_cg_16_l2(void* smem_ptr, const void* gmem_ptr, bool pred) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    int src_size = pred ? 16 : 0;
    if constexpr (L2_BYTES == 256) {
        asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16, %2;\n"
                     :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_size));
    } else if constexpr (L2_BYTES == 128) {
        asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16, %2;\n"
                     :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_size));
    } else {
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                     :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_size));
    }
}

__device__ __forceinline__ void cp_async_cg_16(void* smem_ptr, const void* gmem_ptr, bool pred) {
    cp_async_cg_16_l2<128>(smem_ptr, gmem_ptr, pred);
}

__device__ __forceinline__ void cp_async_ca_4(void* smem_ptr, const void* gmem_ptr, bool pred) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    int src_size = pred ? 4 : 0;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n"
                 :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_size));
}

// Round 2 Bet 1A: Exact UE8M0 -> BF16x2 scale & 1-instruction HMUL2.BF16_V2 scaled FP4 decode!
__device__ __forceinline__ __nv_bfloat162 ue8m0_to_bf162(uint8_t e) {
    uint16_t b = (e == 0) ? 0x0040u : ((e == 255) ? 0x7FC0u : static_cast<uint16_t>(e) << 7);
    uint32_t p = static_cast<uint32_t>(b) | (static_cast<uint32_t>(b) << 16);
    return *reinterpret_cast<__nv_bfloat162*>(&p);
}

__device__ __forceinline__ uint32_t scale_bf162_u32(uint32_t unscaled_u32, __nv_bfloat162 sc2) {
    __nv_bfloat162 w2 = *reinterpret_cast<__nv_bfloat162*>(&unscaled_u32);
    __nv_bfloat162 r2 = __hmul2(w2, sc2);
    return *reinterpret_cast<uint32_t*>(&r2);
}

// Round 2 Bet 1B: Native Blackwell QMMA.SF.16832 (E4M3 x E2M1, UE8M0 block_scale::1X)
template <int BA, int TA, int BB, int TB>
__device__ __forceinline__ void mma_mxf8f4_m16n8k32(
    float (&d)[4], unsigned a0, unsigned a1, unsigned a2, unsigned a3,
    unsigned b0, unsigned b1, unsigned sfA, unsigned sfB)
{
    static_assert(0 <= BA && BA < 4 && 0 <= BB && BB < 4, "BA/BB out of range");
    static_assert(0 <= TA && TA < 2 && 0 <= TB && TB < 4, "TA/TB out of range");
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale."
        "scale_vec::1X.f32.e4m3.e2m1.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, "
        "%10, {%11,%12}, %13, {%14,%15};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "r"(sfA), "n"(BA), "n"(TA), "r"(sfB), "n"(BB), "n"(TB));
}

// Compute upward UE8M0 scale byte and inverse float scale (exact 2^-p) for E4M3 (max 448.0)
__device__ __forceinline__ void ue8m0_from_amax_e4m3(float amax, uint8_t& out_e, float& out_inv) {
    if (amax <= 0.0f) {
        out_e   = 127u;
        out_inv = 1.0f;
        return;
    }
    float sc = amax * (1.0f / 448.0f);
    uint32_t bits = (__float_as_uint(sc) + 0x007FFFFFu) & 0x7F800000u;
    int e = static_cast<int>(bits >> 23);
    if (e < 1) e = 1;
    if (e > 254) e = 254;
    out_e   = static_cast<uint8_t>(e);
    out_inv = __uint_as_float(static_cast<uint32_t>(254 - e) << 23);
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::);
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
}

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1)
{
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ float ue8m0_to_float(uint8_t e) {
    if (e == 0) return 0.0f;
    return __uint_as_float(static_cast<uint32_t>(e) << 23);
}

__device__ __forceinline__ float sigmoidf_fast(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

// ============================================================================
// Exact Mistral5 Sigmoid + Score-Space Load-Balancing Bias + Top-10 Router
// Matches `_sigmoid_bias_topk_kernel` in vllm/models/mistral/mistral_large5/nvidia/moe.py!
//   scores[e] = sigmoid(logits[e])
//   keys[e]   = scores[e] + router_bias[e]
//   select top-10 by keys (ties broken by lower expert id)
//   weights[k] = (scores[id_k] / sum(scores[id])) * routed_scale (3.16)
// ============================================================================
__global__ void sigmoid_bias_topk_kernel_cutlass(
    const float* __restrict__ logits,      // [T, 512]
    const float* __restrict__ router_bias, // [512]
    int32_t* __restrict__ topk_ids,        // [T, 10]
    float* __restrict__ topk_weights,      // [T, 10]
    int T, int num_experts, int top_k, float routed_scale,
    bool bias_in_logit_space)
{
    int t = blockIdx.x;
    if (t >= T) return;

    auto is_finite_f32 = [](float x) -> bool {
        return (__float_as_uint(x) & 0x7F800000u) != 0x7F800000u;
    };

    __shared__ float   s_scores[512];
    __shared__ float   s_keys[512];
    __shared__ uint8_t s_used[512];
    __shared__ int32_t s_ids[16];
    __shared__ float   s_wts[16];

    const int E_eff = (num_experts <= 512) ? num_experts : 512;
    const float* row = logits + static_cast<int64_t>(t) * num_experts;
    for (int e = threadIdx.x; e < E_eff; e += blockDim.x) {
        float lg = row[e];
        float rb = router_bias[e];
        float sc = sigmoidf_fast(lg);
        float kv = (bias_in_logit_space ? lg : sc) + rb;
        const bool ok = is_finite_f32(lg) && is_finite_f32(rb) && is_finite_f32(sc) && is_finite_f32(kv);
        s_scores[e] = ok ? sc : 0.0f;
        s_keys[e]   = ok ? kv : 0.0f;
        s_used[e]   = ok ? 0u : 1u; // Exclude nonfinite keys from selection
    }
    __syncthreads();

    // 1 block of 128 threads -> iterative max-reduction over <=512 experts for top_k=10 (ultra-fast in SMEM!)
    __shared__ float s_best_val[4];
    __shared__ int32_t s_best_idx[4];

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;

    for (int k = 0; k < top_k; ++k) {
        float best_v = -FLT_MAX;
        int32_t best_i = 0x7FFFFFFF;
        for (int e = threadIdx.x; e < E_eff; e += blockDim.x) {
            if (s_used[e] != 0u) continue;
            float kv = s_keys[e];
            if (best_i == 0x7FFFFFFF || kv > best_v || (kv == best_v && e < best_i)) {
                best_v = kv;
                best_i = e;
            }
        }
        // Warp-level argmax reduction (invalid sentinel 0x7FFFFFFF never beats a valid candidate)
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
            int32_t oi = __shfl_xor_sync(0xffffffffu, best_i, off);
            if (oi != 0x7FFFFFFF && (best_i == 0x7FFFFFFF || ov > best_v || (ov == best_v && oi < best_i))) {
                best_v = ov;
                best_i = oi;
            }
        }
        if (lane == 0) {
            s_best_val[warp] = best_v;
            s_best_idx[warp] = best_i;
        }
        __syncthreads();

        if (threadIdx.x == 0) {
            float bv = s_best_val[0];
            int32_t bi = s_best_idx[0];
            for (int w = 1; w < 4; ++w) {
                int32_t wi = s_best_idx[w];
                if (wi != 0x7FFFFFFF && (bi == 0x7FFFFFFF || s_best_val[w] > bv || (s_best_val[w] == bv && wi < bi))) {
                    bv = s_best_val[w];
                    bi = wi;
                }
            }
            if (bi >= 0 && bi < E_eff && s_used[bi] == 0u) {
                s_ids[k]   = bi;
                s_wts[k]   = s_scores[bi];
                s_used[bi] = 1u; // Permanently exclude chosen expert from subsequent passes
            } else {
                // Insufficient finite candidates: pad safely with -1 and zero weight (never duplicate or OOB index)
                s_ids[k] = -1;
                s_wts[k] = 0.0f;
            }
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        float sum_w = 0.0f;
        for (int k = 0; k < top_k; ++k) sum_w += s_wts[k];
        float inv_sum = (sum_w > 0.0f) ? (routed_scale / sum_w) : 0.0f;
        for (int k = 0; k < top_k; ++k) {
            topk_ids[t * top_k + k]     = s_ids[k];
            topk_weights[t * top_k + k] = s_wts[k] * inv_sum;
        }
    }
}

// ============================================================================
// Latent Shortcut MoE MXFP4 Kernels:
//   w1 : [E=512, N=4096, K=768]  -> packed MXFP4 [E, 4096, 384], scale [E, 4096, 24]
//   activation : clamped_relu2(16.0) = (16 * tanh(max(0, x) / 16))^2
//   w2 : [E=512, N=768,  K=4096] -> packed MXFP4 [E, 768, 2048], scale [E, 768, 128]
//
// Stage 1: Fused w1 MXFP4 GEMV + clamped_relu2(16.0)
//   K = 768 = 24 MXFP4 blocks!
//   Notice 24 <= 32! One warp computes ONE output row n in a SINGLE unrolled step!
//   Lanes 0..23 each load ONE uint4 (16 bytes = 32 FP4 weights) + 1 scale byte -> ZERO loop overhead!
// ============================================================================
__global__ void moe_mxfp4_w1_clamped_relu2_kernel_cutlass(
    const __nv_bfloat16* __restrict__ x_latent, // [T, 768]
    const int32_t* __restrict__ topk_ids,       // [T, 10]
    const uint8_t* __restrict__ w1_data,        // [E, 4096, 384]
    const uint8_t* __restrict__ w1_scale,       // [E, 4096, 24]
    __nv_bfloat16* __restrict__ inter_out,      // [T * 10, 4096]
    int T, int top_k, int num_experts, int hidden_dim, int latent_dim,
    float clamp_scale, float inv_clamp_scale,
    uint8_t* __restrict__ act_mask_u8 = nullptr) // optional [T * 10, hidden_dim / 8] (exclusive byte per CTA!)
{
    int slot = blockIdx.y; // 0 .. T*top_k - 1
    int t = slot / top_k;
    int expert_id = topk_ids[slot];
    if (expert_id < 0 || expert_id >= num_experts) return;

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n = blockIdx.x * (blockDim.x >> 5) + warp;

    // Cache x_latent[t, 0..latent_dim-1] into shared memory once per block (supports Nano 768 & Flash 1536!)
    __shared__ float s_x[1536];
    __shared__ uint8_t s_nz[8];
    const __nv_bfloat16* x_row = x_latent + static_cast<int64_t>(t) * latent_dim;
    for (int d = threadIdx.x; d < latent_dim; d += blockDim.x) {
        s_x[d] = __bfloat162float(x_row[d]);
    }
    __syncthreads();

    if (n < hidden_dim) {
        int num_blocks_k = latent_dim / 32; // 24 for Nano (768), 48 for Flash (1536)
        float acc = 0.0f;

        int64_t row_idx = static_cast<int64_t>(expert_id) * hidden_dim + n;
        const uint4* w_ptr = reinterpret_cast<const uint4*>(w1_data + row_idx * (latent_dim / 2));
        const uint8_t* s_ptr = w1_scale + row_idx * num_blocks_k;

        for (int bk = lane; bk < num_blocks_k; bk += 32) {
            uint4 wv = ld_cs_u4(w_ptr + bk); // 16 bytes = 32 FP4 weights (L2-streaming)!
            float sc = ue8m0_to_float(ld_cs_u8(s_ptr + bk));

            const uint8_t* wb = reinterpret_cast<const uint8_t*>(&wv);
            const float* xp = s_x + bk * 32;
            float blk_sum = 0.0f;
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                float2 wf = decode_fp4x2_hw(wb[j]);
                blk_sum = fmaf(wf.x, xp[j * 2], blk_sum);
                blk_sum = fmaf(wf.y, xp[j * 2 + 1], blk_sum);
            }
            acc = fmaf(blk_sum, sc, acc);
        }

        float sum = warp_reduce_sum(acc);
        if (lane == 0) {
            // Exact Mistral5 clamped_relu2: (scale * tanh(max(0, x) / scale))^2
            float clamped = clamp_scale * tanhf(sum * inv_clamp_scale);
            float r = fmaxf(0.0f, clamped);
            __nv_bfloat16 out_v = __float2bfloat16(r * r);
            inter_out[static_cast<int64_t>(slot) * hidden_dim + n] = out_v;
            if (act_mask_u8 != nullptr) {
                s_nz[warp] = ((__bfloat16_as_ushort(out_v) & 0x7FFFu) != 0u) ? 1u : 0u;
            }
        }
    }
    if (act_mask_u8 != nullptr) {
        __syncthreads();
        if (threadIdx.x == 0) {
            uint8_t b = 0u;
            #pragma unroll
            for (int w = 0; w < 8; ++w) b |= static_cast<uint8_t>(s_nz[w] << w);
            act_mask_u8[static_cast<int64_t>(slot) * (hidden_dim >> 3) + blockIdx.x] = b;
        }
    }
}

// Stage 2: Fused w2 MXFP4 GEMV + weighted top-10 accumulation directly into out_accum_f32 [T, 768]
// K = 4096 = 128 MXFP4 blocks -> 4 iterations per warp (32 lanes * 4 = 128 blocks)!
template <bool DETERMINISTIC = false>
__global__ void moe_mxfp4_w2_accum_kernel_cutlass(
    const __nv_bfloat16* __restrict__ inter_in, // [T * 10, 4096]
    const int32_t* __restrict__ topk_ids,       // [T, 10]
    const float* __restrict__ topk_weights,     // [T, 10]
    const uint8_t* __restrict__ w2_data,        // [E, 768, 2048]
    const uint8_t* __restrict__ w2_scale,       // [E, 768, 128]
    float* __restrict__ out_accum_f32,          // [T, 768] (zero-initialized)
    int T, int top_k, int hidden_dim, int latent_dim,
    int num_experts = 512,
    float* __restrict__ split_out_f32 = nullptr)
{
    int slot = blockIdx.y; // 0 .. T*top_k - 1
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n = blockIdx.x * (blockDim.x >> 5) + warp;
    if (n >= latent_dim) return;

    int expert_id = topk_ids[slot];
    if (expert_id < 0 || expert_id >= num_experts) {
        if constexpr (DETERMINISTIC) {
            if (lane == 0) split_out_f32[static_cast<int64_t>(slot) * latent_dim + n] = 0.0f;
        }
        return;
    }
    int num_blocks_k = hidden_dim / 32; // 128

    int64_t row_idx = static_cast<int64_t>(expert_id) * latent_dim + n;
    const uint4* w_ptr = reinterpret_cast<const uint4*>(w2_data + row_idx * (hidden_dim / 2));
    const uint8_t* s_ptr = w2_scale + row_idx * num_blocks_k;
    const __nv_bfloat16* x_row = inter_in + static_cast<int64_t>(slot) * hidden_dim;

    float acc = 0.0f;
    for (int bk = lane; bk < num_blocks_k; bk += 32) {
        uint4 wv = ld_cs_u4(w_ptr + bk);
        float sc = ue8m0_to_float(ld_cs_u8(s_ptr + bk));
        const uint8_t* wb = reinterpret_cast<const uint8_t*>(&wv);
        const uint4* xp = reinterpret_cast<const uint4*>(x_row + bk * 32);

        float blk_sum = 0.0f;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            uint4 xv = ld_ca_u4(xp + c);
            const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 wf = decode_fp4x2_hw(wb[c * 4 + j]);
                float2 xf = __bfloat1622float2(x2[j]);
                blk_sum = fmaf(wf.x, xf.x, blk_sum);
                blk_sum = fmaf(wf.y, xf.y, blk_sum);
            }
        }
        acc = fmaf(blk_sum, sc, acc);
    }

    float sum = warp_reduce_sum(acc);
    if (lane == 0) {
        if constexpr (DETERMINISTIC) {
            split_out_f32[static_cast<int64_t>(slot) * latent_dim + n] = sum;
        } else {
            int t = slot / top_k;
            float router_w = topk_weights[slot];
            atomicAdd(&out_accum_f32[static_cast<int64_t>(t) * latent_dim + n], sum * router_w);
        }
    }
}

__global__ void f32_to_bf16_kernel_cutlass(
    const float* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    int64_t numel)
{
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < numel) {
        dst[idx] = __float2bfloat16(src[idx]);
    }
}

// Grouped MoE Prefill Gather kernel
__global__ void moe_gather_latent_kernel_cutlass(
    const __nv_bfloat16* __restrict__ x_latent, // [T, 768]
    const int32_t* __restrict__ gather_tok,     // [total_slots]
    __nv_bfloat16* __restrict__ x_grouped,      // [total_slots, 768]
    int total_slots, int latent_dim)
{
    int pos = blockIdx.x;
    if (pos >= total_slots) return;
    int t = gather_tok[pos];
    const uint4* src = reinterpret_cast<const uint4*>(x_latent + static_cast<int64_t>(t) * latent_dim);
    uint4* dst       = reinterpret_cast<uint4*>(x_grouped + static_cast<int64_t>(pos) * latent_dim);
    int vecs = latent_dim / 8; // 768 / 8 = 96
    for (int i = threadIdx.x; i < vecs; i += blockDim.x) {
        dst[i] = src[i];
    }
}

// Fast 1-instruction FP4x2 -> FP16x2 (half2 packed in uint32_t) for low-register weight caching!
__device__ __forceinline__ __half2 decode_fp4x2_h2_hw(uint8_t packed) {
    __half2_raw h2r = __nv_cvt_fp4x2_to_halfraw2(packed, __NV_E2M1);
    return *reinterpret_cast<__half2*>(&h2r);
}

// ============================================================================
// Zero-Sync GPU-Only Expert Deduplication for Decode / Multi-Draft Verify (T = 2..16)
//   - Runs in 1 block (~3 us): ZERO cudaStreamSynchronize, ZERO D2H/H2D!
//   - Also zeroes out_accum_f32 [T, L] in the same launch (eliminates cudaMemsetAsync!)
// ============================================================================
template <bool DET = false>
__global__ void moe_dedup_small_batch_kernel_cutlass(
    const int32_t* __restrict__ topk_ids,    // [T * 10]
    const float* __restrict__ topk_weights,  // [T * 10]
    int32_t* __restrict__ d_num_uniq,        // [1]
    int32_t* __restrict__ uniq_ids,          // [<= T * 10]
    int32_t* __restrict__ uniq_offs,         // [<= T * 10]
    int32_t* __restrict__ uniq_cnts,         // [<= T * 10]
    int32_t* __restrict__ gather_tok,        // [T * 10]
    float* __restrict__ gather_wt,           // [T * 10]
    float* __restrict__ out_accum_f32,       // [T * L]
    int32_t* __restrict__ d_uniq_accum,      // optional [1] telemetry counter
    int T, int top_k, int E, int L,
    int32_t* __restrict__ d_num_t4 = nullptr,
    int32_t* __restrict__ t4_ids   = nullptr,
    int32_t* __restrict__ t4_offs  = nullptr,
    int32_t* __restrict__ t4_cnts  = nullptr,
    int32_t* __restrict__ d_num_t8 = nullptr,
    int32_t* __restrict__ t8_ids   = nullptr,
    int32_t* __restrict__ t8_offs  = nullptr,
    int32_t* __restrict__ t8_cnts  = nullptr,
    unsigned long long* __restrict__ d_stats6 = nullptr,
    int32_t* __restrict__ gather_rank = nullptr,
    int32_t* __restrict__ slot_to_pos = nullptr)
{
    __shared__ int32_t s_cnt[512];
    __shared__ int32_t s_cur[512];
    __shared__ int32_t s_w_off[8];
    __shared__ int32_t s_w_u[8];
    __shared__ int32_t s_w_t4[8];
    __shared__ int32_t s_w_t8[8];

    int tid  = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int total_slots = T * top_k;

    // 1. Zero out_accum_f32 [T * L] (only needed on non-deterministic atomicAdd path)
    if constexpr (!DET) {
        if (out_accum_f32 != nullptr) {
            int total_f4 = (T * L) >> 2;
            float4* acc4 = reinterpret_cast<float4*>(out_accum_f32);
            for (int i = tid; i < total_f4; i += blockDim.x) {
                acc4[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        }
    }

    // 2. Zero expert histogram
    s_cnt[tid]       = 0;
    s_cnt[tid + 256] = 0;
    __syncthreads();

    auto slot_is_valid_unique = [&](int slot_idx) -> bool {
        int e = topk_ids[slot_idx];
        if (e < 0 || e >= E) return false;
        int tok_base = (slot_idx / top_k) * top_k;
        for (int p = tok_base; p < slot_idx; ++p) {
            if (topk_ids[p] == e) return false; // Reject duplicate valid expert ID in same token row
        }
        return true;
    };

    // 3. Count unique valid expert occurrences per token row across all T * top_k slots (guarantees s_cnt[e] <= T!)
    for (int i = tid; i < total_slots; i += blockDim.x) {
        if (slot_is_valid_unique(i)) {
            int e = topk_ids[i];
            atomicAdd(&s_cnt[e], 1);
        }
    }
    __syncthreads();

    // 4. Fully parallel 256-thread warp-scan compaction (2 experts/thread, ~1 us, ZERO serial tid==0 loop!)
    int e0 = tid << 1;
    int e1 = e0 + 1;
    int c0 = (e0 < E) ? s_cnt[e0] : 0;
    int c1 = (e1 < E) ? s_cnt[e1] : 0;
    int u0 = (c0 > 0) ? 1 : 0;
    int u1 = (c1 > 0) ? 1 : 0;
    int t4_0 = (c0 + 3) >> 2;
    int t4_1 = (c1 + 3) >> 2;
    int t8_0 = (c0 + 7) >> 3;
    int t8_1 = (c1 + 7) >> 3;

    int sum_c  = c0 + c1;
    int sum_u  = u0 + u1;
    int sum_t4 = t4_0 + t4_1;
    int sum_t8 = t8_0 + t8_1;

    auto warp_scan_inc = [](int v) -> int {
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            int n = __shfl_up_sync(0xffffffffu, v, off);
            if ((threadIdx.x & 31) >= off) v += n;
        }
        return v;
    };

    int inc_c  = warp_scan_inc(sum_c);
    int inc_u  = warp_scan_inc(sum_u);
    int inc_t4 = warp_scan_inc(sum_t4);
    int inc_t8 = warp_scan_inc(sum_t8);

    if (lane == 31) {
        s_w_off[warp] = inc_c;
        s_w_u[warp]   = inc_u;
        s_w_t4[warp]  = inc_t4;
        s_w_t8[warp]  = inc_t8;
    }
    __syncthreads();

    if (warp == 0) {
        int wc  = (lane < 8) ? s_w_off[lane] : 0;
        int wu  = (lane < 8) ? s_w_u[lane]   : 0;
        int wt4 = (lane < 8) ? s_w_t4[lane]  : 0;
        int wt8 = (lane < 8) ? s_w_t8[lane]  : 0;
        int pwc  = warp_scan_inc(wc);
        int pwu  = warp_scan_inc(wu);
        int pwt4 = warp_scan_inc(wt4);
        int pwt8 = warp_scan_inc(wt8);
        if (lane < 8) {
            s_w_off[lane] = pwc - wc;
            s_w_u[lane]   = pwu - wu;
            s_w_t4[lane]  = pwt4 - wt4;
            s_w_t8[lane]  = pwt8 - wt8;
        }
        if (lane == 7) {
            *d_num_uniq = pwu;
            if (d_uniq_accum) atomicAdd(d_uniq_accum, pwu);
            if (d_num_t4 != nullptr) *d_num_t4 = pwt4;
            if (d_num_t8 != nullptr) *d_num_t8 = pwt8;
            if (d_stats6 != nullptr) {
                atomicAdd(&d_stats6[0], static_cast<unsigned long long>(pwu));
                atomicAdd(&d_stats6[1], static_cast<unsigned long long>(pwt4));
                atomicAdd(&d_stats6[3], static_cast<unsigned long long>(total_slots));
                atomicAdd(&d_stats6[5], 1ULL);
            }
        }
    }
    __syncthreads();

    int off0 = s_w_off[warp] + (inc_c - sum_c);
    int up0  = s_w_u[warp]   + (inc_u - sum_u);
    int p4_0 = s_w_t4[warp]  + (inc_t4 - sum_t4);
    int p8_0 = s_w_t8[warp]  + (inc_t8 - sum_t8);

    auto emit_exp = [&](int e, int c, int off, int up, int p4, int p8) {
        if (e < E) s_cur[e] = off;
        if (c > 0) {
            if (d_stats6 != nullptr && c <= 4) {
                atomicAdd(&d_stats6[2], 1ULL);
            }
            uniq_ids[up]  = e;
            uniq_offs[up] = off;
            uniq_cnts[up] = c;
            if (d_num_t4 != nullptr) {
                for (int j = 0, t = 0; t < c; ++j, t += 4) {
                    t4_ids[p4 + j]  = e;
                    t4_offs[p4 + j] = off + t;
                    t4_cnts[p4 + j] = (c - t > 4) ? 4 : (c - t);
                }
            }
            if (d_num_t8 != nullptr) {
                for (int j = 0, t = 0; t < c; ++j, t += 8) {
                    t8_ids[p8 + j]  = e;
                    t8_offs[p8 + j] = off + t;
                    t8_cnts[p8 + j] = (c - t > 8) ? 8 : (c - t);
                }
            }
        }
    };
    emit_exp(e0, c0, off0,      up0,      p4_0,        p8_0);
    emit_exp(e1, c1, off0 + c0, up0 + u0, p4_0 + t4_0, p8_0 + t8_0);
    __syncthreads();

    // 5. Scatter gather_tok / gather_wt into expert-grouped positions (no CPU sync!)
    if constexpr (DET) {
        if (tid == 0) {
            for (int i = 0; i < total_slots; ++i) {
                if (slot_is_valid_unique(i)) {
                    int e   = topk_ids[i];
                    int pos = s_cur[e]++;
                    gather_tok[pos] = i / top_k;
                    gather_wt[pos]  = topk_weights[i];
                    if (slot_to_pos != nullptr) slot_to_pos[i] = pos;
                } else if (slot_to_pos != nullptr) {
                    slot_to_pos[i] = -1;
                }
            }
        }
    } else if (tid == 0) {
        // Production path (R1-R10): serial scatter keeps stable token order + rank telemetry
        for (int i = 0; i < total_slots; ++i) {
            if (slot_is_valid_unique(i)) {
                int e = topk_ids[i];
                int dst = s_cur[e]++;
                gather_tok[dst] = i / top_k;
                gather_wt[dst]  = topk_weights[i];
                if (gather_rank != nullptr) gather_rank[dst] = i % top_k;
            }
        }
    }
}

static int g_w1_nano_fast_ovr = -1;
static int g_w1_sc2_ovr       = -1;
static int g_w1_grid_y_ovr    = -1;
static int g_w1_pair_pref_ovr = -1; // R4: -1=env/default(1), 0=base, 1=pair+pref, 2=pref_only, 3=pair_only
static int g_w1_npw_ovr       = -1; // R6: -1=env/default(2), 1=legacy 1n, 2=2 neurons/warp
static int g_moe_w1_ind_a_ovr = -1; // R6: -1=env/default(1=indirect A gather), 0=explicit gather kernel
static int g_w2_wc_ovr        = -1;
static int g_w2_lean128_ovr   = -1;
static int g_w2_sc4_ovr       = -1;
static int g_w2_sx_ovr        = -1;
static int g_w2_qmma_ctg_ovr  = -1;
static int g_w2_qmma_bn_ovr   = 0;  // R7: 0=auto(128 on sm<=96), 64, 128
static int g_moe_w1_2x4_ovr   = -1; // R8: -1=env/default(1=2x4_int on BM=96), 0=legacy 1x8
static int g_moe_pf_pingpong_ovr    = 0;  // R9: 0=serial (default), 1=two-stream ping-pong
static int g_moe_pf_cohort_rows_ovr = 0;  // R9: 0=auto/arg, >0=override cohort_rows
static int g_moe_pf_fast_glue_ovr   = -1; // R9: -1=default(1=par bucket + vec8 combine), 0=legacy
static int g_moe_pf_r10_fast_ovr    = -1; // R10: -1=default(1=trans_sc + W2 fast128 + A L2::256 + gy48), 0=R9
static unsigned long long* g_moe_stats_ptr = nullptr;

inline bool use_moe_pf_r10_fast() {
    if (g_moe_pf_r10_fast_ovr >= 0) return g_moe_pf_r10_fast_ovr != 0;
    static const bool v = []() {
        const char* e = std::getenv("NC_MOE_PF_R10_FAST");
        return e ? (std::atoi(e) != 0) : true;
    }();
    return v;
}

inline bool use_moe_pf_fast_glue() {
    if (g_moe_pf_fast_glue_ovr >= 0) return g_moe_pf_fast_glue_ovr != 0;
    static const bool v = []() {
        const char* e = std::getenv("NC_MOE_PF_FAST_GLUE");
        return e ? (std::atoi(e) != 0) : true;
    }();
    return v;
}

inline bool use_moe_w1_2x4() {
    if (g_moe_w1_2x4_ovr >= 0) return g_moe_w1_2x4_ovr != 0;
    static const bool v = []() {
        const char* e = std::getenv("NC_MOE_W1_2X4");
        return e ? (std::atoi(e) != 0) : true;
    }();
    return v;
}

inline int get_w2_qmma_bn(int sm_count) {
    if (g_w2_qmma_bn_ovr == 64 || g_w2_qmma_bn_ovr == 128) return g_w2_qmma_bn_ovr;
    static const int v = []() {
        const char* e = std::getenv("NC_MOE_W2_QMMA_BN");
        return e ? std::atoi(e) : 0;
    }();
    if (v == 64 || v == 128) return v;
    return (sm_count <= 96) ? 128 : 64;
}

inline int get_w1_npw() {
    if (g_w1_npw_ovr >= 0) return g_w1_npw_ovr;
    static const int v = []() {
        const char* e = std::getenv("NC_W1_NPW");
        return e ? std::atoi(e) : 2;
    }();
    return v;
}

inline bool use_moe_w1_ind_a() {
    if (g_moe_w1_ind_a_ovr >= 0) return g_moe_w1_ind_a_ovr != 0;
    static const bool v = []() {
        const char* e = std::getenv("NC_MOE_W1_IND_A");
        return e ? (std::atoi(e) != 0) : true;
    }();
    return v;
}

inline int get_w1_pair_pref() {
    if (g_w1_pair_pref_ovr >= 0) return g_w1_pair_pref_ovr;
    static const int v = []() {
        const char* e = std::getenv("NC_W1_PAIR_PREF");
        return e ? std::atoi(e) : 1;
    }();
    return v;
}

inline bool use_w1_sc2() {
    if (g_w1_sc2_ovr >= 0) return g_w1_sc2_ovr != 0;
    static const bool v = []() {
        const char* e = std::getenv("NC_W1_SC2");
        return e ? (std::atoi(e) != 0) : true;
    }();
    return v;
}

inline int get_w1_grid_y() {
    if (g_w1_grid_y_ovr >= 0) return g_w1_grid_y_ovr;
    static const int v = []() {
        const char* e = std::getenv("NC_W1_GRID_Y");
        return e ? std::atoi(e) : 24;
    }();
    return v;
}

inline bool use_w2_sc4() {
    if (g_w2_sc4_ovr >= 0) return g_w2_sc4_ovr != 0;
    static const bool v = []() {
        const char* e = std::getenv("NC_W2_SC4");
        return e ? (std::atoi(e) != 0) : true;
    }();
    return v;
}

__device__ __forceinline__ uint2 ld_cs_u2(const uint2* ptr) {
    uint2 v;
    asm volatile("ld.global.cs.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(ptr));
    return v;
}

inline bool use_w2_lean128() {
    if (g_w2_lean128_ovr >= 0) return g_w2_lean128_ovr != 0;
    static const bool v = []() {
        const char* e = std::getenv("NC_W2_LEAN128");
        return e ? (std::atoi(e) != 0) : true;
    }();
    return v;
}

inline bool use_w2_sx() {
    if (g_w2_sx_ovr >= 0) return g_w2_sx_ovr != 0;
    static const bool v = []() {
        const char* e = std::getenv("NC_W2_SX");
        return e ? (std::atoi(e) != 0) : true;
    }();
    return v;
}

inline bool use_w2_qmma_ctg() {
    if (g_w2_qmma_ctg_ovr >= 0) return g_w2_qmma_ctg_ovr != 0;
    static const bool v = []() {
        const char* e = std::getenv("NC_W2_QMMA_CTG");
        return e ? (std::atoi(e) != 0) : true;
    }();
    return v;
}

__device__ __forceinline__ void cp_async_ca_16_l2_128(void* smem_ptr, const void* gmem_ptr) {
    uint32_t sa = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.ca.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(sa), "l"(gmem_ptr));
}

// Round 2 Decode W2: 128T paired-output + flat live-row queue + STAGE_ROWS=16 + preloaded scales +
//   cp.async.ca.L2::128B + fixed split_k=8 (NO_SX_SMEM).
//   56 regs, 0 stack, 0 spills, 9,360 B SMEM -> 9 CTAs/SM (1,152 thr/SM); 0 bit_diffs per split vs cur!
// Round 5: optional SX_FULL stages inter_in[cnt][512] via coalesced ld_ca_u4 (LB=8, 64 regs, 0 spills, -18% at C=8!).
template <int M_CAP, int STAGE_ROWS, int MAX_BK_SPAN, int LB, bool SPLIT_OUT = false, bool USE_SC4 = false, bool SX_FULL = false>
__global__ __launch_bounds__(128, LB) void moe_w2_kmajor_sparse_dedup_lean128_k(
    const __nv_bfloat16* __restrict__ inter_in,
    const uint32_t* __restrict__ act_mask,
    const int32_t* __restrict__ d_num_tiles,
    const int32_t* __restrict__ tile_ids,
    const int32_t* __restrict__ tile_offs,
    const int32_t* __restrict__ tile_cnts,
    const int32_t* __restrict__ gather_tok,
    const float* __restrict__ gather_wt,
    const W2StripeK32* __restrict__ w2_kmajor,
    float* __restrict__ out_accum_f32,
    int hidden_dim, int latent_dim, int split_k,
    unsigned long long* __restrict__ d_stats6 = nullptr,
    const uint8_t* __restrict__ w2_sc4_pk = nullptr,
    const uint32_t* __restrict__ w2_sc4_meta = nullptr)
{
    int ui = blockIdx.y;
    if (ui >= *d_num_tiles) return;
    int expert_id = tile_ids[ui];
    int off       = tile_offs[ui];
    int cnt       = tile_cnts[ui];
    if (cnt <= 0) return;

    int num_stripes = latent_dim >> 8; // 3
    int sp          = blockIdx.x / num_stripes;
    int n_stripe    = blockIdx.x - sp * num_stripes;
    int tid         = threadIdx.x; // 0..127 == byte index p
    int warp        = tid >> 5;
    int lane        = tid & 31;
    int n_lo        = ((tid >> 3) << 4) | (tid & 7);
    int n_hi        = n_lo + 8;
    int n_abs_lo    = (n_stripe << 8) + n_lo;
    int n_abs_hi    = n_abs_lo + 8;
    if (n_abs_lo >= latent_dim) return;

    int num_bk   = hidden_dim >> 5; // 128
    int bk_start = (sp * num_bk) / split_k;
    int bk_end   = ((sp + 1) * num_bk) / split_k;
    int bk_span  = bk_end - bk_start;

    __shared__ uint32_t s_msk[MAX_BK_SPAN];
    __shared__ uint16_t s_base[MAX_BK_SPAN];
    __shared__ uint16_t s_q[MAX_BK_SPAN * 32];
    __shared__ int32_t  s_nrows;
    __shared__ int32_t  s_tok[M_CAP];
    __shared__ float    s_wt[M_CAP];
    __align__(16) __shared__ uint8_t  s_sc[MAX_BK_SPAN][USE_SC4 ? 128 : 256];
    __align__(16) __shared__ uint32_t s_meta[USE_SC4 ? MAX_BK_SPAN : 1];
    __align__(16) __shared__ uint8_t  s_code[2][STAGE_ROWS][128];
    __align__(16) __shared__ __nv_bfloat16 s_x_full[SX_FULL ? M_CAP : 1][SX_FULL ? (MAX_BK_SPAN * 32) : 1];

    const W2StripeK32* exp_base = w2_kmajor + static_cast<int64_t>(expert_id) * num_bk * num_stripes;
    if (tid < cnt && tid < M_CAP) {
        s_tok[tid] = gather_tok[off + tid];
        s_wt[tid]  = gather_wt[off + tid];
    }

    if constexpr (USE_SC4) {
        const uint8_t* pkb = w2_sc4_pk + ((static_cast<int64_t>(expert_id) * num_stripes + n_stripe) * num_bk + bk_start) * 128;
        const uint32_t* mb = w2_sc4_meta + (static_cast<int64_t>(expert_id) * num_stripes + n_stripe) * num_bk + bk_start;
        if (tid < bk_span * 8) {
            cp_async_ca_16_l2_128(&s_sc[0][tid << 4], pkb + (tid << 4));
        }
        if (tid >= 64 && tid < 64 + ((bk_span + 3) >> 2)) {
            int m4 = tid - 64;
            cp_async_ca_16_l2_128(&s_meta[m4 << 2], mb + (m4 << 2));
        }
    } else {
        int tot_sc16 = bk_span * 16;
        for (int i = tid; i < tot_sc16; i += 128) {
            int bkl = i >> 4, c16 = i & 15;
            cp_async_ca_16_l2_128(&s_sc[bkl][c16 << 4], (exp_base + static_cast<int64_t>(bk_start + bkl) * num_stripes + n_stripe)->scale + (c16 << 4));
        }
    }
    cp_async_commit();

    if (warp == 0) {
        uint32_t msk = 0u;
        if (lane < bk_span) {
            int bk = bk_start + lane;
            for (int m = 0; m < cnt; ++m) {
                msk |= __ldg(act_mask + static_cast<int64_t>(off + m) * num_bk + bk);
            }
            s_msk[lane] = msk;
        }
        int pc = __popc(msk), inc = pc;
        #pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            int n = __shfl_up_sync(0xffffffffu, inc, o);
            if (lane >= o) inc += n;
        }
        if (lane < bk_span) s_base[lane] = static_cast<uint16_t>(inc - pc);
        if (lane == bk_span - 1) s_nrows = inc;
    }
    __syncthreads();
    int nrows = s_nrows;
    if (d_stats6 != nullptr && tid == 0 && n_stripe == 0) {
        atomicAdd(&d_stats6[4], static_cast<unsigned long long>(nrows));
    }
    if (nrows == 0) {
        cp_async_wait<0>();
        return;
    }

    if constexpr (SX_FULL) {
        int n_u4 = cnt * (bk_span << 2);
        for (int i = tid; i < n_u4; i += 128) {
            int m = i / (bk_span << 2);
            int c = i - m * (bk_span << 2);
            *reinterpret_cast<uint4*>(&s_x_full[m][c * 8]) =
                ld_ca_u4(reinterpret_cast<const uint4*>(inter_in + static_cast<int64_t>(off + m) * hidden_dim + (bk_start << 5)) + c);
        }
    }

    for (int bkl = warp; bkl < bk_span; bkl += 4) {
        uint32_t msk = s_msk[bkl];
        if (msk != 0u) {
            uint32_t bit = 1u << lane;
            if (msk & bit) {
                s_q[s_base[bkl] + __popc(msk & (bit - 1u))] = static_cast<uint16_t>((bkl << 5) | lane);
            }
        }
    }
    __syncthreads();

    int n_st = (nrows + STAGE_ROWS - 1) / STAGE_ROWS;
    auto iss = [&](int st, int si) {
        int r0 = si * STAGE_ROWS;
        int rc = (nrows - r0 < STAGE_ROWS) ? (nrows - r0) : STAGE_ROWS;
        int n_vec = rc * 8;
        for (int idx = tid; idx < n_vec; idx += 128) {
            int rr = idx >> 3, c16 = idx & 7;
            uint16_t qv = s_q[r0 + rr];
            const W2StripeK32* bp = exp_base + static_cast<int64_t>(bk_start + (qv >> 5)) * num_stripes + n_stripe;
            cp_async_ca_16_l2_128(&s_code[st][rr][c16 << 4], bp->code[qv & 31] + (c16 << 4));
        }
        cp_async_commit();
    };
    iss(0, 0);
    if (n_st > 1) iss(1, 1);

    float acc_lo[M_CAP];
    float acc_hi[M_CAP];
    #pragma unroll
    for (int m = 0; m < M_CAP; ++m) { acc_lo[m] = 0.0f; acc_hi[m] = 0.0f; }

    int cur_bk = -1;
    float sc_lo = 0.0f, sc_hi = 0.0f;
    for (int si = 0; si < n_st; ++si) {
        if (si + 1 < n_st) cp_async_wait<1>();
        else               cp_async_wait<0>();
        __syncthreads();
        int st = si & 1, r0 = si * STAGE_ROWS;
        int rc = (nrows - r0 < STAGE_ROWS) ? (nrows - r0) : STAGE_ROWS;

        auto loop = [&](auto kt) {
            constexpr int KU = decltype(kt)::value;
            for (int rr = 0; rr < rc; ++rr) {
                uint16_t qv = s_q[r0 + rr];
                int bkl = qv >> 5;
                if (bkl != cur_bk) {
                    cur_bk = bkl;
                    if constexpr (USE_SC4) {
                        uint32_t base = s_meta[bkl] & 0xFFu;
                        uint32_t pk   = s_sc[bkl][tid];
                        sc_lo = ue8m0_to_float(static_cast<uint8_t>(base + (pk & 0xFu)));
                        sc_hi = ue8m0_to_float(static_cast<uint8_t>(base + (pk >> 4)));
                    } else {
                        sc_lo = ue8m0_to_float(s_sc[bkl][n_lo]);
                        sc_hi = ue8m0_to_float(s_sc[bkl][n_hi]);
                    }
                }
                float2 wf = decode_fp4x2_hw(s_code[st][rr][tid]);
                float wlo = wf.x * sc_lo;
                float whi = wf.y * sc_hi;
                int k_abs = (bk_start << 5) + static_cast<int>(qv);
                #pragma unroll
                for (int m = 0; m < KU; ++m) {
                    if (m < cnt) {
                        float xv;
                        if constexpr (SX_FULL) xv = __bfloat162float(s_x_full[m][qv]);
                        else                   xv = __bfloat162float(__ldg(inter_in + static_cast<int64_t>(off + m) * hidden_dim + k_abs));
                        acc_lo[m] = fmaf(wlo, xv, acc_lo[m]);
                        acc_hi[m] = fmaf(whi, xv, acc_hi[m]);
                    }
                }
            }
        };
        if constexpr (M_CAP == 1) {
            loop(std::integral_constant<int, 1>{});
        } else {
            if (cnt == 1)      loop(std::integral_constant<int, 1>{});
            else if (cnt == 2) loop(std::integral_constant<int, 2>{});
            else               loop(std::integral_constant<int, 4>{});
        }
        __syncthreads();
        if (si + 2 < n_st) iss((si + 2) & 1, si + 2);
    }

    if constexpr (SPLIT_OUT) {
        if (cnt == 1) {
            out_accum_f32[(static_cast<int64_t>(ui) * split_k + sp) * latent_dim + n_abs_lo] = acc_lo[0];
            out_accum_f32[(static_cast<int64_t>(ui) * split_k + sp) * latent_dim + n_abs_hi] = acc_hi[0];
        }
    } else {
        #pragma unroll
        for (int m = 0; m < M_CAP; ++m) {
            if (m < cnt) {
                float wt = s_wt[m];
                if (acc_lo[m] != 0.0f) atomicAdd(&out_accum_f32[static_cast<int64_t>(s_tok[m]) * latent_dim + n_abs_lo], acc_lo[m] * wt);
                if (acc_hi[m] != 0.0f) atomicAdd(&out_accum_f32[static_cast<int64_t>(s_tok[m]) * latent_dim + n_abs_hi], acc_hi[m] * wt);
            }
        }
    }
}

// Round 2 Decode T=1 W2: identical 128T paired-output + live-row queue + ca.L2::128B + sk=8
// Round 5: optional SX_FULL stages inter_in[slot, bk_start*32..+512] in 1 KiB SMEM (keeps 48 regs, 10 CTAs/SM!)
template <int STAGE_ROWS, int MAX_BK_SPAN, int LB, bool USE_SC4 = false, bool SX_FULL = false>
__global__ __launch_bounds__(128, LB) void moe_w2_kmajor_sparse_t1_lean128_k(
    const __nv_bfloat16* __restrict__ inter_in,
    const uint32_t* __restrict__ act_mask,
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    const W2StripeK32* __restrict__ w2_kmajor,
    float* __restrict__ out_accum_f32,
    int top_k, int hidden_dim, int latent_dim, int split_k,
    unsigned long long* __restrict__ d_stats6 = nullptr,
    const uint8_t* __restrict__ w2_sc4_pk = nullptr,
    const uint32_t* __restrict__ w2_sc4_meta = nullptr)
{
    int slot      = blockIdx.y;
    int expert_id = topk_ids[slot];
    if (expert_id < 0) return;

    int num_stripes = latent_dim >> 8;
    int sp          = blockIdx.x / num_stripes;
    int n_stripe    = blockIdx.x - sp * num_stripes;
    int tid         = threadIdx.x;
    int warp        = tid >> 5;
    int lane        = tid & 31;
    int n_lo        = ((tid >> 3) << 4) | (tid & 7);
    int n_hi        = n_lo + 8;
    int n_abs_lo    = (n_stripe << 8) + n_lo;
    int n_abs_hi    = n_abs_lo + 8;
    if (n_abs_lo >= latent_dim) return;

    int num_bk   = hidden_dim >> 5;
    int bk_start = (sp * num_bk) / split_k;
    int bk_end   = ((sp + 1) * num_bk) / split_k;
    int bk_span  = bk_end - bk_start;

    __shared__ uint32_t s_msk[MAX_BK_SPAN];
    __shared__ uint16_t s_base[MAX_BK_SPAN];
    __shared__ uint16_t s_q[MAX_BK_SPAN * 32];
    __shared__ int32_t  s_nrows;
    __align__(16) __shared__ uint8_t  s_sc[MAX_BK_SPAN][USE_SC4 ? 128 : 256];
    __align__(16) __shared__ uint32_t s_meta[USE_SC4 ? MAX_BK_SPAN : 1];
    __align__(16) __shared__ uint8_t  s_code[2][STAGE_ROWS][128];
    __align__(16) __shared__ __nv_bfloat16 s_x_full[SX_FULL ? (MAX_BK_SPAN * 32) : 1];

    const W2StripeK32* exp_base = w2_kmajor + static_cast<int64_t>(expert_id) * num_bk * num_stripes;
    if constexpr (USE_SC4) {
        const uint8_t* pkb = w2_sc4_pk + ((static_cast<int64_t>(expert_id) * num_stripes + n_stripe) * num_bk + bk_start) * 128;
        const uint32_t* mb = w2_sc4_meta + (static_cast<int64_t>(expert_id) * num_stripes + n_stripe) * num_bk + bk_start;
        if (tid < bk_span * 8) {
            cp_async_ca_16_l2_128(&s_sc[0][tid << 4], pkb + (tid << 4));
        }
        if (tid >= 64 && tid < 64 + ((bk_span + 3) >> 2)) {
            int m4 = tid - 64;
            cp_async_ca_16_l2_128(&s_meta[m4 << 2], mb + (m4 << 2));
        }
    } else {
        int tot_sc16 = bk_span * 16;
        for (int i = tid; i < tot_sc16; i += 128) {
            int bkl = i >> 4, c16 = i & 15;
            cp_async_ca_16_l2_128(&s_sc[bkl][c16 << 4], (exp_base + static_cast<int64_t>(bk_start + bkl) * num_stripes + n_stripe)->scale + (c16 << 4));
        }
    }
    cp_async_commit();

    const uint32_t* mask_row = act_mask + static_cast<int64_t>(slot) * num_bk;
    if (warp == 0) {
        uint32_t msk = (lane < bk_span) ? __ldg(mask_row + bk_start + lane) : 0u;
        if (lane < bk_span) s_msk[lane] = msk;
        int pc = __popc(msk), inc = pc;
        #pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            int n = __shfl_up_sync(0xffffffffu, inc, o);
            if (lane >= o) inc += n;
        }
        if (lane < bk_span) s_base[lane] = static_cast<uint16_t>(inc - pc);
        if (lane == bk_span - 1) s_nrows = inc;
    }
    __syncthreads();
    int nrows = s_nrows;
    if (d_stats6 != nullptr && tid == 0 && n_stripe == 0) {
        atomicAdd(&d_stats6[4], static_cast<unsigned long long>(nrows));
        if (sp == 0) {
            atomicAdd(&d_stats6[0], 1ULL);
            atomicAdd(&d_stats6[1], 1ULL);
            atomicAdd(&d_stats6[2], 1ULL);
            atomicAdd(&d_stats6[3], 1ULL);
            if (slot == 0) atomicAdd(&d_stats6[5], 1ULL);
        }
    }
    if (nrows == 0) {
        cp_async_wait<0>();
        return;
    }

    if constexpr (SX_FULL) {
        int n_u4 = bk_span << 2;
        if (tid < n_u4) {
            *reinterpret_cast<uint4*>(&s_x_full[tid * 8]) =
                ld_ca_u4(reinterpret_cast<const uint4*>(inter_in + static_cast<int64_t>(slot) * hidden_dim + (bk_start << 5)) + tid);
        }
    }

    for (int bkl = warp; bkl < bk_span; bkl += 4) {
        uint32_t msk = s_msk[bkl];
        if (msk != 0u) {
            uint32_t bit = 1u << lane;
            if (msk & bit) {
                s_q[s_base[bkl] + __popc(msk & (bit - 1u))] = static_cast<uint16_t>((bkl << 5) | lane);
            }
        }
    }
    __syncthreads();

    int n_st = (nrows + STAGE_ROWS - 1) / STAGE_ROWS;
    auto iss = [&](int st, int si) {
        int r0 = si * STAGE_ROWS;
        int rc = (nrows - r0 < STAGE_ROWS) ? (nrows - r0) : STAGE_ROWS;
        int n_vec = rc * 8;
        for (int idx = tid; idx < n_vec; idx += 128) {
            int rr = idx >> 3, c16 = idx & 7;
            uint16_t qv = s_q[r0 + rr];
            const W2StripeK32* bp = exp_base + static_cast<int64_t>(bk_start + (qv >> 5)) * num_stripes + n_stripe;
            cp_async_ca_16_l2_128(&s_code[st][rr][c16 << 4], bp->code[qv & 31] + (c16 << 4));
        }
        cp_async_commit();
    };
    iss(0, 0);
    if (n_st > 1) iss(1, 1);

    const __nv_bfloat16* x_row = inter_in + static_cast<int64_t>(slot) * hidden_dim;
    float acc_lo = 0.0f, acc_hi = 0.0f;
    int cur_bk = -1;
    float sc_lo = 0.0f, sc_hi = 0.0f;
    for (int si = 0; si < n_st; ++si) {
        if (si + 1 < n_st) cp_async_wait<1>();
        else               cp_async_wait<0>();
        __syncthreads();
        int st = si & 1, r0 = si * STAGE_ROWS;
        int rc = (nrows - r0 < STAGE_ROWS) ? (nrows - r0) : STAGE_ROWS;
        for (int rr = 0; rr < rc; ++rr) {
            uint16_t qv = s_q[r0 + rr];
            int bkl = qv >> 5;
            if (bkl != cur_bk) {
                cur_bk = bkl;
                if constexpr (USE_SC4) {
                    uint32_t base = s_meta[bkl] & 0xFFu;
                    uint32_t pk   = s_sc[bkl][tid];
                    sc_lo = ue8m0_to_float(static_cast<uint8_t>(base + (pk & 0xFu)));
                    sc_hi = ue8m0_to_float(static_cast<uint8_t>(base + (pk >> 4)));
                } else {
                    sc_lo = ue8m0_to_float(s_sc[bkl][n_lo]);
                    sc_hi = ue8m0_to_float(s_sc[bkl][n_hi]);
                }
            }
            float2 wf = decode_fp4x2_hw(s_code[st][rr][tid]);
            float xv;
            if constexpr (SX_FULL) xv = __bfloat162float(s_x_full[qv]);
            else                   xv = __bfloat162float(__ldg(x_row + (bk_start << 5) + static_cast<int>(qv)));
            acc_lo = fmaf(wf.x * sc_lo, xv, acc_lo);
            acc_hi = fmaf(wf.y * sc_hi, xv, acc_hi);
        }
        __syncthreads();
        if (si + 2 < n_st) iss((si + 2) & 1, si + 2);
    }

    int t = slot / top_k;
    float wt = topk_weights[slot];
    if (acc_lo != 0.0f) atomicAdd(&out_accum_f32[static_cast<int64_t>(t) * latent_dim + n_abs_lo], acc_lo * wt);
    if (acc_hi != 0.0f) atomicAdd(&out_accum_f32[static_cast<int64_t>(t) * latent_dim + n_abs_hi], acc_hi * wt);
}

// Per-split reference helper for strict 0-bit-diff parity testing in test_kernels
__global__ void moe_w2_kmajor_ref_split_k(
    const __nv_bfloat16* __restrict__ inter_in,
    const uint32_t* __restrict__ act_mask,
    const int32_t* __restrict__ d_num_uniq,
    const int32_t* __restrict__ uniq_ids,
    const int32_t* __restrict__ uniq_offs,
    const int32_t* __restrict__ uniq_cnts,
    const W2StripeK32* __restrict__ w2_kmajor,
    float* __restrict__ out_split,
    int hidden_dim, int latent_dim, int split_k)
{
    int ui = blockIdx.y;
    if (ui >= *d_num_uniq) return;
    int eid = uniq_ids[ui], off = uniq_offs[ui], cnt = uniq_cnts[ui];
    if (cnt != 1) return;
    int num_stripes = latent_dim >> 8;
    int sp = blockIdx.x / num_stripes, n_stripe = blockIdx.x - sp * num_stripes;
    int tid = threadIdx.x;
    int n_abs = (n_stripe << 8) + tid;
    int num_bk = hidden_dim >> 5;
    int bk_start = (sp * num_bk) / split_k, bk_end = ((sp + 1) * num_bk) / split_k;
    int p = ((tid >> 4) << 3) | (tid & 7), is_hi = (tid >> 3) & 1;
    const W2StripeK32* eb = w2_kmajor + static_cast<int64_t>(eid) * num_bk * num_stripes;
    float acc = 0.0f;
    for (int bk = bk_start; bk < bk_end; ++bk) {
        uint32_t m = act_mask[static_cast<int64_t>(off) * num_bk + bk];
        const W2StripeK32* bp = eb + static_cast<int64_t>(bk) * num_stripes + n_stripe;
        float sc = ue8m0_to_float(bp->scale[tid]);
        while (m != 0u) {
            int ki = __ffs(m) - 1;
            m &= (m - 1u);
            float2 wf = decode_fp4x2_hw(bp->code[ki][p]);
            float wv = (is_hi ? wf.y : wf.x) * sc;
            acc = fmaf(wv, __bfloat162float(inter_in[static_cast<int64_t>(off) * hidden_dim + (bk << 5) + ki]), acc);
        }
    }
    out_split[(static_cast<int64_t>(ui) * split_k + sp) * latent_dim + n_abs] = acc;
}

inline bool use_w1_nano_fast() {
    if (g_w1_nano_fast_ovr >= 0) return g_w1_nano_fast_ovr != 0;
    static const bool v = []() {
        const char* e = std::getenv("NC_W1_NANO_FAST");
        return e ? (std::atoi(e) != 0) : true;
    }();
    return v;
}

inline bool use_w2_wc() {
    if (g_w2_wc_ovr >= 0) return g_w2_wc_ovr != 0;
    static const bool v = []() {
        const char* e = std::getenv("NC_W2_WC");
        return e ? (std::atoi(e) != 0) : true;
    }();
    return v;
}

__device__ __forceinline__ void prefetch_global_l2(const void* ptr) {
    asm volatile("prefetch.global.L2 [%0];" :: "l"(ptr));
}

__device__ __forceinline__ float dot_w4_nano768(uint32_t w4b, uint4 xv, float blk_sum) {
    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        __half2 wh = decode_fp4x2_h2_hw(static_cast<uint8_t>((w4b >> (j * 8)) & 0xFFu));
        float2 wf = __half22float2(wh);
        float2 xf = __bfloat1622float2(x2[j]);
        blk_sum = fmaf(wf.x, xf.x, blk_sum);
        blk_sum = fmaf(wf.y, xf.y, blk_sum);
    }
    return blk_sum;
}

__device__ __forceinline__ void dot_w4_nano768_pair(
    uint32_t w4b, uint4 xv0, uint4 xv1, float& s0, float& s1)
{
    const __nv_bfloat162* x2_0 = reinterpret_cast<const __nv_bfloat162*>(&xv0);
    const __nv_bfloat162* x2_1 = reinterpret_cast<const __nv_bfloat162*>(&xv1);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        __half2 wh = decode_fp4x2_h2_hw(static_cast<uint8_t>((w4b >> (j * 8)) & 0xFFu));
        float2 wf = __half22float2(wh);
        float2 xf0 = __bfloat1622float2(x2_0[j]);
        float2 xf1 = __bfloat1622float2(x2_1[j]);
        s0 = fmaf(wf.x, xf0.x, s0);
        s0 = fmaf(wf.y, xf0.y, s0);
        s1 = fmaf(wf.x, xf1.x, s1);
        s1 = fmaf(wf.y, xf1.y, s1);
    }
}

// Round 6: Nano-768 2-neurons-per-warp W1 (64 regs, 0 spills, 6,208 B SMEM -> 4 CTAs/SM, 0 extra VRAM!).
// Halves s_x loads, loop/barrier overhead, and grid.x vs 1-neuron/warp while preserving 0 bit_diffs!
template <int NPW = 2, int MIN_BLK = 4, bool PAIR_ROW = true, bool PREF_L2 = true>
__global__ void __launch_bounds__(256, MIN_BLK) moe_w1_n768_2np_k(
    const __nv_bfloat16* __restrict__ x_latent,
    const int32_t* __restrict__ d_num_uniq,
    const int32_t* __restrict__ uniq_ids,
    const int32_t* __restrict__ uniq_offs,
    const int32_t* __restrict__ uniq_cnts,
    const int32_t* __restrict__ gather_tok,
    const uint8_t* __restrict__ w1_data,
    __nv_bfloat16* __restrict__ inter_out,
    float clamp_scale, float inv_clamp_scale,
    uint8_t* __restrict__ act_mask_u8,
    const uint64_t* __restrict__ w1_sc2_u64)
{
    constexpr int L = 768, NBK = 24, VPR = 96, H = 4096, MC = 4, NPC = 8 * NPW;
    int nu = *d_num_uniq, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    int n_base = blockIdx.x * NPC + warp * NPW;

    __align__(16) __shared__ __nv_bfloat16 s_x[MC * L];
    __shared__ uint8_t s_nz[MC][NPC];
    uint4* sx = reinterpret_cast<uint4*>(s_x);

    for (int ui = static_cast<int>(blockIdx.y); ui < nu; ui += static_cast<int>(gridDim.y)) {
        int eid = uniq_ids[ui], off = uniq_offs[ui], cnt = uniq_cnts[ui];
        uint4 wv[NPW];
        float sc[NPW];
        #pragma unroll
        for (int p = 0; p < NPW; ++p) { wv[p] = make_uint4(0u, 0u, 0u, 0u); sc[p] = 0.0f; }
        if (lane < NBK) {
            #pragma unroll
            for (int p = 0; p < NPW; ++p) {
                int64_t r = static_cast<int64_t>(eid) * H + (n_base + p);
                wv[p] = ld_cs_u4(reinterpret_cast<const uint4*>(w1_data + r * (L >> 1)) + lane);
                uint2 pk = ld_cs_u2(reinterpret_cast<const uint2*>(w1_sc2_u64 + r));
                uint32_t base = pk.x & 0xFFu;
                uint32_t delta = (lane < 12) ? ((pk.x >> (8 + 2 * lane)) & 3u)
                                             : ((pk.y >> (2 * (lane - 12))) & 3u);
                sc[p] = ue8m0_to_float(static_cast<uint8_t>(base + delta));
            }
        }
        int un = ui + static_cast<int>(gridDim.y);
        if constexpr (PREF_L2) {
            if (un < nu) {
                int64_t nr = static_cast<int64_t>(uniq_ids[un]) * H + n_base;
                if (lane == 0 || lane == 8 || lane == 16) {
                    #pragma unroll
                    for (int p = 0; p < NPW; ++p) prefetch_global_l2(w1_data + (nr + p) * (L >> 1) + lane * 16);
                } else if (lane == 24) {
                    #pragma unroll
                    for (int p = 0; p < NPW; ++p) prefetch_global_l2(w1_sc2_u64 + nr + p);
                }
            }
        }
        for (int mb = 0; mb < cnt; mb += MC) {
            int mt = (cnt - mb < MC) ? (cnt - mb) : MC;
            for (int v = tid; v < mt * VPR; v += 256) {
                int m = v / VPR, kv = v - m * VPR;
                sx[m * VPR + kv] = ld_ca_u4(reinterpret_cast<const uint4*>(
                    x_latent + static_cast<int64_t>(gather_tok[off + mb + m]) * L) + kv);
            }
            __syncthreads();
            if constexpr (PAIR_ROW) {
                int m = 0;
                for (; m + 1 < mt; m += 2) {
                    float a0[NPW], a1[NPW];
                    #pragma unroll
                    for (int p = 0; p < NPW; ++p) { a0[p] = 0.0f; a1[p] = 0.0f; }
                    if (lane < NBK) {
                        int k0 = m * VPR + lane * 4, k1 = (m + 1) * VPR + lane * 4;
                        uint4 x00 = sx[k0 + 0], x01 = sx[k0 + 1], x02 = sx[k0 + 2], x03 = sx[k0 + 3];
                        uint4 x10 = sx[k1 + 0], x11 = sx[k1 + 1], x12 = sx[k1 + 2], x13 = sx[k1 + 3];
                        #pragma unroll
                        for (int p = 0; p < NPW; ++p) {
                            float s0 = 0.0f, s1 = 0.0f;
                            dot_w4_nano768_pair(wv[p].x, x00, x10, s0, s1);
                            dot_w4_nano768_pair(wv[p].y, x01, x11, s0, s1);
                            dot_w4_nano768_pair(wv[p].z, x02, x12, s0, s1);
                            dot_w4_nano768_pair(wv[p].w, x03, x13, s0, s1);
                            a0[p] = s0 * sc[p];
                            a1[p] = s1 * sc[p];
                        }
                    }
                    #pragma unroll
                    for (int p = 0; p < NPW; ++p) {
                        float sm0 = warp_reduce_sum(a0[p]), sm1 = warp_reduce_sum(a1[p]);
                        if (lane == 0) {
                            float r0 = fmaxf(0.0f, clamp_scale * tanhf(sm0 * inv_clamp_scale));
                            float r1 = fmaxf(0.0f, clamp_scale * tanhf(sm1 * inv_clamp_scale));
                            __nv_bfloat16 o0 = __float2bfloat16(r0 * r0), o1 = __float2bfloat16(r1 * r1);
                            inter_out[static_cast<int64_t>(off + mb + m    ) * H + n_base + p] = o0;
                            inter_out[static_cast<int64_t>(off + mb + m + 1) * H + n_base + p] = o1;
                            s_nz[m    ][warp * NPW + p] = ((__bfloat16_as_ushort(o0) & 0x7FFFu) != 0u) ? 1u : 0u;
                            s_nz[m + 1][warp * NPW + p] = ((__bfloat16_as_ushort(o1) & 0x7FFFu) != 0u) ? 1u : 0u;
                        }
                    }
                }
                if (m < mt) {
                    float a[NPW];
                    #pragma unroll
                    for (int p = 0; p < NPW; ++p) a[p] = 0.0f;
                    if (lane < NBK) {
                        int k = m * VPR + lane * 4;
                        uint4 x0 = sx[k + 0], x1 = sx[k + 1], x2 = sx[k + 2], x3 = sx[k + 3];
                        #pragma unroll
                        for (int p = 0; p < NPW; ++p) {
                            float s0 = 0.0f;
                            s0 = dot_w4_nano768(wv[p].x, x0, s0);
                            s0 = dot_w4_nano768(wv[p].y, x1, s0);
                            s0 = dot_w4_nano768(wv[p].z, x2, s0);
                            s0 = dot_w4_nano768(wv[p].w, x3, s0);
                            a[p] = s0 * sc[p];
                        }
                    }
                    #pragma unroll
                    for (int p = 0; p < NPW; ++p) {
                        float sm = warp_reduce_sum(a[p]);
                        if (lane == 0) {
                            float r = fmaxf(0.0f, clamp_scale * tanhf(sm * inv_clamp_scale));
                            __nv_bfloat16 o = __float2bfloat16(r * r);
                            inter_out[static_cast<int64_t>(off + mb + m) * H + n_base + p] = o;
                            s_nz[m][warp * NPW + p] = ((__bfloat16_as_ushort(o) & 0x7FFFu) != 0u) ? 1u : 0u;
                        }
                    }
                }
            }
            __syncthreads();
            if (tid < mt) {
                #pragma unroll
                for (int p = 0; p < NPW; ++p) {
                    uint8_t bb = 0u;
                    #pragma unroll
                    for (int w = 0; w < 8; ++w) bb |= static_cast<uint8_t>(s_nz[tid][p * 8 + w] << w);
                    act_mask_u8[static_cast<int64_t>(off + mb + tid) * (H >> 3) + blockIdx.x * NPW + p] = bb;
                }
            }
            if (mb + MC < cnt) __syncthreads();
        }
        if (un < nu) __syncthreads();
    }
}

// Nano-768 specialized W1: keeps raw uint4 weights in 4 regs + on-the-fly FP4x2->half2 hardware decode
// -> 40 regs, 0 spills, 6,176 B SMEM -> 6 CTAs/SM across ALL T=2..32 (vs 96-reg 2 CTAs/SM on HEAD and
// 40-reg 6->3 CTA/SM cliff at T>=16 on Dec 22 baseline!).
// Round 4 adds optional look-ahead prefetch.global.L2 (Opus #1) and paired-row FP4 decode (Astra #1)
// with 0 register spills (40 regs, 6 CTAs/SM) and 0 bit differences.
template <int M_CHUNK = 4, bool SWZ = false, bool HAS_MASK = true, int H_CONST = 4096, bool USE_SC2 = false, bool BOUNDED = false, bool PREF_L2 = false, bool PAIR_ROW = false>
__global__ void __launch_bounds__(256, 6) moe_w1_n768_k(
    const __nv_bfloat16* __restrict__ x_latent,   // [T, 768]
    const int32_t* __restrict__ d_num_uniq,       // [1]
    const int32_t* __restrict__ uniq_ids,         // [<= total_slots]
    const int32_t* __restrict__ uniq_offs,        // [<= total_slots]
    const int32_t* __restrict__ uniq_cnts,        // [<= total_slots]
    const int32_t* __restrict__ gather_tok,       // [total_slots]
    const uint8_t* __restrict__ w1_data,          // [E, H, 384]
    const uint8_t* __restrict__ w1_scale,         // [E, H, 24]
    __nv_bfloat16* __restrict__ inter_out,        // [total_slots, H]
    float clamp_scale, float inv_clamp_scale,
    uint8_t* __restrict__ act_mask_u8 = nullptr,  // [total_slots, H / 8] when HAS_MASK
    const uint64_t* __restrict__ w1_sc2_u64 = nullptr) // [E, H] when USE_SC2
{
    constexpr int L   = 768;
    constexpr int NBK = 24;
    constexpr int VPR = 96; // L / 8 uint4 vectors per row
    constexpr int H   = H_CONST;

    int num_uniq = *d_num_uniq;
    int tid  = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int n    = blockIdx.x * 8 + warp;

    __align__(16) __shared__ __nv_bfloat16 s_x[M_CHUNK * L];
    __shared__ uint8_t s_nz[HAS_MASK ? M_CHUNK : 1][8];
    uint4* sx_u4 = reinterpret_cast<uint4*>(s_x);

    auto swz = [](int kv) -> int {
        if constexpr (!SWZ) return kv;
        return kv ^ ((kv >> 3) & 7);
    };

    int ui_end = BOUNDED ? num_uniq : ((static_cast<int>(blockIdx.y) < num_uniq) ? (static_cast<int>(blockIdx.y) + 1) : static_cast<int>(blockIdx.y));
    for (int ui = static_cast<int>(blockIdx.y); ui < ui_end; ui += static_cast<int>(gridDim.y)) {
    int expert_id = uniq_ids[ui];
    int off       = uniq_offs[ui];
    int cnt       = uniq_cnts[ui];

    uint4 wv_raw = make_uint4(0u, 0u, 0u, 0u);
    float sc = 0.0f;
    if (lane < NBK) {
        const int64_t row_idx = static_cast<int64_t>(expert_id) * H + n;
        const uint4* w_ptr    = reinterpret_cast<const uint4*>(w1_data + row_idx * (L >> 1));
        wv_raw = ld_cs_u4(w_ptr + lane);
        if constexpr (USE_SC2) {
            uint2 pk = ld_cs_u2(reinterpret_cast<const uint2*>(w1_sc2_u64 + row_idx));
            uint32_t base = pk.x & 0xFFu;
            uint32_t delta = (lane < 12) ? ((pk.x >> (8 + 2 * lane)) & 3u)
                                         : ((pk.y >> (2 * (lane - 12))) & 3u);
            sc = ue8m0_to_float(static_cast<uint8_t>(base + delta));
        } else {
            const uint8_t* s_ptr = w1_scale + row_idx * NBK;
            sc = ue8m0_to_float(ld_cs_u8(s_ptr + lane));
        }
    }

    if constexpr (BOUNDED && PREF_L2) {
        int ui_next = ui + static_cast<int>(gridDim.y);
        if (ui_next < num_uniq) {
            int ne = uniq_ids[ui_next];
            const int64_t nrow = static_cast<int64_t>(ne) * H + n;
            const uint8_t* nw  = w1_data + nrow * (L >> 1);
            if (lane == 0 || lane == 8 || lane == 16) {
                prefetch_global_l2(nw + lane * 16);
            } else if (lane == 24) {
                if constexpr (USE_SC2) prefetch_global_l2(w1_sc2_u64 + nrow);
                else                   prefetch_global_l2(w1_scale + nrow * NBK);
            }
        }
    }

    for (int m_base = 0; m_base < cnt; m_base += M_CHUNK) {
        int m_tile = (cnt - m_base < M_CHUNK) ? (cnt - m_base) : M_CHUNK;
        for (int v = tid; v < m_tile * VPR; v += 256) {
            int m  = v / VPR;
            int kv = v - m * VPR;
            sx_u4[m * VPR + kv] = ld_ca_u4(reinterpret_cast<const uint4*>(
                x_latent + static_cast<int64_t>(gather_tok[off + m_base + m]) * L) + kv);
        }
        __syncthreads();

        if constexpr (PAIR_ROW) {
            int m = 0;
            for (; m + 1 < m_tile; m += 2) {
                float acc0 = 0.0f, acc1 = 0.0f;
                if (lane < NBK) {
                    int kb0 = m * VPR + lane * 4;
                    int kb1 = (m + 1) * VPR + lane * 4;
                    float s0 = 0.0f, s1 = 0.0f;
                    dot_w4_nano768_pair(wv_raw.x, sx_u4[kb0 + 0], sx_u4[kb1 + 0], s0, s1);
                    dot_w4_nano768_pair(wv_raw.y, sx_u4[kb0 + 1], sx_u4[kb1 + 1], s0, s1);
                    dot_w4_nano768_pair(wv_raw.z, sx_u4[kb0 + 2], sx_u4[kb1 + 2], s0, s1);
                    dot_w4_nano768_pair(wv_raw.w, sx_u4[kb0 + 3], sx_u4[kb1 + 3], s0, s1);
                    acc0 = s0 * sc;
                    acc1 = s1 * sc;
                }
                float sum0 = warp_reduce_sum(acc0);
                float sum1 = warp_reduce_sum(acc1);
                if (lane == 0) {
                    float r0 = fmaxf(0.0f, clamp_scale * tanhf(sum0 * inv_clamp_scale));
                    float r1 = fmaxf(0.0f, clamp_scale * tanhf(sum1 * inv_clamp_scale));
                    __nv_bfloat16 o0 = __float2bfloat16(r0 * r0);
                    __nv_bfloat16 o1 = __float2bfloat16(r1 * r1);
                    inter_out[static_cast<int64_t>(off + m_base + m) * H + n] = o0;
                    inter_out[static_cast<int64_t>(off + m_base + m + 1) * H + n] = o1;
                    if constexpr (HAS_MASK) {
                        s_nz[m][warp]     = ((__bfloat16_as_ushort(o0) & 0x7FFFu) != 0u) ? 1u : 0u;
                        s_nz[m + 1][warp] = ((__bfloat16_as_ushort(o1) & 0x7FFFu) != 0u) ? 1u : 0u;
                    }
                }
            }
            if (m < m_tile) {
                float acc = 0.0f;
                if (lane < NBK) {
                    int kv_base = m * VPR + lane * 4;
                    float blk_sum = 0.0f;
                    blk_sum = dot_w4_nano768(wv_raw.x, sx_u4[kv_base + 0], blk_sum);
                    blk_sum = dot_w4_nano768(wv_raw.y, sx_u4[kv_base + 1], blk_sum);
                    blk_sum = dot_w4_nano768(wv_raw.z, sx_u4[kv_base + 2], blk_sum);
                    blk_sum = dot_w4_nano768(wv_raw.w, sx_u4[kv_base + 3], blk_sum);
                    acc = blk_sum * sc;
                }
                float sum = warp_reduce_sum(acc);
                if (lane == 0) {
                    float r = fmaxf(0.0f, clamp_scale * tanhf(sum * inv_clamp_scale));
                    __nv_bfloat16 out_v = __float2bfloat16(r * r);
                    inter_out[static_cast<int64_t>(off + m_base + m) * H + n] = out_v;
                    if constexpr (HAS_MASK) {
                        s_nz[m][warp] = ((__bfloat16_as_ushort(out_v) & 0x7FFFu) != 0u) ? 1u : 0u;
                    }
                }
            }
        } else {
            #pragma unroll 1
            for (int m = 0; m < m_tile; ++m) {
                float acc = 0.0f;
                if (lane < NBK) {
                    int kv_base = m * VPR + lane * 4;
                    float blk_sum = 0.0f;
                    blk_sum = dot_w4_nano768(wv_raw.x, sx_u4[kv_base + 0], blk_sum);
                    blk_sum = dot_w4_nano768(wv_raw.y, sx_u4[kv_base + 1], blk_sum);
                    blk_sum = dot_w4_nano768(wv_raw.z, sx_u4[kv_base + 2], blk_sum);
                    blk_sum = dot_w4_nano768(wv_raw.w, sx_u4[kv_base + 3], blk_sum);
                    acc = blk_sum * sc;
                }
                float sum = warp_reduce_sum(acc);
                if (lane == 0) {
                    float clamped = clamp_scale * tanhf(sum * inv_clamp_scale);
                    float r = fmaxf(0.0f, clamped);
                    __nv_bfloat16 out_v = __float2bfloat16(r * r);
                    inter_out[static_cast<int64_t>(off + m_base + m) * H + n] = out_v;
                    if constexpr (HAS_MASK) {
                        s_nz[m][warp] = ((__bfloat16_as_ushort(out_v) & 0x7FFFu) != 0u) ? 1u : 0u;
                    }
                }
            }
        }
        if constexpr (HAS_MASK) {
            __syncthreads();
            if (tid < m_tile) {
                uint8_t b = 0u;
                #pragma unroll
                for (int w = 0; w < 8; ++w) b |= static_cast<uint8_t>(s_nz[tid][w] << w);
                act_mask_u8[static_cast<int64_t>(off + m_base + tid) * (H >> 3) + blockIdx.x] = b;
            }
            if (m_base + M_CHUNK < cnt) __syncthreads();
        } else if (m_base + M_CHUNK < cnt) {
            __syncthreads();
        }
    }
    if constexpr (BOUNDED) {
        if (ui + static_cast<int>(gridDim.y) < num_uniq) __syncthreads();
    }
    }
}

// Zero-Sync Deduplicated W1 + Clamped Squared-ReLU for T = 2..32:
//   - Reads & decodes w1_data ONCE per unique expert regardless of cnt (1..32)!
//   - Preserves 24 KiB SMEM (4 CTAs/SM!) via m_base += 16 tiling for rare cnt > 16 experts!
// SINGLE_PASS_K is a template parameter rather than a runtime branch so the Nano
// (latent_dim <= 1024) instantiation does not pay the 2-pass register budget and
// stays at 48 regs/thread (4 CTAs/SM).
template <bool SINGLE_PASS_K>
__global__ void moe_grouped_mxfp4_w1_dedup_kernel(
    const __nv_bfloat16* __restrict__ x_latent,   // [T, 768]
    const int32_t* __restrict__ d_num_uniq,       // [1]
    const int32_t* __restrict__ uniq_ids,         // [<= total_slots]
    const int32_t* __restrict__ uniq_offs,        // [<= total_slots]
    const int32_t* __restrict__ uniq_cnts,        // [<= total_slots]
    const int32_t* __restrict__ gather_tok,       // [total_slots]
    const uint8_t* __restrict__ w1_data,          // [E, 4096, 384]
    const uint8_t* __restrict__ w1_scale,         // [E, 4096, 24]
    __nv_bfloat16* __restrict__ inter_out,        // [total_slots, 4096]
    int hidden_dim, int latent_dim,
    float clamp_scale, float inv_clamp_scale,
    uint8_t* __restrict__ act_mask_u8 = nullptr)  // optional [total_slots, hidden_dim / 8] (exclusive byte per CTA!)
{
    int ui = blockIdx.y;
    if (ui >= *d_num_uniq) return;

    int expert_id = uniq_ids[ui];
    int off       = uniq_offs[ui];
    int cnt       = uniq_cnts[ui];

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n0   = blockIdx.x * (blockDim.x >> 5);
    int n    = n0 + warp;

    // Support both Nano (latent_dim=768, 24 blks <= 32: register-cached fast path)
    // and Flash (latent_dim=1536, 48 blks: 2-pass K loop with M_CHUNK=8 so SMEM stays <= 24 KiB)!
    int num_blocks_k = latent_dim >> 5;
    constexpr bool single_pass_k = SINGLE_PASS_K;
    constexpr int m_chunk = single_pass_k ? 16 : 8;

    __half2 wf_h2[16];
    float sc = 0.0f;
    const int64_t row_idx = static_cast<int64_t>(expert_id) * hidden_dim + n;
    const uint4* w_ptr = reinterpret_cast<const uint4*>(w1_data + row_idx * (latent_dim >> 1));
    const uint8_t* s_ptr = w1_scale + row_idx * num_blocks_k;
    if constexpr (single_pass_k) {
        if (n < hidden_dim && lane < num_blocks_k) {
            uint4 wv = ld_cs_u4(w_ptr + lane);
            sc = ue8m0_to_float(ld_cs_u8(s_ptr + lane));
            const uint8_t* wb = reinterpret_cast<const uint8_t*>(&wv);
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                wf_h2[j] = decode_fp4x2_h2_hw(wb[j]);
            }
        }
    }

    // Dynamic shared memory: [min(T, m_chunk), latent_dim] BF16 (<= 24 KiB -> full occupancy!)
    extern __shared__ __nv_bfloat16 s_x_dyn[];
    __shared__ uint8_t s_nz[16][8];
    int vecs_per_row = latent_dim >> 3;
    uint4* sx_u4 = reinterpret_cast<uint4*>(s_x_dyn);
    const int mask_stride_u8 = hidden_dim >> 3;

    for (int m_base = 0; m_base < cnt; m_base += m_chunk) {
        int m_tile = (cnt - m_base < m_chunk) ? (cnt - m_base) : m_chunk;
        int total_vecs = m_tile * vecs_per_row;
        for (int v = threadIdx.x; v < total_vecs; v += blockDim.x) {
            int m  = v / vecs_per_row;
            int kv = v - m * vecs_per_row;
            int tok = gather_tok[off + m_base + m];
            const uint4* x_row = reinterpret_cast<const uint4*>(
                x_latent + static_cast<int64_t>(tok) * latent_dim);
            sx_u4[v] = ld_ca_u4(x_row + kv);
        }
        __syncthreads();

        if (n < hidden_dim) {
            if constexpr (single_pass_k) {
                for (int m = 0; m < m_tile; ++m) {
                    float acc = 0.0f;
                    if (lane < num_blocks_k) {
                        const uint4* xp_u4 = reinterpret_cast<const uint4*>(
                            s_x_dyn + static_cast<int64_t>(m) * latent_dim + lane * 32);
                        float blk_sum = 0.0f;
                        #pragma unroll
                        for (int c = 0; c < 4; ++c) {
                            uint4 xv = xp_u4[c];
                            const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
                            #pragma unroll
                            for (int j = 0; j < 4; ++j) {
                                float2 wf = __half22float2(wf_h2[c * 4 + j]);
                                float2 xf = __bfloat1622float2(x2[j]);
                                blk_sum = fmaf(wf.x, xf.x, blk_sum);
                                blk_sum = fmaf(wf.y, xf.y, blk_sum);
                            }
                        }
                        acc = blk_sum * sc;
                    }
                    float sum = warp_reduce_sum(acc);
                    if (lane == 0) {
                        float clamped = clamp_scale * tanhf(sum * inv_clamp_scale);
                        float r = fmaxf(0.0f, clamped);
                        __nv_bfloat16 out_v = __float2bfloat16(r * r);
                        inter_out[static_cast<int64_t>(off + m_base + m) * hidden_dim + n] = out_v;
                        if (act_mask_u8 != nullptr) {
                            s_nz[m][warp] = ((__bfloat16_as_ushort(out_v) & 0x7FFFu) != 0u) ? 1u : 0u;
                        }
                    }
                }
            } else {
                float acc_m[8];
                #pragma unroll
                for (int m = 0; m < 8; ++m) acc_m[m] = 0.0f;
                for (int bk = lane; bk < num_blocks_k; bk += 32) {
                    uint4 wv = ld_cs_u4(w_ptr + bk);
                    float sc_bk = ue8m0_to_float(ld_cs_u8(s_ptr + bk));
                    const uint8_t* wb = reinterpret_cast<const uint8_t*>(&wv);
                    #pragma unroll
                    for (int j = 0; j < 16; ++j) wf_h2[j] = decode_fp4x2_h2_hw(wb[j]);
                    for (int m = 0; m < m_tile; ++m) {
                        const uint4* xp_u4 = reinterpret_cast<const uint4*>(
                            s_x_dyn + static_cast<int64_t>(m) * latent_dim + bk * 32);
                        float blk_sum = 0.0f;
                        #pragma unroll
                        for (int c = 0; c < 4; ++c) {
                            uint4 xv = xp_u4[c];
                            const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
                            #pragma unroll
                            for (int j = 0; j < 4; ++j) {
                                float2 wf = __half22float2(wf_h2[c * 4 + j]);
                                float2 xf = __bfloat1622float2(x2[j]);
                                blk_sum = fmaf(wf.x, xf.x, blk_sum);
                                blk_sum = fmaf(wf.y, xf.y, blk_sum);
                            }
                        }
                        acc_m[m] = fmaf(blk_sum, sc_bk, acc_m[m]);
                    }
                }
                for (int m = 0; m < m_tile; ++m) {
                    float sum = warp_reduce_sum(acc_m[m]);
                    if (lane == 0) {
                        float clamped = clamp_scale * tanhf(sum * inv_clamp_scale);
                        float r = fmaxf(0.0f, clamped);
                        __nv_bfloat16 out_v = __float2bfloat16(r * r);
                        inter_out[static_cast<int64_t>(off + m_base + m) * hidden_dim + n] = out_v;
                        if (act_mask_u8 != nullptr) {
                            s_nz[m][warp] = ((__bfloat16_as_ushort(out_v) & 0x7FFFu) != 0u) ? 1u : 0u;
                        }
                    }
                }
            }
        }
        if (act_mask_u8 != nullptr) {
            __syncthreads();
            if (threadIdx.x < m_tile && n0 < hidden_dim) {
                uint8_t b = 0u;
                #pragma unroll
                for (int w = 0; w < 8; ++w) b |= static_cast<uint8_t>(s_nz[threadIdx.x][w] << w);
                act_mask_u8[static_cast<int64_t>(off + m_base + threadIdx.x) * mask_stride_u8 + blockIdx.x] = b;
            }
            if (m_base + m_chunk < cnt) __syncthreads();
        } else if (m_base + m_chunk < cnt) {
            __syncthreads();
        }
    }
}

// Flash R2 Phase 4B: 100%-Active Half-Warp MXFP4 W1 T=1 Kernel for Flash TP=4 (latent_dim=1536, 48 K32 blks)!
__global__ __launch_bounds__(256, 2) void moe_mxfp4_w1_clamped_relu2_flash1536_kernel_cutlass(
    const __nv_bfloat16* __restrict__ x_latent,   // [T, 1536]
    const int32_t* __restrict__ topk_ids,         // [T, 10]
    const uint8_t* __restrict__ w1_data,          // [E, hidden_dim, 768]
    const uint8_t* __restrict__ w1_scale,         // [E, hidden_dim, 48]
    __nv_bfloat16* __restrict__ inter_out,        // [T * 10, hidden_dim]
    int top_k, int num_experts, int hidden_dim,
    float clamp_scale, float inv_clamp_scale,
    uint32_t* __restrict__ act_mask)              // nullable [T * 10, hidden_dim / 32]
{
    constexpr int LATENT_DIM = 1536;
    constexpr int NUM_BLK_K  = 48;

    int slot = blockIdx.y;
    int t = slot / top_k;
    int expert_id = topk_ids[slot];
    if (expert_id < 0 || expert_id >= num_experts) return;

    int hw = threadIdx.x >> 4; // 0..15 half-warps
    int hl = threadIdx.x & 15; // 0..15 lanes/half-warp
    int n0 = blockIdx.x * 32;

    __shared__ float s_x[LATENT_DIM];
    __shared__ uint8_t s_nz[32];
    const __nv_bfloat16* x_row = x_latent + static_cast<int64_t>(t) * LATENT_DIM;
    for (int d = threadIdx.x; d < LATENT_DIM; d += blockDim.x) {
        s_x[d] = __bfloat162float(x_row[d]);
    }
    __syncthreads();

    #pragma unroll
    for (int ri = 0; ri < 2; ++ri) {
        int col_loc = hw + ri * 16;
        int n = n0 + col_loc;
        if (n < hidden_dim) {
            int64_t row_idx = static_cast<int64_t>(expert_id) * hidden_dim + n;
            const uint4* w_ptr   = reinterpret_cast<const uint4*>(w1_data + row_idx * (LATENT_DIM >> 1));
            const uint8_t* s_ptr = w1_scale + row_idx * NUM_BLK_K;

            float acc = 0.0f;
            #pragma unroll
            for (int p = 0; p < 3; ++p) {
                int bk = p * 16 + hl;
                uint4 wv = ld_cs_u4(w_ptr + bk);
                float sc = ue8m0_to_float(ld_cs_u8(s_ptr + bk));
                const uint8_t* wb = reinterpret_cast<const uint8_t*>(&wv);
                const float* xp = s_x + bk * 32;
                float blk_sum = 0.0f;
                #pragma unroll
                for (int j = 0; j < 16; ++j) {
                    float2 wf = decode_fp4x2_hw(wb[j]);
                    blk_sum = fmaf(wf.x, xp[2 * j],     blk_sum);
                    blk_sum = fmaf(wf.y, xp[2 * j + 1], blk_sum);
                }
                acc = fmaf(blk_sum, sc, acc);
            }

            acc += __shfl_xor_sync(0xffffffffu, acc, 8, 16);
            acc += __shfl_xor_sync(0xffffffffu, acc, 4, 16);
            acc += __shfl_xor_sync(0xffffffffu, acc, 2, 16);
            acc += __shfl_xor_sync(0xffffffffu, acc, 1, 16);
            if (hl == 0) {
                float clamped = clamp_scale * tanhf(acc * inv_clamp_scale);
                float r = fmaxf(0.0f, clamped);
                __nv_bfloat16 out_v = __float2bfloat16(r * r);
                inter_out[static_cast<int64_t>(slot) * hidden_dim + n] = out_v;
                if (act_mask != nullptr) {
                    s_nz[col_loc] = ((__bfloat16_as_ushort(out_v) & 0x7FFFu) != 0u) ? 1u : 0u;
                }
            }
        }
    }

    if (act_mask != nullptr) {
        __syncthreads();
        if (threadIdx.x == 0 && n0 < hidden_dim) {
            uint32_t word = 0u;
            #pragma unroll
            for (int b = 0; b < 32; ++b) word |= (static_cast<uint32_t>(s_nz[b]) << b);
            act_mask[static_cast<int64_t>(slot) * (hidden_dim >> 5) + blockIdx.x] = word;
        }
    }
}

// Flash R2 Phase 4B: 100%-Active Half-Warp MXFP4 W1 Dedup Kernel for Flash TP=4 (latent_dim=1536, 48 K32 blks)!
//   - 16 lanes/row (half-warp) x 3 K32 passes = 48 blocks -> 100% lane utilization (fixes 50% idle warp on pass 2!)
//   - 32 output rows/CTA (2 rows/half-warp) -> 4x fewer CTAs & 4x fewer x_latent SMEM reloads vs 8-row kernel!
//   - Single-pass SMEM up to M_CAP=16 (49,664 B -> 2 CTAs/SM) -> ZERO weight reloads even at C=4 (T=16)!
//   - Exclusive coalesced uint32_t act_mask store (0 atomics!)
template <int M_CAP>
__global__ __launch_bounds__(256, 2) void moe_grouped_mxfp4_w1_dedup_flash1536_kernel_cutlass(
    const __nv_bfloat16* __restrict__ x_latent,   // [T, 1536]
    const int32_t* __restrict__ d_num_uniq,       // [1]
    const int32_t* __restrict__ uniq_ids,         // [<= total_slots]
    const int32_t* __restrict__ uniq_offs,        // [<= total_slots]
    const int32_t* __restrict__ uniq_cnts,        // [<= total_slots]
    const int32_t* __restrict__ gather_tok,       // [total_slots]
    const uint8_t* __restrict__ w1_data,          // [E, hidden_dim, 768]
    const uint8_t* __restrict__ w1_scale,         // [E, hidden_dim, 48]
    __nv_bfloat16* __restrict__ inter_out,        // [total_slots, hidden_dim]
    int hidden_dim,
    float clamp_scale, float inv_clamp_scale,
    uint32_t* __restrict__ act_mask)              // nullable [total_slots, hidden_dim / 32]
{
    constexpr int LATENT_DIM = 1536;
    constexpr int NUM_BLK_K  = 48;
    constexpr int VECS_ROW   = LATENT_DIM >> 3; // 192 uint4s

    int ui = blockIdx.y;
    if (ui >= *d_num_uniq) return;

    int expert_id = uniq_ids[ui];
    int off       = uniq_offs[ui];
    int cnt       = uniq_cnts[ui];
    if (cnt <= 0) return;
    if (cnt > M_CAP) cnt = M_CAP;

    int hw = threadIdx.x >> 4; // 0..15 half-warps
    int hl = threadIdx.x & 15; // 0..15 lanes/half-warp
    int n0 = blockIdx.x * 32;

    extern __shared__ __nv_bfloat16 s_x_dyn[]; // [M_CAP, 1536] BF16
    __shared__ uint8_t s_nz[M_CAP][32];

    // Load all cnt <= M_CAP rows of x_latent ONCE into SMEM (reused across all 32 output rows!)
    uint4* sx_u4 = reinterpret_cast<uint4*>(s_x_dyn);
    int total_vecs = cnt * VECS_ROW;
    for (int v = threadIdx.x; v < total_vecs; v += blockDim.x) {
        int m  = v / VECS_ROW;
        int kv = v - m * VECS_ROW;
        int tok = gather_tok[off + m];
        const uint4* x_row = reinterpret_cast<const uint4*>(
            x_latent + static_cast<int64_t>(tok) * LATENT_DIM);
        sx_u4[v] = ld_ca_u4(x_row + kv);
    }
    __syncthreads();

    #pragma unroll
    for (int ri = 0; ri < 2; ++ri) {
        int col_loc = hw + ri * 16;
        int n = n0 + col_loc;
        if (n < hidden_dim) {
            const int64_t row_idx = static_cast<int64_t>(expert_id) * hidden_dim + n;
            const uint4* w_ptr   = reinterpret_cast<const uint4*>(w1_data + row_idx * (LATENT_DIM >> 1));
            const uint8_t* s_ptr = w1_scale + row_idx * NUM_BLK_K;

            if (cnt == 1) {
                float acc0 = 0.0f;
                #pragma unroll
                for (int p = 0; p < 3; ++p) {
                    int bk = p * 16 + hl;
                    uint4 wv = ld_cs_u4(w_ptr + bk);
                    float sc_bk = ue8m0_to_float(ld_cs_u8(s_ptr + bk));
                    const uint8_t* wb = reinterpret_cast<const uint8_t*>(&wv);
                    const uint4* xp0 = reinterpret_cast<const uint4*>(s_x_dyn + bk * 32);
                    float blk_sum = 0.0f;
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        uint4 xv0 = xp0[c];
                        const __nv_bfloat162* x20 = reinterpret_cast<const __nv_bfloat162*>(&xv0);
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            float2 wf = decode_fp4x2_hw(wb[c * 4 + j]);
                            float2 xf = __bfloat1622float2(x20[j]);
                            blk_sum = fmaf(wf.x, xf.x, blk_sum);
                            blk_sum = fmaf(wf.y, xf.y, blk_sum);
                        }
                    }
                    acc0 = fmaf(blk_sum, sc_bk, acc0);
                }
                acc0 += __shfl_xor_sync(0xffffffffu, acc0, 8, 16);
                acc0 += __shfl_xor_sync(0xffffffffu, acc0, 4, 16);
                acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2, 16);
                acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1, 16);
                if (hl == 0) {
                    float r = (acc0 > 0.0f) ? (clamp_scale * tanhf(acc0 * inv_clamp_scale)) : 0.0f;
                    __nv_bfloat16 out_v = __float2bfloat16(r * r);
                    inter_out[static_cast<int64_t>(off) * hidden_dim + n] = out_v;
                    if (act_mask != nullptr) {
                        s_nz[0][col_loc] = ((__bfloat16_as_ushort(out_v) & 0x7FFFu) != 0u) ? 1u : 0u;
                    }
                }
            } else if (cnt == 2) {
                float acc0 = 0.0f;
                float acc1 = 0.0f;
                #pragma unroll
                for (int p = 0; p < 3; ++p) {
                    int bk = p * 16 + hl;
                    uint4 wv = ld_cs_u4(w_ptr + bk);
                    float sc_bk = ue8m0_to_float(ld_cs_u8(s_ptr + bk));
                    const uint8_t* wb = reinterpret_cast<const uint8_t*>(&wv);
                    const uint4* xp0 = reinterpret_cast<const uint4*>(s_x_dyn + bk * 32);
                    const uint4* xp1 = reinterpret_cast<const uint4*>(s_x_dyn + LATENT_DIM + bk * 32);
                    float s0 = 0.0f, s1 = 0.0f;
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        uint4 xv0 = xp0[c];
                        uint4 xv1 = xp1[c];
                        const __nv_bfloat162* x20 = reinterpret_cast<const __nv_bfloat162*>(&xv0);
                        const __nv_bfloat162* x21 = reinterpret_cast<const __nv_bfloat162*>(&xv1);
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            float2 wf  = decode_fp4x2_hw(wb[c * 4 + j]);
                            float2 xf0 = __bfloat1622float2(x20[j]);
                            float2 xf1 = __bfloat1622float2(x21[j]);
                            s0 = fmaf(wf.x, xf0.x, s0);
                            s0 = fmaf(wf.y, xf0.y, s0);
                            s1 = fmaf(wf.x, xf1.x, s1);
                            s1 = fmaf(wf.y, xf1.y, s1);
                        }
                    }
                    acc0 = fmaf(s0, sc_bk, acc0);
                    acc1 = fmaf(s1, sc_bk, acc1);
                }
                acc0 += __shfl_xor_sync(0xffffffffu, acc0, 8, 16);
                acc0 += __shfl_xor_sync(0xffffffffu, acc0, 4, 16);
                acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2, 16);
                acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1, 16);
                acc1 += __shfl_xor_sync(0xffffffffu, acc1, 8, 16);
                acc1 += __shfl_xor_sync(0xffffffffu, acc1, 4, 16);
                acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2, 16);
                acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1, 16);
                if (hl == 0) {
                    float r0 = (acc0 > 0.0f) ? (clamp_scale * tanhf(acc0 * inv_clamp_scale)) : 0.0f;
                    __nv_bfloat16 o0 = __float2bfloat16(r0 * r0);
                    inter_out[static_cast<int64_t>(off) * hidden_dim + n] = o0;
                    float r1 = (acc1 > 0.0f) ? (clamp_scale * tanhf(acc1 * inv_clamp_scale)) : 0.0f;
                    __nv_bfloat16 o1 = __float2bfloat16(r1 * r1);
                    inter_out[static_cast<int64_t>(off + 1) * hidden_dim + n] = o1;
                    if (act_mask != nullptr) {
                        s_nz[0][col_loc] = ((__bfloat16_as_ushort(o0) & 0x7FFFu) != 0u) ? 1u : 0u;
                        s_nz[1][col_loc] = ((__bfloat16_as_ushort(o1) & 0x7FFFu) != 0u) ? 1u : 0u;
                    }
                }
            } else {
                float acc_m[M_CAP];
                #pragma unroll
                for (int m = 0; m < M_CAP; ++m) acc_m[m] = 0.0f;

                #pragma unroll
                for (int p = 0; p < 3; ++p) {
                    int bk = p * 16 + hl;
                    uint4 wv = ld_cs_u4(w_ptr + bk);
                    float sc_bk = ue8m0_to_float(ld_cs_u8(s_ptr + bk));
                    const uint8_t* wb = reinterpret_cast<const uint8_t*>(&wv);
                    __half2 wf_h2[16];
                    #pragma unroll
                    for (int j = 0; j < 16; ++j) wf_h2[j] = decode_fp4x2_h2_hw(wb[j]);

                    for (int m = 0; m < cnt; ++m) {
                        const uint4* xp_u4 = reinterpret_cast<const uint4*>(
                            s_x_dyn + static_cast<int64_t>(m) * LATENT_DIM + bk * 32);
                        float blk_sum = 0.0f;
                        #pragma unroll
                        for (int c = 0; c < 4; ++c) {
                            uint4 xv = xp_u4[c];
                            const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
                            #pragma unroll
                            for (int j = 0; j < 4; ++j) {
                                float2 wf = __half22float2(wf_h2[c * 4 + j]);
                                float2 xf = __bfloat1622float2(x2[j]);
                                blk_sum = fmaf(wf.x, xf.x, blk_sum);
                                blk_sum = fmaf(wf.y, xf.y, blk_sum);
                            }
                        }
                        acc_m[m] = fmaf(blk_sum, sc_bk, acc_m[m]);
                    }
                }

                for (int m = 0; m < cnt; ++m) {
                    float v = acc_m[m];
                    v += __shfl_xor_sync(0xffffffffu, v, 8, 16);
                    v += __shfl_xor_sync(0xffffffffu, v, 4, 16);
                    v += __shfl_xor_sync(0xffffffffu, v, 2, 16);
                    v += __shfl_xor_sync(0xffffffffu, v, 1, 16);
                    if (hl == 0) {
                        float r = (v > 0.0f) ? (clamp_scale * tanhf(v * inv_clamp_scale)) : 0.0f;
                        __nv_bfloat16 out_v = __float2bfloat16(r * r);
                        inter_out[static_cast<int64_t>(off + m) * hidden_dim + n] = out_v;
                        if (act_mask != nullptr) {
                            s_nz[m][col_loc] = ((__bfloat16_as_ushort(out_v) & 0x7FFFu) != 0u) ? 1u : 0u;
                        }
                    }
                }
            }
        }
    }

    if (act_mask != nullptr) {
        __syncthreads();
        if (threadIdx.x < cnt && n0 < hidden_dim) {
            uint32_t word = 0u;
            #pragma unroll
            for (int b = 0; b < 32; ++b) {
                word |= (static_cast<uint32_t>(s_nz[threadIdx.x][b]) << b);
            }
            act_mask[static_cast<int64_t>(off + threadIdx.x) * (hidden_dim >> 5) + blockIdx.x] = word;
        }
    }
}

// Zero-Sync Deduplicated W2 + Weighted FP32 Accum for T = 2..16:
//   - Reads w2_data ONCE for up to 8 tokens (chunked by 8 for cnt = 9..16 from L2)!
//   - 8 warps/block halves inter_in L2 traffic and launch overhead!
template <bool DETERMINISTIC = false>
__global__ void moe_grouped_mxfp4_w2_dedup_accum_kernel_cutlass(
    const __nv_bfloat16* __restrict__ inter_in,   // [total_slots, 4096]
    const int32_t* __restrict__ d_num_uniq,       // [1]
    const int32_t* __restrict__ uniq_ids,         // [<= total_slots]
    const int32_t* __restrict__ uniq_offs,        // [<= total_slots]
    const int32_t* __restrict__ uniq_cnts,        // [<= total_slots]
    const int32_t* __restrict__ gather_tok,       // [total_slots]
    const float* __restrict__ gather_wt,          // [total_slots]
    const uint8_t* __restrict__ w2_data,          // [E, 768, 2048]
    const uint8_t* __restrict__ w2_scale,         // [E, 768, 128]
    float* __restrict__ out_accum_f32,            // [T, 768]
    int hidden_dim, int latent_dim,
    float* __restrict__ split_out_f32 = nullptr)
{
    int ui = blockIdx.y;
    if (ui >= *d_num_uniq) return;

    int expert_id = uniq_ids[ui];
    int off       = uniq_offs[ui];
    int cnt       = uniq_cnts[ui];

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n    = blockIdx.x * (blockDim.x >> 5) + warp;
    if (n >= latent_dim) return;

    int num_blocks_k = hidden_dim >> 5; // 128
    int64_t row_idx  = static_cast<int64_t>(expert_id) * latent_dim + n;
    const uint4* w_ptr   = reinterpret_cast<const uint4*>(w2_data + row_idx * (hidden_dim >> 1));
    const uint8_t* s_ptr = w2_scale + row_idx * num_blocks_k;

    for (int m0 = 0; m0 < cnt; m0 += 8) {
        int m_tile = (cnt - m0 < 8) ? (cnt - m0) : 8;
        float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

        for (int bk = lane; bk < num_blocks_k; bk += 32) {
            uint4 wv = ld_cs_u4(w_ptr + bk);
            float sc = ue8m0_to_float(ld_cs_u8(s_ptr + bk));
            const uint8_t* wb = reinterpret_cast<const uint8_t*>(&wv);

            __half2 wf_h2[16];
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                wf_h2[j] = decode_fp4x2_h2_hw(wb[j]);
            }

            for (int m = 0; m < m_tile; ++m) {
                const uint4* xp = reinterpret_cast<const uint4*>(
                    inter_in + static_cast<int64_t>(off + m0 + m) * hidden_dim + bk * 32);
                float blk_sum = 0.0f;
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    uint4 xv = ld_ca_u4(xp + c);
                    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        float2 wf = __half22float2(wf_h2[c * 4 + j]);
                        float2 xf = __bfloat1622float2(x2[j]);
                        blk_sum = fmaf(wf.x, xf.x, blk_sum);
                        blk_sum = fmaf(wf.y, xf.y, blk_sum);
                    }
                }
                acc[m] = fmaf(blk_sum, sc, acc[m]);
            }
        }

        for (int m = 0; m < m_tile; ++m) {
            float sum = warp_reduce_sum(acc[m]);
            if (lane == 0) {
                if constexpr (DETERMINISTIC) {
                    split_out_f32[static_cast<int64_t>(off + m0 + m) * latent_dim + n] = sum;
                } else {
                    int tok = gather_tok[off + m0 + m];
                    float wt = gather_wt[off + m0 + m];
                    atomicAdd(&out_accum_f32[static_cast<int64_t>(tok) * latent_dim + n], sum * wt);
                }
            }
        }
    }
}

// P0.4: GPU-Scheduled Pipelined Mixed-Tile (BM=64/32/16, BK_W=256 / BK_A=64) cp.async
//       Direct In-Register MXFP4 -> BF16 Tensor Core Grouped MoE Prefill!
//   - BK_W = 256 -> 128 contiguous bytes/row of packed MXFP4 = 100% 128B DRAM/L2 coalescing (4x less sector waste!)
//   - BK_A = 64  -> 2-stage cp.async double-buffering of A inside each BK_W=256 super-tile!
//   - ZERO CPU-GPU syncs (GPU histogram + prefix scan + mixed-tile emission)
//   - 1 x WARPS_N warp layout -> 4x MMA reuse per FP4 decode (at BM=64)!
//   - Expert-grouped L2 raster (blockIdx.x = n_tile, blockIdx.y = tile_idx) -> 12x less L2 traffic on inter_in!
//   - Zero-atomic deterministic FP32 weighted combine via o_grouped!
constexpr int MOE_SMALL_MAX_M = 8;

struct MoeTcTile {
    int32_t expert_id;
    int32_t row_off;
    int32_t m_cnt;
};
__global__ void moe_prefill_bucket_tiles_kernel_cutlass(
    const int32_t* __restrict__ topk_ids, // [total_slots]
    int total_slots, int E,
    int32_t* __restrict__ d_cur,          // [E]
    int32_t* __restrict__ d_counts,       // [4]: n_small, n_t64, n_t32, n_t16
    int32_t* __restrict__ d_small_ids,
    int32_t* __restrict__ d_small_offs,
    int32_t* __restrict__ d_small_cnts,
    MoeTcTile* __restrict__ d_t64,
    MoeTcTile* __restrict__ d_t32,
    MoeTcTile* __restrict__ d_t16)
{
    __shared__ int32_t s_cnt[512];
    int tid = threadIdx.x;
    for (int e = tid; e < E; e += blockDim.x) s_cnt[e] = 0;
    __syncthreads();

    for (int s = tid; s < total_slots; s += blockDim.x) {
        int e = topk_ids[s];
        if (e >= 0 && e < E) atomicAdd(&s_cnt[e], 1);
    }
    __syncthreads();

    if (tid == 0) {
        int off = 0;
        int n_small = 0, n64 = 0, n32 = 0, n16 = 0;
        for (int e = 0; e < E; ++e) {
            int c = s_cnt[e];
            d_cur[e] = off;
            if (c > 0) {
                if (c <= MOE_SMALL_MAX_M) {
                    d_small_ids[n_small]  = e;
                    d_small_offs[n_small] = off;
                    d_small_cnts[n_small] = c;
                    n_small++;
                } else {
                    int rem = c;
                    int cur_off = off;
                    while (rem > 32) {
                        int m = (rem >= 64) ? 64 : rem;
                        d_t64[n64++] = MoeTcTile{e, cur_off, m};
                        cur_off += m;
                        rem -= m;
                    }
                    if (rem > 16) {
                        int m = (rem >= 32) ? 32 : rem;
                        d_t32[n32++] = MoeTcTile{e, cur_off, m};
                        cur_off += m;
                        rem -= m;
                    }
                    if (rem > 0) {
                        d_t16[n16++] = MoeTcTile{e, cur_off, rem};
                    }
                }
                off += c;
            }
        }
        d_counts[0] = n_small;
        d_counts[1] = n64;
        d_counts[2] = n32;
        d_counts[3] = n16;
    }
}

__global__ void moe_prefill_scatter_kernel_cutlass(
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    int total_slots, int top_k, int E,
    int32_t* __restrict__ d_cur,
    int32_t* __restrict__ gather_tok,
    float* __restrict__ gather_wt,
    int32_t* __restrict__ slot_to_pos)
{
    int s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= total_slots) return;
    int e = topk_ids[s];
    if (e >= 0 && e < E) {
        int dst = atomicAdd(&d_cur[e], 1);
        gather_tok[dst] = s / top_k;
        if (gather_wt) gather_wt[dst] = topk_weights[s];
        slot_to_pos[s]  = dst;
    } else {
        slot_to_pos[s] = -1;
    }
}

// Small-count (cnt <= 8) W1 & W2 reading device count d_counts[0] (zero CPU sync) and writing o_grouped!
__global__ void moe_grouped_mxfp4_w1_small_dev_kernel_cutlass(
    const __nv_bfloat16* __restrict__ x_in,
    const int32_t* __restrict__ d_num_small,
    const int32_t* __restrict__ small_e_ids,
    const int32_t* __restrict__ small_offs,
    const int32_t* __restrict__ small_cnts,
    const uint8_t* __restrict__ w1_data,
    const uint8_t* __restrict__ w1_scale,
    __nv_bfloat16* __restrict__ inter_out,
    int hidden_dim, int latent_dim,
    float clamp_scale, float inv_clamp_scale,
    const int32_t* __restrict__ gather_idx = nullptr)
{
    const int num_small = *d_num_small;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n    = blockIdx.x * (blockDim.x >> 5) + warp;
    const int num_blocks_k = latent_dim / 32;

    __shared__ __nv_bfloat16 s_x[MOE_SMALL_MAX_M][1536];
    for (int si = blockIdx.y; si < num_small; si += gridDim.y) {
        int expert_id = small_e_ids[si];
        int off       = small_offs[si];
        int cnt       = small_cnts[si];

        int total_x = cnt * latent_dim;
        for (int idx = threadIdx.x; idx < total_x; idx += blockDim.x) {
            int m = idx / latent_dim;
            int d = idx - m * latent_dim;
            int src_row = gather_idx ? gather_idx[off + m] : (off + m);
            s_x[m][d] = x_in[static_cast<int64_t>(src_row) * latent_dim + d];
        }
        __syncthreads();
        if (n < hidden_dim) {
            float acc[MOE_SMALL_MAX_M];
            #pragma unroll
            for (int m = 0; m < MOE_SMALL_MAX_M; ++m) acc[m] = 0.0f;

            int64_t row_idx = static_cast<int64_t>(expert_id) * hidden_dim + n;
            const uint4* w_ptr = reinterpret_cast<const uint4*>(w1_data + row_idx * (latent_dim / 2));
            const uint8_t* s_ptr = w1_scale + row_idx * num_blocks_k;
            for (int bk = lane; bk < num_blocks_k; bk += 32) {
                uint4 wv = ld_cs_u4(w_ptr + bk);
                float sc = ue8m0_to_float(ld_cs_u8(s_ptr + bk));
                const uint8_t* wb = reinterpret_cast<const uint8_t*>(&wv);
                __half2 wf_h2[16];
                #pragma unroll
                for (int j = 0; j < 16; ++j) wf_h2[j] = decode_fp4x2_h2_hw(wb[j]);
                for (int m = 0; m < cnt; ++m) {
                    const __nv_bfloat162* xp2 = reinterpret_cast<const __nv_bfloat162*>(&s_x[m][bk * 32]);
                    float blk_sum = 0.0f;
                    #pragma unroll
                    for (int j = 0; j < 16; ++j) {
                        float2 wf = __half22float2(wf_h2[j]);
                        float2 xf = __bfloat1622float2(xp2[j]);
                        blk_sum = fmaf(wf.x, xf.x, blk_sum);
                        blk_sum = fmaf(wf.y, xf.y, blk_sum);
                    }
                    acc[m] = fmaf(blk_sum, sc, acc[m]);
                }
            }
            for (int m = 0; m < cnt; ++m) {
                float sum = warp_reduce_sum(acc[m]);
                if (lane == 0) {
                    float clamped = clamp_scale * tanhf(sum * inv_clamp_scale);
                    float r = fmaxf(0.0f, clamped);
                    inter_out[static_cast<int64_t>(off + m) * hidden_dim + n] = __float2bfloat16(r * r);
                }
            }
        }
        __syncthreads();
    }
}

__global__ void moe_grouped_mxfp4_w2_small_dev_kernel_cutlass(
    const __nv_bfloat16* __restrict__ inter_in,
    const int32_t* __restrict__ d_num_small,
    const int32_t* __restrict__ small_e_ids,
    const int32_t* __restrict__ small_offs,
    const int32_t* __restrict__ small_cnts,
    const uint8_t* __restrict__ w2_data,
    const uint8_t* __restrict__ w2_scale,
    __nv_bfloat16* __restrict__ o_grouped,
    int hidden_dim, int latent_dim)
{
    int si = blockIdx.y;
    if (si >= *d_num_small) return;

    int expert_id = small_e_ids[si];
    int off       = small_offs[si];
    int cnt       = small_cnts[si];

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n    = blockIdx.x * (blockDim.x >> 5) + warp;
    if (n >= latent_dim) return;

    int num_blocks_k = hidden_dim / 32;
    int64_t row_idx = static_cast<int64_t>(expert_id) * latent_dim + n;
    const uint4* w_ptr   = reinterpret_cast<const uint4*>(w2_data + row_idx * (hidden_dim / 2));
    const uint8_t* s_ptr = w2_scale + row_idx * num_blocks_k;

    float acc[MOE_SMALL_MAX_M];
    #pragma unroll
    for (int m = 0; m < MOE_SMALL_MAX_M; ++m) acc[m] = 0.0f;

    for (int bk = lane; bk < num_blocks_k; bk += 32) {
        uint4 wv = ld_cs_u4(w_ptr + bk);
        float sc = ue8m0_to_float(ld_cs_u8(s_ptr + bk));
        const uint8_t* wb = reinterpret_cast<const uint8_t*>(&wv);
        __half2 wf_h2[16];
        #pragma unroll
        for (int j = 0; j < 16; ++j) wf_h2[j] = decode_fp4x2_h2_hw(wb[j]);

        for (int m = 0; m < cnt; ++m) {
            const uint4* xp = reinterpret_cast<const uint4*>(
                inter_in + static_cast<int64_t>(off + m) * hidden_dim + bk * 32);
            float blk_sum = 0.0f;
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                uint4 xv = ld_ca_u4(xp + c);
                const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 wf = __half22float2(wf_h2[c * 4 + j]);
                    float2 xf = __bfloat1622float2(x2[j]);
                    blk_sum = fmaf(wf.x, xf.x, blk_sum);
                    blk_sum = fmaf(wf.y, xf.y, blk_sum);
                }
            }
            acc[m] = fmaf(blk_sum, sc, acc[m]);
        }
    }
    for (int m = 0; m < cnt; ++m) {
        float sum = warp_reduce_sum(acc[m]);
        if (lane == 0) {
            o_grouped[static_cast<int64_t>(off + m) * latent_dim + n] = __float2bfloat16(sum);
        }
    }
}

// Pipelined 2-Stage cp.async Direct MXFP4 -> BF16 Tensor Core Grouped Kernel!
//   BK_W = 256 (128 contiguous bytes/row of MXFP4 -> 100% 128B DRAM/L2 cache-line coalescing!)
//   BK_A = 64  (2-stage cp.async double-buffering of A stepped 4x inside each BK_W=256 tile!)
//   IS_W1=true : W1 [E, 4096, 768], BN=64 or 128, fused clamped_relu2(16.0)
//   IS_W1=false: W2 [E, 768, 4096], BN=64, contiguous BF16x2 store to o_grouped!
template <int BM, int BN, int WARPS_N, bool IS_W1>
__global__ void moe_mxfp4_tc_pipelined_kernel_cutlass(
    const __nv_bfloat16* __restrict__ A_grouped, // [valid_slots, K]
    const int32_t* __restrict__ d_num_tiles,     // [1]
    const MoeTcTile* __restrict__ tiles,         // [num_tiles]
    const uint8_t* __restrict__ W_data,          // [E, N, K/2]
    const uint8_t* __restrict__ W_scale,         // [E, N, K/32]
    __nv_bfloat16* __restrict__ C_out,           // [valid_slots, N]
    int N, int K,
    float clamp_scale, float inv_clamp_scale)
{
    constexpr int BK_W    = 256; // 128 contiguous bytes of packed MXFP4 per row (8 MX blocks!)
    constexpr int BK_A    = 64;  // 4 sub-steps per BK_W super-tile
    constexpr int THREADS = WARPS_N * 32;
    constexpr int M_FRAGS = BM / 16;

    int n_tile   = blockIdx.x;
    int tile_idx = blockIdx.y;
    if (tile_idx >= *d_num_tiles) return;
    int n_base = n_tile * BN;
    if (n_base >= N) return;

    MoeTcTile tile = tiles[tile_idx];
    int expert_id  = tile.expert_id;
    int row_off    = tile.row_off;
    int m_cnt      = tile.m_cnt;

    int tid  = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int g    = lane >> 2; // 0..7
    int t    = lane & 3;  // 0..3

    __shared__ __nv_bfloat16 s_A[2][BM][BK_A + 8]; // bank-conflict-free stride 72
    __shared__ uint8_t       s_W[BN][BK_W / 2];    // BN x 128 B (100% 128B coalesced!)
    __shared__ float         s_S[BN][BK_W / 32];   // BN x 8 UE8M0 scales

    float acc[M_FRAGS][2][4];
    #pragma unroll
    for (int mf = 0; mf < M_FRAGS; ++mf) {
        acc[mf][0][0] = 0.0f; acc[mf][0][1] = 0.0f; acc[mf][0][2] = 0.0f; acc[mf][0][3] = 0.0f;
        acc[mf][1][0] = 0.0f; acc[mf][1][1] = 0.0f; acc[mf][1][2] = 0.0f; acc[mf][1][3] = 0.0f;
    }

    const int num_blocks_k = K >> 5;
    const int64_t exp_w_base = static_cast<int64_t>(expert_id) * N * (K >> 1);
    const int64_t exp_s_base = static_cast<int64_t>(expert_id) * N * num_blocks_k;

    auto issue_A = [&](int st, int k_abs) {
        constexpr int A_VECS = BM * (BK_A / 8);
        #pragma unroll
        for (int idx = tid; idx < A_VECS; idx += THREADS) {
            int am = idx >> 3;
            int ac = idx & 7;
            bool pred = (am < m_cnt) && ((k_abs + ac * 8) < K);
            const void* src = pred
                ? static_cast<const void*>(A_grouped + static_cast<int64_t>(row_off + am) * K + k_abs + ac * 8)
                : static_cast<const void*>(A_grouped);
            cp_async_cg_16(&s_A[st][am][ac * 8], src, pred);
        }
    };

    auto issue_W_and_S = [&](int k_super) {
        int bk0 = k_super >> 5;
        // 8 consecutive threads read 8 consecutive uint4s = 128 contiguous bytes of ONE weight row!
        constexpr int W_VECS = BN * 8;
        #pragma unroll
        for (int idx = tid; idx < W_VECS; idx += THREADS) {
            int wn = idx >> 3;
            int wc = idx & 7;
            int n_abs = n_base + wn;
            bool pred = (n_abs < N) && (((k_super >> 1) + wc * 16) < (K >> 1));
            const void* src = pred
                ? static_cast<const void*>(W_data + exp_w_base + static_cast<int64_t>(n_abs) * (K >> 1) + (k_super >> 1) + wc * 16)
                : static_cast<const void*>(W_data);
            cp_async_cg_16_l2<256>(&s_W[wn][wc * 16], src, pred);
        }
        // 8 consecutive threads read 8 contiguous scale bytes of ONE weight row!
        constexpr int S_ELEMS = BN * 8;
        #pragma unroll
        for (int idx = tid; idx < S_ELEMS; idx += THREADS) {
            int sn = idx >> 3;
            int sb = idx & 7;
            int n_abs = n_base + sn;
            s_S[sn][sb] = (n_abs < N && (bk0 + sb) < num_blocks_k)
                ? ue8m0_to_float(ld_cs_u8(W_scale + exp_s_base + static_cast<int64_t>(n_abs) * num_blocks_k + bk0 + sb))
                : 0.0f;
        }
    };

    const int n0 = warp * 16 + g;
    const int n1 = warp * 16 + 8 + g;

    for (int k_super = 0; k_super < K; k_super += BK_W) {
        // Load W[BN, 128B] + S[BN, 8] + first sub-tile A[BM, 64] asynchronously in one batch!
        issue_W_and_S(k_super);
        issue_A(0, k_super);
        cp_async_commit();

        #pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            int cur = sub & 1;
            int nxt = cur ^ 1;
            if (sub + 1 < 4) {
                issue_A(nxt, k_super + (sub + 1) * BK_A);
                cp_async_commit();
                cp_async_wait<1>();
            } else {
                cp_async_wait<0>();
            }
            __syncthreads();

            #pragma unroll 1
            for (int blk = 0; blk < 2; ++blk) {
                int s_idx = sub * 2 + blk;
                float sc0 = s_S[n0][s_idx];
                float sc1 = s_S[n1][s_idx];

                #pragma unroll
                for (int kh = 0; kh < 2; ++kh) {
                    int wb = s_idx * 16 + kh * 8 + t;
                    uint32_t b0_0 = decode_fp4x2_to_bf162_u32(s_W[n0][wb],     sc0);
                    uint32_t b1_0 = decode_fp4x2_to_bf162_u32(s_W[n0][wb + 4], sc0);
                    uint32_t b0_1 = decode_fp4x2_to_bf162_u32(s_W[n1][wb],     sc1);
                    uint32_t b1_1 = decode_fp4x2_to_bf162_u32(s_W[n1][wb + 4], sc1);

                    int k_off = blk * 32 + kh * 16 + 2 * t;
                    #pragma unroll
                    for (int mf = 0; mf < M_FRAGS; ++mf) {
                        int m0 = mf * 16;
                        uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_A[cur][m0 + g    ][k_off    ]);
                        uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_A[cur][m0 + g + 8][k_off    ]);
                        uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_A[cur][m0 + g    ][k_off + 8]);
                        uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_A[cur][m0 + g + 8][k_off + 8]);

                        mma_m16n8k16_bf16(acc[mf][0][0], acc[mf][0][1], acc[mf][0][2], acc[mf][0][3],
                                          a0, a1, a2, a3, b0_0, b1_0);
                        mma_m16n8k16_bf16(acc[mf][1][0], acc[mf][1][1], acc[mf][1][2], acc[mf][1][3],
                                          a0, a1, a2, a3, b0_1, b1_1);
                    }
                }
            }
            __syncthreads();
        }
    }

    // Epilogue: vectorized BF16x2 contiguous stores (fused clamped_relu2 for W1; direct store for W2!)
    auto post_f = [&](float v) -> float {
        if constexpr (IS_W1) {
            float c = clamp_scale * tanhf(v * inv_clamp_scale);
            float r = fmaxf(0.0f, c);
            return r * r;
        } else {
            return v;
        }
    };

    #pragma unroll
    for (int ns = 0; ns < 2; ++ns) {
        int col = n_base + warp * 16 + ns * 8 + 2 * t;
        if (col + 1 < N) {
            #pragma unroll
            for (int mf = 0; mf < M_FRAGS; ++mf) {
                int r0 = mf * 16 + g;
                int r1 = r0 + 8;
                if (r0 < m_cnt) {
                    __nv_bfloat162 out2 = __floats2bfloat162_rn(post_f(acc[mf][ns][0]), post_f(acc[mf][ns][1]));
                    *reinterpret_cast<__nv_bfloat162*>(
                        C_out + static_cast<int64_t>(row_off + r0) * N + col) = out2;
                }
                if (r1 < m_cnt) {
                    __nv_bfloat162 out2 = __floats2bfloat162_rn(post_f(acc[mf][ns][2]), post_f(acc[mf][ns][3]));
                    *reinterpret_cast<__nv_bfloat162*>(
                        C_out + static_cast<int64_t>(row_off + r1) * N + col) = out2;
                }
            }
        }
    }
}

// Zero-Atomic Deterministic FP32 Weighted Top-10 Combine: out_latent[t, :] = sum_k wt[t,k] * o_grouped[pos[t,k], :]
__global__ void moe_combine_grouped_kernel_cutlass(
    const __nv_bfloat16* __restrict__ o_grouped,  // [valid_slots, L]
    const int32_t* __restrict__ slot_to_pos,      // [T * 10]
    const float* __restrict__ topk_weights,       // [T * 10]
    __nv_bfloat16* __restrict__ out_latent,       // [T, L]
    int T, int top_k, int L)
{
    int t = blockIdx.x;
    if (t >= T) return;

    __shared__ int32_t s_pos[16];
    __shared__ float   s_wt[16];
    if (threadIdx.x < top_k) {
        s_pos[threadIdx.x] = slot_to_pos[t * top_k + threadIdx.x];
        s_wt[threadIdx.x]  = topk_weights[t * top_k + threadIdx.x];
    }
    __syncthreads();

    int pairs = L >> 1; // 768 / 2 = 384 BF16x2 pairs
    __nv_bfloat162* dst2 = reinterpret_cast<__nv_bfloat162*>(out_latent + static_cast<int64_t>(t) * L);

    for (int d = threadIdx.x; d < pairs; d += blockDim.x) {
        float sum_x = 0.0f, sum_y = 0.0f;
        #pragma unroll
        for (int k = 0; k < 10; ++k) {
            int pos = s_pos[k];
            if (pos >= 0) {
                float w = s_wt[k];
                const __nv_bfloat162* src2 = reinterpret_cast<const __nv_bfloat162*>(
                    o_grouped + static_cast<int64_t>(pos) * L);
                float2 vf = __bfloat1622float2(src2[d]);
                sum_x = fmaf(w, vf.x, sum_x);
                sum_y = fmaf(w, vf.y, sum_y);
            }
        }
        dst2[d] = __floats2bfloat162_rn(sum_x, sum_y);
    }
}

// Opt-in fixed-order FP32 combine over [top_k slots] x [split_k K-slices].
// Note: sums splits unweighted per expert then applies fmaf(weight, slot_sum, tot);
// verify model quality against stock in addition to repeatability.
__global__ void moe_combine_split_f32_kernel(
    const float* __restrict__ split_out_f32,     // [total_slots * split_k, L]
    const int32_t* __restrict__ slot_to_pos,     // optional [T * top_k]; nullptr => identity
    const int32_t* __restrict__ topk_ids,        // [T * top_k]
    const float* __restrict__ topk_weights,      // [T * top_k]
    float* __restrict__ out_accum_f32,           // optional [T, L]
    __nv_bfloat16* __restrict__ out_latent,      // [T, L]
    int T, int top_k, int num_experts, int split_k, int L,
    bool skip_f32_to_bf16)
{
    int t = blockIdx.y;
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T) return;

    __shared__ int32_t s_pos[16];
    __shared__ float   s_wt[16];
    if (threadIdx.x < top_k && threadIdx.x < 16) {
        int s = t * top_k + threadIdx.x;
        int e = topk_ids[s];
        bool ok = (e >= 0 && e < num_experts);
        if (ok && slot_to_pos == nullptr) {
            int row_base = t * top_k;
            for (int prev = row_base; prev < s; ++prev) {
                if (topk_ids[prev] == e) { ok = false; break; }
            }
        }
        s_pos[threadIdx.x] = ok ? (slot_to_pos ? slot_to_pos[s] : s) : -1;
        s_wt[threadIdx.x]  = ok ? topk_weights[s] : 0.0f;
    }
    __syncthreads();
    if (n >= L) return;

    float tot = 0.0f;
    for (int k = 0; k < top_k; ++k) {
        int pos = s_pos[k];
        if (pos >= 0) {
            float slot_sum = 0.0f;
            int64_t base = static_cast<int64_t>(pos) * split_k;
            for (int sp = 0; sp < split_k; ++sp) {
                slot_sum += split_out_f32[(base + sp) * L + n];
            }
            tot = fmaf(s_wt[k], slot_sum, tot);
        }
    }
    int64_t out_idx = static_cast<int64_t>(t) * L + n;
    if (out_accum_f32 != nullptr) out_accum_f32[out_idx] = tot;
    if (!skip_f32_to_bf16) out_latent[out_idx] = __float2bfloat16(tot);
}

// ============================================================================
// Round 2 Bet 1A: Strict BF16 Routed MoE Prefill v2
//   - BK_W = 128, BK_A = 64: 2-stage cp.async double-buffering for BOTH A and W+S!
//     SMEM = 36 KiB (BM=64) / 40.5 KiB (BM=80) -> 2 resident CTAs/SM!
//   - 1 KiB SMEM FP4x2->BF16x2 LUT + hoisted UE8M0 BF16x2 + 1-insn HMUL2.BF16_V2!
//   - Unified Expert-Major (m_sub, n_tile, exp_idx) queue: 1 launch per W1/W2,
//     m_sub=0 & m_sub=1 co-scheduled for 100% L2 weight reuse (eliminates 2nd DRAM sweep!)
// ============================================================================
struct MoeExpertSpan {
    int32_t expert_id;
    int32_t row_off;
    int32_t m_total;
};

__global__ void moe_prefill_bucket_v2_kernel_cutlass(
    const int32_t* __restrict__ topk_ids, // [total_slots]
    int total_slots, int E, int small_max,
    int32_t* __restrict__ d_cur,          // [E]
    int32_t* __restrict__ d_counts,       // [2]: n_small, n_tc
    int32_t* __restrict__ d_small_ids,
    int32_t* __restrict__ d_small_offs,
    int32_t* __restrict__ d_small_cnts,
    MoeExpertSpan* __restrict__ d_tc_spans)
{
    __shared__ int32_t s_cnt[512];
    int tid = threadIdx.x;
    for (int e = tid; e < E; e += blockDim.x) s_cnt[e] = 0;
    __syncthreads();

    for (int s = tid; s < total_slots; s += blockDim.x) {
        int e = topk_ids[s];
        if (e >= 0 && e < E) atomicAdd(&s_cnt[e], 1);
    }
    __syncthreads();

    if (tid == 0) {
        int off = 0;
        int n_small = 0, n_tc = 0;
        for (int e = 0; e < E; ++e) {
            int c = s_cnt[e];
            d_cur[e] = off;
            if (c > 0) {
                if (c <= small_max) {
                    d_small_ids[n_small]  = e;
                    d_small_offs[n_small] = off;
                    d_small_cnts[n_small] = c;
                    n_small++;
                } else {
                    d_tc_spans[n_tc++] = MoeExpertSpan{e, off, c};
                }
                off += c;
            }
        }
        d_counts[0] = n_small;
        d_counts[1] = n_tc;
    }
}

__device__ __forceinline__ void ldmatrix_m8n8_x4_b16(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr)
{
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared::cta.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(smem_addr)
    );
}

template <int BM, int BN, int WARPS_N, bool IS_W1>
__global__ __launch_bounds__(256, 2) void moe_mxfp4_tc_v2_kernel_cutlass(
    const __nv_bfloat16* __restrict__ A_grouped, // [valid_slots, K]
    const int32_t* __restrict__ d_num_tc,        // [1]
    const MoeExpertSpan* __restrict__ spans,     // [num_tc]
    const uint8_t* __restrict__ W_data,          // [E, N, K/2]
    const uint8_t* __restrict__ W_scale,         // [E, N, K/32]
    __nv_bfloat16* __restrict__ C_out,           // [valid_slots, N]
    int N, int K,
    float clamp_scale, float inv_clamp_scale)
{
    constexpr int BK_W    = 128; // 64B packed FP4/row = 4 MX blocks/row -> double-buffered!
    constexpr int BK_A    = 64;  // 2 sub-steps per BK_W slab
    constexpr int THREADS = WARPS_N * 32;
    constexpr int M_FRAGS = BM / 16;

    int exp_idx = blockIdx.z;
    if (exp_idx >= *d_num_tc) return;
    int n_tile = blockIdx.y;
    int n_base = n_tile * BN;
    if (n_base >= N) return;

    MoeExpertSpan span = spans[exp_idx];
    int m_sub_start = blockIdx.x * BM;
    if (m_sub_start >= span.m_total) return;

    int tid  = threadIdx.x; // 0..255
    int warp = tid >> 5;    // 0..7
    int lane = tid & 31;    // 0..31
    int g    = lane >> 2;   // 0..7
    int t    = lane & 3;    // 0..3

    __align__(16) __shared__ __nv_bfloat16 s_A[2][BM][BK_A + 8]; // 18,432 B (BM=64) / 23,040 B (BM=80)
    __align__(16) __shared__ uint8_t       s_W[2][BN][BK_W / 2]; // 16,384 B (2 stages x 128 x 64B)
    __align__(16) __shared__ uint8_t       s_S[2][BN][BK_W / 32];//  1,024 B (2 stages x 128 x 4B)
    __shared__ uint32_t                    s_fp4_lut[256];       //  1,024 B

    // Populate exact 256-entry FP4x2 -> unscaled BF16x2 LUT once per CTA (1 thread/entry!)
    for (int i = tid; i < 256; i += THREADS) {
        float2 wf = decode_fp4x2_hw(static_cast<uint8_t>(i));
        __nv_bfloat162 b2 = __floats2bfloat162_rn(wf.x, wf.y);
        s_fp4_lut[i] = *reinterpret_cast<uint32_t*>(&b2);
    }

    const int expert_id    = span.expert_id;
    const int num_blocks_k = K >> 5;
    const int num_steps    = K >> 6; // K / 64 (12 for W1, 64 for W2)
    const int64_t exp_w_base = static_cast<int64_t>(expert_id) * N * (K >> 1);
    const int64_t exp_s_base = static_cast<int64_t>(expert_id) * N * num_blocks_k;

    const int n0 = warp * 16 + g;
    const int n1 = warp * 16 + 8 + g;

    auto issue_W_and_S = [&](int w_st, int k_slab) {
        int bk0 = k_slab >> 5;
        // 4 consecutive threads read 4 x 16B = 64 contiguous bytes of ONE weight row!
        constexpr int W_VECS = BN * 4;
        #pragma unroll
        for (int idx = tid; idx < W_VECS; idx += THREADS) {
            int wn = idx >> 2;
            int wc = idx & 3;
            int n_abs = n_base + wn;
            bool pred = (n_abs < N) && (((k_slab >> 1) + wc * 16) < (K >> 1));
            const void* src = pred
                ? static_cast<const void*>(W_data + exp_w_base + static_cast<int64_t>(n_abs) * (K >> 1) + (k_slab >> 1) + wc * 16)
                : static_cast<const void*>(W_data);
            cp_async_cg_16_l2<256>(&s_W[w_st][wn][wc * 16], src, pred);
        }
        // 128 threads issue 128 x 4B cp.async.ca for 4 contiguous UE8M0 scales per row!
        if (tid < BN) {
            int n_abs = n_base + tid;
            bool pred = (n_abs < N) && (bk0 + 3 < num_blocks_k);
            const void* src = pred
                ? static_cast<const void*>(W_scale + exp_s_base + static_cast<int64_t>(n_abs) * num_blocks_k + bk0)
                : static_cast<const void*>(W_scale);
            cp_async_ca_4(&s_S[w_st][tid][0], src, pred);
        }
    };

    for (int m_sub_off = m_sub_start; m_sub_off < span.m_total; m_sub_off += gridDim.x * BM) {
        int row_off = span.row_off + m_sub_off;
        int m_cnt   = span.m_total - m_sub_off;
        if (m_cnt > BM) m_cnt = BM;
        int active_frags = (m_cnt + 15) >> 4;

        auto issue_A = [&](int a_st, int k_abs) {
            constexpr int A_VECS = BM * (BK_A / 8);
            #pragma unroll
            for (int idx = tid; idx < A_VECS; idx += THREADS) {
                int am = idx >> 3;
                int ac = idx & 7;
                bool pred = (am < m_cnt) && ((k_abs + ac * 8) < K);
                const void* src = pred
                    ? static_cast<const void*>(A_grouped + static_cast<int64_t>(row_off + am) * K + k_abs + ac * 8)
                    : static_cast<const void*>(A_grouped);
                cp_async_cg_16(&s_A[a_st][am][ac * 8], src, pred);
            }
        };

        float acc[M_FRAGS][2][4];
        #pragma unroll
        for (int mf = 0; mf < M_FRAGS; ++mf) {
            acc[mf][0][0] = 0.0f; acc[mf][0][1] = 0.0f; acc[mf][0][2] = 0.0f; acc[mf][0][3] = 0.0f;
            acc[mf][1][0] = 0.0f; acc[mf][1][1] = 0.0f; acc[mf][1][2] = 0.0f; acc[mf][1][3] = 0.0f;
        }

        // Prime 2-stage cp.async pipeline: G_0 (A_0 + W/S slab 0) and G_1 (A_1 + W/S slab 1)!
        issue_A(0, 0);
        issue_W_and_S(0, 0);
        cp_async_commit();

        if (num_steps > 1) {
            issue_A(1, BK_A);
            if (BK_W < K) issue_W_and_S(1, BK_W);
            cp_async_commit();
        }

        for (int step = 0; step < num_steps; ++step) {
            if (step + 1 < num_steps) {
                cp_async_wait<1>();
            } else {
                cp_async_wait<0>();
            }
            __syncthreads();

            int a_st = step & 1;
            int w_st = (step >> 1) & 1;
            int sub  = step & 1; // 0 = first 64 K of BK_W=128 slab, 1 = second 64 K

            #pragma unroll 1
            for (int blk = 0; blk < 2; ++blk) {
                int s_idx = sub * 2 + blk; // 0..3 inside BK_W=128 slab
                __nv_bfloat162 sc0_2 = ue8m0_to_bf162(s_S[w_st][n0][s_idx]);
                __nv_bfloat162 sc1_2 = ue8m0_to_bf162(s_S[w_st][n1][s_idx]);

                #pragma unroll
                for (int kh = 0; kh < 2; ++kh) {
                    int wb_in = kh * 8 + t;
                    int wb0 = ((s_idx ^ (n0 & 3)) << 4) + wb_in;
                    int wb1 = ((s_idx ^ (n1 & 3)) << 4) + wb_in;
                    uint32_t b0_0 = scale_bf162_u32(s_fp4_lut[s_W[w_st][n0][wb0    ]], sc0_2);
                    uint32_t b1_0 = scale_bf162_u32(s_fp4_lut[s_W[w_st][n0][wb0 + 4]], sc0_2);
                    uint32_t b0_1 = scale_bf162_u32(s_fp4_lut[s_W[w_st][n1][wb1    ]], sc1_2);
                    uint32_t b1_1 = scale_bf162_u32(s_fp4_lut[s_W[w_st][n1][wb1 + 4]], sc1_2);

                    const int r_ldm = lane & 15;
                    const int k_ldm = blk * 32 + kh * 16 + ((lane >> 4) & 1) * 8;
                    #pragma unroll
                    for (int mf = 0; mf < M_FRAGS; ++mf) {
                        if (mf < active_frags) {
                            int m0 = mf * 16;
                            uint32_t a0, a1, a2, a3;
                            ldmatrix_m8n8_x4_b16(a0, a1, a2, a3, &s_A[a_st][m0 + r_ldm][k_ldm]);

                            mma_m16n8k16_bf16(acc[mf][0][0], acc[mf][0][1], acc[mf][0][2], acc[mf][0][3],
                                              a0, a1, a2, a3, b0_0, b1_0);
                            mma_m16n8k16_bf16(acc[mf][1][0], acc[mf][1][1], acc[mf][1][2], acc[mf][1][3],
                                              a0, a1, a2, a3, b0_1, b1_1);
                        }
                    }
                }
            }
            __syncthreads();

            int nxt_step = step + 2;
            if (nxt_step < num_steps) {
                issue_A(nxt_step & 1, nxt_step * BK_A);
                if ((nxt_step & 1) == 1) {
                    int nxt_slab_idx = (nxt_step + 1) >> 1;
                    int nxt_k_slab   = nxt_slab_idx * BK_W;
                    if (nxt_k_slab < K) {
                        issue_W_and_S(nxt_slab_idx & 1, nxt_k_slab);
                    }
                }
                cp_async_commit();
            }
        }

        auto post_f = [&](float v) -> float {
            if constexpr (IS_W1) {
                if (v <= 0.0f) return 0.0f;
                float c = clamp_scale * tanhf(v * inv_clamp_scale);
                return c * c;
            } else {
                return v;
            }
        };

        #pragma unroll
        for (int ns = 0; ns < 2; ++ns) {
            int col = n_base + warp * 16 + ns * 8 + 2 * t;
            if (col + 1 < N) {
                #pragma unroll
                for (int mf = 0; mf < M_FRAGS; ++mf) {
                    if (mf < active_frags) {
                        int r0 = mf * 16 + g;
                        int r1 = r0 + 8;
                        if (r0 < m_cnt) {
                            __nv_bfloat162 out2 = __floats2bfloat162_rn(post_f(acc[mf][ns][0]), post_f(acc[mf][ns][1]));
                            *reinterpret_cast<__nv_bfloat162*>(
                                C_out + static_cast<int64_t>(row_off + r0) * N + col) = out2;
                        }
                        if (r1 < m_cnt) {
                            __nv_bfloat162 out2 = __floats2bfloat162_rn(post_f(acc[mf][ns][2]), post_f(acc[mf][ns][3]));
                            *reinterpret_cast<__nv_bfloat162*>(
                                C_out + static_cast<int64_t>(row_off + r1) * N + col) = out2;
                        }
                    }
                }
            }
        }
        __syncthreads();
    }
}

__global__ void test_fp4_lut_parity_kernel_cutlass(int32_t* d_mismatches) {
    __shared__ uint32_t s_lut[256];
    int tid = threadIdx.x;
    float2 wf = decode_fp4x2_hw(static_cast<uint8_t>(tid));
    __nv_bfloat162 b2 = __floats2bfloat162_rn(wf.x, wf.y);
    s_lut[tid] = *reinterpret_cast<uint32_t*>(&b2);
    __syncthreads();

    int e = blockIdx.x; // 0..255
    int b = tid;        // 0..255
    if (e == 255) return; // UE8M0 NaN sentinel
    uint32_t ref = decode_fp4x2_to_bf162_u32(static_cast<uint8_t>(b), ue8m0_to_float(static_cast<uint8_t>(e)));
    uint32_t got = scale_bf162_u32(s_lut[b], ue8m0_to_bf162(static_cast<uint8_t>(e)));
    if (ref != got) {
        // Check if both are +0/-0 or subnormal FTZ diff at e==0
        __nv_bfloat162 r2 = *reinterpret_cast<__nv_bfloat162*>(&ref);
        __nv_bfloat162 g2 = *reinterpret_cast<__nv_bfloat162*>(&got);
        float2 rf = __bfloat1622float2(r2);
        float2 gf = __bfloat1622float2(g2);
        if (rf.x != gf.x || rf.y != gf.y) {
            if (!(e == 0 && fabsf(rf.x - gf.x) < 1e-36f && fabsf(rf.y - gf.y) < 1e-36f)) {
                atomicAdd(d_mismatches, 1);
            }
        }
    }
}

// ============================================================================
// Round 2 Bet 1B (Opt-In Experimental): Native Blackwell QMMA.SF.16832
//   Mixed E4M3 (activation) x E2M1 (packed MXFP4 weight) MoE Prefill!
//   - Zero-PRMT 4-insn expand_e2m1_even_odd: (x<<2)&0x3c3c3c3c, (x>>2)&0x3c3c3c3c
//   - Matching within-block-32 even/odd permutation: perm(orig) = ((orig&1)<<4)|(orig>>1)
//   - W1 input quantized & permuted ONCE before top-10 routing (10x less quant work!)
//   - Fused W1 ClampedReLU2(16) -> permuted E4M3 + UE8M0 epilogue (halves inter_scratch DRAM!)
//   - 100% zero extra VRAM (reuses inter_scratch & x_grouped_scratch!)
// ============================================================================

// Mandatory Single-Warp Impulse Test verifying exact QMMA.SF.16832 K-indexing,
// 4-insn expand_e2m1_even_odd, even/odd A-permutation, and UE8M0 scale_vec::1X selectors!
__global__ void test_qmma_mxf8f4_impulse_kernel_cutlass(int32_t* d_mismatches) {
    int lane = threadIdx.x & 31;
    int g    = lane >> 2; // 0..7
    int t    = lane & 3;  // 0..3

    __shared__ uint8_t s_A_perm[16][32]; // permuted E4M3 activations
    __shared__ uint8_t s_W_pack[8][16];  // packed E2M1 weights (32 nibbles = 16 bytes/row)
    __shared__ float   s_C[16][8];

    // Test 1: Sweep all 32 K positions with unique row/col/scale impulses!
    // Use A[m, k] = (m==m_t && k==k_t) ? 2.0 : 0.0 (E4M3), W[n, k] = (n==n_t && k==k_t) ? 1.5 : 0.0 (E2M1=0x3)
    // Scale A: row m_t gets 2^+2 (129), others 2^-2 (125); Scale B: col n_t gets 2^+1 (128), others 2^-3 (124)
    // Expected C[m_t, n_t] = (2.0 * 4.0) * (1.5 * 2.0) = 24.0; all other 127 entries == 0.0!
    for (int k_t = 0; k_t < 32; ++k_t) {
        int m_t = (k_t * 5 + 3) & 15;
        int n_t = (k_t * 3 + 1) & 7;
        for (int idx = lane; idx < 16 * 32; idx += 32) {
            s_A_perm[idx >> 5][idx & 31] = 0;
        }
        for (int idx = lane; idx < 8 * 16; idx += 32) {
            s_W_pack[idx >> 4][idx & 15] = 0;
        }
        __syncwarp();
        if (lane == 0) {
            int perm_k = ((k_t & 1) << 4) | (k_t >> 1);
            s_A_perm[m_t][perm_k] = __nv_fp8_e4m3(2.0f).__x;
            // E2M1 encoding for +1.5 is 0x3 (sign=0, exp=01, mant=1 -> 1.5)
            uint8_t nib = 0x3u;
            s_W_pack[n_t][k_t >> 1] = (k_t & 1) ? (nib << 4) : nib;
        }
        __syncwarp();

        uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_A_perm[g    ][4 * t     ]);
        uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_A_perm[g + 8][4 * t     ]);
        uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_A_perm[g    ][16 + 4 * t]);
        uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_A_perm[g + 8][16 + 4 * t]);

        uint32_t x  = *reinterpret_cast<const uint32_t*>(&s_W_pack[g][4 * t]);
        constexpr uint32_t mask = 0x3c3c3c3cu;
        uint32_t b0 = (x << 2) & mask;
        uint32_t b1 = (x >> 2) & mask;

        // Put contrasting poison scales in ignored bytes & ignored threads!
        uint8_t sa0 = (g == m_t) ? 129u : 125u;
        uint8_t sa1 = (g + 8 == m_t) ? 129u : 125u;
        uint8_t sb0 = (g == n_t) ? 128u : 124u;
        uint32_t sfA = (t == 0) ? (0x78787800u | sa0) : ((t == 1) ? (0x78787800u | sa1) : 0x70707070u);
        uint32_t sfB = (t == 0) ? (0x78787800u | sb0) : 0x70707070u;

        // Test all 4 byte-selector positions (BA=BB=0,1,2,3) by shifting scale into byte (k_t & 3)!
        int sel = k_t & 3;
        if (sel == 1) {
            sfA = (t == 0) ? (0x78780078u | (static_cast<uint32_t>(sa0) << 8))
                : ((t == 1) ? (0x78780078u | (static_cast<uint32_t>(sa1) << 8)) : 0x70707070u);
            sfB = (t == 0) ? (0x78780078u | (static_cast<uint32_t>(sb0) << 8)) : 0x70707070u;
        } else if (sel == 2) {
            sfA = (t == 0) ? (0x78007878u | (static_cast<uint32_t>(sa0) << 16))
                : ((t == 1) ? (0x78007878u | (static_cast<uint32_t>(sa1) << 16)) : 0x70707070u);
            sfB = (t == 0) ? (0x78007878u | (static_cast<uint32_t>(sb0) << 16)) : 0x70707070u;
        } else if (sel == 3) {
            sfA = (t == 0) ? (0x00787878u | (static_cast<uint32_t>(sa0) << 24))
                : ((t == 1) ? (0x00787878u | (static_cast<uint32_t>(sa1) << 24)) : 0x70707070u);
            sfB = (t == 0) ? (0x00787878u | (static_cast<uint32_t>(sb0) << 24)) : 0x70707070u;
        }

        float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (sel == 0)      mma_mxf8f4_m16n8k32<0, 0, 0, 0>(d, a0, a1, a2, a3, b0, b1, sfA, sfB);
        else if (sel == 1) mma_mxf8f4_m16n8k32<1, 0, 1, 0>(d, a0, a1, a2, a3, b0, b1, sfA, sfB);
        else if (sel == 2) mma_mxf8f4_m16n8k32<2, 0, 2, 0>(d, a0, a1, a2, a3, b0, b1, sfA, sfB);
        else               mma_mxf8f4_m16n8k32<3, 0, 3, 0>(d, a0, a1, a2, a3, b0, b1, sfA, sfB);

        s_C[g    ][2 * t    ] = d[0];
        s_C[g    ][2 * t + 1] = d[1];
        s_C[g + 8][2 * t    ] = d[2];
        s_C[g + 8][2 * t + 1] = d[3];
        __syncwarp();

        for (int idx = lane; idx < 128; idx += 32) {
            int r = idx >> 3;
            int c = idx & 7;
            float exp_v = (r == m_t && c == n_t) ? 24.0f : 0.0f;
            if (fabsf(s_C[r][c] - exp_v) > 1e-4f) {
                atomicAdd(d_mismatches, 1);
            }
        }
        __syncwarp();
    }
}

// Quantize x_latent [T, L=768] BF16 -> permuted E4M3 [T, 768] + UE8M0 scales [T, 24] ONCE before top-10 routing!
// Grid: T blocks, 128 threads (4 warps); each warp handles 6 blocks of 32 (24 blocks total).
__global__ void moe_quantize_x_mxfp8_perm_kernel_cutlass(
    const __nv_bfloat16* __restrict__ x_in,   // [T, L]
    uint8_t* __restrict__ x_fp8_perm,         // [T, L]
    uint8_t* __restrict__ x_scale,            // [T, L/32]
    int T, int L)
{
    int t = blockIdx.x;
    if (t >= T) return;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int num_blks = L >> 5;

    const __nv_bfloat16* row_in = x_in + static_cast<int64_t>(t) * L;
    uint8_t* row_q = x_fp8_perm + static_cast<int64_t>(t) * L;
    uint8_t* row_s = x_scale + static_cast<int64_t>(t) * num_blks;

    __shared__ uint8_t s_perm[4][32];
    for (int blk = warp; blk < num_blks; blk += 4) {
        float v = __bfloat162float(row_in[blk * 32 + lane]);
        float amax = fabsf(v);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        }
        uint8_t e = 127u;
        float inv = 1.0f;
        ue8m0_from_amax_e4m3(amax, e, inv);
        uint8_t q = __nv_fp8_e4m3(fminf(fmaxf(v * inv, -448.0f), 448.0f)).__x;
        int perm_i = ((lane & 1) << 4) | (lane >> 1);
        s_perm[warp][perm_i] = q;
        __syncwarp();
        // Coalesced 32-byte write!
        row_q[blk * 32 + lane] = s_perm[warp][lane];
        if (lane == 0) row_s[blk] = e;
    }
}

// Gather pre-quantized permuted E4M3 [T, L] + UE8M0 scales [T, L/32] into contiguous expert-sorted slots!
__global__ void moe_gather_mxfp8_perm_kernel_cutlass(
    const uint8_t* __restrict__ x_fp8_in,     // [T, L]
    const uint8_t* __restrict__ x_sc_in,      // [T, L/32]
    const int32_t* __restrict__ gather_tok,   // [valid_slots]
    uint8_t* __restrict__ x_fp8_out,          // [valid_slots, L]
    uint8_t* __restrict__ x_sc_out,           // [valid_slots, L/32]
    int valid_slots, int L)
{
    int slot = blockIdx.x;
    if (slot >= valid_slots) return;
    int tok = gather_tok[slot];
    int tid = threadIdx.x;

    const uint4* src_q = reinterpret_cast<const uint4*>(x_fp8_in + static_cast<int64_t>(tok) * L);
    uint4* dst_q       = reinterpret_cast<uint4*>(x_fp8_out + static_cast<int64_t>(slot) * L);
    int n_vec = L >> 4; // 768 / 16 = 48 uint4s
    for (int i = tid; i < n_vec; i += blockDim.x) {
        dst_q[i] = src_q[i];
    }
    int n_blks = L >> 5; // 24 scale bytes
    if (tid < n_blks) {
        x_sc_out[static_cast<int64_t>(slot) * n_blks + tid] = x_sc_in[static_cast<int64_t>(tok) * n_blks + tid];
    }
}

// Native Blackwell QMMA.SF.16832 (E4M3 x E2M1) Unified Expert-Major Grouped MoE Kernel!
//   BK = 128 (4 x k32 QMMA steps per 2-stage cp.async slab!)
//   IS_W1=true : fused ClampedReLU2(16) -> permuted E4M3 + UE8M0 epilogue (zero extra pass!)
//   IS_W1=false: direct BF16x2 store to o_grouped!
template <int BM, int BN, int WARPS_N, bool IS_W1>
__global__ __launch_bounds__(256, 2) void moe_mxfp4_qmma_kernel_cutlass(
    const uint8_t* __restrict__ A_fp8_perm,      // [valid_slots, K] permuted E4M3
    const uint8_t* __restrict__ A_scale,         // [valid_slots, K/32] UE8M0
    const int32_t* __restrict__ d_num_tc,        // [1]
    const MoeExpertSpan* __restrict__ spans,     // [num_tc]
    const uint8_t* __restrict__ W_data,          // [E, N, K/2] packed E2M1
    const uint8_t* __restrict__ W_scale,         // [E, N, K/32] UE8M0
    void* __restrict__ C_out,                    // IS_W1: uint8_t* [slots, N] | !IS_W1: __nv_bfloat16* [slots, N]
    uint8_t* __restrict__ C_scale,               // IS_W1: uint8_t* [slots, N/32] | !IS_W1: nullptr
    int N, int K,
    float clamp_scale, float inv_clamp_scale)
{
    constexpr int BK      = 128; // 4 MX blocks of 32 per cp.async stage
    constexpr int THREADS = WARPS_N * 32;
    constexpr int M_FRAGS = BM / 16;

    int exp_idx = blockIdx.z;
    if (exp_idx >= *d_num_tc) return;
    int n_tile = blockIdx.y;
    int n_base = n_tile * BN;
    if (n_base >= N) return;

    MoeExpertSpan span = spans[exp_idx];
    int m_sub_start = blockIdx.x * BM;
    if (m_sub_start >= span.m_total) return;

    int tid  = threadIdx.x; // 0..255
    int warp = tid >> 5;    // 0..7
    int lane = tid & 31;    // 0..31
    int g    = lane >> 2;   // 0..7
    int t    = lane & 3;    // 0..3

    // Shared memory union: Mainloop buffers (48.75 KiB at BM=96, 16B-aligned rows -> 0 bank conflicts, 2 CTAs/SM!)
    __align__(16) __shared__ union {
        struct {
            uint8_t s_A[2][BM][BK + 16];      // 27,648 B (BM=96, stride 144: 16B aligned, 36 banks -> 0 conflicts!)
            uint8_t s_W[2][BN][BK / 2 + 16];  // 20,480 B (stride 80: 16B aligned, 20 banks -> 0 conflicts!)
            uint8_t s_SA[2][BM][BK / 32];     //    768 B (BM=96)
            uint8_t s_SW[2][BN][BK / 32];     //  1,024 B
        } main;
        struct {
            float   s_val[16][BN];            //  8,192 B (16 rows x 128 cols FP32)
            uint8_t s_q[16][BN];              //  2,048 B (16 rows x 128 cols permuted E4M3)
        } epi;
        struct {
            float   s_amax[M_FRAGS][8][16];   //  3,072 B (bank-conflict-free paired-warp amax)
            uint8_t s_q[BM][BN + 16];         // 13,824 B (16B aligned, stride 144 = 36 banks)
        } epi_pair;
    } smem;

    const int expert_id    = span.expert_id;
    const int num_blocks_k = K >> 5;
    const int num_slabs    = K >> 7; // K / 128 (6 for W1, 32 for W2)
    const int64_t exp_w_base = static_cast<int64_t>(expert_id) * N * (K >> 1);
    const int64_t exp_s_base = static_cast<int64_t>(expert_id) * N * num_blocks_k;

    const int n0 = warp * 16 + g;
    const int n1 = warp * 16 + 8 + g;

    auto issue_W_and_SW = [&](int st, int k_slab) {
        int bk0 = k_slab >> 5;
        constexpr int W_VECS = BN * 4;
        #pragma unroll
        for (int idx = tid; idx < W_VECS; idx += THREADS) {
            int wn = idx >> 2;
            int wc = idx & 3;
            int n_abs = n_base + wn;
            bool pred = (n_abs < N) && (((k_slab >> 1) + wc * 16) < (K >> 1));
            const void* src = pred
                ? static_cast<const void*>(W_data + exp_w_base + static_cast<int64_t>(n_abs) * (K >> 1) + (k_slab >> 1) + wc * 16)
                : static_cast<const void*>(W_data);
            cp_async_cg_16_l2<256>(&smem.main.s_W[st][wn][wc * 16], src, pred);
        }
        if (tid < BN) {
            int n_abs = n_base + tid;
            bool pred = (n_abs < N) && (bk0 + 3 < num_blocks_k);
            const void* src = pred
                ? static_cast<const void*>(W_scale + exp_s_base + static_cast<int64_t>(n_abs) * num_blocks_k + bk0)
                : static_cast<const void*>(W_scale);
            cp_async_ca_4(&smem.main.s_SW[st][tid][0], src, pred);
        }
    };

    for (int m_sub_off = m_sub_start; m_sub_off < span.m_total; m_sub_off += gridDim.x * BM) {
        int row_off = span.row_off + m_sub_off;
        int m_cnt   = span.m_total - m_sub_off;
        if (m_cnt > BM) m_cnt = BM;
        int active_frags = (m_cnt + 15) >> 4;

        auto issue_A_and_SA = [&](int st, int k_slab) {
            int bk0 = k_slab >> 5;
            // 8 consecutive threads read 8 x 16B = 128B of ONE activation row!
            constexpr int A_VECS = BM * 8;
            #pragma unroll
            for (int idx = tid; idx < A_VECS; idx += THREADS) {
                int am = idx >> 3;
                int ac = idx & 7;
                bool pred = (am < m_cnt) && ((k_slab + ac * 16) < K);
                const void* src = pred
                    ? static_cast<const void*>(A_fp8_perm + static_cast<int64_t>(row_off + am) * K + k_slab + ac * 16)
                    : static_cast<const void*>(A_fp8_perm);
                cp_async_cg_16(&smem.main.s_A[st][am][ac * 16], src, pred);
            }
            if (tid < BM) {
                bool pred = (tid < m_cnt) && (bk0 + 3 < num_blocks_k);
                const void* src = pred
                    ? static_cast<const void*>(A_scale + static_cast<int64_t>(row_off + tid) * num_blocks_k + bk0)
                    : static_cast<const void*>(A_scale);
                cp_async_ca_4(&smem.main.s_SA[st][tid][0], src, pred);
            }
        };

        float acc[M_FRAGS][2][4];
        #pragma unroll
        for (int mf = 0; mf < M_FRAGS; ++mf) {
            acc[mf][0][0] = 0.0f; acc[mf][0][1] = 0.0f; acc[mf][0][2] = 0.0f; acc[mf][0][3] = 0.0f;
            acc[mf][1][0] = 0.0f; acc[mf][1][1] = 0.0f; acc[mf][1][2] = 0.0f; acc[mf][1][3] = 0.0f;
        }

        // Prime 2-stage cp.async pipeline (slab 0 and slab 1)
        issue_A_and_SA(0, 0);
        issue_W_and_SW(0, 0);
        cp_async_commit();

        if (num_slabs > 1) {
            issue_A_and_SA(1, BK);
            issue_W_and_SW(1, BK);
            cp_async_commit();
        }

        for (int slab = 0; slab < num_slabs; ++slab) {
            if (slab + 1 < num_slabs) cp_async_wait<1>();
            else                      cp_async_wait<0>();
            __syncthreads();

            int st = slab & 1;

            // Load 4-byte packed UE8M0 weight scales ONCE per BK=128 slab!
            uint32_t sfB0 = (t == 0) ? *reinterpret_cast<const uint32_t*>(&smem.main.s_SW[st][n0][0]) : 0x7f7f7f7fu;
            uint32_t sfB1 = (t == 0) ? *reinterpret_cast<const uint32_t*>(&smem.main.s_SW[st][n1][0]) : 0x7f7f7f7fu;

            uint32_t sfA_f[M_FRAGS];
            #pragma unroll
            for (int mf = 0; mf < M_FRAGS; ++mf) {
                int m0 = mf * 16;
                if (t == 0)      sfA_f[mf] = *reinterpret_cast<const uint32_t*>(&smem.main.s_SA[st][m0 + g    ][0]);
                else if (t == 1) sfA_f[mf] = *reinterpret_cast<const uint32_t*>(&smem.main.s_SA[st][m0 + g + 8][0]);
                else             sfA_f[mf] = 0x7f7f7f7fu;
            }

            constexpr uint32_t E2M1_MASK = 0x3c3c3c3cu;

            auto run_k32 = [&](auto k_tag) {
                constexpr int ks = decltype(k_tag)::value; // 0..3
                int wb = ks * 16 + 4 * t;
                uint32_t x0 = *reinterpret_cast<const uint32_t*>(&smem.main.s_W[st][n0][wb]);
                uint32_t x1 = *reinterpret_cast<const uint32_t*>(&smem.main.s_W[st][n1][wb]);
                uint32_t b0_0 = (x0 << 2) & E2M1_MASK;
                uint32_t b1_0 = (x0 >> 2) & E2M1_MASK;
                uint32_t b0_1 = (x1 << 2) & E2M1_MASK;
                uint32_t b1_1 = (x1 >> 2) & E2M1_MASK;

                int ka = ks * 32 + 4 * t;
                #pragma unroll
                for (int mf = 0; mf < M_FRAGS; ++mf) {
                    if (mf < active_frags) {
                        int m0 = mf * 16;
                        uint32_t a0 = *reinterpret_cast<const uint32_t*>(&smem.main.s_A[st][m0 + g    ][ka     ]);
                        uint32_t a1 = *reinterpret_cast<const uint32_t*>(&smem.main.s_A[st][m0 + g + 8][ka     ]);
                        uint32_t a2 = *reinterpret_cast<const uint32_t*>(&smem.main.s_A[st][m0 + g    ][ka + 16]);
                        uint32_t a3 = *reinterpret_cast<const uint32_t*>(&smem.main.s_A[st][m0 + g + 8][ka + 16]);

                        mma_mxf8f4_m16n8k32<ks, 0, ks, 0>(acc[mf][0], a0, a1, a2, a3, b0_0, b1_0, sfA_f[mf], sfB0);
                        mma_mxf8f4_m16n8k32<ks, 0, ks, 0>(acc[mf][1], a0, a1, a2, a3, b0_1, b1_1, sfA_f[mf], sfB1);
                    }
                }
            };

            run_k32(std::integral_constant<int, 0>{});
            run_k32(std::integral_constant<int, 1>{});
            run_k32(std::integral_constant<int, 2>{});
            run_k32(std::integral_constant<int, 3>{});

            __syncthreads();
            if (slab + 2 < num_slabs) {
                int nxt = slab + 2;
                issue_A_and_SA(nxt & 1, nxt * BK);
                issue_W_and_SW(nxt & 1, nxt * BK);
                cp_async_commit();
            }
        }

        if constexpr (IS_W1) {
            // Fused W1 Epilogue: ClampedReLU2(16) -> per-32 UE8M0 + permuted E4M3 direct write!
            auto act_f = [&](float v) -> float {
                float c = clamp_scale * tanhf(v * inv_clamp_scale);
                float r = fmaxf(0.0f, c);
                return r * r;
            };
            uint8_t* c_fp8 = static_cast<uint8_t*>(C_out);
            int num_n_blks = N >> 5;
            int n_blk_base = n_base >> 5;

            for (int mf = 0; mf < M_FRAGS; ++mf) {
                if (mf >= active_frags) break;
                // 1. Write 16 x 128 post-activation FP32 values into smem.epi.s_val
                #pragma unroll
                for (int ns = 0; ns < 2; ++ns) {
                    int col = warp * 16 + ns * 8 + 2 * t;
                    smem.epi.s_val[g    ][col    ] = act_f(acc[mf][ns][0]);
                    smem.epi.s_val[g    ][col + 1] = act_f(acc[mf][ns][1]);
                    smem.epi.s_val[g + 8][col    ] = act_f(acc[mf][ns][2]);
                    smem.epi.s_val[g + 8][col + 1] = act_f(acc[mf][ns][3]);
                }
                __syncthreads();

                // 2. 8 warps quantize & even/odd-permute 16 rows x 4 blocks-of-32 = 64 blocks!
                for (int bi = warp; bi < 64; bi += 8) {
                    int rr  = bi >> 2; // 0..15
                    int blk = bi & 3;  // 0..3 (32 cols each)
                    int abs_r = mf * 16 + rr;
                    if (abs_r < m_cnt) {
                        float v = smem.epi.s_val[rr][blk * 32 + lane];
                        float amax = fabsf(v);
                        #pragma unroll
                        for (int off = 16; off > 0; off >>= 1) {
                            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
                        }
                        uint8_t e = 127u;
                        float inv = 1.0f;
                        ue8m0_from_amax_e4m3(amax, e, inv);
                        uint8_t q = __nv_fp8_e4m3(fminf(fmaxf(v * inv, -448.0f), 448.0f)).__x;
                        int perm_i = ((lane & 1) << 4) | (lane >> 1);
                        smem.epi.s_q[rr][blk * 32 + perm_i] = q;
                        if (lane == 0) {
                            C_scale[static_cast<int64_t>(row_off + abs_r) * num_n_blks + n_blk_base + blk] = e;
                        }
                    }
                }
                __syncthreads();

                // 3. Coalesced 16B uint4 global writes of [16, 128] E4M3 bytes!
                for (int idx = tid; idx < 16 * 8; idx += THREADS) {
                    int rr = idx >> 3;
                    int vc = idx & 7;
                    int abs_r = mf * 16 + rr;
                    if (abs_r < m_cnt && (n_base + vc * 16) < N) {
                        *reinterpret_cast<uint4*>(
                            c_fp8 + static_cast<int64_t>(row_off + abs_r) * N + n_base + vc * 16) =
                            *reinterpret_cast<const uint4*>(&smem.epi.s_q[rr][vc * 16]);
                    }
                }
                __syncthreads();
            }
        } else {
            __nv_bfloat16* c_bf16 = static_cast<__nv_bfloat16*>(C_out);
            #pragma unroll
            for (int ns = 0; ns < 2; ++ns) {
                int col = n_base + warp * 16 + ns * 8 + 2 * t;
                if (col + 1 < N) {
                    #pragma unroll
                    for (int mf = 0; mf < M_FRAGS; ++mf) {
                        if (mf < active_frags) {
                            int r0 = mf * 16 + g;
                            int r1 = r0 + 8;
                            if (r0 < m_cnt) {
                                *reinterpret_cast<__nv_bfloat162*>(
                                    c_bf16 + static_cast<int64_t>(row_off + r0) * N + col) =
                                    __floats2bfloat162_rn(acc[mf][ns][0], acc[mf][ns][1]);
                            }
                            if (r1 < m_cnt) {
                                *reinterpret_cast<__nv_bfloat162*>(
                                    c_bf16 + static_cast<int64_t>(row_off + r1) * N + col) =
                                    __floats2bfloat162_rn(acc[mf][ns][2], acc[mf][ns][3]);
                            }
                        }
                    }
                }
            }
            __syncthreads();
        }
    }
}

// ============================================================================
// Round 4 Bet 2A / 2B / 2C:
//   - Compact GPU MoeCohortTile schedule (eliminates ~545K dead CTAs/4K!)
//   - Fixed-budget row cohorts (H=1536 BF16 / H=3072 FP8 -> ~12.75 MiB L2-hot!)
//   - Paired-warp 2-barrier QMMA W1 epilogue (18 -> 2 barriers, 0 s_val staging!)
// ============================================================================
struct MoeCohortTile {
    int32_t expert_id;
    int32_t global_row; // row offset in x_grouped (W1 in) and o_grouped (W2 out)
    int32_t inter_row;  // row offset in inter_scratch (W1 out / W2 in): cohort-local or global
    int32_t m_cnt;      // 1..BM
};

__global__ void moe_prefill_bucket_cohort_kernel_cutlass(
    const int32_t* __restrict__ topk_ids, // [total_slots]
    int total_slots, int E, int small_max, int bm, int cohort_rows, int n_cohorts,
    int32_t* __restrict__ d_cur,          // [E]
    int32_t* __restrict__ d_counts,       // [2]: n_small, n_total_tiles
    int32_t* __restrict__ d_small_ids,
    int32_t* __restrict__ d_small_offs,
    int32_t* __restrict__ d_small_cnts,
    MoeCohortTile* __restrict__ d_tiles,  // [cap_tiles]
    int32_t* __restrict__ d_cohort_start, // [n_cohorts]
    int32_t* __restrict__ d_cohort_cnt)   // [n_cohorts]
{
    __shared__ int32_t s_cnt[512];
    int tid = threadIdx.x;
    for (int e = tid; e < E; e += blockDim.x) s_cnt[e] = 0;
    for (int c = tid; c < n_cohorts; c += blockDim.x) {
        d_cohort_start[c] = 0;
        d_cohort_cnt[c]   = 0;
    }
    __syncthreads();

    for (int s = tid; s < total_slots; s += blockDim.x) {
        int e = topk_ids[s];
        if (e >= 0 && e < E) atomicAdd(&s_cnt[e], 1);
    }
    __syncthreads();

    if (tid == 0) {
        int off = 0;
        int n_small = 0;
        int n_tiles = 0;
        for (int e = 0; e < E; ++e) {
            int c = s_cnt[e];
            d_cur[e] = off;
            if (c > 0) {
                if (c <= small_max) {
                    d_small_ids[n_small]  = e;
                    d_small_offs[n_small] = off;
                    d_small_cnts[n_small] = c;
                    n_small++;
                } else {
                    for (int sub = 0; sub < c; sub += bm) {
                        int g_row = off + sub;
                        int m_cnt = c - sub;
                        if (m_cnt > bm) m_cnt = bm;
                        int cid = (cohort_rows > 0) ? (g_row / cohort_rows) : 0;
                        if (cid >= n_cohorts) cid = n_cohorts - 1;
                        int i_row = (cohort_rows > 0) ? (g_row - cid * cohort_rows) : g_row;
                        if (d_cohort_cnt[cid] == 0) {
                            d_cohort_start[cid] = n_tiles;
                        }
                        d_cohort_cnt[cid]++;
                        d_tiles[n_tiles++] = MoeCohortTile{e, g_row, i_row, m_cnt};
                    }
                }
                off += c;
            }
        }
        d_counts[0] = n_small;
        d_counts[1] = n_tiles;
    }
}

// Round 9 (Opus #4a): Parallel 48-block histogram + warp-scan cohort tile emitter (381.8 -> 10.4 us/L, 0 diffs!)
__global__ void moe_prefill_bucket_hist_k(
    const int32_t* __restrict__ topk_ids, int total_slots, int E, int32_t* __restrict__ d_hist)
{
    __shared__ int32_t s_h[512];
    int tid = threadIdx.x;
    for (int e = tid; e < E; e += blockDim.x) s_h[e] = 0;
    __syncthreads();
    int stride = gridDim.x * blockDim.x;
    for (int i = blockIdx.x * blockDim.x + tid; i < total_slots; i += stride) {
        int e = topk_ids[i];
        if (e >= 0 && e < E) atomicAdd(&s_h[e], 1);
    }
    __syncthreads();
    for (int e = tid; e < E; e += blockDim.x) {
        int v = s_h[e];
        if (v != 0) atomicAdd(&d_hist[e], v);
    }
}

__global__ void moe_prefill_bucket_emit_par_k(
    int32_t* __restrict__ d_hist, int E, int small_max, int bm, int cohort_rows, int n_cohorts,
    int32_t* __restrict__ d_cur,
    int32_t* __restrict__ d_counts,
    int32_t* __restrict__ d_small_ids,
    int32_t* __restrict__ d_small_offs,
    int32_t* __restrict__ d_small_cnts,
    MoeCohortTile* __restrict__ d_tiles,
    int32_t* __restrict__ d_cohort_start,
    int32_t* __restrict__ d_cohort_cnt)
{
    __shared__ int32_t sw_c[8], sw_s[8], sw_t[8];
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    auto wscan_inc = [&](int v) -> int {
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            int n = __shfl_up_sync(0xffffffffu, v, off);
            if (lane >= off) v += n;
        }
        return v;
    };
    for (int c = tid; c < n_cohorts; c += blockDim.x) {
        d_cohort_start[c] = (cohort_rows > 0) ? 0x7fffffff : 0;
        d_cohort_cnt[c]   = 0;
    }
    int e0 = tid * 2, e1 = e0 + 1;
    int c0 = (e0 < E) ? d_hist[e0] : 0;
    if (e0 < E) d_hist[e0] = 0;
    int c1 = (e1 < E) ? d_hist[e1] : 0;
    if (e1 < E) d_hist[e1] = 0;
    int s0 = (c0 > 0 && c0 <= small_max) ? 1 : 0;
    int s1 = (c1 > 0 && c1 <= small_max) ? 1 : 0;
    int t0 = (c0 > small_max) ? ((c0 + bm - 1) / bm) : 0;
    int t1 = (c1 > small_max) ? ((c1 + bm - 1) / bm) : 0;
    int ic = wscan_inc(c0 + c1), is = wscan_inc(s0 + s1), it = wscan_inc(t0 + t1);
    if (lane == 31) { sw_c[warp] = ic; sw_s[warp] = is; sw_t[warp] = it; }
    __syncthreads();
    if (warp == 0) {
        int vc = (lane < 8) ? sw_c[lane] : 0;
        int vs = (lane < 8) ? sw_s[lane] : 0;
        int vt = (lane < 8) ? sw_t[lane] : 0;
        int pc = wscan_inc(vc), ps = wscan_inc(vs), pt = wscan_inc(vt);
        if (lane < 8) { sw_c[lane] = pc - vc; sw_s[lane] = ps - vs; sw_t[lane] = pt - vt; }
        if (lane == 7) { d_counts[0] = ps; d_counts[1] = pt; }
    }
    __syncthreads();
    int off0 = sw_c[warp] + ic - (c0 + c1);
    int sp0  = sw_s[warp] + is - (s0 + s1);
    int tp0  = sw_t[warp] + it - (t0 + t1);
    auto emit_one = [&](int e, int c, int off, int sp, int tp) {
        if (e >= E) return;
        d_cur[e] = off;
        if (c > 0) {
            if (c <= small_max) {
                d_small_ids[sp] = e; d_small_offs[sp] = off; d_small_cnts[sp] = c;
            } else {
                int j = 0;
                for (int sub = 0; sub < c; sub += bm, ++j) {
                    int g_row = off + sub;
                    int m_cnt = (c - sub > bm) ? bm : (c - sub);
                    int cid = (cohort_rows > 0) ? (g_row / cohort_rows) : 0;
                    if (cid >= n_cohorts) cid = n_cohorts - 1;
                    int i_row = (cohort_rows > 0) ? (g_row - cid * cohort_rows) : g_row;
                    int tidx = tp + j;
                    d_tiles[tidx] = MoeCohortTile{e, g_row, i_row, m_cnt};
                    atomicAdd(&d_cohort_cnt[cid], 1);
                    if (cohort_rows > 0) atomicMin(&d_cohort_start[cid], tidx);
                }
            }
        }
    };
    emit_one(e0, c0, off0,      sp0,      tp0);
    emit_one(e1, c1, off0 + c0, sp0 + s0, tp0 + t0);
    if (cohort_rows > 0) {
        __syncthreads();
        for (int c = tid; c < n_cohorts; c += blockDim.x) {
            if (d_cohort_cnt[c] == 0) d_cohort_start[c] = 0;
        }
    }
}

// Round 9 (Opus #4a): Vectorized uint4 (8-bf16) top-10 combine (2 tokens/block, 192 thr, 0 bit_diffs, 94.2% DRAM floor!)
__global__ void moe_combine_grouped_vec8_2x96_k(
    const __nv_bfloat16* __restrict__ o_grouped,
    const int32_t* __restrict__ slot_to_pos,
    const float* __restrict__ topk_weights,
    __nv_bfloat16* __restrict__ out_latent,
    int T, int L)
{
    int tid = threadIdx.x;
    int lt = tid / 96;
    int lc = tid - lt * 96;
    int t = blockIdx.x * 2 + lt;
    if (t >= T) return;
    int col8 = lc * 8;
    const int32_t* sp = slot_to_pos + t * 10;
    const float* sw = topk_weights + t * 10;
    float s[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (int k = 0; k < 10; ++k) {
        int pos = sp[k];
        if (pos >= 0) {
            float w = sw[k];
            uint4 v = *reinterpret_cast<const uint4*>(o_grouped + static_cast<int64_t>(pos) * L + col8);
            const __nv_bfloat162* v2 = reinterpret_cast<const __nv_bfloat162*>(&v);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 vf = __bfloat1622float2(v2[j]);
                s[j * 2 + 0] = fmaf(w, vf.x, s[j * 2 + 0]);
                s[j * 2 + 1] = fmaf(w, vf.y, s[j * 2 + 1]);
            }
        }
    }
    __nv_bfloat162 o2[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) o2[j] = __floats2bfloat162_rn(s[j * 2 + 0], s[j * 2 + 1]);
    *reinterpret_cast<uint4*>(out_latent + static_cast<int64_t>(t) * L + col8) = *reinterpret_cast<uint4*>(o2);
}

// Track A Compact-Tile / Cohort Direct BF16 TC Kernel (bitwise-exact vs moe_mxfp4_tc_v2_kernel!)
template <int BM, int BN, int WARPS_N, bool IS_W1>
__global__ __launch_bounds__(256, 2) void moe_mxfp4_tc_v2_tiles_kernel_cutlass(
    const __nv_bfloat16* __restrict__ A_in,
    const int32_t* __restrict__ d_tile_start,
    const int32_t* __restrict__ d_tile_cnt,
    const MoeCohortTile* __restrict__ tiles,
    const uint8_t* __restrict__ W_data,
    const uint8_t* __restrict__ W_scale,
    __nv_bfloat16* __restrict__ C_out,
    int N, int K,
    float clamp_scale, float inv_clamp_scale,
    uint32_t* __restrict__ tile_mask = nullptr,
    const int32_t* __restrict__ gather_idx = nullptr)
{
    constexpr int BK_W    = 128;
    constexpr int BK_A    = 64;
    constexpr int THREADS = WARPS_N * 32;
    constexpr int M_FRAGS = BM / 16;

    const int tile_cnt = *d_tile_cnt;
    if (blockIdx.y >= tile_cnt) return;
    const int n_tile = blockIdx.x;
    const int n_base = n_tile * BN;
    if (n_base >= N) return;
    const int tile_base = d_tile_start ? *d_tile_start : 0;

    int tid  = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int g    = lane >> 2;
    int t    = lane & 3;

    __align__(16) __shared__ __nv_bfloat16 s_A[2][BM][BK_A + 8];
    __align__(16) __shared__ uint8_t       s_W[2][BN][BK_W / 2];
    __align__(16) __shared__ uint8_t       s_S[2][BN][BK_W / 32];
    __shared__ uint32_t                    s_fp4_lut[256];
    __shared__ uint16_t                    s_wmask[8];
    __shared__ int32_t                     s_gather[IS_W1 ? BM : 1];

    for (int i = tid; i < 256; i += THREADS) {
        float2 wf = decode_fp4x2_hw(static_cast<uint8_t>(i));
        __nv_bfloat162 b2 = __floats2bfloat162_rn(wf.x, wf.y);
        s_fp4_lut[i] = *reinterpret_cast<uint32_t*>(&b2);
    }

    const int num_blocks_k = K >> 5;
    const int num_steps    = K >> 6;
    const int n0 = warp * 16 + g;
    const int n1 = warp * 16 + 8 + g;

    for (int ti = blockIdx.y; ti < tile_cnt; ti += gridDim.y) {
        MoeCohortTile tile = tiles[tile_base + ti];
        const int expert_id   = tile.expert_id;
        const int in_row_off  = IS_W1 ? tile.global_row : tile.inter_row;
        const int out_row_off = IS_W1 ? tile.inter_row  : tile.global_row;
        const int m_cnt       = tile.m_cnt;
        const int active_frags = (m_cnt + 15) >> 4;
        const int64_t exp_w_base = static_cast<int64_t>(expert_id) * N * (K >> 1);
        const int64_t exp_s_base = static_cast<int64_t>(expert_id) * N * num_blocks_k;

        if constexpr (IS_W1) {
            if (gather_idx != nullptr) {
                if (tid < m_cnt) s_gather[tid] = gather_idx[in_row_off + tid];
                __syncthreads();
            }
        }

        auto issue_W_and_S = [&](int w_st, int k_slab) {
            int bk0 = k_slab >> 5;
            constexpr int W_VECS = BN * 4;
            #pragma unroll
            for (int idx = tid; idx < W_VECS; idx += THREADS) {
                int wn = idx >> 2;
                int wc = idx & 3;
                int n_abs = n_base + wn;
                bool pred = (n_abs < N) && (((k_slab >> 1) + wc * 16) < (K >> 1));
                const void* src = pred
                    ? static_cast<const void*>(W_data + exp_w_base + static_cast<int64_t>(n_abs) * (K >> 1) + (k_slab >> 1) + wc * 16)
                    : static_cast<const void*>(W_data);
                int swz_wc = wc ^ (wn & 3);
                cp_async_cg_16_l2<256>(&s_W[w_st][wn][swz_wc * 16], src, pred);
            }
            if (tid < BN) {
                int n_abs = n_base + tid;
                bool pred = (n_abs < N) && (bk0 + 3 < num_blocks_k);
                const void* src = pred
                    ? static_cast<const void*>(W_scale + exp_s_base + static_cast<int64_t>(n_abs) * num_blocks_k + bk0)
                    : static_cast<const void*>(W_scale);
                cp_async_ca_4(&s_S[w_st][tid][0], src, pred);
            }
        };

        auto issue_A = [&](int a_st, int k_abs) {
            constexpr int A_VECS = BM * (BK_A / 8);
            #pragma unroll
            for (int idx = tid; idx < A_VECS; idx += THREADS) {
                int am = idx >> 3;
                int ac = idx & 7;
                bool pred = (am < m_cnt) && ((k_abs + ac * 8) < K);
                int src_row = (IS_W1 && gather_idx != nullptr) ? (pred ? s_gather[am] : 0) : (in_row_off + am);
                const void* src = pred
                    ? static_cast<const void*>(A_in + static_cast<int64_t>(src_row) * K + k_abs + ac * 8)
                    : static_cast<const void*>(A_in);
                cp_async_cg_16(&s_A[a_st][am][ac * 8], src, pred);
            }
        };

        float acc[M_FRAGS][2][4];
        #pragma unroll
        for (int mf = 0; mf < M_FRAGS; ++mf) {
            acc[mf][0][0] = 0.0f; acc[mf][0][1] = 0.0f; acc[mf][0][2] = 0.0f; acc[mf][0][3] = 0.0f;
            acc[mf][1][0] = 0.0f; acc[mf][1][1] = 0.0f; acc[mf][1][2] = 0.0f; acc[mf][1][3] = 0.0f;
        }

        issue_A(0, 0);
        issue_W_and_S(0, 0);
        cp_async_commit();
        if (num_steps > 1) {
            issue_A(1, BK_A);
            if (BK_W < K) issue_W_and_S(1, BK_W);
            cp_async_commit();
        }

        for (int step = 0; step < num_steps; ++step) {
            if (step + 1 < num_steps) cp_async_wait<1>();
            else                      cp_async_wait<0>();
            __syncthreads();

            int a_st = step & 1;
            int w_st = (step >> 1) & 1;
            int sub  = step & 1;

            #pragma unroll 1
            for (int blk = 0; blk < 2; ++blk) {
                int s_idx = sub * 2 + blk;
                __nv_bfloat162 sc0_2 = ue8m0_to_bf162(s_S[w_st][n0][s_idx]);
                __nv_bfloat162 sc1_2 = ue8m0_to_bf162(s_S[w_st][n1][s_idx]);

                #pragma unroll
                for (int kh = 0; kh < 2; ++kh) {
                    int wb_in = kh * 8 + t;
                    int wb0 = ((s_idx ^ (n0 & 3)) << 4) + wb_in;
                    int wb1 = ((s_idx ^ (n1 & 3)) << 4) + wb_in;
                    uint32_t b0_0 = scale_bf162_u32(s_fp4_lut[s_W[w_st][n0][wb0    ]], sc0_2);
                    uint32_t b1_0 = scale_bf162_u32(s_fp4_lut[s_W[w_st][n0][wb0 + 4]], sc0_2);
                    uint32_t b0_1 = scale_bf162_u32(s_fp4_lut[s_W[w_st][n1][wb1    ]], sc1_2);
                    uint32_t b1_1 = scale_bf162_u32(s_fp4_lut[s_W[w_st][n1][wb1 + 4]], sc1_2);

                    const int r_ldm = lane & 15;
                    const int k_ldm = blk * 32 + kh * 16 + ((lane >> 4) & 1) * 8;
                    #pragma unroll
                    for (int mf = 0; mf < M_FRAGS; ++mf) {
                        if (mf < active_frags) {
                            int m0 = mf * 16;
                            uint32_t a0, a1, a2, a3;
                            ldmatrix_m8n8_x4_b16(a0, a1, a2, a3, &s_A[a_st][m0 + r_ldm][k_ldm]);

                            mma_m16n8k16_bf16(acc[mf][0][0], acc[mf][0][1], acc[mf][0][2], acc[mf][0][3],
                                              a0, a1, a2, a3, b0_0, b1_0);
                            mma_m16n8k16_bf16(acc[mf][1][0], acc[mf][1][1], acc[mf][1][2], acc[mf][1][3],
                                              a0, a1, a2, a3, b0_1, b1_1);
                        }
                    }
                }
            }
            __syncthreads();

            int nxt_step = step + 2;
            if (nxt_step < num_steps) {
                issue_A(nxt_step & 1, nxt_step * BK_A);
                if ((nxt_step & 1) == 1) {
                    int nxt_slab_idx = (nxt_step + 1) >> 1;
                    int nxt_k_slab   = nxt_slab_idx * BK_W;
                    if (nxt_k_slab < K) {
                        issue_W_and_S(nxt_slab_idx & 1, nxt_k_slab);
                    }
                }
                cp_async_commit();
            }
        }

        auto post_f = [&](float v) -> float {
            if constexpr (IS_W1) {
                if (v <= 0.0f) return 0.0f;
                float c = clamp_scale * tanhf(v * inv_clamp_scale);
                return c * c;
            } else {
                return v;
            }
        };

        uint32_t local_nz = 0u;
        #pragma unroll
        for (int ns = 0; ns < 2; ++ns) {
            int col = n_base + warp * 16 + ns * 8 + 2 * t;
            if (col + 1 < N) {
                uint32_t bit0 = 1u << (ns * 8 + 2 * t);
                uint32_t bit1 = bit0 << 1;
                #pragma unroll
                for (int mf = 0; mf < M_FRAGS; ++mf) {
                    if (mf < active_frags) {
                        int r0 = mf * 16 + g;
                        int r1 = r0 + 8;
                        if (r0 < m_cnt) {
                            __nv_bfloat162 out2 = __floats2bfloat162_rn(post_f(acc[mf][ns][0]), post_f(acc[mf][ns][1]));
                            *reinterpret_cast<__nv_bfloat162*>(
                                C_out + static_cast<int64_t>(out_row_off + r0) * N + col) = out2;
                            if constexpr (IS_W1) {
                                if (tile_mask != nullptr) {
                                    if ((__bfloat16_as_ushort(out2.x) & 0x7FFFu) != 0u) local_nz |= bit0;
                                    if ((__bfloat16_as_ushort(out2.y) & 0x7FFFu) != 0u) local_nz |= bit1;
                                }
                            }
                        }
                        if (r1 < m_cnt) {
                            __nv_bfloat162 out2 = __floats2bfloat162_rn(post_f(acc[mf][ns][2]), post_f(acc[mf][ns][3]));
                            *reinterpret_cast<__nv_bfloat162*>(
                                C_out + static_cast<int64_t>(out_row_off + r1) * N + col) = out2;
                            if constexpr (IS_W1) {
                                if (tile_mask != nullptr) {
                                    if ((__bfloat16_as_ushort(out2.x) & 0x7FFFu) != 0u) local_nz |= bit0;
                                    if ((__bfloat16_as_ushort(out2.y) & 0x7FFFu) != 0u) local_nz |= bit1;
                                }
                            }
                        }
                    }
                }
            }
        }
        if constexpr (IS_W1 && WARPS_N == 8) {
            if (tile_mask != nullptr) {
                local_nz |= __shfl_xor_sync(0xffffffffu, local_nz, 16);
                local_nz |= __shfl_xor_sync(0xffffffffu, local_nz, 8);
                local_nz |= __shfl_xor_sync(0xffffffffu, local_nz, 4);
                local_nz |= __shfl_xor_sync(0xffffffffu, local_nz, 2);
                local_nz |= __shfl_xor_sync(0xffffffffu, local_nz, 1);
                if (lane == 0) s_wmask[warp] = static_cast<uint16_t>(local_nz);
            }
        }
        __syncthreads();
        if constexpr (IS_W1 && WARPS_N == 8) {
            if (tile_mask != nullptr && tid < 4) {
                uint32_t m32 = static_cast<uint32_t>(s_wmask[tid * 2]) |
                               (static_cast<uint32_t>(s_wmask[tid * 2 + 1]) << 16);
                tile_mask[static_cast<int64_t>(tile_base + ti) * (N >> 5) + n_tile * 4 + tid] = m32;
            }
        }
    }
}

// Round 8 (Astra #4): QMMA Prefill W1 with interleaved 2x4 warp layout (wm=0..1, wn=0..3).
// Each warp owns a FULL 32-col MXFP8 quantization group -> eliminates s_amax & Barrier #1 completely!
// Verified sm_121a: 124 regs, 0 spills, 49,952 B SMEM (2 CTAs/SM), BM=96 -10.4% @ 4K / -7.8% @ 8K, 0 bit_diffs!
template <int BM, bool IND_A = true, bool TRANS_SC = false>
__global__ __launch_bounds__(256, 2) void moe_mxfp4_qmma_w1_2x4_k(
    const uint8_t* __restrict__ A_fp8_perm,
    const uint8_t* __restrict__ A_scale,
    const int32_t* __restrict__ d_tile_start,
    const int32_t* __restrict__ d_tile_cnt,
    const MoeCohortTile* __restrict__ tiles,
    const uint8_t* __restrict__ W_data,
    const uint8_t* __restrict__ W_scale,
    uint8_t* __restrict__ c_fp8,
    uint8_t* __restrict__ C_scale,
    int N, int K,
    float clamp_scale, float inv_clamp_scale,
    uint32_t* __restrict__ tile_mask = nullptr,
    const int32_t* __restrict__ gather_tok_idx = nullptr,
    int inter_rows_cap = 0)
{
    constexpr int BN      = 128;
    constexpr int BK      = 128;
    constexpr int THREADS = 256;
    constexpr int M_FRAGS = BM / 16;
    constexpr int MF_W    = M_FRAGS / 2;

    const int tile_cnt = *d_tile_cnt;
    if (blockIdx.y >= tile_cnt) return;
    const int n_tile = blockIdx.x;
    const int n_base = n_tile * BN;
    if (n_base >= N) return;
    const int tile_base = d_tile_start ? *d_tile_start : 0;

    int tid  = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int g    = lane >> 2;
    int t    = lane & 3;
    int wm   = warp >> 2; // 0..1
    int wn   = warp & 3;  // 0..3 (owns full 32-col MXFP8 group!)

    __align__(16) __shared__ union {
        struct {
            uint8_t s_A[2][BM][BK + 16];
            uint8_t s_W[2][BN][BK / 2 + 16];
            uint8_t s_SA[2][BM][BK / 32];
            uint8_t s_SW[2][BN][BK / 32];
        } main;
        struct {
            uint8_t s_q[BM][BN + 16];
            uint8_t s_sc[TRANS_SC ? BM : 1][4];
        } epi;
    } smem;
    __shared__ uint32_t s_wmask[8];

    const int num_blocks_k = K >> 5;
    const int num_slabs    = K >> 7;
    const int n_col_base   = wn * 32 + g;
    const int num_n_blks   = N >> 5;
    const int n_blk_base   = n_base >> 5;

    for (int ti = blockIdx.y; ti < tile_cnt; ti += gridDim.y) {
        MoeCohortTile tile = tiles[tile_base + ti];
        const int expert_id    = tile.expert_id;
        const int in_row_off   = tile.global_row;
        const int out_row_off  = tile.inter_row;
        const int m_cnt        = tile.m_cnt;
        const int active_frags = (m_cnt + 15) >> 4;
        const int64_t exp_w_base = static_cast<int64_t>(expert_id) * N * (K >> 1);
        const int64_t exp_s_base = static_cast<int64_t>(expert_id) * N * num_blocks_k;

        auto issue_W_and_SW = [&](int st, int k_slab) {
            int bk0 = k_slab >> 5;
            constexpr int W_VECS = BN * 4;
            #pragma unroll
            for (int idx = tid; idx < W_VECS; idx += THREADS) {
                int r = idx >> 2, wc = idx & 3;
                int n_abs = n_base + r;
                bool pred = (n_abs < N) && (((k_slab >> 1) + wc * 16) < (K >> 1));
                const void* src = pred
                    ? static_cast<const void*>(W_data + exp_w_base + static_cast<int64_t>(n_abs) * (K >> 1) + (k_slab >> 1) + wc * 16)
                    : static_cast<const void*>(W_data);
                cp_async_cg_16_l2<256>(&smem.main.s_W[st][r][wc * 16], src, pred);
            }
            if (tid < BN) {
                int n_abs = n_base + tid;
                bool pred = (n_abs < N) && (bk0 + 3 < num_blocks_k);
                const void* src = pred
                    ? static_cast<const void*>(W_scale + exp_s_base + static_cast<int64_t>(n_abs) * num_blocks_k + bk0)
                    : static_cast<const void*>(W_scale);
                cp_async_ca_4(&smem.main.s_SW[st][tid][0], src, pred);
            }
        };

        auto issue_A_and_SA = [&](int st, int k_slab) {
            int bk0 = k_slab >> 5;
            constexpr int A_VECS = BM * 8;
            #pragma unroll
            for (int idx = tid; idx < A_VECS; idx += THREADS) {
                int am = idx >> 3, ac = idx & 7;
                bool pred = (am < m_cnt) && ((k_slab + ac * 16) < K);
                int src_row = pred ? (IND_A ? __ldg(&gather_tok_idx[in_row_off + am]) : (in_row_off + am)) : 0;
                const void* src = pred
                    ? static_cast<const void*>(A_fp8_perm + static_cast<int64_t>(src_row) * K + k_slab + ac * 16)
                    : static_cast<const void*>(A_fp8_perm);
                if constexpr (TRANS_SC) cp_async_cg_16_l2<256>(&smem.main.s_A[st][am][ac * 16], src, pred);
                else                    cp_async_cg_16(&smem.main.s_A[st][am][ac * 16], src, pred);
            }
            if (tid < BM) {
                bool pred = (tid < m_cnt) && (bk0 + 3 < num_blocks_k);
                int src_row = pred ? (IND_A ? __ldg(&gather_tok_idx[in_row_off + tid]) : (in_row_off + tid)) : 0;
                const void* src = pred
                    ? static_cast<const void*>(A_scale + static_cast<int64_t>(src_row) * num_blocks_k + bk0)
                    : static_cast<const void*>(A_scale);
                cp_async_ca_4(&smem.main.s_SA[st][tid][0], src, pred);
            }
        };

        float acc[MF_W][4][4];
        #pragma unroll
        for (int mf = 0; mf < MF_W; ++mf) {
            #pragma unroll
            for (int ns = 0; ns < 4; ++ns) {
                acc[mf][ns][0] = 0.0f; acc[mf][ns][1] = 0.0f; acc[mf][ns][2] = 0.0f; acc[mf][ns][3] = 0.0f;
            }
        }

        issue_A_and_SA(0, 0);
        issue_W_and_SW(0, 0);
        cp_async_commit();
        if (num_slabs > 1) {
            issue_A_and_SA(1, BK);
            issue_W_and_SW(1, BK);
            cp_async_commit();
        }

        for (int slab = 0; slab < num_slabs; ++slab) {
            if (slab + 1 < num_slabs) cp_async_wait<1>();
            else                      cp_async_wait<0>();
            __syncthreads();

            int st = slab & 1;
            uint32_t sfB[4];
            #pragma unroll
            for (int ns = 0; ns < 4; ++ns) {
                sfB[ns] = (t == 0) ? *reinterpret_cast<const uint32_t*>(&smem.main.s_SW[st][n_col_base + ns * 8][0]) : 0x7f7f7f7fu;
            }
            uint32_t sfA[MF_W];
            #pragma unroll
            for (int mf = 0; mf < MF_W; ++mf) {
                int m_f = mf * 2 + wm;
                int m0  = m_f * 16;
                if (t == 0)      sfA[mf] = *reinterpret_cast<const uint32_t*>(&smem.main.s_SA[st][m0 + g    ][0]);
                else if (t == 1) sfA[mf] = *reinterpret_cast<const uint32_t*>(&smem.main.s_SA[st][m0 + g + 8][0]);
                else             sfA[mf] = 0x7f7f7f7fu;
            }

            constexpr uint32_t E2M1_MASK = 0x3c3c3c3cu;
            auto run_k32 = [&](auto k_tag) {
                constexpr int ks = decltype(k_tag)::value;
                int wb = ks * 16 + 4 * t;
                int ka = ks * 32 + 4 * t;
                uint32_t b0[4], b1[4];
                #pragma unroll
                for (int ns = 0; ns < 4; ++ns) {
                    uint32_t x = *reinterpret_cast<const uint32_t*>(&smem.main.s_W[st][n_col_base + ns * 8][wb]);
                    b0[ns] = (x << 2) & E2M1_MASK;
                    b1[ns] = (x >> 2) & E2M1_MASK;
                }
                #pragma unroll
                for (int mf = 0; mf < MF_W; ++mf) {
                    int m_f = mf * 2 + wm;
                    if (m_f < active_frags) {
                        int m0 = m_f * 16;
                        uint32_t a0 = *reinterpret_cast<const uint32_t*>(&smem.main.s_A[st][m0 + g    ][ka     ]);
                        uint32_t a1 = *reinterpret_cast<const uint32_t*>(&smem.main.s_A[st][m0 + g + 8][ka     ]);
                        uint32_t a2 = *reinterpret_cast<const uint32_t*>(&smem.main.s_A[st][m0 + g    ][ka + 16]);
                        uint32_t a3 = *reinterpret_cast<const uint32_t*>(&smem.main.s_A[st][m0 + g + 8][ka + 16]);
                        #pragma unroll
                        for (int ns = 0; ns < 4; ++ns) {
                            mma_mxf8f4_m16n8k32<ks, 0, ks, 0>(acc[mf][ns], a0, a1, a2, a3, b0[ns], b1[ns], sfA[mf], sfB[ns]);
                        }
                    }
                }
            };
            run_k32(std::integral_constant<int, 0>{});
            run_k32(std::integral_constant<int, 1>{});
            run_k32(std::integral_constant<int, 2>{});
            run_k32(std::integral_constant<int, 3>{});

            __syncthreads();
            if (slab + 2 < num_slabs) {
                int nxt = slab + 2;
                issue_A_and_SA(nxt & 1, nxt * BK);
                issue_W_and_SW(nxt & 1, nxt * BK);
                cp_async_commit();
            }
        }

        auto act_f = [&](float v) -> float {
            float c = clamp_scale * tanhf(v * inv_clamp_scale);
            float r = fmaxf(0.0f, c);
            return r * r;
        };
        uint32_t local_nz = 0u;
        #pragma unroll
        for (int mf = 0; mf < MF_W; ++mf) {
            int m_f = mf * 2 + wm;
            if (m_f < active_frags) {
                int r0 = m_f * 16 + g;
                int r1 = r0 + 8;
                #pragma unroll
                for (int ns = 0; ns < 4; ++ns) {
                    acc[mf][ns][0] = act_f(acc[mf][ns][0]);
                    acc[mf][ns][1] = act_f(acc[mf][ns][1]);
                    acc[mf][ns][2] = act_f(acc[mf][ns][2]);
                    acc[mf][ns][3] = act_f(acc[mf][ns][3]);
                }
                float mx0 = fmaxf(fmaxf(fabsf(acc[mf][0][0]), fabsf(acc[mf][0][1])),
                                  fmaxf(fabsf(acc[mf][1][0]), fabsf(acc[mf][1][1])));
                mx0 = fmaxf(mx0, fmaxf(fmaxf(fabsf(acc[mf][2][0]), fabsf(acc[mf][2][1])),
                                       fmaxf(fabsf(acc[mf][3][0]), fabsf(acc[mf][3][1]))));
                float mx1 = fmaxf(fmaxf(fabsf(acc[mf][0][2]), fabsf(acc[mf][0][3])),
                                  fmaxf(fabsf(acc[mf][1][2]), fabsf(acc[mf][1][3])));
                mx1 = fmaxf(mx1, fmaxf(fmaxf(fabsf(acc[mf][2][2]), fabsf(acc[mf][2][3])),
                                       fmaxf(fabsf(acc[mf][3][2]), fabsf(acc[mf][3][3]))));
                mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
                mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
                mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
                mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
                if (r0 < m_cnt) {
                    uint8_t e0 = 127u; float inv0 = 1.0f;
                    ue8m0_from_amax_e4m3(mx0, e0, inv0);
                    if (t == 0) {
                        if constexpr (TRANS_SC) smem.epi.s_sc[r0][wn] = e0;
                        else C_scale[static_cast<int64_t>(out_row_off + r0) * num_n_blks + n_blk_base + wn] = e0;
                    }
                    #pragma unroll
                    for (int ns = 0; ns < 4; ++ns) {
                        int lc0 = ns * 8 + 2 * t;
                        uint8_t q0 = __nv_fp8_e4m3(fminf(fmaxf(acc[mf][ns][0] * inv0, -448.0f), 448.0f)).__x;
                        uint8_t q1 = __nv_fp8_e4m3(fminf(fmaxf(acc[mf][ns][1] * inv0, -448.0f), 448.0f)).__x;
                        smem.epi.s_q[r0][wn * 32 + (lc0 >> 1)]      = q0;
                        smem.epi.s_q[r0][wn * 32 + 16 + (lc0 >> 1)] = q1;
                        if (tile_mask != nullptr) {
                            if ((q0 & 0x7Fu) != 0u) local_nz |= (1u << lc0);
                            if ((q1 & 0x7Fu) != 0u) local_nz |= (1u << (lc0 + 1));
                        }
                    }
                }
                if (r1 < m_cnt) {
                    uint8_t e1 = 127u; float inv1 = 1.0f;
                    ue8m0_from_amax_e4m3(mx1, e1, inv1);
                    if (t == 0) {
                        if constexpr (TRANS_SC) smem.epi.s_sc[r1][wn] = e1;
                        else C_scale[static_cast<int64_t>(out_row_off + r1) * num_n_blks + n_blk_base + wn] = e1;
                    }
                    #pragma unroll
                    for (int ns = 0; ns < 4; ++ns) {
                        int lc0 = ns * 8 + 2 * t;
                        uint8_t q2 = __nv_fp8_e4m3(fminf(fmaxf(acc[mf][ns][2] * inv1, -448.0f), 448.0f)).__x;
                        uint8_t q3 = __nv_fp8_e4m3(fminf(fmaxf(acc[mf][ns][3] * inv1, -448.0f), 448.0f)).__x;
                        smem.epi.s_q[r1][wn * 32 + (lc0 >> 1)]      = q2;
                        smem.epi.s_q[r1][wn * 32 + 16 + (lc0 >> 1)] = q3;
                        if (tile_mask != nullptr) {
                            if ((q2 & 0x7Fu) != 0u) local_nz |= (1u << lc0);
                            if ((q3 & 0x7Fu) != 0u) local_nz |= (1u << (lc0 + 1));
                        }
                    }
                }
            }
        }
        if (tile_mask != nullptr) {
            local_nz |= __shfl_xor_sync(0xffffffffu, local_nz, 16);
            local_nz |= __shfl_xor_sync(0xffffffffu, local_nz, 8);
            local_nz |= __shfl_xor_sync(0xffffffffu, local_nz, 4);
            local_nz |= __shfl_xor_sync(0xffffffffu, local_nz, 2);
            local_nz |= __shfl_xor_sync(0xffffffffu, local_nz, 1);
            if (lane == 0) s_wmask[warp] = local_nz;
        }
        __syncthreads(); // SINGLE epilogue barrier!
        if (tile_mask != nullptr && tid < 4) {
            tile_mask[static_cast<int64_t>(tile_base + ti) * num_n_blks + n_blk_base + tid] =
                s_wmask[tid] | s_wmask[tid + 4];
        }
        if constexpr (TRANS_SC) {
            if (tid < m_cnt) {
                reinterpret_cast<uint32_t*>(C_scale)[static_cast<int64_t>(n_tile) * inter_rows_cap + out_row_off + tid] =
                    *reinterpret_cast<const uint32_t*>(smem.epi.s_sc[tid]);
            }
        }
        int total_u4 = m_cnt * 8;
        for (int idx = tid; idx < total_u4; idx += THREADS) {
            int rr = idx >> 3, vc = idx & 7;
            if ((n_base + vc * 16) < N) {
                *reinterpret_cast<uint4*>(
                    c_fp8 + static_cast<int64_t>(out_row_off + rr) * N + n_base + vc * 16) =
                    *reinterpret_cast<const uint4*>(&smem.epi.s_q[rr][vc * 16]);
            }
        }
        __syncthreads();
    }
}

// Track B Compact-Tile / Cohort Native Blackwell QMMA.SF.16832 Kernel with Bet 2A Paired-Warp 2-Barrier Epilogue!
// Round 6: IND_A=true reads unpermuted [T, K] A_fp8 / [T, K/32] A_scale via __ldg(gather_tok_idx) with 0 extra SMEM (49,952 B -> 2 CTAs/SM)!
template <int BM, int BN, int WARPS_N, bool IS_W1, bool PAIR_EPI, bool IND_A = false>
__global__ __launch_bounds__(WARPS_N * 32, 2) void moe_mxfp4_qmma_tiles_kernel_cutlass(
    const uint8_t* __restrict__ A_fp8_perm,
    const uint8_t* __restrict__ A_scale,
    const int32_t* __restrict__ d_tile_start,
    const int32_t* __restrict__ d_tile_cnt,
    const MoeCohortTile* __restrict__ tiles,
    const uint8_t* __restrict__ W_data,
    const uint8_t* __restrict__ W_scale,
    void* __restrict__ C_out,
    uint8_t* __restrict__ C_scale,
    int N, int K,
    float clamp_scale, float inv_clamp_scale,
    uint32_t* __restrict__ tile_mask = nullptr,
    const int32_t* __restrict__ gather_tok_idx = nullptr)
{
    constexpr int BK      = 128;
    constexpr int THREADS = WARPS_N * 32;
    constexpr int M_FRAGS = BM / 16;

    const int tile_cnt = *d_tile_cnt;
    if (blockIdx.y >= tile_cnt) return;
    const int n_tile = blockIdx.x;
    const int n_base = n_tile * BN;
    if (n_base >= N) return;
    const int tile_base = d_tile_start ? *d_tile_start : 0;

    int tid  = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int g    = lane >> 2;
    int t    = lane & 3;

    __align__(16) __shared__ union {
        struct {
            uint8_t s_A[2][BM][BK + 16];      // 27,648 B
            uint8_t s_W[2][BN][BK / 2 + 16];  // 20,480 B
            uint8_t s_SA[2][BM][BK / 32];     //    768 B
            uint8_t s_SW[2][BN][BK / 32];     //  1,024 B
        } main;                               // Total = 49,920 B -> 2 CTAs/SM!
        struct {
            float   s_val[16][BN];
            uint8_t s_q[16][BN];
        } epi;
        struct {
            float   s_amax[M_FRAGS][8][16];   //  3,072 B (0 bank conflicts!)
            uint8_t s_q[BM][BN + 16];         // 13,824 B (stride 144 = 16B aligned, 36 banks!)
        } epi_pair;
    } smem;
    __shared__ uint32_t s_wmask[8];

    const int num_blocks_k = K >> 5;
    const int num_slabs    = K >> 7;
    const int n0 = warp * 16 + g;
    const int n1 = warp * 16 + 8 + g;

    for (int ti = blockIdx.y; ti < tile_cnt; ti += gridDim.y) {
        MoeCohortTile tile = tiles[tile_base + ti];
        const int expert_id    = tile.expert_id;
        const int in_row_off   = IS_W1 ? tile.global_row : tile.inter_row;
        const int out_row_off  = IS_W1 ? tile.inter_row  : tile.global_row;
        const int m_cnt        = tile.m_cnt;
        const int active_frags = (m_cnt + 15) >> 4;
        const int64_t exp_w_base = static_cast<int64_t>(expert_id) * N * (K >> 1);
        const int64_t exp_s_base = static_cast<int64_t>(expert_id) * N * num_blocks_k;

        auto issue_W_and_SW = [&](int st, int k_slab) {
            int bk0 = k_slab >> 5;
            constexpr int W_VECS = BN * 4;
            #pragma unroll
            for (int idx = tid; idx < W_VECS; idx += THREADS) {
                int wn = idx >> 2;
                int wc = idx & 3;
                int n_abs = n_base + wn;
                bool pred = (n_abs < N) && (((k_slab >> 1) + wc * 16) < (K >> 1));
                const void* src = pred
                    ? static_cast<const void*>(W_data + exp_w_base + static_cast<int64_t>(n_abs) * (K >> 1) + (k_slab >> 1) + wc * 16)
                    : static_cast<const void*>(W_data);
                cp_async_cg_16_l2<256>(&smem.main.s_W[st][wn][wc * 16], src, pred);
            }
            if (tid < BN) {
                int n_abs = n_base + tid;
                bool pred = (n_abs < N) && (bk0 + 3 < num_blocks_k);
                const void* src = pred
                    ? static_cast<const void*>(W_scale + exp_s_base + static_cast<int64_t>(n_abs) * num_blocks_k + bk0)
                    : static_cast<const void*>(W_scale);
                cp_async_ca_4(&smem.main.s_SW[st][tid][0], src, pred);
            }
        };

        auto issue_A_and_SA = [&](int st, int k_slab) {
            int bk0 = k_slab >> 5;
            constexpr int A_VECS = BM * 8;
            #pragma unroll
            for (int idx = tid; idx < A_VECS; idx += THREADS) {
                int am = idx >> 3;
                int ac = idx & 7;
                bool pred = (am < m_cnt) && ((k_slab + ac * 16) < K);
                int src_row = pred ? (IND_A ? __ldg(&gather_tok_idx[in_row_off + am]) : (in_row_off + am)) : 0;
                const void* src = pred
                    ? static_cast<const void*>(A_fp8_perm + static_cast<int64_t>(src_row) * K + k_slab + ac * 16)
                    : static_cast<const void*>(A_fp8_perm);
                cp_async_cg_16(&smem.main.s_A[st][am][ac * 16], src, pred);
            }
            if (tid < BM) {
                bool pred = (tid < m_cnt) && (bk0 + 3 < num_blocks_k);
                int src_row = pred ? (IND_A ? __ldg(&gather_tok_idx[in_row_off + tid]) : (in_row_off + tid)) : 0;
                const void* src = pred
                    ? static_cast<const void*>(A_scale + static_cast<int64_t>(src_row) * num_blocks_k + bk0)
                    : static_cast<const void*>(A_scale);
                cp_async_ca_4(&smem.main.s_SA[st][tid][0], src, pred);
            }
        };

        float acc[M_FRAGS][2][4];
        #pragma unroll
        for (int mf = 0; mf < M_FRAGS; ++mf) {
            acc[mf][0][0] = 0.0f; acc[mf][0][1] = 0.0f; acc[mf][0][2] = 0.0f; acc[mf][0][3] = 0.0f;
            acc[mf][1][0] = 0.0f; acc[mf][1][1] = 0.0f; acc[mf][1][2] = 0.0f; acc[mf][1][3] = 0.0f;
        }

        issue_A_and_SA(0, 0);
        issue_W_and_SW(0, 0);
        cp_async_commit();
        if (num_slabs > 1) {
            issue_A_and_SA(1, BK);
            issue_W_and_SW(1, BK);
            cp_async_commit();
        }

        for (int slab = 0; slab < num_slabs; ++slab) {
            if (slab + 1 < num_slabs) cp_async_wait<1>();
            else                      cp_async_wait<0>();
            __syncthreads();

            int st = slab & 1;
            uint32_t sfB0 = (t == 0) ? *reinterpret_cast<const uint32_t*>(&smem.main.s_SW[st][n0][0]) : 0x7f7f7f7fu;
            uint32_t sfB1 = (t == 0) ? *reinterpret_cast<const uint32_t*>(&smem.main.s_SW[st][n1][0]) : 0x7f7f7f7fu;

            uint32_t sfA_f[M_FRAGS];
            #pragma unroll
            for (int mf = 0; mf < M_FRAGS; ++mf) {
                int m0 = mf * 16;
                if (t == 0)      sfA_f[mf] = *reinterpret_cast<const uint32_t*>(&smem.main.s_SA[st][m0 + g    ][0]);
                else if (t == 1) sfA_f[mf] = *reinterpret_cast<const uint32_t*>(&smem.main.s_SA[st][m0 + g + 8][0]);
                else             sfA_f[mf] = 0x7f7f7f7fu;
            }

            constexpr uint32_t E2M1_MASK = 0x3c3c3c3cu;
            auto run_k32 = [&](auto k_tag) {
                constexpr int ks = decltype(k_tag)::value;
                int wb = ks * 16 + 4 * t;
                uint32_t x0 = *reinterpret_cast<const uint32_t*>(&smem.main.s_W[st][n0][wb]);
                uint32_t x1 = *reinterpret_cast<const uint32_t*>(&smem.main.s_W[st][n1][wb]);
                uint32_t b0_0 = (x0 << 2) & E2M1_MASK;
                uint32_t b1_0 = (x0 >> 2) & E2M1_MASK;
                uint32_t b0_1 = (x1 << 2) & E2M1_MASK;
                uint32_t b1_1 = (x1 >> 2) & E2M1_MASK;

                int ka = ks * 32 + 4 * t;
                #pragma unroll
                for (int mf = 0; mf < M_FRAGS; ++mf) {
                    if (mf < active_frags) {
                        int m0 = mf * 16;
                        uint32_t a0 = *reinterpret_cast<const uint32_t*>(&smem.main.s_A[st][m0 + g    ][ka     ]);
                        uint32_t a1 = *reinterpret_cast<const uint32_t*>(&smem.main.s_A[st][m0 + g + 8][ka     ]);
                        uint32_t a2 = *reinterpret_cast<const uint32_t*>(&smem.main.s_A[st][m0 + g    ][ka + 16]);
                        uint32_t a3 = *reinterpret_cast<const uint32_t*>(&smem.main.s_A[st][m0 + g + 8][ka + 16]);

                        mma_mxf8f4_m16n8k32<ks, 0, ks, 0>(acc[mf][0], a0, a1, a2, a3, b0_0, b1_0, sfA_f[mf], sfB0);
                        mma_mxf8f4_m16n8k32<ks, 0, ks, 0>(acc[mf][1], a0, a1, a2, a3, b0_1, b1_1, sfA_f[mf], sfB1);
                    }
                }
            };

            run_k32(std::integral_constant<int, 0>{});
            run_k32(std::integral_constant<int, 1>{});
            run_k32(std::integral_constant<int, 2>{});
            run_k32(std::integral_constant<int, 3>{});

            __syncthreads();
            if (slab + 2 < num_slabs) {
                int nxt = slab + 2;
                issue_A_and_SA(nxt & 1, nxt * BK);
                issue_W_and_SW(nxt & 1, nxt * BK);
                cp_async_commit();
            }
        }

        if constexpr (IS_W1) {
            auto act_f = [&](float v) -> float {
                float c = clamp_scale * tanhf(v * inv_clamp_scale);
                float r = fmaxf(0.0f, c);
                return r * r;
            };
            uint8_t* c_fp8 = static_cast<uint8_t*>(C_out);
            int num_n_blks = N >> 5;
            int n_blk_base = n_base >> 5;

            if constexpr (PAIR_EPI) {
                // Bet 2A: Paired-warp 2-barrier W1 epilogue (0 s_val staging, 0 byte diffs vs legacy!)
                #pragma unroll
                for (int mf = 0; mf < M_FRAGS; ++mf) {
                    if (mf < active_frags) {
                        acc[mf][0][0] = act_f(acc[mf][0][0]);
                        acc[mf][0][1] = act_f(acc[mf][0][1]);
                        acc[mf][0][2] = act_f(acc[mf][0][2]);
                        acc[mf][0][3] = act_f(acc[mf][0][3]);
                        acc[mf][1][0] = act_f(acc[mf][1][0]);
                        acc[mf][1][1] = act_f(acc[mf][1][1]);
                        acc[mf][1][2] = act_f(acc[mf][1][2]);
                        acc[mf][1][3] = act_f(acc[mf][1][3]);

                        float mx0 = fmaxf(fmaxf(fabsf(acc[mf][0][0]), fabsf(acc[mf][0][1])),
                                          fmaxf(fabsf(acc[mf][1][0]), fabsf(acc[mf][1][1])));
                        float mx1 = fmaxf(fmaxf(fabsf(acc[mf][0][2]), fabsf(acc[mf][0][3])),
                                          fmaxf(fabsf(acc[mf][1][2]), fabsf(acc[mf][1][3])));
                        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
                        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
                        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
                        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
                        if (t == 0) {
                            smem.epi_pair.s_amax[mf][warp][g    ] = mx0;
                            smem.epi_pair.s_amax[mf][warp][g + 8] = mx1;
                        }
                    }
                }
                __syncthreads(); // Barrier #1

                const int blk = warp >> 1;
                const int wa  = blk << 1;
                const int wb  = wa + 1;
                const int half_col = (warp & 1) * 16;
                uint32_t local_nz = 0u;
                #pragma unroll
                for (int mf = 0; mf < M_FRAGS; ++mf) {
                    if (mf < active_frags) {
                        int r0 = mf * 16 + g;
                        int r1 = r0 + 8;
                        if (r0 < m_cnt) {
                            float amax0 = fmaxf(smem.epi_pair.s_amax[mf][wa][g], smem.epi_pair.s_amax[mf][wb][g]);
                            uint8_t e0 = 127u; float inv0 = 1.0f;
                            ue8m0_from_amax_e4m3(amax0, e0, inv0);
                            if ((warp & 1) == 0 && t == 0) {
                                C_scale[static_cast<int64_t>(out_row_off + r0) * num_n_blks + n_blk_base + blk] = e0;
                            }
                            #pragma unroll
                            for (int ns = 0; ns < 2; ++ns) {
                                int lc0 = half_col + ns * 8 + 2 * t;
                                uint8_t q0 = __nv_fp8_e4m3(fminf(fmaxf(acc[mf][ns][0] * inv0, -448.0f), 448.0f)).__x;
                                uint8_t q1 = __nv_fp8_e4m3(fminf(fmaxf(acc[mf][ns][1] * inv0, -448.0f), 448.0f)).__x;
                                smem.epi_pair.s_q[r0][blk * 32 + (lc0 >> 1)]      = q0;
                                smem.epi_pair.s_q[r0][blk * 32 + 16 + (lc0 >> 1)] = q1;
                                if (tile_mask != nullptr) {
                                    if ((q0 & 0x7Fu) != 0u) local_nz |= (1u << lc0);
                                    if ((q1 & 0x7Fu) != 0u) local_nz |= (1u << (lc0 + 1));
                                }
                            }
                        }
                        if (r1 < m_cnt) {
                            float amax1 = fmaxf(smem.epi_pair.s_amax[mf][wa][g + 8], smem.epi_pair.s_amax[mf][wb][g + 8]);
                            uint8_t e1 = 127u; float inv1 = 1.0f;
                            ue8m0_from_amax_e4m3(amax1, e1, inv1);
                            if ((warp & 1) == 0 && t == 0) {
                                C_scale[static_cast<int64_t>(out_row_off + r1) * num_n_blks + n_blk_base + blk] = e1;
                            }
                            #pragma unroll
                            for (int ns = 0; ns < 2; ++ns) {
                                int lc0 = half_col + ns * 8 + 2 * t;
                                uint8_t q2 = __nv_fp8_e4m3(fminf(fmaxf(acc[mf][ns][2] * inv1, -448.0f), 448.0f)).__x;
                                uint8_t q3 = __nv_fp8_e4m3(fminf(fmaxf(acc[mf][ns][3] * inv1, -448.0f), 448.0f)).__x;
                                smem.epi_pair.s_q[r1][blk * 32 + (lc0 >> 1)]      = q2;
                                smem.epi_pair.s_q[r1][blk * 32 + 16 + (lc0 >> 1)] = q3;
                                if (tile_mask != nullptr) {
                                    if ((q2 & 0x7Fu) != 0u) local_nz |= (1u << lc0);
                                    if ((q3 & 0x7Fu) != 0u) local_nz |= (1u << (lc0 + 1));
                                }
                            }
                        }
                    }
                }
                if constexpr (WARPS_N == 8) {
                    if (tile_mask != nullptr) {
                        local_nz |= __shfl_xor_sync(0xffffffffu, local_nz, 16);
                        local_nz |= __shfl_xor_sync(0xffffffffu, local_nz, 8);
                        local_nz |= __shfl_xor_sync(0xffffffffu, local_nz, 4);
                        local_nz |= __shfl_xor_sync(0xffffffffu, local_nz, 2);
                        local_nz |= __shfl_xor_sync(0xffffffffu, local_nz, 1);
                        if (lane == 0) s_wmask[warp] = local_nz;
                    }
                }
                __syncthreads(); // Barrier #2
                if constexpr (WARPS_N == 8) {
                    if (tile_mask != nullptr && tid < 4) {
                        tile_mask[static_cast<int64_t>(tile_base + ti) * num_n_blks + n_blk_base + tid] =
                            s_wmask[tid * 2] | s_wmask[tid * 2 + 1];
                    }
                }

                int total_u4 = m_cnt * 8;
                for (int idx = tid; idx < total_u4; idx += THREADS) {
                    int rr = idx >> 3;
                    int vc = idx & 7;
                    if ((n_base + vc * 16) < N) {
                        *reinterpret_cast<uint4*>(
                            c_fp8 + static_cast<int64_t>(out_row_off + rr) * N + n_base + vc * 16) =
                            *reinterpret_cast<const uint4*>(&smem.epi_pair.s_q[rr][vc * 16]);
                    }
                }
                __syncthreads();
            } else {
                if (tile_mask != nullptr && tid < 4) s_wmask[tid] = 0u;
                for (int mf = 0; mf < M_FRAGS; ++mf) {
                    if (mf >= active_frags) break;
                    #pragma unroll
                    for (int ns = 0; ns < 2; ++ns) {
                        int col = warp * 16 + ns * 8 + 2 * t;
                        smem.epi.s_val[g    ][col    ] = act_f(acc[mf][ns][0]);
                        smem.epi.s_val[g    ][col + 1] = act_f(acc[mf][ns][1]);
                        smem.epi.s_val[g + 8][col    ] = act_f(acc[mf][ns][2]);
                        smem.epi.s_val[g + 8][col + 1] = act_f(acc[mf][ns][3]);
                    }
                    __syncthreads();

                    for (int bi = warp; bi < 64; bi += 8) {
                        int rr  = bi >> 2;
                        int blk = bi & 3;
                        int abs_r = mf * 16 + rr;
                        if (abs_r < m_cnt) {
                            float v = smem.epi.s_val[rr][blk * 32 + lane];
                            float amax = fabsf(v);
                            #pragma unroll
                            for (int off = 16; off > 0; off >>= 1) {
                                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
                            }
                            uint8_t e = 127u;
                            float inv = 1.0f;
                            ue8m0_from_amax_e4m3(amax, e, inv);
                            uint8_t q = __nv_fp8_e4m3(fminf(fmaxf(v * inv, -448.0f), 448.0f)).__x;
                            int perm_i = ((lane & 1) << 4) | (lane >> 1);
                            smem.epi.s_q[rr][blk * 32 + perm_i] = q;
                            if (tile_mask != nullptr) {
                                uint32_t m = __ballot_sync(0xffffffffu, (q & 0x7Fu) != 0u);
                                if (lane == 0 && m != 0u) atomicOr(&s_wmask[blk], m);
                            }
                            if (lane == 0) {
                                C_scale[static_cast<int64_t>(out_row_off + abs_r) * num_n_blks + n_blk_base + blk] = e;
                            }
                        }
                    }
                    __syncthreads();

                    for (int idx = tid; idx < 16 * 8; idx += THREADS) {
                        int rr = idx >> 3;
                        int vc = idx & 7;
                        int abs_r = mf * 16 + rr;
                        if (abs_r < m_cnt && (n_base + vc * 16) < N) {
                            *reinterpret_cast<uint4*>(
                                c_fp8 + static_cast<int64_t>(out_row_off + abs_r) * N + n_base + vc * 16) =
                                *reinterpret_cast<const uint4*>(&smem.epi.s_q[rr][vc * 16]);
                        }
                    }
                    __syncthreads();
                }
                if (tile_mask != nullptr && tid < 4) {
                    tile_mask[static_cast<int64_t>(tile_base + ti) * num_n_blks + n_blk_base + tid] = s_wmask[tid];
                }
            }
        } else {
            __nv_bfloat16* c_bf16 = static_cast<__nv_bfloat16*>(C_out);
            #pragma unroll
            for (int ns = 0; ns < 2; ++ns) {
                int col = n_base + warp * 16 + ns * 8 + 2 * t;
                if (col + 1 < N) {
                    #pragma unroll
                    for (int mf = 0; mf < M_FRAGS; ++mf) {
                        if (mf < active_frags) {
                            int r0 = mf * 16 + g;
                            int r1 = r0 + 8;
                            if (r0 < m_cnt) {
                                *reinterpret_cast<__nv_bfloat162*>(
                                    c_bf16 + static_cast<int64_t>(out_row_off + r0) * N + col) =
                                    __floats2bfloat162_rn(acc[mf][ns][0], acc[mf][ns][1]);
                            }
                            if (r1 < m_cnt) {
                                *reinterpret_cast<__nv_bfloat162*>(
                                    c_bf16 + static_cast<int64_t>(out_row_off + r1) * N + col) =
                                    __floats2bfloat162_rn(acc[mf][ns][2], acc[mf][ns][3]);
                            }
                        }
                    }
                }
            }
            __syncthreads();
        }
    }
}

} // namespace

namespace {
// ============================================================================
// Round 10 P0-A: Single-Copy K-Major BN=256 Activation-Sparse ReLU² W2 Kernels
//   - Zero extra permanent or peak GPU weight memory (exact 4,352 B/W2StripeK32)
//   - Decode (T=1, T=2..32): 100% coalesced 128B bursts, exact joint-zero K-row skipping,
//     2-stage cp.async pipelining, Split-K S=4..8 for C=1, structural cnt>8 elimination!
//   - Prefill (Track A BF16 & Track B QMMA): BM64/BM96 x BN256 single-copy ldmatrix.m16n16.x2.trans.b8
//     with hardware-predicated cp.async exact-zero K-row skipping (~40.5% DRAM savings on BM96!).
// ============================================================================
__device__ __forceinline__ void ldmatrix_m16n16_x2_trans_b8(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr)
{
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m16n16.x2.trans.shared::cta.b8 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(smem_addr)
    );
}

// Decode T=1 sparse K-major W2 v3:
//   - 2-stage cp.async.cg 16B (exact 128B bursts, zero DRAM read on dead k_in!)
//   - ZERO s_live_k barrier (predicated directly on live bitmask; iterates set bits via __ffs!)
//   - Exact power-of-2 UE8M0 pre-scale eliminates blk_acc!
template <int L2_BYTES = 128, bool WARP_COMPACT = true, bool DETERMINISTIC = false>
__global__ void moe_w2_kmajor_sparse_t1_kernel_cutlass(
    const __nv_bfloat16* __restrict__ inter_in,   // [T * 10, 4096]
    const uint32_t* __restrict__ act_mask,        // [T * 10, 128]
    const int32_t* __restrict__ topk_ids,         // [T, 10]
    const float* __restrict__ topk_weights,       // [T, 10]
    const W2StripeK32* __restrict__ w2_kmajor,    // [E, 128, 3]
    float* __restrict__ out_accum_f32,            // [T, 768]
    int top_k, int num_experts, int hidden_dim, int latent_dim, int split_k,
    float* __restrict__ split_out_f32 = nullptr)
{
    int slot        = blockIdx.y;
    int num_stripes = latent_dim >> 8; // 3
    int sp          = blockIdx.x / num_stripes;
    int n_stripe    = blockIdx.x - sp * num_stripes;
    int tid         = threadIdx.x; // 0..255 == n_local!
    int n_abs       = (n_stripe << 8) + tid;
    if (n_abs >= latent_dim) return;

    int expert_id = topk_ids[slot];
    if (expert_id < 0 || expert_id >= num_experts) {
        if constexpr (DETERMINISTIC) {
            split_out_f32[(static_cast<int64_t>(slot) * split_k + sp) * latent_dim + n_abs] = 0.0f;
        }
        return;
    }

    int num_bk   = hidden_dim >> 5; // 128
    int bk_start = (sp * num_bk) / split_k;
    int bk_end   = ((sp + 1) * num_bk) / split_k;
    int bk_span  = bk_end - bk_start;

    __shared__ uint32_t s_jmask[WARP_COMPACT ? 1 : 128];
    __shared__ uint16_t s_live_bk[128];
    __shared__ uint32_t s_live_msk[128];
    __shared__ int32_t  s_n_live;
    __align__(16) __shared__ uint8_t s_code[2][32][128];
    __align__(16) __shared__ uint8_t s_scale[2][256];
    __shared__ __nv_bfloat16 s_x[2][32];

    const uint32_t* mask_row = act_mask + static_cast<int64_t>(slot) * num_bk;
    if constexpr (WARP_COMPACT) {
        int warp = tid >> 5;
        int lane = tid & 31;
        if (bk_span <= 32) {
            if (warp == 0) {
                uint32_t m = (lane < bk_span) ? __ldg(mask_row + bk_start + lane) : 0u;
                uint32_t b = __ballot_sync(0xffffffffu, m != 0u);
                if (m != 0u) {
                    int pos = __popc(b & ((1u << lane) - 1u));
                    s_live_bk[pos]  = static_cast<uint16_t>(bk_start + lane);
                    s_live_msk[pos] = m;
                }
                if (lane == 0) s_n_live = __popc(b);
            }
            __syncthreads();
        } else {
            __shared__ int32_t s_wc[4];
            uint32_t my_m = 0u;
            uint32_t my_b = 0u;
            if (warp < 4) {
                my_m = (tid < bk_span) ? __ldg(mask_row + bk_start + tid) : 0u;
                my_b = __ballot_sync(0xffffffffu, my_m != 0u);
                if (lane == 0) s_wc[warp] = __popc(my_b);
            }
            __syncthreads();
            if (warp < 4) {
                int woff = 0;
                for (int w = 0; w < warp; ++w) woff += s_wc[w];
                if (my_m != 0u) {
                    int pos = woff + __popc(my_b & ((1u << lane) - 1u));
                    s_live_bk[pos]  = static_cast<uint16_t>(bk_start + tid);
                    s_live_msk[pos] = my_m;
                }
                if (tid == 0) s_n_live = s_wc[0] + s_wc[1] + s_wc[2] + s_wc[3];
            }
            __syncthreads();
        }
    } else {
        if (tid < bk_span) {
            s_jmask[tid] = __ldg(mask_row + bk_start + tid);
        }
        __syncthreads();
        if (tid == 0) {
            int nl = 0;
            for (int i = 0; i < bk_span; ++i) {
                uint32_t m = s_jmask[i];
                if (m != 0u) {
                    s_live_bk[nl]  = static_cast<uint16_t>(bk_start + i);
                    s_live_msk[nl] = m;
                    nl++;
                }
            }
            s_n_live = nl;
        }
        __syncthreads();
    }
    int n_live = s_n_live;
    if (n_live == 0) {
        if constexpr (DETERMINISTIC) {
            split_out_f32[(static_cast<int64_t>(slot) * split_k + sp) * latent_dim + n_abs] = 0.0f;
        }
        return;
    }

    const W2StripeK32* exp_base = w2_kmajor + static_cast<int64_t>(expert_id) * num_bk * num_stripes;
    const __nv_bfloat16* x_row  = inter_in + static_cast<int64_t>(slot) * hidden_dim;

    auto issue_stage = [&](int st, int bk, uint32_t live) {
        const W2StripeK32* blk_ptr = exp_base + static_cast<int64_t>(bk) * num_stripes + n_stripe;
        if (tid < 16) {
            cp_async_cg_16(&s_scale[st][tid << 4], blk_ptr->scale + (tid << 4), true);
        }
        int k_in = tid >> 3;
        int c16  = tid & 7;
        if ((live >> k_in) & 1u) {
            cp_async_cg_16_l2<L2_BYTES>(&s_code[st][k_in][c16 << 4], blk_ptr->code[k_in] + (c16 << 4), true);
        }
        cp_async_commit();
        if (tid < 32 && ((live >> tid) & 1u)) {
            s_x[st][tid] = __ldg(x_row + (bk << 5) + tid);
        }
    };

    issue_stage(0, s_live_bk[0], s_live_msk[0]);
    if (n_live > 1) {
        issue_stage(1, s_live_bk[1], s_live_msk[1]);
    }

    const int p     = ((tid >> 4) << 3) | (tid & 7);
    const int is_hi = (tid >> 3) & 1;
    float acc = 0.0f;

    for (int li = 0; li < n_live; ++li) {
        if (li + 1 < n_live) cp_async_wait<1>();
        else                 cp_async_wait<0>();
        __syncthreads();

        int st = li & 1;
        uint32_t live = s_live_msk[li];
        float sc = ue8m0_to_float(s_scale[st][tid]);
        while (live != 0u) {
            int k_in = __ffs(live) - 1;
            live &= (live - 1u);
            float2 wf = decode_fp4x2_hw(s_code[st][k_in][p]);
            float wv  = (is_hi ? wf.y : wf.x) * sc;
            acc = fmaf(wv, __bfloat162float(s_x[st][k_in]), acc);
        }

        __syncthreads();
        if (li + 2 < n_live) {
            issue_stage((li + 2) & 1, s_live_bk[li + 2], s_live_msk[li + 2]);
        }
    }

    if constexpr (DETERMINISTIC) {
        split_out_f32[(static_cast<int64_t>(slot) * split_k + sp) * latent_dim + n_abs] = acc;
    } else if (acc != 0.0f) {
        int t = slot / top_k;
        float wt = topk_weights[slot];
        atomicAdd(&out_accum_f32[static_cast<int64_t>(t) * latent_dim + n_abs], acc * wt);
    }
}

// Decode T=2..32 sparse K-major deduplicated W2 v3:
//   - 2-stage cp.async.cg 16B (exact 128B bursts, zero DRAM read on dead k_in!)
//   - Eliminates s_live_k & 3rd barrier inside issue_stage (2 barriers/k_blk, 0 prefix scans!)
//   - Exact power-of-2 UE8M0 pre-scale eliminates blk_acc[M_CAP] (high occupancy at M_CAP=32!)
template <int M_CAP, int L2_BYTES = 128, bool WARP_COMPACT = true, bool DETERMINISTIC = false>
__global__ void moe_w2_kmajor_sparse_dedup_kernel_cutlass(
    const __nv_bfloat16* __restrict__ inter_in,   // [total_slots, 4096]
    const uint32_t* __restrict__ act_mask,        // [total_slots, 128]
    const int32_t* __restrict__ d_num_uniq,       // [1]
    const int32_t* __restrict__ uniq_ids,         // [<= total_slots]
    const int32_t* __restrict__ uniq_offs,        // [<= total_slots]
    const int32_t* __restrict__ uniq_cnts,        // [<= total_slots]
    const int32_t* __restrict__ gather_tok,       // [total_slots]
    const float* __restrict__ gather_wt,          // [total_slots]
    const W2StripeK32* __restrict__ w2_kmajor,    // [E, 128, 3]
    float* __restrict__ out_accum_f32,            // [T, 768]
    int hidden_dim, int latent_dim, int split_k,
    float* __restrict__ split_out_f32 = nullptr)
{
    int ui = blockIdx.y;
    if (ui >= *d_num_uniq) return;

    int expert_id = uniq_ids[ui];
    int off       = uniq_offs[ui];
    int cnt       = uniq_cnts[ui];
    if (cnt <= 0) return;

    int num_stripes = latent_dim >> 8; // 3
    int sp          = blockIdx.x / num_stripes;
    int n_stripe    = blockIdx.x - sp * num_stripes;
    int tid         = threadIdx.x; // 0..255 == n_local
    int warp        = tid >> 5;
    int lane        = tid & 31;
    int n_abs       = (n_stripe << 8) + tid;
    if (n_abs >= latent_dim) return;

    if (cnt > M_CAP || expert_id < 0 || expert_id >= 512) {
        if constexpr (DETERMINISTIC) {
            for (int m = 0; m < cnt; ++m) {
                split_out_f32[(static_cast<int64_t>(off + m) * split_k + sp) * latent_dim + n_abs] = 0.0f;
            }
        }
        return;
    }

    int num_bk   = hidden_dim >> 5; // 128
    int bk_start = (sp * num_bk) / split_k;
    int bk_end   = ((sp + 1) * num_bk) / split_k;
    int bk_span  = bk_end - bk_start;

    __shared__ uint32_t s_jmask[WARP_COMPACT ? 1 : 128];
    __shared__ uint16_t s_live_bk[128];
    __shared__ uint32_t s_live_msk[128];
    __shared__ int32_t  s_n_live;
    __shared__ int32_t  s_tok[M_CAP];
    __shared__ float    s_wt[M_CAP];
    __align__(16) __shared__ uint8_t s_code[2][32][128];
    __align__(16) __shared__ uint8_t s_scale[2][256];
    __shared__ __nv_bfloat16 s_x[2][32][M_CAP + 2];

    if (tid < cnt && tid < M_CAP) {
        s_tok[tid] = gather_tok[off + tid];
        s_wt[tid]  = gather_wt[off + tid];
    }
    if constexpr (WARP_COMPACT) {
        if (bk_span <= 32) {
            if (warp == 0) {
                uint32_t msk = 0u;
                if (lane < bk_span) {
                    int bk = bk_start + lane;
                    for (int m = 0; m < cnt; ++m) {
                        msk |= __ldg(act_mask + static_cast<int64_t>(off + m) * num_bk + bk);
                    }
                }
                uint32_t b = __ballot_sync(0xffffffffu, msk != 0u);
                if (msk != 0u) {
                    int pos = __popc(b & ((1u << lane) - 1u));
                    s_live_bk[pos]  = static_cast<uint16_t>(bk_start + lane);
                    s_live_msk[pos] = msk;
                }
                if (lane == 0) s_n_live = __popc(b);
            }
            __syncthreads();
        } else {
            __shared__ int32_t s_wc[4];
            uint32_t my_m = 0u;
            uint32_t my_b = 0u;
            if (warp < 4) {
                if (tid < bk_span) {
                    int bk = bk_start + tid;
                    for (int m = 0; m < cnt; ++m) {
                        my_m |= __ldg(act_mask + static_cast<int64_t>(off + m) * num_bk + bk);
                    }
                }
                my_b = __ballot_sync(0xffffffffu, my_m != 0u);
                if (lane == 0) s_wc[warp] = __popc(my_b);
            }
            __syncthreads();
            if (warp < 4) {
                int woff = 0;
                for (int w = 0; w < warp; ++w) woff += s_wc[w];
                if (my_m != 0u) {
                    int pos = woff + __popc(my_b & ((1u << lane) - 1u));
                    s_live_bk[pos]  = static_cast<uint16_t>(bk_start + tid);
                    s_live_msk[pos] = my_m;
                }
                if (tid == 0) s_n_live = s_wc[0] + s_wc[1] + s_wc[2] + s_wc[3];
            }
            __syncthreads();
        }
    } else {
        if (tid < bk_span) {
            int bk = bk_start + tid;
            uint32_t msk = 0u;
            for (int m = 0; m < cnt; ++m) {
                msk |= __ldg(act_mask + static_cast<int64_t>(off + m) * num_bk + bk);
            }
            s_jmask[tid] = msk;
        }
        __syncthreads();

        if (tid == 0) {
            int nl = 0;
            for (int i = 0; i < bk_span; ++i) {
                uint32_t m = s_jmask[i];
                if (m != 0u) {
                    s_live_bk[nl]  = static_cast<uint16_t>(bk_start + i);
                    s_live_msk[nl] = m;
                    nl++;
                }
            }
            s_n_live = nl;
        }
        __syncthreads();
    }

    int n_live = s_n_live;
    if (n_live == 0) {
        if constexpr (DETERMINISTIC) {
            for (int m = 0; m < cnt; ++m) {
                split_out_f32[(static_cast<int64_t>(off + m) * split_k + sp) * latent_dim + n_abs] = 0.0f;
            }
        }
        return;
    }

    const W2StripeK32* exp_base = w2_kmajor + static_cast<int64_t>(expert_id) * num_bk * num_stripes;

    auto issue_stage = [&](int st, int bk, uint32_t live) {
        const W2StripeK32* blk_ptr = exp_base + static_cast<int64_t>(bk) * num_stripes + n_stripe;
        if (tid < 16) {
            cp_async_cg_16(&s_scale[st][tid << 4], blk_ptr->scale + (tid << 4), true);
        }
        int k_in = tid >> 3;
        int c16  = tid & 7;
        if ((live >> k_in) & 1u) {
            cp_async_cg_16_l2<L2_BYTES>(&s_code[st][k_in][c16 << 4], blk_ptr->code[k_in] + (c16 << 4), true);
        }
        cp_async_commit();
        if ((live >> lane) & 1u) {
            int k_abs = (bk << 5) + lane;
            for (int m = warp; m < cnt; m += 8) {
                s_x[st][lane][m] = __ldg(inter_in + static_cast<int64_t>(off + m) * hidden_dim + k_abs);
            }
        }
    };

    issue_stage(0, s_live_bk[0], s_live_msk[0]);
    if (n_live > 1) {
        issue_stage(1, s_live_bk[1], s_live_msk[1]);
    }

    const int p     = ((tid >> 4) << 3) | (tid & 7);
    const int is_hi = (tid >> 3) & 1;

    float acc[M_CAP];
    #pragma unroll
    for (int m = 0; m < M_CAP; ++m) acc[m] = 0.0f;

    auto run_block_k = [&](auto k_tag, int st, uint32_t live, float sc) {
        constexpr int KU = decltype(k_tag)::value;
        while (live != 0u) {
            int k_in = __ffs(live) - 1;
            live &= (live - 1u);
            float2 wf = decode_fp4x2_hw(s_code[st][k_in][p]);
            float wv  = (is_hi ? wf.y : wf.x) * sc;
            #pragma unroll
            for (int m = 0; m < KU; ++m) {
                if (m < cnt) {
                    acc[m] = fmaf(wv, __bfloat162float(s_x[st][k_in][m]), acc[m]);
                }
            }
        }
    };

    for (int li = 0; li < n_live; ++li) {
        if (li + 1 < n_live) cp_async_wait<1>();
        else                 cp_async_wait<0>();
        __syncthreads();

        int st        = li & 1;
        uint32_t live = s_live_msk[li];
        float sc      = ue8m0_to_float(s_scale[st][tid]);

        if (cnt == 1) {
            run_block_k(std::integral_constant<int, 1>{}, st, live, sc);
        } else if (cnt == 2) {
            run_block_k(std::integral_constant<int, 2>{}, st, live, sc);
        } else if (cnt <= 4) {
            run_block_k(std::integral_constant<int, 4>{}, st, live, sc);
        } else {
            if constexpr (M_CAP >= 8) {
                if (cnt <= 8) {
                    run_block_k(std::integral_constant<int, 8>{}, st, live, sc);
                } else if constexpr (M_CAP >= 16) {
                    if (cnt <= 16) {
                        run_block_k(std::integral_constant<int, 16>{}, st, live, sc);
                    } else if constexpr (M_CAP >= 32) {
                        run_block_k(std::integral_constant<int, 32>{}, st, live, sc);
                    }
                }
            }
        }

        __syncthreads();
        if (li + 2 < n_live) {
            issue_stage((li + 2) & 1, s_live_bk[li + 2], s_live_msk[li + 2]);
        }
    }

    #pragma unroll
    for (int m = 0; m < M_CAP; ++m) {
        if (m < cnt) {
            if constexpr (DETERMINISTIC) {
                split_out_f32[(static_cast<int64_t>(off + m) * split_k + sp) * latent_dim + n_abs] = acc[m];
            } else if (acc[m] != 0.0f) {
                atomicAdd(&out_accum_f32[static_cast<int64_t>(s_tok[m]) * latent_dim + n_abs], acc[m] * s_wt[m]);
            }
        }
    }
}

// Round 7 Bet A: Flash TP=4 (L=1536, H=1792) Register-Direct Sparse K-Major W2 (8 outputs/lane, 6 warps = all 6 stripes/CTA)
//   - Eliminates s_code SMEM (1,072 B total SMEM), inner-K barriers (1 CTA __syncthreads() total),
//     serial tid==0 compaction, and 2x redundant FP4 decodes!
//   - Exact aligned 128B coalesced warp loads (`ld.global.cs.u32`), 4-deep register lookahead, SK=14 (4 K32-blks/CTA),
//     64 regs, 0 bytes stack/spills, handles all T=2..32 via 4-token tiles!
template <int N_WARPS = 6, int SK = 14, int PIPE = 4, bool DETERMINISTIC = false>
__global__ void moe_w2_kmajor_sparse_dedup_direct_8out_kernel_cutlass(
    const __nv_bfloat16* __restrict__ inter_in,   // [total_slots, 1792]
    const uint32_t* __restrict__ act_mask,        // [total_slots, 56]
    const int32_t* __restrict__ d_num_tiles,      // [1]
    const int32_t* __restrict__ tile_ids,         // [<= total_slots]
    const int32_t* __restrict__ tile_offs,        // [<= total_slots]
    const int32_t* __restrict__ tile_cnts,        // [<= total_slots] (1..4)
    const int32_t* __restrict__ gather_tok,       // [total_slots]
    const float* __restrict__ gather_wt,          // [total_slots]
    const W2StripeK32* __restrict__ w2_kmajor,    // [E, 56, 6]
    float* __restrict__ out_accum_f32,            // [T, 1536]
    int hidden_dim, int latent_dim,
    float* __restrict__ split_out_f32 = nullptr)
{
    constexpr int THREADS     = N_WARPS * 32;
    constexpr int MAX_BK_SPAN = (1792 / 32 + SK - 1) / SK; // 4 for SK=14
    constexpr int MAX_K_SPAN  = MAX_BK_SPAN * 32;          // 128 for SK=14

    int ui = blockIdx.y;
    if (ui >= *d_num_tiles) return;
    int expert_id = tile_ids[ui];
    int off       = tile_offs[ui];
    int cnt       = tile_cnts[ui];
    if (cnt <= 0) return;

    int num_stripes   = latent_dim >> 8; // 6
    int stripe_groups = num_stripes / N_WARPS;
    int sp            = blockIdx.x / stripe_groups;
    int sg            = blockIdx.x - sp * stripe_groups;

    int tid      = threadIdx.x;
    int warp     = tid >> 5;
    int lane     = tid & 31;
    int n_stripe = sg * N_WARPS + warp;
    if (n_stripe >= num_stripes) return;

    if (cnt > 4 || expert_id < 0 || expert_id >= 512) {
        if constexpr (DETERMINISTIC) {
            const int n0_z = ((lane >> 1) << 4) + ((lane & 1) << 2);
            const int n_base_z = (n_stripe << 8) + n0_z;
            for (int m = 0; m < cnt; ++m) {
                float* dst_z = split_out_f32 + (static_cast<int64_t>(off + m) * SK + sp) * latent_dim + n_base_z;
                for (int r = 0; r < 4; ++r) { dst_z[r] = 0.0f; dst_z[8 + r] = 0.0f; }
            }
        }
        return;
    }

    int num_bk   = hidden_dim >> 5; // 56
    int bk_start = (sp * num_bk) / SK;
    int bk_end   = ((sp + 1) * num_bk) / SK;
    int bk_span  = bk_end - bk_start;
    int k_start  = bk_start << 5;
    int k_span   = bk_span << 5;

    __shared__ uint32_t s_jmask[MAX_BK_SPAN];
    __shared__ int32_t  s_tok[4];
    __shared__ float    s_wt[4];
    __align__(16) __shared__ __nv_bfloat16 s_x[4][MAX_K_SPAN];

    if (tid < cnt) {
        s_tok[tid] = gather_tok[off + tid];
        s_wt[tid]  = gather_wt[off + tid];
    }
    if (tid < bk_span) {
        int bk = bk_start + tid;
        uint32_t msk = __ldg(act_mask + static_cast<int64_t>(off) * num_bk + bk);
        if (cnt > 1) msk |= __ldg(act_mask + static_cast<int64_t>(off + 1) * num_bk + bk);
        if (cnt > 2) msk |= __ldg(act_mask + static_cast<int64_t>(off + 2) * num_bk + bk);
        if (cnt > 3) msk |= __ldg(act_mask + static_cast<int64_t>(off + 3) * num_bk + bk);
        s_jmask[tid] = msk;
    }
    int vecs_per_tok = k_span >> 3;
    int total_vecs   = cnt * vecs_per_tok;
    for (int v = tid; v < total_vecs; v += THREADS) {
        int m  = v / vecs_per_tok;
        int kv = v - m * vecs_per_tok;
        const uint4* src = reinterpret_cast<const uint4*>(
            inter_in + static_cast<int64_t>(off + m) * hidden_dim + k_start);
        reinterpret_cast<uint4*>(s_x[m])[kv] = __ldg(src + kv);
    }
    __syncthreads();

    const W2StripeK32* exp_base = w2_kmajor + static_cast<int64_t>(expert_id) * num_bk * num_stripes;
    // W2StripeK32 packing invariant: p = 4*lane + {0..3} -> n_lo = n0 + {0..3}, n_hi = n0 + 8 + {0..3}
    const int n0         = ((lane >> 1) << 4) + ((lane & 1) << 2);
    const int p0         = lane << 2;
    const int n_abs_base = (n_stripe << 8) + n0;

    auto run_m = [&](auto m_tag) {
        constexpr int M = decltype(m_tag)::value;
        float acc_lo[M][4];
        float acc_hi[M][4];
        #pragma unroll
        for (int m = 0; m < M; ++m) {
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                acc_lo[m][b] = 0.0f;
                acc_hi[m][b] = 0.0f;
            }
        }

        for (int bi = 0; bi < bk_span; ++bi) {
            uint32_t live = s_jmask[bi];
            if (live == 0u) continue;
            int bk = bk_start + bi;
            const W2StripeK32* blk = exp_base + static_cast<int64_t>(bk) * num_stripes + n_stripe;

            uint32_t sc_lo_u32 = ld_cs_u32(blk->scale + n0);
            uint32_t sc_hi_u32 = ld_cs_u32(blk->scale + n0 + 8);

            int k_q[PIPE]{};
            uint32_t w_q[PIPE]{};
            int n_in = 0;
            #pragma unroll
            for (int p = 0; p < PIPE; ++p) {
                if (live != 0u) {
                    int ki = __ffs(live) - 1;
                    live &= (live - 1u);
                    k_q[p] = ki;
                    w_q[p] = ld_cs_u32(blk->code[ki] + p0);
                    n_in++;
                }
            }

            float sl[4], sh[4];
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                sl[b] = ue8m0_to_float(static_cast<uint8_t>((sc_lo_u32 >> (b * 8)) & 0xFFu));
                sh[b] = ue8m0_to_float(static_cast<uint8_t>((sc_hi_u32 >> (b * 8)) & 0xFFu));
            }
            const int k_base_s = bi << 5;

            while (n_in > 0) {
                int k_cur   = k_q[0];
                uint32_t w4 = w_q[0];
                #pragma unroll
                for (int p = 0; p < PIPE - 1; ++p) {
                    k_q[p] = k_q[p + 1];
                    w_q[p] = w_q[p + 1];
                }
                if (live != 0u) {
                    int ki = __ffs(live) - 1;
                    live &= (live - 1u);
                    k_q[PIPE - 1] = ki;
                    w_q[PIPE - 1] = ld_cs_u32(blk->code[ki] + p0);
                } else {
                    n_in--;
                }
                float xv[M];
                #pragma unroll
                for (int m = 0; m < M; ++m) {
                    if (m < cnt) xv[m] = __bfloat162float(s_x[m][k_base_s + k_cur]);
                }
                #pragma unroll
                for (int b = 0; b < 4; ++b) {
                    float2 wf = decode_fp4x2_hw(static_cast<uint8_t>((w4 >> (b * 8)) & 0xFFu));
                    float wl  = wf.x * sl[b];
                    float wh  = wf.y * sh[b];
                    #pragma unroll
                    for (int m = 0; m < M; ++m) {
                        if (m < cnt) {
                            acc_lo[m][b] = fmaf(wl, xv[m], acc_lo[m][b]);
                            acc_hi[m][b] = fmaf(wh, xv[m], acc_hi[m][b]);
                        }
                    }
                }
            }
        }

        #pragma unroll
        for (int m = 0; m < M; ++m) {
            if (m < cnt) {
                if constexpr (DETERMINISTIC) {
                    float* dst = split_out_f32 + (static_cast<int64_t>(off + m) * SK + sp) * latent_dim + n_abs_base;
                    #pragma unroll
                    for (int b = 0; b < 4; ++b) {
                        dst[b]     = acc_lo[m][b];
                        dst[8 + b] = acc_hi[m][b];
                    }
                } else {
                    int tok    = s_tok[m];
                    float wt   = s_wt[m];
                    float* dst = out_accum_f32 + static_cast<int64_t>(tok) * latent_dim + n_abs_base;
                    #pragma unroll
                    for (int b = 0; b < 4; ++b) {
                        if (acc_lo[m][b] != 0.0f) atomicAdd(dst + b, acc_lo[m][b] * wt);
                        if (acc_hi[m][b] != 0.0f) atomicAdd(dst + 8 + b, acc_hi[m][b] * wt);
                    }
                }
            }
        }
    };

    if (cnt == 1)      run_m(std::integral_constant<int, 1>{});
    else if (cnt == 2) run_m(std::integral_constant<int, 2>{});
    else               run_m(std::integral_constant<int, 4>{});
}

// Round 7 Bet A (low-register 40-reg variant, NC_FLASH_V7_W2_DIRECT=2): 6 warps x 3 stripes (4 outputs/lane)
template <int N_WARPS = 6, int SK = 14, int PIPE = 4, bool DETERMINISTIC = false>
__global__ void moe_w2_kmajor_sparse_dedup_direct_4out_kernel_cutlass(
    const __nv_bfloat16* __restrict__ inter_in,
    const uint32_t* __restrict__ act_mask,
    const int32_t* __restrict__ d_num_tiles,
    const int32_t* __restrict__ tile_ids,
    const int32_t* __restrict__ tile_offs,
    const int32_t* __restrict__ tile_cnts,
    const int32_t* __restrict__ gather_tok,
    const float* __restrict__ gather_wt,
    const W2StripeK32* __restrict__ w2_kmajor,
    float* __restrict__ out_accum_f32,
    int hidden_dim, int latent_dim,
    float* __restrict__ split_out_f32 = nullptr)
{
    constexpr int THREADS         = N_WARPS * 32;
    constexpr int MAX_BK_SPAN     = (1792 / 32 + SK - 1) / SK;
    constexpr int MAX_K_SPAN      = MAX_BK_SPAN * 32;
    constexpr int STRIPES_PER_CTA = N_WARPS / 2;

    int ui = blockIdx.y;
    if (ui >= *d_num_tiles) return;
    int expert_id = tile_ids[ui], off = tile_offs[ui], cnt = tile_cnts[ui];
    if (cnt <= 0) return;

    int num_stripes   = latent_dim >> 8;
    int stripe_groups = num_stripes / STRIPES_PER_CTA;
    int sp            = blockIdx.x / stripe_groups;
    int sg            = blockIdx.x - sp * stripe_groups;

    int tid      = threadIdx.x;
    int warp     = tid >> 5;
    int lane     = tid & 31;
    int n_stripe = sg * STRIPES_PER_CTA + (warp >> 1);
    int w_half   = warp & 1;
    if (n_stripe >= num_stripes) return;

    if (cnt > 4 || expert_id < 0 || expert_id >= 512) {
        if constexpr (DETERMINISTIC) {
            const int hl_z = (w_half << 5) + lane;
            const int n0_z = ((hl_z >> 2) << 4) + ((hl_z & 3) << 1);
            const int n_base_z = (n_stripe << 8) + n0_z;
            for (int m = 0; m < cnt; ++m) {
                float* dst_z = split_out_f32 + (static_cast<int64_t>(off + m) * SK + sp) * latent_dim + n_base_z;
                dst_z[0] = 0.0f; dst_z[1] = 0.0f; dst_z[8] = 0.0f; dst_z[9] = 0.0f;
            }
        }
        return;
    }

    int num_bk   = hidden_dim >> 5;
    int bk_start = (sp * num_bk) / SK;
    int bk_end   = ((sp + 1) * num_bk) / SK;
    int bk_span  = bk_end - bk_start;
    int k_start  = bk_start << 5;
    int k_span   = bk_span << 5;

    __shared__ uint32_t s_jmask[MAX_BK_SPAN];
    __shared__ int32_t  s_tok[4];
    __shared__ float    s_wt[4];
    __align__(16) __shared__ __nv_bfloat16 s_x[4][MAX_K_SPAN];

    if (tid < cnt) {
        s_tok[tid] = gather_tok[off + tid];
        s_wt[tid]  = gather_wt[off + tid];
    }
    if (tid < bk_span) {
        int bk = bk_start + tid;
        uint32_t msk = __ldg(act_mask + static_cast<int64_t>(off) * num_bk + bk);
        if (cnt > 1) msk |= __ldg(act_mask + static_cast<int64_t>(off + 1) * num_bk + bk);
        if (cnt > 2) msk |= __ldg(act_mask + static_cast<int64_t>(off + 2) * num_bk + bk);
        if (cnt > 3) msk |= __ldg(act_mask + static_cast<int64_t>(off + 3) * num_bk + bk);
        s_jmask[tid] = msk;
    }
    int vecs_per_tok = k_span >> 3;
    int total_vecs   = cnt * vecs_per_tok;
    for (int v = tid; v < total_vecs; v += THREADS) {
        int m  = v / vecs_per_tok;
        int kv = v - m * vecs_per_tok;
        const uint4* src = reinterpret_cast<const uint4*>(
            inter_in + static_cast<int64_t>(off + m) * hidden_dim + k_start);
        reinterpret_cast<uint4*>(s_x[m])[kv] = __ldg(src + kv);
    }
    __syncthreads();

    const W2StripeK32* exp_base = w2_kmajor + static_cast<int64_t>(expert_id) * num_bk * num_stripes;
    int hl = (w_half << 5) + lane;
    const int n0         = ((hl >> 2) << 4) + ((hl & 3) << 1);
    const int p0         = hl << 1;
    const int n_abs_base = (n_stripe << 8) + n0;

    auto run_m = [&](auto m_tag) {
        constexpr int M = decltype(m_tag)::value;
        float acc_lo[M][2], acc_hi[M][2];
        #pragma unroll
        for (int m = 0; m < M; ++m) {
            #pragma unroll
            for (int b = 0; b < 2; ++b) { acc_lo[m][b] = 0.0f; acc_hi[m][b] = 0.0f; }
        }
        for (int bi = 0; bi < bk_span; ++bi) {
            uint32_t live = s_jmask[bi];
            if (live == 0u) continue;
            int bk = bk_start + bi;
            const W2StripeK32* blk = exp_base + static_cast<int64_t>(bk) * num_stripes + n_stripe;
            uint16_t sc_lo_u16 = ld_cs_u16(blk->scale + n0);
            uint16_t sc_hi_u16 = ld_cs_u16(blk->scale + n0 + 8);
            int k_q[PIPE]{}; uint16_t w_q[PIPE]{}; int n_in = 0;
            #pragma unroll
            for (int p = 0; p < PIPE; ++p) {
                if (live != 0u) {
                    int ki = __ffs(live) - 1; live &= (live - 1u);
                    k_q[p] = ki; w_q[p] = ld_cs_u16(blk->code[ki] + p0); n_in++;
                }
            }
            float sl0 = ue8m0_to_float(static_cast<uint8_t>(sc_lo_u16 & 0xFFu));
            float sl1 = ue8m0_to_float(static_cast<uint8_t>(sc_lo_u16 >> 8));
            float sh0 = ue8m0_to_float(static_cast<uint8_t>(sc_hi_u16 & 0xFFu));
            float sh1 = ue8m0_to_float(static_cast<uint8_t>(sc_hi_u16 >> 8));
            const int k_base_s = bi << 5;
            while (n_in > 0) {
                int k_cur = k_q[0]; uint16_t w2 = w_q[0];
                #pragma unroll
                for (int p = 0; p < PIPE - 1; ++p) { k_q[p] = k_q[p + 1]; w_q[p] = w_q[p + 1]; }
                if (live != 0u) {
                    int ki = __ffs(live) - 1; live &= (live - 1u);
                    k_q[PIPE - 1] = ki; w_q[PIPE - 1] = ld_cs_u16(blk->code[ki] + p0);
                } else { n_in--; }
                float xv[M];
                #pragma unroll
                for (int m = 0; m < M; ++m) if (m < cnt) xv[m] = __bfloat162float(s_x[m][k_base_s + k_cur]);
                float2 wf0 = decode_fp4x2_hw(static_cast<uint8_t>(w2 & 0xFFu));
                float2 wf1 = decode_fp4x2_hw(static_cast<uint8_t>(w2 >> 8));
                float wl0 = wf0.x * sl0, wh0 = wf0.y * sh0;
                float wl1 = wf1.x * sl1, wh1 = wf1.y * sh1;
                #pragma unroll
                for (int m = 0; m < M; ++m) {
                    if (m < cnt) {
                        acc_lo[m][0] = fmaf(wl0, xv[m], acc_lo[m][0]);
                        acc_hi[m][0] = fmaf(wh0, xv[m], acc_hi[m][0]);
                        acc_lo[m][1] = fmaf(wl1, xv[m], acc_lo[m][1]);
                        acc_hi[m][1] = fmaf(wh1, xv[m], acc_hi[m][1]);
                    }
                }
            }
        }
        #pragma unroll
        for (int m = 0; m < M; ++m) {
            if (m < cnt) {
                if constexpr (DETERMINISTIC) {
                    float* dst = split_out_f32 + (static_cast<int64_t>(off + m) * SK + sp) * latent_dim + n_abs_base;
                    dst[0] = acc_lo[m][0];
                    dst[1] = acc_lo[m][1];
                    dst[8] = acc_hi[m][0];
                    dst[9] = acc_hi[m][1];
                } else {
                    int tok = s_tok[m]; float wt = s_wt[m];
                    float* dst = out_accum_f32 + static_cast<int64_t>(tok) * latent_dim + n_abs_base;
                    if (acc_lo[m][0] != 0.0f) atomicAdd(dst + 0, acc_lo[m][0] * wt);
                    if (acc_lo[m][1] != 0.0f) atomicAdd(dst + 1, acc_lo[m][1] * wt);
                    if (acc_hi[m][0] != 0.0f) atomicAdd(dst + 8, acc_hi[m][0] * wt);
                    if (acc_hi[m][1] != 0.0f) atomicAdd(dst + 9, acc_hi[m][1] * wt);
                }
            }
        }
    };
    if (cnt == 1)      run_m(std::integral_constant<int, 1>{});
    else if (cnt == 2) run_m(std::integral_constant<int, 2>{});
    else               run_m(std::integral_constant<int, 4>{});
}

// Prefill small-count experts (cnt <= 8) v3: 2-stage cp.async 16B, zero s_live_k barrier, zero blk_acc!
__global__ void moe_w2_kmajor_prefill_small_kernel_cutlass(
    const __nv_bfloat16* __restrict__ inter_in,
    const int32_t* __restrict__ d_num_small,
    const int32_t* __restrict__ small_ids,
    const int32_t* __restrict__ small_offs,
    const int32_t* __restrict__ small_cnts,
    const W2StripeK32* __restrict__ w2_kmajor,
    __nv_bfloat16* __restrict__ o_grouped,
    int hidden_dim, int latent_dim)
{
    int ui = blockIdx.y;
    if (ui >= *d_num_small) return;

    int expert_id   = small_ids[ui];
    int off         = small_offs[ui];
    int cnt         = small_cnts[ui];
    int num_stripes = latent_dim >> 8; // 3
    int n_stripe    = blockIdx.x;
    int tid         = threadIdx.x; // 0..255
    int warp        = tid >> 5;
    int lane        = tid & 31;
    int n_abs       = (n_stripe << 8) + tid;
    if (n_abs >= latent_dim || cnt <= 0) return;

    int num_bk = hidden_dim >> 5; // 128
    __shared__ uint32_t s_jmask[128];
    __shared__ uint16_t s_live_bk[128];
    __shared__ uint32_t s_live_msk[128];
    __shared__ int32_t  s_n_live;
    __align__(16) __shared__ uint8_t s_code[2][32][128];
    __align__(16) __shared__ uint8_t s_scale[2][256];
    __shared__ __nv_bfloat16 s_x[2][32][10];

    for (int bk = warp; bk < num_bk; bk += 8) {
        int k = (bk << 5) + lane;
        bool nz = false;
        for (int m = 0; m < cnt; ++m) {
            if ((__bfloat16_as_ushort(__ldg(inter_in + static_cast<int64_t>(off + m) * hidden_dim + k)) & 0x7FFFu) != 0u) {
                nz = true;
                break;
            }
        }
        uint32_t msk = __ballot_sync(0xffffffffu, nz);
        if (lane == 0) s_jmask[bk] = msk;
    }
    __syncthreads();

    if (tid == 0) {
        int nl = 0;
        for (int bk = 0; bk < num_bk; ++bk) {
            if (s_jmask[bk] != 0u) {
                s_live_bk[nl]  = static_cast<uint16_t>(bk);
                s_live_msk[nl] = s_jmask[bk];
                nl++;
            }
        }
        s_n_live = nl;
    }
    __syncthreads();

    int n_live = s_n_live;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    if (n_live > 0) {
        const W2StripeK32* exp_base = w2_kmajor + static_cast<int64_t>(expert_id) * num_bk * num_stripes;
        auto issue_stage = [&](int st, int bk, uint32_t live) {
            const W2StripeK32* blk_ptr = exp_base + static_cast<int64_t>(bk) * num_stripes + n_stripe;
            if (tid < 16) cp_async_cg_16(&s_scale[st][tid << 4], blk_ptr->scale + (tid << 4), true);
            int k_in = tid >> 3, c16 = tid & 7;
            if ((live >> k_in) & 1u) {
                cp_async_cg_16_l2<256>(&s_code[st][k_in][c16 << 4], blk_ptr->code[k_in] + (c16 << 4), true);
            }
            cp_async_commit();
            if (warp < cnt && ((live >> lane) & 1u)) {
                s_x[st][lane][warp] = __ldg(inter_in + static_cast<int64_t>(off + warp) * hidden_dim + (bk << 5) + lane);
            }
        };

        issue_stage(0, s_live_bk[0], s_live_msk[0]);
        if (n_live > 1) issue_stage(1, s_live_bk[1], s_live_msk[1]);

        const int p     = ((tid >> 4) << 3) | (tid & 7);
        const int is_hi = (tid >> 3) & 1;

        for (int li = 0; li < n_live; ++li) {
            if (li + 1 < n_live) cp_async_wait<1>();
            else                 cp_async_wait<0>();
            __syncthreads();
            int st        = li & 1;
            uint32_t live = s_live_msk[li];
            float sc      = ue8m0_to_float(s_scale[st][tid]);
            while (live != 0u) {
                int k_in = __ffs(live) - 1;
                live &= (live - 1u);
                float2 wf = decode_fp4x2_hw(s_code[st][k_in][p]);
                float wv  = (is_hi ? wf.y : wf.x) * sc;
                #pragma unroll
                for (int m = 0; m < 8; ++m) {
                    if (m < cnt) acc[m] = fmaf(wv, __bfloat162float(s_x[st][k_in][m]), acc[m]);
                }
            }
            __syncthreads();
            if (li + 2 < n_live) issue_stage((li + 2) & 1, s_live_bk[li + 2], s_live_msk[li + 2]);
        }
    }

    #pragma unroll
    for (int m = 0; m < 8; ++m) {
        if (m < cnt) {
            o_grouped[static_cast<int64_t>(off + m) * latent_dim + n_abs] = __float2bfloat16(acc[m]);
        }
    }
}

// Track A Prefill W2 v3: Single-Copy BM64/BM96 x BN128 x BK64 BF16 Tensor Core (256 threads = 2x4 warps)
//   - Half-stripe BN=128 (6 N-tiles) + BK=64 (2 live K32-blocks/stage): 2x occupancy (2 CTAs/SM),
//     2x fewer barriers, 0 wave tails, 1-insn HMUL2 LUT decode, and ~40.5% exact-zero DRAM skip!
template <int BM>
__global__ __launch_bounds__(256, 2) void moe_w2_kmajor_bf16_tc_tiles_kernel_cutlass(
    const __nv_bfloat16* __restrict__ A_inter,    // [inter_cap, 4096]
    const int32_t* __restrict__ d_tile_start,     // optional [1]
    const int32_t* __restrict__ d_tile_cnt,       // [1]
    const MoeCohortTile* __restrict__ tiles,      // [num_tiles]
    const W2StripeK32* __restrict__ w2_kmajor,    // [E, 128, 3]
    __nv_bfloat16* __restrict__ C_out,            // [total_slots, 768]
    int N, int K,
    const uint32_t* __restrict__ tile_mask = nullptr)
{
    static_assert(BM == 64 || BM == 96, "BM must be 64 or 96");
    constexpr int BM_HALF      = BM / 2;       // 32 or 48
    constexpr int M_FRAGS_HALF = BM_HALF / 16; // 2 or 3
    constexpr int THREADS      = 256;          // 2 M-groups x 4 N-warps

    const int t_cnt = *d_tile_cnt;
    if (blockIdx.y >= t_cnt) return;
    const int n_tile   = blockIdx.x;           // 0..5 (BN = 128)
    const int n_base   = n_tile << 7;
    if (n_base >= N) return;
    const int n_stripe = n_tile >> 1;          // 0..2
    const int n_half   = n_tile & 1;           // 0..1
    const int p_base   = n_half << 6;          // 0 or 64
    const int s_base   = n_half << 7;          // 0 or 128
    const int t_start  = d_tile_start ? *d_tile_start : 0;

    int tid  = threadIdx.x;
    int warp = tid >> 5;   // 0..7
    int lane = tid & 31;   // 0..31
    int mg   = warp >> 2;  // 0..1 (M half)
    int wn   = warp & 3;   // 0..3 (32 output channels each -> 128 total!)
    int g    = lane >> 2;  // 0..7
    int t    = lane & 3;   // 0..3

    __align__(16) __shared__ __nv_bfloat16 s_A[2][BM][72];      // 27,648 B (stride 72 = 0 bank conflicts!)
    __align__(16) __shared__ uint8_t       s_W[2][2][32][64];   //  8,192 B (2 stages x 2 K32 x 32 x 64B)
    __align__(16) __shared__ uint8_t       s_S[2][2][128];      //    512 B
    __shared__ uint32_t                    s_fp4_lut[256];      //  1,024 B
    __shared__ uint32_t                    s_jmask[128];
    __shared__ uint16_t                    s_live_bk[128];
    __shared__ uint32_t                    s_live_msk[128];
    __shared__ int32_t                     s_n_live;

    {
        float2 wf = decode_fp4x2_hw(static_cast<uint8_t>(tid));
        __nv_bfloat162 b2 = __floats2bfloat162_rn(wf.x, wf.y);
        s_fp4_lut[tid] = *reinterpret_cast<uint32_t*>(&b2);
    }

    const int num_bk      = K >> 5; // 128
    const int num_stripes = N >> 8; // 3
    const int k_phys = (lane & 16) + 2 * ((lane & 15) >> 2) + (lane & 1) + 8 * ((lane >> 1) & 1);
    const int p_warp = wn * 16;
    const int m_grp0 = mg * BM_HALF;

    for (int ti = blockIdx.y; ti < t_cnt; ti += gridDim.y) {
        MoeCohortTile tile = tiles[t_start + ti];
        const int expert_id   = tile.expert_id;
        const int in_row_off  = tile.inter_row;
        const int out_row_off = tile.global_row;
        const int m_cnt       = tile.m_cnt;
        if (m_cnt <= 0) continue;

        __shared__ int32_t s_wc_a[4];
        {
            uint32_t my_m = 0u;
            uint32_t my_b = 0u;
            if (warp < 4) {
                if (tid < num_bk) {
                    my_m = tile_mask
                        ? __ldg(tile_mask + static_cast<int64_t>(t_start + ti) * num_bk + tid)
                        : 0xFFFFFFFFu;
                }
                my_b = __ballot_sync(0xffffffffu, my_m != 0u);
                if (lane == 0) s_wc_a[warp] = __popc(my_b);
            }
            __syncthreads();
            if (warp < 4) {
                int woff = 0;
                for (int w = 0; w < warp; ++w) woff += s_wc_a[w];
                if (my_m != 0u) {
                    int pos = woff + __popc(my_b & ((1u << lane) - 1u));
                    s_live_bk[pos]  = static_cast<uint16_t>(tid);
                    s_live_msk[pos] = my_m;
                }
                if (tid == 0) s_n_live = s_wc_a[0] + s_wc_a[1] + s_wc_a[2] + s_wc_a[3];
            }
            __syncthreads();
        }

        float acc[M_FRAGS_HALF][4][4];
        #pragma unroll
        for (int mf = 0; mf < M_FRAGS_HALF; ++mf) {
            #pragma unroll
            for (int ns = 0; ns < 4; ++ns) {
                acc[mf][ns][0] = 0.0f; acc[mf][ns][1] = 0.0f;
                acc[mf][ns][2] = 0.0f; acc[mf][ns][3] = 0.0f;
            }
        }

        const int n_live = s_n_live;
        if (n_live > 0) {
            const W2StripeK32* exp_base = w2_kmajor + static_cast<int64_t>(expert_id) * num_bk * num_stripes;
            const int active_frags = (m_cnt > m_grp0) ? ((m_cnt - m_grp0 + 15) >> 4) : 0;
            const int n_pairs = (n_live + 1) >> 1;

            auto issue_pair = [&](int st, int pi) {
                int li0 = pi << 1;
                int li1 = li0 + 1;
                bool has1 = (li1 < n_live);
                int bk0 = s_live_bk[li0];
                int bk1 = has1 ? s_live_bk[li1] : 0;
                uint32_t msk0 = s_live_msk[li0];
                uint32_t msk1 = has1 ? s_live_msk[li1] : 0u;

                constexpr int A_VECS = BM * 8;
                #pragma unroll
                for (int idx = tid; idx < A_VECS; idx += THREADS) {
                    int am  = idx >> 3;
                    int ac  = idx & 7;
                    int sub = ac >> 2;
                    int ac_in = ac & 3;
                    bool pred = (am < m_cnt) && (sub == 0 || has1);
                    int bk = (sub == 0) ? bk0 : bk1;
                    const void* src = pred
                        ? static_cast<const void*>(A_inter + static_cast<int64_t>(in_row_off + am) * K + (bk << 5) + (ac_in << 3))
                        : static_cast<const void*>(A_inter);
                    cp_async_cg_16(&s_A[st][am][ac << 3], src, pred);
                }

                const W2StripeK32* blk0 = exp_base + static_cast<int64_t>(bk0) * num_stripes + n_stripe;
                const W2StripeK32* blk1 = has1 ? (exp_base + static_cast<int64_t>(bk1) * num_stripes + n_stripe) : blk0;
                if (tid < 8) {
                    cp_async_cg_16(&s_S[st][0][tid << 4], blk0->scale + s_base + (tid << 4), true);
                } else if (tid < 16) {
                    int c16 = tid - 8;
                    cp_async_cg_16(&s_S[st][1][c16 << 4], blk1->scale + s_base + (c16 << 4), has1);
                }
                {
                    int sub  = tid >> 7;
                    int rem  = tid & 127;
                    int k_in = rem >> 2;
                    int c16  = rem & 3;
                    uint32_t lv = (sub == 0) ? msk0 : msk1;
                    bool pred = ((lv >> k_in) & 1u) != 0u;
                    const W2StripeK32* bptr = (sub == 0) ? blk0 : blk1;
                    cp_async_cg_16_l2<128>(&s_W[st][sub][k_in][c16 << 4], bptr->code[k_in] + p_base + (c16 << 4), pred);
                }
                cp_async_commit();
            };

            issue_pair(0, 0);
            if (n_pairs > 1) issue_pair(1, 1);

            for (int pi = 0; pi < n_pairs; ++pi) {
                if (pi + 1 < n_pairs) cp_async_wait<1>();
                else                  cp_async_wait<0>();
                __syncthreads();

                int cur = pi & 1;
                #pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    int li = (pi << 1) + sub;
                    if (li >= n_live) break;
                    uint32_t cur_live = s_live_msk[li];
                    uint32_t r0, r1, r2, r3;
                    ldmatrix_m16n16_x2_trans_b8(r0, r1, r2, r3, &s_W[cur][sub][k_phys][p_warp]);

                    __nv_bfloat162 sc0_2 = ue8m0_to_bf162(s_S[cur][sub][wn * 32 +  0 + g]);
                    __nv_bfloat162 sc1_2 = ue8m0_to_bf162(s_S[cur][sub][wn * 32 +  8 + g]);
                    __nv_bfloat162 sc2_2 = ue8m0_to_bf162(s_S[cur][sub][wn * 32 + 16 + g]);
                    __nv_bfloat162 sc3_2 = ue8m0_to_bf162(s_S[cur][sub][wn * 32 + 24 + g]);

                    auto run_half = [&](uint32_t ra, uint32_t rb, int k_base) {
                        uint8_t lo0_01 = static_cast<uint8_t>((ra & 0x0Fu) | ((ra >> 4) & 0xF0u));
                        uint8_t lo0_23 = static_cast<uint8_t>(((ra >> 16) & 0x0Fu) | ((ra >> 20) & 0xF0u));
                        uint8_t hi1_01 = static_cast<uint8_t>(((ra >> 4) & 0x0Fu) | ((ra >> 8) & 0xF0u));
                        uint8_t hi1_23 = static_cast<uint8_t>(((ra >> 20) & 0x0Fu) | ((ra >> 24) & 0xF0u));

                        uint8_t lo2_01 = static_cast<uint8_t>((rb & 0x0Fu) | ((rb >> 4) & 0xF0u));
                        uint8_t lo2_23 = static_cast<uint8_t>(((rb >> 16) & 0x0Fu) | ((rb >> 20) & 0xF0u));
                        uint8_t hi3_01 = static_cast<uint8_t>(((rb >> 4) & 0x0Fu) | ((rb >> 8) & 0xF0u));
                        uint8_t hi3_23 = static_cast<uint8_t>(((rb >> 20) & 0x0Fu) | ((rb >> 24) & 0xF0u));

                        uint32_t b0_0 = scale_bf162_u32(s_fp4_lut[lo0_01], sc0_2);
                        uint32_t b1_0 = scale_bf162_u32(s_fp4_lut[lo0_23], sc0_2);
                        uint32_t b0_1 = scale_bf162_u32(s_fp4_lut[hi1_01], sc1_2);
                        uint32_t b1_1 = scale_bf162_u32(s_fp4_lut[hi1_23], sc1_2);
                        uint32_t b0_2 = scale_bf162_u32(s_fp4_lut[lo2_01], sc2_2);
                        uint32_t b1_2 = scale_bf162_u32(s_fp4_lut[lo2_23], sc2_2);
                        uint32_t b0_3 = scale_bf162_u32(s_fp4_lut[hi3_01], sc3_2);
                        uint32_t b1_3 = scale_bf162_u32(s_fp4_lut[hi3_23], sc3_2);

                        int k_ldm = (sub << 5) + k_base + ((lane >> 4) << 3);
                        int r_ldm = lane & 15;
                        #pragma unroll
                        for (int mf = 0; mf < M_FRAGS_HALF; ++mf) {
                            if (mf < active_frags) {
                                int m0 = m_grp0 + mf * 16;
                                uint32_t a0, a1, a2, a3;
                                ldmatrix_m8n8_x4_b16(a0, a1, a2, a3, &s_A[cur][m0 + r_ldm][k_ldm]);

                                mma_m16n8k16_bf16(acc[mf][0][0], acc[mf][0][1], acc[mf][0][2], acc[mf][0][3], a0, a1, a2, a3, b0_0, b1_0);
                                mma_m16n8k16_bf16(acc[mf][1][0], acc[mf][1][1], acc[mf][1][2], acc[mf][1][3], a0, a1, a2, a3, b0_1, b1_1);
                                mma_m16n8k16_bf16(acc[mf][2][0], acc[mf][2][1], acc[mf][2][2], acc[mf][2][3], a0, a1, a2, a3, b0_2, b1_2);
                                mma_m16n8k16_bf16(acc[mf][3][0], acc[mf][3][1], acc[mf][3][2], acc[mf][3][3], a0, a1, a2, a3, b0_3, b1_3);
                            }
                        }
                    };

                    if (cur_live & 0xFFFFu) run_half(r0, r1, 0);
                    if (cur_live >> 16)     run_half(r2, r3, 16);
                }

                __syncthreads();
                if (pi + 2 < n_pairs) {
                    issue_pair(cur, pi + 2);
                }
            }
        }

        // Epilogue: contiguous BF16x2 stores
        #pragma unroll
        for (int ns = 0; ns < 4; ++ns) {
            int col = n_base + wn * 32 + ns * 8 + 2 * t;
            if (col + 1 < N) {
                #pragma unroll
                for (int mf = 0; mf < M_FRAGS_HALF; ++mf) {
                    int r0 = m_grp0 + mf * 16 + g;
                    int r1 = r0 + 8;
                    if (r0 < m_cnt) {
                        *reinterpret_cast<__nv_bfloat162*>(
                            C_out + static_cast<int64_t>(out_row_off + r0) * N + col) =
                            __floats2bfloat162_rn(acc[mf][ns][0], acc[mf][ns][1]);
                    }
                    if (r1 < m_cnt) {
                        *reinterpret_cast<__nv_bfloat162*>(
                            C_out + static_cast<int64_t>(out_row_off + r1) * N + col) =
                            __floats2bfloat162_rn(acc[mf][ns][2], acc[mf][ns][3]);
                    }
                }
            }
        }
        __syncthreads();
    }
}

// Track B Prefill W2 v3: Single-Copy BM64/BM96 x BN64 x BK128 QMMA.SF.16832 (128 threads = 2x2 warps)
//   - Quarter-stripe BN=64 (12 N-tiles -> zero GB10 wave tails!) + BK=128 (4 live K32-blocks/stage):
//     4x fewer barriers (64 vs 256), 2 CTAs/SM, ~40.5% exact-zero DRAM skip!
template <int BM, bool FAST_CTG = true>
__global__ __launch_bounds__(128, 2) void moe_w2_kmajor_qmma_tiles_kernel_cutlass(
    const uint8_t* __restrict__ A_fp8,            // [inter_cap, 4096] (permuted E4M3 per 32-blk)
    const uint8_t* __restrict__ A_scale,          // [inter_cap, 128]  (UE8M0)
    const int32_t* __restrict__ d_tile_start,     // optional [1]
    const int32_t* __restrict__ d_tile_cnt,       // [1]
    const MoeCohortTile* __restrict__ tiles,      // [num_tiles]
    const W2StripeK32* __restrict__ w2_kmajor,    // [E, 128, 3]
    __nv_bfloat16* __restrict__ C_out,            // [total_slots, 768]
    int N, int K,
    const uint32_t* __restrict__ tile_mask = nullptr)
{
    static_assert(BM == 64 || BM == 96, "BM must be 64 or 96");
    constexpr int BM_HALF      = BM / 2;
    constexpr int M_FRAGS_HALF = BM_HALF / 16;
    constexpr int THREADS      = 128;             // 2 M-groups x 2 N-warps

    const int t_cnt = *d_tile_cnt;
    if (blockIdx.y >= t_cnt) return;
    const int n_tile   = blockIdx.x;              // 0..11 (BN = 64)
    const int n_base   = n_tile << 6;
    if (n_base >= N) return;
    const int n_stripe = n_tile >> 2;             // 0..2
    const int n_qtr    = n_tile & 3;              // 0..3
    const int p_base   = n_qtr << 5;              // 0, 32, 64, 96
    const int s_base   = n_qtr << 6;              // 0, 64, 128, 192
    const int t_start  = d_tile_start ? *d_tile_start : 0;

    int tid  = threadIdx.x;
    int warp = tid >> 5;   // 0..3
    int lane = tid & 31;
    int mg   = warp >> 1;  // 0..1
    int wn   = warp & 1;   // 0..1 (32 cols each -> 64 total!)
    int g    = lane >> 2;
    int t    = lane & 3;

    __align__(16) __shared__ uint8_t s_A[2][BM][144];     // 27,648 B (stride 144 = 36 banks -> 0 conflicts!)
    __align__(16) __shared__ uint8_t s_SA[2][BM][4];      //    768 B
    __align__(16) __shared__ uint8_t s_W[2][4][32][32];   //  8,192 B (2 stages x 4 K32 x 32 x 32B)
    __align__(16) __shared__ uint8_t s_SW[2][4][64];      //    512 B
    __shared__ uint32_t              s_jmask[128];
    __shared__ uint16_t              s_live_bk[128];
    __shared__ uint32_t              s_live_msk[128];
    __shared__ int32_t               s_n_live;

    const int num_bk      = K >> 5; // 128
    const int num_stripes = N >> 8; // 3
    const int k_phys = 2 * (lane & 15) + (lane >> 4);
    const int p_warp = wn * 16;
    const int m_grp0 = mg * BM_HALF;
    constexpr uint32_t E2M1_MASK = 0x3c3c3c3cu;

    for (int ti = blockIdx.y; ti < t_cnt; ti += gridDim.y) {
        MoeCohortTile tile = tiles[t_start + ti];
        const int expert_id   = tile.expert_id;
        const int in_row_off  = tile.inter_row;
        const int out_row_off = tile.global_row;
        const int m_cnt       = tile.m_cnt;
        if (m_cnt <= 0) continue;

        __shared__ int32_t s_wc_b[4];
        {
            uint32_t my_m = (tid < num_bk)
                ? (tile_mask ? __ldg(tile_mask + static_cast<int64_t>(t_start + ti) * num_bk + tid) : 0xFFFFFFFFu)
                : 0u;
            uint32_t my_b = __ballot_sync(0xffffffffu, my_m != 0u);
            if (lane == 0) s_wc_b[warp] = __popc(my_b);
            __syncthreads();
            int woff = 0;
            for (int w = 0; w < warp; ++w) woff += s_wc_b[w];
            if (my_m != 0u) {
                int pos = woff + __popc(my_b & ((1u << lane) - 1u));
                s_live_bk[pos]  = static_cast<uint16_t>(tid);
                s_live_msk[pos] = my_m;
            }
            if (tid == 0) s_n_live = s_wc_b[0] + s_wc_b[1] + s_wc_b[2] + s_wc_b[3];
            __syncthreads();
        }

        float acc[M_FRAGS_HALF][4][4];
        #pragma unroll
        for (int mf = 0; mf < M_FRAGS_HALF; ++mf) {
            #pragma unroll
            for (int ns = 0; ns < 4; ++ns) {
                acc[mf][ns][0] = 0.0f; acc[mf][ns][1] = 0.0f;
                acc[mf][ns][2] = 0.0f; acc[mf][ns][3] = 0.0f;
            }
        }

        const int n_live = s_n_live;
        if (n_live > 0) {
            const W2StripeK32* exp_base = w2_kmajor + static_cast<int64_t>(expert_id) * num_bk * num_stripes;
            const int active_frags = (m_cnt > m_grp0) ? ((m_cnt - m_grp0 + 15) >> 4) : 0;
            const int n_quads = (n_live + 3) >> 2;

            auto issue_quad = [&](int st, int qi) {
                int li_base = qi << 2;
                constexpr int A_VECS = BM * 8;
                if constexpr (FAST_CTG) {
                    if (n_live == 128) {
                        int k_base = li_base << 5;
                        #pragma unroll
                        for (int idx = tid; idx < A_VECS; idx += THREADS) {
                            int am = idx >> 3;
                            int ac = idx & 7;
                            bool pred = (am < m_cnt);
                            const void* src = pred
                                ? static_cast<const void*>(A_fp8 + static_cast<int64_t>(in_row_off + am) * K + k_base + (ac << 4))
                                : static_cast<const void*>(A_fp8);
                            cp_async_cg_16(&s_A[st][am][ac << 4], src, pred);
                        }
                        #pragma unroll
                        for (int am = tid; am < BM; am += THREADS) {
                            if (am < m_cnt) {
                                cp_async_ca_4(&s_SA[st][am][0], A_scale + static_cast<int64_t>(in_row_off + am) * num_bk + li_base, true);
                            } else {
                                *reinterpret_cast<uint32_t*>(&s_SA[st][am][0]) = 0x7f7f7f7fu;
                            }
                        }
                    } else {
                        #pragma unroll
                        for (int idx = tid; idx < A_VECS; idx += THREADS) {
                            int am    = idx >> 3;
                            int ac    = idx & 7;
                            int sub   = ac >> 1;
                            int ac_in = ac & 1;
                            int li    = li_base + sub;
                            bool pred = (am < m_cnt) && (li < n_live);
                            int bk    = pred ? s_live_bk[li] : 0;
                            const void* src = pred
                                ? static_cast<const void*>(A_fp8 + static_cast<int64_t>(in_row_off + am) * K + (bk << 5) + (ac_in << 4))
                                : static_cast<const void*>(A_fp8);
                            cp_async_cg_16(&s_A[st][am][ac << 4], src, pred);
                        }
                        constexpr int SA_ELEMS = BM * 4;
                        #pragma unroll
                        for (int idx = tid; idx < SA_ELEMS; idx += THREADS) {
                            int am  = idx >> 2;
                            int sub = idx & 3;
                            int li  = li_base + sub;
                            bool pred = (am < m_cnt) && (li < n_live);
                            s_SA[st][am][sub] = pred
                                ? __ldg(A_scale + static_cast<int64_t>(in_row_off + am) * num_bk + s_live_bk[li])
                                : 127u;
                        }
                    }
                } else {
                    #pragma unroll
                    for (int idx = tid; idx < A_VECS; idx += THREADS) {
                        int am    = idx >> 3;
                        int ac    = idx & 7;
                        int sub   = ac >> 1;
                        int ac_in = ac & 1;
                        int li    = li_base + sub;
                        bool pred = (am < m_cnt) && (li < n_live);
                        int bk    = pred ? s_live_bk[li] : 0;
                        const void* src = pred
                            ? static_cast<const void*>(A_fp8 + static_cast<int64_t>(in_row_off + am) * K + (bk << 5) + (ac_in << 4))
                            : static_cast<const void*>(A_fp8);
                        cp_async_cg_16(&s_A[st][am][ac << 4], src, pred);
                    }
                    constexpr int SA_ELEMS = BM * 4;
                    #pragma unroll
                    for (int idx = tid; idx < SA_ELEMS; idx += THREADS) {
                        int am  = idx >> 2;
                        int sub = idx & 3;
                        int li  = li_base + sub;
                        bool pred = (am < m_cnt) && (li < n_live);
                        s_SA[st][am][sub] = pred
                            ? __ldg(A_scale + static_cast<int64_t>(in_row_off + am) * num_bk + s_live_bk[li])
                            : 127u;
                    }
                }
                if (tid < 16) {
                    int sub = tid >> 2;
                    int c16 = tid & 3;
                    int li  = li_base + sub;
                    bool pred = (li < n_live);
                    int bk  = pred ? s_live_bk[li] : 0;
                    const W2StripeK32* bptr = exp_base + static_cast<int64_t>(bk) * num_stripes + n_stripe;
                    cp_async_cg_16(&s_SW[st][sub][c16 << 4], bptr->scale + s_base + (c16 << 4), pred);
                }
                #pragma unroll
                for (int idx = tid; idx < 256; idx += THREADS) {
                    int sub  = idx >> 6;
                    int rem  = idx & 63;
                    int k_in = rem >> 1;
                    int c16  = rem & 1;
                    int li   = li_base + sub;
                    bool pred = (li < n_live) && (((s_live_msk[li] >> k_in) & 1u) != 0u);
                    int bk   = (li < n_live) ? s_live_bk[li] : 0;
                    const W2StripeK32* bptr = exp_base + static_cast<int64_t>(bk) * num_stripes + n_stripe;
                    cp_async_cg_16_l2<256>(&s_W[st][sub][k_in][c16 << 4], bptr->code[k_in] + p_base + (c16 << 4), pred);
                }
                cp_async_commit();
            };

            issue_quad(0, 0);
            if (n_quads > 1) issue_quad(1, 1);

            for (int qi = 0; qi < n_quads; ++qi) {
                if (qi + 1 < n_quads) cp_async_wait<1>();
                else                  cp_async_wait<0>();
                __syncthreads();

                int cur = qi & 1;
                uint32_t sfA_f[M_FRAGS_HALF];
                #pragma unroll
                for (int mf = 0; mf < M_FRAGS_HALF; ++mf) {
                    int m0 = m_grp0 + mf * 16;
                    if (t == 0)      sfA_f[mf] = *reinterpret_cast<const uint32_t*>(&s_SA[cur][m0 + g    ][0]);
                    else if (t == 1) sfA_f[mf] = *reinterpret_cast<const uint32_t*>(&s_SA[cur][m0 + g + 8][0]);
                    else             sfA_f[mf] = 0x7f7f7f7fu;
                }

                auto run_sub = [&](auto sub_tag) {
                    constexpr int sub = decltype(sub_tag)::value;
                    int li = (qi << 2) + sub;
                    if (li >= n_live) return;
                    uint32_t r0, r1, r2, r3;
                    ldmatrix_m16n16_x2_trans_b8(r0, r1, r2, r3, &s_W[cur][sub][k_phys][p_warp]);

                    uint32_t b0_0 = (r0 << 2) & E2M1_MASK;
                    uint32_t b1_0 = (r2 << 2) & E2M1_MASK;
                    uint32_t b0_1 = (r0 >> 2) & E2M1_MASK;
                    uint32_t b1_1 = (r2 >> 2) & E2M1_MASK;
                    uint32_t b0_2 = (r1 << 2) & E2M1_MASK;
                    uint32_t b1_2 = (r3 << 2) & E2M1_MASK;
                    uint32_t b0_3 = (r1 >> 2) & E2M1_MASK;
                    uint32_t b1_3 = (r3 >> 2) & E2M1_MASK;

                    uint32_t sfB0 = (t == 0) ? static_cast<uint32_t>(s_SW[cur][sub][wn * 32 +  0 + g]) : 0x7fu;
                    uint32_t sfB1 = (t == 0) ? static_cast<uint32_t>(s_SW[cur][sub][wn * 32 +  8 + g]) : 0x7fu;
                    uint32_t sfB2 = (t == 0) ? static_cast<uint32_t>(s_SW[cur][sub][wn * 32 + 16 + g]) : 0x7fu;
                    uint32_t sfB3 = (t == 0) ? static_cast<uint32_t>(s_SW[cur][sub][wn * 32 + 24 + g]) : 0x7fu;

                    int ka = (sub << 5) + 4 * t;
                    #pragma unroll
                    for (int mf = 0; mf < M_FRAGS_HALF; ++mf) {
                        if (mf < active_frags) {
                            int m0 = m_grp0 + mf * 16;
                            uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_A[cur][m0 + g    ][ka     ]);
                            uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_A[cur][m0 + g + 8][ka     ]);
                            uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_A[cur][m0 + g    ][ka + 16]);
                            uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_A[cur][m0 + g + 8][ka + 16]);

                            mma_mxf8f4_m16n8k32<sub, 0, 0, 0>(acc[mf][0], a0, a1, a2, a3, b0_0, b1_0, sfA_f[mf], sfB0);
                            mma_mxf8f4_m16n8k32<sub, 0, 0, 0>(acc[mf][1], a0, a1, a2, a3, b0_1, b1_1, sfA_f[mf], sfB1);
                            mma_mxf8f4_m16n8k32<sub, 0, 0, 0>(acc[mf][2], a0, a1, a2, a3, b0_2, b1_2, sfA_f[mf], sfB2);
                            mma_mxf8f4_m16n8k32<sub, 0, 0, 0>(acc[mf][3], a0, a1, a2, a3, b0_3, b1_3, sfA_f[mf], sfB3);
                        }
                    }
                };

                run_sub(std::integral_constant<int, 0>{});
                run_sub(std::integral_constant<int, 1>{});
                run_sub(std::integral_constant<int, 2>{});
                run_sub(std::integral_constant<int, 3>{});

                __syncthreads();
                if (qi + 2 < n_quads) {
                    issue_quad(cur, qi + 2);
                }
            }
        }

        #pragma unroll
        for (int ns = 0; ns < 4; ++ns) {
            int col = n_base + wn * 32 + ns * 8 + 2 * t;
            if (col + 1 < N) {
                #pragma unroll
                for (int mf = 0; mf < M_FRAGS_HALF; ++mf) {
                    int r0 = m_grp0 + mf * 16 + g;
                    int r1 = r0 + 8;
                    if (r0 < m_cnt) {
                        *reinterpret_cast<__nv_bfloat162*>(
                            C_out + static_cast<int64_t>(out_row_off + r0) * N + col) =
                            __floats2bfloat162_rn(acc[mf][ns][0], acc[mf][ns][1]);
                    }
                    if (r1 < m_cnt) {
                        *reinterpret_cast<__nv_bfloat162*>(
                            C_out + static_cast<int64_t>(out_row_off + r1) * N + col) =
                            __floats2bfloat162_rn(acc[mf][ns][2], acc[mf][ns][3]);
                    }
                }
            }
        }
        __syncthreads();
    }
}

// Round 7 Opus #3: Wider W2 BN=128 (256 threads = 2 M-groups x 4 N-warps, 6 N-tiles -> 2 CTAs/SM = 512 thr/SM!).
// Halves L2 A_fp8/A_scale reads & s_live_bk scans vs BN=64; 115-123 regs, 37,156-46,628 B SMEM, 0 spills, 0 bit_diffs!
template <int BM, bool FAST_CTG = true>
__global__ __launch_bounds__(256, 2) void moe_w2_kmajor_qmma_tiles_bn128_k(
    const uint8_t* __restrict__ A_fp8,
    const uint8_t* __restrict__ A_scale,
    const int32_t* __restrict__ d_tile_start,
    const int32_t* __restrict__ d_tile_cnt,
    const MoeCohortTile* __restrict__ tiles,
    const W2StripeK32* __restrict__ w2_kmajor,
    __nv_bfloat16* __restrict__ C_out,
    int N, int K,
    const uint32_t* __restrict__ tile_mask = nullptr)
{
    static_assert(BM == 64 || BM == 96, "BM must be 64 or 96");
    constexpr int BM_HALF      = BM / 2;
    constexpr int M_FRAGS_HALF = BM_HALF / 16;
    constexpr int THREADS      = 256;

    const int t_cnt = *d_tile_cnt;
    if (blockIdx.y >= t_cnt) return;
    const int n_tile   = blockIdx.x;
    const int n_base   = n_tile << 7;
    if (n_base >= N) return;
    const int n_stripe = n_tile >> 1;
    const int n_half   = n_tile & 1;
    const int p_base   = n_half << 6;
    const int s_base   = n_half << 7;
    const int t_start  = d_tile_start ? *d_tile_start : 0;

    int tid  = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int mg   = warp >> 2;
    int wn   = warp & 3;
    int g    = lane >> 2;
    int t    = lane & 3;

    __align__(16) __shared__ uint8_t s_A[2][BM][144];
    __align__(16) __shared__ uint8_t s_SA[2][BM][4];
    __align__(16) __shared__ uint8_t s_W[2][4][32][64];
    __align__(16) __shared__ uint8_t s_SW[2][4][128];
    __shared__ uint16_t              s_live_bk[128];
    __shared__ uint32_t              s_live_msk[128];
    __shared__ int32_t               s_n_live;

    const int num_bk      = K >> 5;
    const int num_stripes = N >> 8;
    const int k_phys = 2 * (lane & 15) + (lane >> 4);
    const int p_warp = wn * 16;
    const int m_grp0 = mg * BM_HALF;
    constexpr uint32_t E2M1_MASK = 0x3c3c3c3cu;

    for (int ti = blockIdx.y; ti < t_cnt; ti += gridDim.y) {
        MoeCohortTile tile = tiles[t_start + ti];
        const int expert_id   = tile.expert_id;
        const int in_row_off  = tile.inter_row;
        const int out_row_off = tile.global_row;
        const int m_cnt       = tile.m_cnt;
        if (m_cnt <= 0) continue;

        __shared__ int32_t s_wc_b[8];
        {
            uint32_t my_m = (tid < num_bk)
                ? (tile_mask ? __ldg(tile_mask + static_cast<int64_t>(t_start + ti) * num_bk + tid) : 0xFFFFFFFFu)
                : 0u;
            uint32_t my_b = __ballot_sync(0xffffffffu, my_m != 0u);
            if (lane == 0) s_wc_b[warp] = __popc(my_b);
            __syncthreads();
            int woff = 0;
            for (int w = 0; w < warp; ++w) woff += s_wc_b[w];
            if (my_m != 0u) {
                int pos = woff + __popc(my_b & ((1u << lane) - 1u));
                s_live_bk[pos]  = static_cast<uint16_t>(tid);
                s_live_msk[pos] = my_m;
            }
            if (tid == 0) {
                int tot = 0;
                for (int w = 0; w < 8; ++w) tot += s_wc_b[w];
                s_n_live = tot;
            }
            __syncthreads();
        }

        float acc[M_FRAGS_HALF][4][4];
        #pragma unroll
        for (int mf = 0; mf < M_FRAGS_HALF; ++mf) {
            #pragma unroll
            for (int ns = 0; ns < 4; ++ns) {
                acc[mf][ns][0] = 0.0f; acc[mf][ns][1] = 0.0f;
                acc[mf][ns][2] = 0.0f; acc[mf][ns][3] = 0.0f;
            }
        }

        const int n_live = s_n_live;
        if (n_live > 0) {
            const W2StripeK32* exp_base = w2_kmajor + static_cast<int64_t>(expert_id) * num_bk * num_stripes;
            const int active_frags = (m_cnt > m_grp0) ? ((m_cnt - m_grp0 + 15) >> 4) : 0;
            const int n_quads = (n_live + 3) >> 2;

            auto issue_quad = [&](int st, int qi) {
                int li_base = qi << 2;
                constexpr int A_VECS = BM * 8;
                if constexpr (FAST_CTG) {
                    if (n_live == 128) {
                        int k_base = li_base << 5;
                        #pragma unroll
                        for (int idx = tid; idx < A_VECS; idx += THREADS) {
                            int am = idx >> 3;
                            int ac = idx & 7;
                            bool pred = (am < m_cnt);
                            const void* src = pred
                                ? static_cast<const void*>(A_fp8 + static_cast<int64_t>(in_row_off + am) * K + k_base + (ac << 4))
                                : static_cast<const void*>(A_fp8);
                            cp_async_cg_16(&s_A[st][am][ac << 4], src, pred);
                        }
                        #pragma unroll
                        for (int am = tid; am < BM; am += THREADS) {
                            if (am < m_cnt) {
                                cp_async_ca_4(&s_SA[st][am][0], A_scale + static_cast<int64_t>(in_row_off + am) * num_bk + li_base, true);
                            } else {
                                *reinterpret_cast<uint32_t*>(&s_SA[st][am][0]) = 0x7f7f7f7fu;
                            }
                        }
                    } else {
                        #pragma unroll
                        for (int idx = tid; idx < A_VECS; idx += THREADS) {
                            int am = idx >> 3, ac = idx & 7, sub = ac >> 1, ac_in = ac & 1;
                            int li = li_base + sub;
                            bool pred = (am < m_cnt) && (li < n_live);
                            int bk = pred ? s_live_bk[li] : 0;
                            const void* src = pred
                                ? static_cast<const void*>(A_fp8 + static_cast<int64_t>(in_row_off + am) * K + (bk << 5) + (ac_in << 4))
                                : static_cast<const void*>(A_fp8);
                            cp_async_cg_16(&s_A[st][am][ac << 4], src, pred);
                        }
                        #pragma unroll
                        for (int idx = tid; idx < BM * 4; idx += THREADS) {
                            int am = idx >> 2, sub = idx & 3, li = li_base + sub;
                            bool pred = (am < m_cnt) && (li < n_live);
                            s_SA[st][am][sub] = pred
                                ? __ldg(A_scale + static_cast<int64_t>(in_row_off + am) * num_bk + s_live_bk[li])
                                : 127u;
                        }
                    }
                } else {
                    #pragma unroll
                    for (int idx = tid; idx < A_VECS; idx += THREADS) {
                        int am = idx >> 3, ac = idx & 7, sub = ac >> 1, ac_in = ac & 1;
                        int li = li_base + sub;
                        bool pred = (am < m_cnt) && (li < n_live);
                        int bk = pred ? s_live_bk[li] : 0;
                        const void* src = pred
                            ? static_cast<const void*>(A_fp8 + static_cast<int64_t>(in_row_off + am) * K + (bk << 5) + (ac_in << 4))
                            : static_cast<const void*>(A_fp8);
                        cp_async_cg_16(&s_A[st][am][ac << 4], src, pred);
                    }
                    #pragma unroll
                    for (int idx = tid; idx < BM * 4; idx += THREADS) {
                        int am = idx >> 2, sub = idx & 3, li = li_base + sub;
                        bool pred = (am < m_cnt) && (li < n_live);
                        s_SA[st][am][sub] = pred
                            ? __ldg(A_scale + static_cast<int64_t>(in_row_off + am) * num_bk + s_live_bk[li])
                            : 127u;
                    }
                }
                if (tid < 32) {
                    int sub = tid >> 3, c16 = tid & 7, li = li_base + sub;
                    bool pred = (li < n_live);
                    int bk = pred ? s_live_bk[li] : 0;
                    const W2StripeK32* bptr = exp_base + static_cast<int64_t>(bk) * num_stripes + n_stripe;
                    cp_async_cg_16(&s_SW[st][sub][c16 << 4], bptr->scale + s_base + (c16 << 4), pred);
                }
                #pragma unroll
                for (int idx = tid; idx < 512; idx += THREADS) {
                    int sub = idx >> 7, rem = idx & 127, k_in = rem >> 2, c16 = rem & 3;
                    int li = li_base + sub;
                    bool pred = (li < n_live) && (((s_live_msk[li] >> k_in) & 1u) != 0u);
                    int bk = (li < n_live) ? s_live_bk[li] : 0;
                    const W2StripeK32* bptr = exp_base + static_cast<int64_t>(bk) * num_stripes + n_stripe;
                    cp_async_cg_16_l2<256>(&s_W[st][sub][k_in][c16 << 4], bptr->code[k_in] + p_base + (c16 << 4), pred);
                }
                cp_async_commit();
            };

            issue_quad(0, 0);
            if (n_quads > 1) issue_quad(1, 1);

            for (int qi = 0; qi < n_quads; ++qi) {
                if (qi + 1 < n_quads) cp_async_wait<1>();
                else                  cp_async_wait<0>();
                __syncthreads();

                int cur = qi & 1;
                uint32_t sfA_f[M_FRAGS_HALF];
                #pragma unroll
                for (int mf = 0; mf < M_FRAGS_HALF; ++mf) {
                    int m0 = m_grp0 + mf * 16;
                    if (t == 0)      sfA_f[mf] = *reinterpret_cast<const uint32_t*>(&s_SA[cur][m0 + g    ][0]);
                    else if (t == 1) sfA_f[mf] = *reinterpret_cast<const uint32_t*>(&s_SA[cur][m0 + g + 8][0]);
                    else             sfA_f[mf] = 0x7f7f7f7fu;
                }

                auto run_sub = [&](auto sub_tag) {
                    constexpr int sub = decltype(sub_tag)::value;
                    int li = (qi << 2) + sub;
                    if (li >= n_live) return;
                    uint32_t r0, r1, r2, r3;
                    ldmatrix_m16n16_x2_trans_b8(r0, r1, r2, r3, &s_W[cur][sub][k_phys][p_warp]);

                    uint32_t b0_0 = (r0 << 2) & E2M1_MASK;
                    uint32_t b1_0 = (r2 << 2) & E2M1_MASK;
                    uint32_t b0_1 = (r0 >> 2) & E2M1_MASK;
                    uint32_t b1_1 = (r2 >> 2) & E2M1_MASK;
                    uint32_t b0_2 = (r1 << 2) & E2M1_MASK;
                    uint32_t b1_2 = (r3 << 2) & E2M1_MASK;
                    uint32_t b0_3 = (r1 >> 2) & E2M1_MASK;
                    uint32_t b1_3 = (r3 >> 2) & E2M1_MASK;

                    uint32_t sfB0 = (t == 0) ? static_cast<uint32_t>(s_SW[cur][sub][wn * 32 +  0 + g]) : 0x7fu;
                    uint32_t sfB1 = (t == 0) ? static_cast<uint32_t>(s_SW[cur][sub][wn * 32 +  8 + g]) : 0x7fu;
                    uint32_t sfB2 = (t == 0) ? static_cast<uint32_t>(s_SW[cur][sub][wn * 32 + 16 + g]) : 0x7fu;
                    uint32_t sfB3 = (t == 0) ? static_cast<uint32_t>(s_SW[cur][sub][wn * 32 + 24 + g]) : 0x7fu;

                    int ka = (sub << 5) + 4 * t;
                    #pragma unroll
                    for (int mf = 0; mf < M_FRAGS_HALF; ++mf) {
                        if (mf < active_frags) {
                            int m0 = m_grp0 + mf * 16;
                            uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_A[cur][m0 + g    ][ka     ]);
                            uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_A[cur][m0 + g + 8][ka     ]);
                            uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_A[cur][m0 + g    ][ka + 16]);
                            uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_A[cur][m0 + g + 8][ka + 16]);

                            mma_mxf8f4_m16n8k32<sub, 0, 0, 0>(acc[mf][0], a0, a1, a2, a3, b0_0, b1_0, sfA_f[mf], sfB0);
                            mma_mxf8f4_m16n8k32<sub, 0, 0, 0>(acc[mf][1], a0, a1, a2, a3, b0_1, b1_1, sfA_f[mf], sfB1);
                            mma_mxf8f4_m16n8k32<sub, 0, 0, 0>(acc[mf][2], a0, a1, a2, a3, b0_2, b1_2, sfA_f[mf], sfB2);
                            mma_mxf8f4_m16n8k32<sub, 0, 0, 0>(acc[mf][3], a0, a1, a2, a3, b0_3, b1_3, sfA_f[mf], sfB3);
                        }
                    }
                };

                run_sub(std::integral_constant<int, 0>{});
                run_sub(std::integral_constant<int, 1>{});
                run_sub(std::integral_constant<int, 2>{});
                run_sub(std::integral_constant<int, 3>{});

                __syncthreads();
                if (qi + 2 < n_quads) {
                    issue_quad(cur, qi + 2);
                }
            }
        }

        #pragma unroll
        for (int ns = 0; ns < 4; ++ns) {
            int col = n_base + wn * 32 + ns * 8 + 2 * t;
            if (col + 1 < N) {
                #pragma unroll
                for (int mf = 0; mf < M_FRAGS_HALF; ++mf) {
                    int r0 = m_grp0 + mf * 16 + g;
                    int r1 = r0 + 8;
                    if (r0 < m_cnt) {
                        *reinterpret_cast<__nv_bfloat162*>(
                            C_out + static_cast<int64_t>(out_row_off + r0) * N + col) =
                            __floats2bfloat162_rn(acc[mf][ns][0], acc[mf][ns][1]);
                    }
                    if (r1 < m_cnt) {
                        *reinterpret_cast<__nv_bfloat162*>(
                            C_out + static_cast<int64_t>(out_row_off + r1) * N + col) =
                            __floats2bfloat162_rn(acc[mf][ns][2], acc[mf][ns][3]);
                    }
                }
            }
        }
        __syncthreads();
    }
}

// Round 10 (Astra Bet 5 + Opus #4 diag): Transposed intermediate scale plane [K/128][inter_rows_cap][4]
// + dedicated all-bk-live loop (pred-less L2::256B W cp.async, m_cnt==BM pred-less A/SA, 0 extra VRAM/spills!).
__device__ __forceinline__ void cp_async_cg_16_u_r10(void* dst, const void* src) {
    uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(s), "l"(src));
}
__device__ __forceinline__ void cp_async_cg_16_l2_256_u_r10(void* dst, const void* src) {
    uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16;\n" :: "r"(s), "l"(src));
}
__device__ __forceinline__ void cp_async_ca_4_u_r10(void* dst, const void* src) {
    uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(s), "l"(src));
}

template <int BM>
__global__ __launch_bounds__(256, 2) void moe_w2_kmajor_qmma_tiles_bn128_r10_k(
    const uint8_t* __restrict__ A_fp8,
    const uint8_t* __restrict__ A_scale, // [K/128][inter_rows_cap][4]
    const int32_t* __restrict__ d_tile_start,
    const int32_t* __restrict__ d_tile_cnt,
    const MoeCohortTile* __restrict__ tiles,
    const W2StripeK32* __restrict__ w2_kmajor,
    __nv_bfloat16* __restrict__ C_out,
    int N, int K,
    const uint32_t* __restrict__ tile_mask,
    int inter_rows_cap)
{
    static_assert(BM == 64 || BM == 96, "BM must be 64 or 96");
    constexpr int BM_HALF      = BM / 2;
    constexpr int M_FRAGS_HALF = BM_HALF / 16;
    constexpr int THREADS      = 256;

    const int t_cnt = *d_tile_cnt;
    if (blockIdx.y >= t_cnt) return;
    const int n_tile   = blockIdx.x;
    const int n_base   = n_tile << 7;
    if (n_base >= N) return;
    const int n_stripe = n_tile >> 1;
    const int n_half   = n_tile & 1;
    const int p_base   = n_half << 6;
    const int s_base   = n_half << 7;
    const int t_start  = d_tile_start ? *d_tile_start : 0;

    int tid  = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int mg   = warp >> 2;
    int wn   = warp & 3;
    int g    = lane >> 2;
    int t    = lane & 3;

    __align__(16) __shared__ uint8_t s_A[2][BM][144];
    __align__(16) __shared__ uint8_t s_SA[2][BM][4];
    __align__(16) __shared__ uint8_t s_W[2][4][32][64];
    __align__(16) __shared__ uint8_t s_SW[2][4][128];
    __shared__ uint16_t              s_live_bk[128];
    __shared__ uint32_t              s_live_msk[128];
    __shared__ int32_t               s_n_live;
    __shared__ int32_t               s_wc_b[8];

    const int num_bk      = K >> 5;
    const int num_stripes = N >> 8;
    const int k_phys = 2 * (lane & 15) + (lane >> 4);
    const int p_warp = wn * 16;
    const int m_grp0 = mg * BM_HALF;
    constexpr uint32_t E2M1_MASK = 0x3c3c3c3cu;

    for (int ti = blockIdx.y; ti < t_cnt; ti += gridDim.y) {
        MoeCohortTile tile = tiles[t_start + ti];
        const int expert_id   = tile.expert_id;
        const int in_row_off  = tile.inter_row;
        const int out_row_off = tile.global_row;
        const int m_cnt       = tile.m_cnt;
        if (m_cnt <= 0) continue;

        uint32_t my_m = (tid < num_bk)
            ? (tile_mask ? __ldg(tile_mask + static_cast<int64_t>(t_start + ti) * num_bk + tid) : 0xFFFFFFFFu)
            : 0u;
        // All K-blocks nonzero => fast path skips s_live_bk/s_live_msk lookups and predication!
        // Safe bit-exact: W1 ReLU^2 zeros are +0.0f E4M3 and E2M1 codes are all finite (UE8M0 scales < 255).
        const bool is_all_bk_live = __syncthreads_and((tid < num_bk) ? (my_m != 0u) : true);
        int n_live = num_bk;
        if (!is_all_bk_live) {
            uint32_t my_b = __ballot_sync(0xffffffffu, my_m != 0u);
            if (lane == 0) s_wc_b[warp] = __popc(my_b);
            __syncthreads();
            int woff = 0;
            for (int w = 0; w < warp; ++w) woff += s_wc_b[w];
            if (my_m != 0u) {
                int pos = woff + __popc(my_b & ((1u << lane) - 1u));
                s_live_bk[pos]  = static_cast<uint16_t>(tid);
                s_live_msk[pos] = my_m;
            }
            if (tid == 0) {
                int tot = 0;
                for (int w = 0; w < 8; ++w) tot += s_wc_b[w];
                s_n_live = tot;
            }
            __syncthreads();
            n_live = s_n_live;
        }

        float acc[M_FRAGS_HALF][4][4];
        #pragma unroll
        for (int mf = 0; mf < M_FRAGS_HALF; ++mf) {
            #pragma unroll
            for (int ns = 0; ns < 4; ++ns) {
                acc[mf][ns][0] = 0.0f; acc[mf][ns][1] = 0.0f;
                acc[mf][ns][2] = 0.0f; acc[mf][ns][3] = 0.0f;
            }
        }

        if (n_live > 0) {
            const W2StripeK32* exp_base = w2_kmajor + static_cast<int64_t>(expert_id) * num_bk * num_stripes;
            const W2StripeK32* exp_st   = exp_base + n_stripe;
            const int active_frags = (m_cnt > m_grp0) ? ((m_cnt - m_grp0 + 15) >> 4) : 0;

            if (is_all_bk_live && ((num_bk & 3) == 0)) {
                const int n_quads_full = num_bk >> 2;
                const bool full_m = (m_cnt == BM);
                auto issue_128 = [&](int st, int qi) {
                    int li_base = qi << 2;
                    int k_base  = li_base << 5;
                    constexpr int A_VECS = BM * 8;
                    if (full_m) {
                        #pragma unroll
                        for (int idx = tid; idx < A_VECS; idx += THREADS) {
                            int am = idx >> 3, ac = idx & 7;
                            cp_async_cg_16_u_r10(&s_A[st][am][ac << 4],
                                                 A_fp8 + static_cast<int64_t>(in_row_off + am) * K + k_base + (ac << 4));
                        }
                        if (tid < BM) {
                            cp_async_ca_4_u_r10(&s_SA[st][tid][0],
                                                reinterpret_cast<const uint32_t*>(A_scale) + static_cast<int64_t>(qi) * inter_rows_cap + in_row_off + tid);
                        }
                    } else {
                        #pragma unroll
                        for (int idx = tid; idx < A_VECS; idx += THREADS) {
                            int am = idx >> 3, ac = idx & 7;
                            bool pred = (am < m_cnt);
                            const void* src = pred
                                ? static_cast<const void*>(A_fp8 + static_cast<int64_t>(in_row_off + am) * K + k_base + (ac << 4))
                                : static_cast<const void*>(A_fp8);
                            cp_async_cg_16(&s_A[st][am][ac << 4], src, pred);
                        }
                        if (tid < BM) {
                            if (tid < m_cnt) {
                                cp_async_ca_4_u_r10(&s_SA[st][tid][0],
                                                    reinterpret_cast<const uint32_t*>(A_scale) + static_cast<int64_t>(qi) * inter_rows_cap + in_row_off + tid);
                            } else {
                                *reinterpret_cast<uint32_t*>(&s_SA[st][tid][0]) = 0x7f7f7f7fu;
                            }
                        }
                    }
                    if (tid < 32) {
                        int sub = tid >> 3, c16 = tid & 7;
                        cp_async_cg_16_u_r10(&s_SW[st][sub][c16 << 4],
                                             (exp_st + static_cast<int64_t>(li_base + sub) * num_stripes)->scale + s_base + (c16 << 4));
                    }
                    #pragma unroll
                    for (int idx = tid; idx < 512; idx += THREADS) {
                        int sub = idx >> 7, rem = idx & 127, k_in = rem >> 2, c16 = rem & 3;
                        cp_async_cg_16_l2_256_u_r10(&s_W[st][sub][k_in][c16 << 4],
                                                    (exp_st + static_cast<int64_t>(li_base + sub) * num_stripes)->code[k_in] + p_base + (c16 << 4));
                    }
                    cp_async_commit();
                };

                issue_128(0, 0);
                if (n_quads_full > 1) issue_128(1, 1);
                for (int qi = 0; qi < n_quads_full; ++qi) {
                    if (qi + 1 < n_quads_full) cp_async_wait<1>();
                    else                       cp_async_wait<0>();
                    __syncthreads();
                    int cur = qi & 1;
                    uint32_t sfA_f[M_FRAGS_HALF];
                    #pragma unroll
                    for (int mf = 0; mf < M_FRAGS_HALF; ++mf) {
                        int m0 = m_grp0 + mf * 16;
                        if (t == 0)      sfA_f[mf] = *reinterpret_cast<const uint32_t*>(&s_SA[cur][m0 + g    ][0]);
                        else if (t == 1) sfA_f[mf] = *reinterpret_cast<const uint32_t*>(&s_SA[cur][m0 + g + 8][0]);
                        else             sfA_f[mf] = 0x7f7f7f7fu;
                    }
                    auto run_sub_f = [&](auto sub_tag) {
                        constexpr int sub = decltype(sub_tag)::value;
                        uint32_t r0, r1, r2, r3;
                        ldmatrix_m16n16_x2_trans_b8(r0, r1, r2, r3, &s_W[cur][sub][k_phys][p_warp]);
                        uint32_t b0_0 = (r0 << 2) & E2M1_MASK, b1_0 = (r2 << 2) & E2M1_MASK;
                        uint32_t b0_1 = (r0 >> 2) & E2M1_MASK, b1_1 = (r2 >> 2) & E2M1_MASK;
                        uint32_t b0_2 = (r1 << 2) & E2M1_MASK, b1_2 = (r3 << 2) & E2M1_MASK;
                        uint32_t b0_3 = (r1 >> 2) & E2M1_MASK, b1_3 = (r3 >> 2) & E2M1_MASK;
                        uint32_t sfB0 = (t == 0) ? static_cast<uint32_t>(s_SW[cur][sub][wn * 32 +  0 + g]) : 0x7fu;
                        uint32_t sfB1 = (t == 0) ? static_cast<uint32_t>(s_SW[cur][sub][wn * 32 +  8 + g]) : 0x7fu;
                        uint32_t sfB2 = (t == 0) ? static_cast<uint32_t>(s_SW[cur][sub][wn * 32 + 16 + g]) : 0x7fu;
                        uint32_t sfB3 = (t == 0) ? static_cast<uint32_t>(s_SW[cur][sub][wn * 32 + 24 + g]) : 0x7fu;
                        int ka = (sub << 5) + 4 * t;
                        #pragma unroll
                        for (int mf = 0; mf < M_FRAGS_HALF; ++mf) {
                            if (mf < active_frags) {
                                int m0 = m_grp0 + mf * 16;
                                uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_A[cur][m0 + g    ][ka     ]);
                                uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_A[cur][m0 + g + 8][ka     ]);
                                uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_A[cur][m0 + g    ][ka + 16]);
                                uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_A[cur][m0 + g + 8][ka + 16]);
                                mma_mxf8f4_m16n8k32<sub, 0, 0, 0>(acc[mf][0], a0, a1, a2, a3, b0_0, b1_0, sfA_f[mf], sfB0);
                                mma_mxf8f4_m16n8k32<sub, 0, 0, 0>(acc[mf][1], a0, a1, a2, a3, b0_1, b1_1, sfA_f[mf], sfB1);
                                mma_mxf8f4_m16n8k32<sub, 0, 0, 0>(acc[mf][2], a0, a1, a2, a3, b0_2, b1_2, sfA_f[mf], sfB2);
                                mma_mxf8f4_m16n8k32<sub, 0, 0, 0>(acc[mf][3], a0, a1, a2, a3, b0_3, b1_3, sfA_f[mf], sfB3);
                            }
                        }
                    };
                    run_sub_f(std::integral_constant<int, 0>{});
                    run_sub_f(std::integral_constant<int, 1>{});
                    run_sub_f(std::integral_constant<int, 2>{});
                    run_sub_f(std::integral_constant<int, 3>{});
                    __syncthreads();
                    if (qi + 2 < n_quads_full) issue_128(cur, qi + 2);
                }
            } else {
                const int n_quads = (n_live + 3) >> 2;
                auto issue_sp = [&](int st, int qi) {
                    int li_base = qi << 2;
                    constexpr int A_VECS = BM * 8;
                    #pragma unroll
                    for (int idx = tid; idx < A_VECS; idx += THREADS) {
                        int am = idx >> 3, ac = idx & 7, sub = ac >> 1, ac_in = ac & 1;
                        int li = li_base + sub;
                        bool pred = (am < m_cnt) && (li < n_live);
                        int bk = pred ? s_live_bk[li] : 0;
                        const void* src = pred
                            ? static_cast<const void*>(A_fp8 + static_cast<int64_t>(in_row_off + am) * K + (bk << 5) + (ac_in << 4))
                            : static_cast<const void*>(A_fp8);
                        cp_async_cg_16(&s_A[st][am][ac << 4], src, pred);
                    }
                    #pragma unroll
                    for (int idx = tid; idx < BM * 4; idx += THREADS) {
                        int am = idx >> 2, sub = idx & 3, li = li_base + sub;
                        bool pred = (am < m_cnt) && (li < n_live);
                        if (pred) {
                            int bk = s_live_bk[li];
                            s_SA[st][am][sub] = __ldg(A_scale + (static_cast<int64_t>(bk >> 2) * inter_rows_cap + in_row_off + am) * 4 + (bk & 3));
                        } else {
                            s_SA[st][am][sub] = 127u;
                        }
                    }
                    if (tid < 32) {
                        int sub = tid >> 3, c16 = tid & 7, li = li_base + sub;
                        bool pred = (li < n_live);
                        int bk = pred ? s_live_bk[li] : 0;
                        cp_async_cg_16(&s_SW[st][sub][c16 << 4],
                                       (exp_st + static_cast<int64_t>(bk) * num_stripes)->scale + s_base + (c16 << 4), pred);
                    }
                    #pragma unroll
                    for (int idx = tid; idx < 512; idx += THREADS) {
                        int sub = idx >> 7, rem = idx & 127, k_in = rem >> 2, c16 = rem & 3;
                        int li = li_base + sub;
                        bool pred = (li < n_live) && (((s_live_msk[li] >> k_in) & 1u) != 0u);
                        int bk = (li < n_live) ? s_live_bk[li] : 0;
                        cp_async_cg_16_l2<256>(&s_W[st][sub][k_in][c16 << 4],
                                               (exp_st + static_cast<int64_t>(bk) * num_stripes)->code[k_in] + p_base + (c16 << 4), pred);
                    }
                    cp_async_commit();
                };

                issue_sp(0, 0);
                if (n_quads > 1) issue_sp(1, 1);
                for (int qi = 0; qi < n_quads; ++qi) {
                    if (qi + 1 < n_quads) cp_async_wait<1>();
                    else                  cp_async_wait<0>();
                    __syncthreads();
                    int cur = qi & 1;
                    uint32_t sfA_f[M_FRAGS_HALF];
                    #pragma unroll
                    for (int mf = 0; mf < M_FRAGS_HALF; ++mf) {
                        int m0 = m_grp0 + mf * 16;
                        if (t == 0)      sfA_f[mf] = *reinterpret_cast<const uint32_t*>(&s_SA[cur][m0 + g    ][0]);
                        else if (t == 1) sfA_f[mf] = *reinterpret_cast<const uint32_t*>(&s_SA[cur][m0 + g + 8][0]);
                        else             sfA_f[mf] = 0x7f7f7f7fu;
                    }
                    auto run_sub_s = [&](auto sub_tag) {
                        constexpr int sub = decltype(sub_tag)::value;
                        if ((qi << 2) + sub >= n_live) return;
                        uint32_t r0, r1, r2, r3;
                        ldmatrix_m16n16_x2_trans_b8(r0, r1, r2, r3, &s_W[cur][sub][k_phys][p_warp]);
                        uint32_t b0_0 = (r0 << 2) & E2M1_MASK, b1_0 = (r2 << 2) & E2M1_MASK;
                        uint32_t b0_1 = (r0 >> 2) & E2M1_MASK, b1_1 = (r2 >> 2) & E2M1_MASK;
                        uint32_t b0_2 = (r1 << 2) & E2M1_MASK, b1_2 = (r3 << 2) & E2M1_MASK;
                        uint32_t b0_3 = (r1 >> 2) & E2M1_MASK, b1_3 = (r3 >> 2) & E2M1_MASK;
                        uint32_t sfB0 = (t == 0) ? static_cast<uint32_t>(s_SW[cur][sub][wn * 32 +  0 + g]) : 0x7fu;
                        uint32_t sfB1 = (t == 0) ? static_cast<uint32_t>(s_SW[cur][sub][wn * 32 +  8 + g]) : 0x7fu;
                        uint32_t sfB2 = (t == 0) ? static_cast<uint32_t>(s_SW[cur][sub][wn * 32 + 16 + g]) : 0x7fu;
                        uint32_t sfB3 = (t == 0) ? static_cast<uint32_t>(s_SW[cur][sub][wn * 32 + 24 + g]) : 0x7fu;
                        int ka = (sub << 5) + 4 * t;
                        #pragma unroll
                        for (int mf = 0; mf < M_FRAGS_HALF; ++mf) {
                            if (mf < active_frags) {
                                int m0 = m_grp0 + mf * 16;
                                uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_A[cur][m0 + g    ][ka     ]);
                                uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_A[cur][m0 + g + 8][ka     ]);
                                uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_A[cur][m0 + g    ][ka + 16]);
                                uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_A[cur][m0 + g + 8][ka + 16]);
                                mma_mxf8f4_m16n8k32<sub, 0, 0, 0>(acc[mf][0], a0, a1, a2, a3, b0_0, b1_0, sfA_f[mf], sfB0);
                                mma_mxf8f4_m16n8k32<sub, 0, 0, 0>(acc[mf][1], a0, a1, a2, a3, b0_1, b1_1, sfA_f[mf], sfB1);
                                mma_mxf8f4_m16n8k32<sub, 0, 0, 0>(acc[mf][2], a0, a1, a2, a3, b0_2, b1_2, sfA_f[mf], sfB2);
                                mma_mxf8f4_m16n8k32<sub, 0, 0, 0>(acc[mf][3], a0, a1, a2, a3, b0_3, b1_3, sfA_f[mf], sfB3);
                            }
                        }
                    };
                    run_sub_s(std::integral_constant<int, 0>{});
                    run_sub_s(std::integral_constant<int, 1>{});
                    run_sub_s(std::integral_constant<int, 2>{});
                    run_sub_s(std::integral_constant<int, 3>{});
                    __syncthreads();
                    if (qi + 2 < n_quads) issue_sp(cur, qi + 2);
                }
            }
        }

        #pragma unroll
        for (int ns = 0; ns < 4; ++ns) {
            int col = n_base + wn * 32 + ns * 8 + 2 * t;
            if (col + 1 < N) {
                #pragma unroll
                for (int mf = 0; mf < M_FRAGS_HALF; ++mf) {
                    int r0 = m_grp0 + mf * 16 + g;
                    int r1 = r0 + 8;
                    if (r0 < m_cnt) {
                        *reinterpret_cast<__nv_bfloat162*>(
                            C_out + static_cast<int64_t>(out_row_off + r0) * N + col) =
                            __floats2bfloat162_rn(acc[mf][ns][0], acc[mf][ns][1]);
                    }
                    if (r1 < m_cnt) {
                        *reinterpret_cast<__nv_bfloat162*>(
                            C_out + static_cast<int64_t>(out_row_off + r1) * N + col) =
                            __floats2bfloat162_rn(acc[mf][ns][2], acc[mf][ns][3]);
                    }
                }
            }
        }
        __syncthreads();
    }
}
// Exhaustive single-warp impulse test verifying BOTH BF16 & QMMA ldmatrix.m16n16.x2.trans.b8 paths
// across every k in [0..31], every n in [0..31], every FP4 code 0..15, and UE8M0 scales!
__global__ void test_w2_kmajor_impulse_kernel_cutlass(int32_t* mismatches) {
    __align__(16) __shared__ uint8_t s_W[32][16];
    __align__(16) __shared__ __nv_bfloat16 s_A_bf16[16][32];
    __align__(16) __shared__ uint8_t s_A_fp8[16][32];

    int lane = threadIdx.x;
    int g    = lane >> 2;
    int t    = lane & 3;
    __shared__ float fp4_tbl[16];
    if (lane < 16) {
        const float v = (lane & 7) == 0 ? 0.0f :
                        (lane & 7) == 1 ? 0.5f :
                        (lane & 7) == 2 ? 1.0f :
                        (lane & 7) == 3 ? 1.5f :
                        (lane & 7) == 4 ? 2.0f :
                        (lane & 7) == 5 ? 3.0f :
                        (lane & 7) == 6 ? 4.0f : 6.0f;
        fp4_tbl[lane] = (lane & 8) ? -v : v;
    }
    __syncwarp();

    const int k_phys_bf16 = (lane & 16) + 2 * ((lane & 15) >> 2) + (lane & 1) + 8 * ((lane >> 1) & 1);
    const int k_phys_qmma = 2 * (lane & 15) + (lane >> 4);
    constexpr uint32_t E2M1_MASK = 0x3c3c3c3cu;

    for (int test_k = 0; test_k < 32; ++test_k) {
        for (int test_n = 0; test_n < 32; ++test_n) {
            int code = ((test_k * 7 + test_n * 3) % 15) + 1;
            if (code == 8) code = 7; // nonzero FP4 code
            uint8_t sc_u8 = static_cast<uint8_t>(126 + ((test_k + test_n) & 3));
            float sc_f = ue8m0_to_float(sc_u8);
            float expected = fp4_tbl[code] * sc_f;

            // Zero shared memory
            for (int c = 0; c < 16; ++c) s_W[lane][c] = 0u;
            for (int m = 0; m < 16; ++m) {
                s_A_bf16[m][lane] = __float2bfloat16(0.0f);
                s_A_fp8[m][lane]  = 0u;
            }
            __syncwarp();
            if (lane == 0) {
                // Pack impulse at (test_k, test_n) using exact W2StripeK32 (n, n+8) nibble pairing!
                int p     = ((test_n >> 4) << 3) | (test_n & 7);
                int is_hi = (test_n >> 3) & 1;
                s_W[test_k][p] = static_cast<uint8_t>(is_hi ? (code << 4) : code);
                // Put A[0, test_k] = 1.0
                s_A_bf16[0][test_k] = __float2bfloat16(1.0f);
                int perm_i = ((test_k & 1) << 4) | (test_k >> 1);
                s_A_fp8[0][perm_i] = __nv_fp8_e4m3(1.0f).__x;
            }
            __syncwarp();

            // 1. Verify Track A BF16 ldmatrix path
            {
                uint32_t r0, r1, r2, r3;
                ldmatrix_m16n16_x2_trans_b8(r0, r1, r2, r3, &s_W[k_phys_bf16][0]);
                float acc[4][4] = {};
                auto run_h = [&](uint32_t ra, uint32_t rb, int kb) {
                    uint8_t lo0_01 = (ra & 0x0Fu) | ((ra >> 4) & 0xF0u);
                    uint8_t lo0_23 = ((ra >> 16) & 0x0Fu) | ((ra >> 20) & 0xF0u);
                    uint8_t hi1_01 = ((ra >> 4) & 0x0Fu) | ((ra >> 8) & 0xF0u);
                    uint8_t hi1_23 = ((ra >> 20) & 0x0Fu) | ((ra >> 24) & 0xF0u);
                    uint8_t lo2_01 = (rb & 0x0Fu) | ((rb >> 4) & 0xF0u);
                    uint8_t lo2_23 = ((rb >> 16) & 0x0Fu) | ((rb >> 20) & 0xF0u);
                    uint8_t hi3_01 = ((rb >> 4) & 0x0Fu) | ((rb >> 8) & 0xF0u);
                    uint8_t hi3_23 = ((rb >> 20) & 0x0Fu) | ((rb >> 24) & 0xF0u);
                    uint32_t b0_0 = decode_fp4x2_to_bf162_u32(lo0_01, sc_f);
                    uint32_t b1_0 = decode_fp4x2_to_bf162_u32(lo0_23, sc_f);
                    uint32_t b0_1 = decode_fp4x2_to_bf162_u32(hi1_01, sc_f);
                    uint32_t b1_1 = decode_fp4x2_to_bf162_u32(hi1_23, sc_f);
                    uint32_t b0_2 = decode_fp4x2_to_bf162_u32(lo2_01, sc_f);
                    uint32_t b1_2 = decode_fp4x2_to_bf162_u32(lo2_23, sc_f);
                    uint32_t b0_3 = decode_fp4x2_to_bf162_u32(hi3_01, sc_f);
                    uint32_t b1_3 = decode_fp4x2_to_bf162_u32(hi3_23, sc_f);
                    int ko = kb + 2 * t;
                    uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_A_bf16[g    ][ko    ]);
                    uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_A_bf16[g + 8][ko    ]);
                    uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_A_bf16[g    ][ko + 8]);
                    uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_A_bf16[g + 8][ko + 8]);
                    mma_m16n8k16_bf16(acc[0][0], acc[0][1], acc[0][2], acc[0][3], a0, a1, a2, a3, b0_0, b1_0);
                    mma_m16n8k16_bf16(acc[1][0], acc[1][1], acc[1][2], acc[1][3], a0, a1, a2, a3, b0_1, b1_1);
                    mma_m16n8k16_bf16(acc[2][0], acc[2][1], acc[2][2], acc[2][3], a0, a1, a2, a3, b0_2, b1_2);
                    mma_m16n8k16_bf16(acc[3][0], acc[3][1], acc[3][2], acc[3][3], a0, a1, a2, a3, b0_3, b1_3);
                };
                run_h(r0, r1, 0);
                run_h(r2, r3, 16);
                if (g == 0) {
                    for (int ns = 0; ns < 4; ++ns) {
                        int c0 = ns * 8 + 2 * t;
                        int c1 = c0 + 1;
                        float e0 = (c0 == test_n) ? expected : 0.0f;
                        float e1 = (c1 == test_n) ? expected : 0.0f;
                        if (fabsf(acc[ns][0] - e0) > 1e-5f || fabsf(acc[ns][1] - e1) > 1e-5f) {
                            atomicAdd(mismatches, 1);
                        }
                    }
                }
            }

            // 2. Verify Track B QMMA ldmatrix path
            {
                uint32_t r0, r1, r2, r3;
                ldmatrix_m16n16_x2_trans_b8(r0, r1, r2, r3, &s_W[k_phys_qmma][0]);
                uint32_t b0_0 = (r0 << 2) & E2M1_MASK, b1_0 = (r2 << 2) & E2M1_MASK;
                uint32_t b0_1 = (r0 >> 2) & E2M1_MASK, b1_1 = (r2 >> 2) & E2M1_MASK;
                uint32_t b0_2 = (r1 << 2) & E2M1_MASK, b1_2 = (r3 << 2) & E2M1_MASK;
                uint32_t b0_3 = (r1 >> 2) & E2M1_MASK, b1_3 = (r3 >> 2) & E2M1_MASK;
                uint32_t sfA = 127u;
                uint32_t sfB = (t == 0) ? static_cast<uint32_t>(sc_u8) : 127u;
                int ka = 4 * t;
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_A_fp8[g    ][ka     ]);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_A_fp8[g + 8][ka     ]);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_A_fp8[g    ][ka + 16]);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_A_fp8[g + 8][ka + 16]);
                float acc[4][4] = {};
                mma_mxf8f4_m16n8k32<0, 0, 0, 0>(acc[0], a0, a1, a2, a3, b0_0, b1_0, sfA, sfB);
                mma_mxf8f4_m16n8k32<0, 0, 0, 0>(acc[1], a0, a1, a2, a3, b0_1, b1_1, sfA, sfB);
                mma_mxf8f4_m16n8k32<0, 0, 0, 0>(acc[2], a0, a1, a2, a3, b0_2, b1_2, sfA, sfB);
                mma_mxf8f4_m16n8k32<0, 0, 0, 0>(acc[3], a0, a1, a2, a3, b0_3, b1_3, sfA, sfB);
                if (g == 0) {
                    for (int ns = 0; ns < 4; ++ns) {
                        int c0 = ns * 8 + 2 * t;
                        int c1 = c0 + 1;
                        float e0 = (c0 == test_n) ? expected : 0.0f;
                        float e1 = (c1 == test_n) ? expected : 0.0f;
                        if (fabsf(acc[ns][0] - e0) > 1e-5f || fabsf(acc[ns][1] - e1) > 1e-5f) {
                            atomicAdd(mismatches, 1);
                        }
                    }
                }
            }
            __syncwarp();
        }
    }
}

struct GpuSmallDedupBuf {
    int32_t*  d_num_uniq = nullptr;
    int32_t*  d_ids      = nullptr;
    int32_t*  d_offs     = nullptr;
    int32_t*  d_cnts     = nullptr;
    int32_t*  d_gtok     = nullptr;
    float*    d_gwt      = nullptr;
    uint32_t* d_act_mask = nullptr; // [320, 128] = 163,840 B (0.156 MiB)
    // Round 7 Bet A: LPT-ordered 4-token (W2) and 8-token (W1) execution tile descriptors
    int32_t*  d_num_t4   = nullptr;
    int32_t*  d_t4_ids   = nullptr;
    int32_t*  d_t4_offs  = nullptr;
    int32_t*  d_t4_cnts  = nullptr;
    int32_t*  d_num_t8   = nullptr;
    int32_t*  d_t8_ids   = nullptr;
    int32_t*  d_t8_offs  = nullptr;
    int32_t*  d_t8_cnts  = nullptr;
    void ensure() {
        if (!d_num_uniq) {
            NC_CUDA_CHECK(cudaMalloc(&d_num_uniq, sizeof(int32_t)));
            NC_CUDA_CHECK(cudaMalloc(&d_ids,      512 * sizeof(int32_t)));
            NC_CUDA_CHECK(cudaMalloc(&d_offs,     512 * sizeof(int32_t)));
            NC_CUDA_CHECK(cudaMalloc(&d_cnts,     512 * sizeof(int32_t)));
            NC_CUDA_CHECK(cudaMalloc(&d_gtok,     512 * sizeof(int32_t)));
            NC_CUDA_CHECK(cudaMalloc(&d_gwt,      512 * sizeof(float)));
            NC_CUDA_CHECK(cudaMalloc(&d_act_mask, 320 * 128 * sizeof(uint32_t)));
            NC_CUDA_CHECK(cudaMalloc(&d_num_t4,   sizeof(int32_t)));
            NC_CUDA_CHECK(cudaMalloc(&d_t4_ids,   512 * sizeof(int32_t)));
            NC_CUDA_CHECK(cudaMalloc(&d_t4_offs,  512 * sizeof(int32_t)));
            NC_CUDA_CHECK(cudaMalloc(&d_t4_cnts,  512 * sizeof(int32_t)));
            NC_CUDA_CHECK(cudaMalloc(&d_num_t8,   sizeof(int32_t)));
            NC_CUDA_CHECK(cudaMalloc(&d_t8_ids,   512 * sizeof(int32_t)));
            NC_CUDA_CHECK(cudaMalloc(&d_t8_offs,  512 * sizeof(int32_t)));
            NC_CUDA_CHECK(cudaMalloc(&d_t8_cnts,  512 * sizeof(int32_t)));
        }
    }
    size_t byte_footprint() const {
        return d_num_uniq ? (3ULL * sizeof(int32_t) + 12ULL * 512ULL * sizeof(int32_t) + 320ULL * 128ULL * sizeof(uint32_t)) : 0ULL;
    }
    void release() {
        auto cf = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
        cf(d_num_uniq); cf(d_ids); cf(d_offs); cf(d_cnts); cf(d_gtok); cf(d_gwt); cf(d_act_mask);
        cf(d_num_t4); cf(d_t4_ids); cf(d_t4_offs); cf(d_t4_cnts);
        cf(d_num_t8); cf(d_t8_ids); cf(d_t8_offs); cf(d_t8_cnts);
    }
};
static GpuSmallDedupBuf g_dedup;

struct GpuPrefillCohortBuf {
    int cap_slots   = 0;
    int cap_tiles   = 0;
    int cap_cohorts = 0;
    int32_t*       d_cur          = nullptr;
    int32_t*       d_counts       = nullptr;
    int32_t*       d_small_ids    = nullptr;
    int32_t*       d_small_offs   = nullptr;
    int32_t*       d_small_cnts   = nullptr;
    int32_t*       d_slot_to_pos  = nullptr;
    MoeCohortTile* d_tiles        = nullptr;
    uint32_t*      d_tile_mask    = nullptr; // [cap_tiles, 128] exact per-tile W1 live K32 mask!
    int32_t*       d_cohort_start = nullptr;
    int32_t*       d_cohort_cnt   = nullptr;
    int32_t*       d_hist         = nullptr; // R9: [512] zeroed on read by bucket_emit_par_k
    cudaStream_t   s_w1           = nullptr; // R9: opt-in ping-pong W1 stream
    cudaStream_t   s_w2           = nullptr; // R9: opt-in ping-pong W2 stream
    cudaEvent_t    ev_prep        = nullptr;
    cudaEvent_t    ev_w1[2]       = {nullptr, nullptr};
    cudaEvent_t    ev_w2[2]       = {nullptr, nullptr};
    int            sm_count       = 48;
    bool           has_persist    = false;

    size_t         persist_limit  = 0;

    void ensure_pp_streams() {
        if (!s_w1) {
            NC_CUDA_CHECK(cudaStreamCreateWithFlags(&s_w1, cudaStreamNonBlocking));
            NC_CUDA_CHECK(cudaStreamCreateWithFlags(&s_w2, cudaStreamNonBlocking));
            NC_CUDA_CHECK(cudaEventCreateWithFlags(&ev_prep, cudaEventDisableTiming));
            for (int i = 0; i < 2; ++i) {
                NC_CUDA_CHECK(cudaEventCreateWithFlags(&ev_w1[i], cudaEventDisableTiming));
                NC_CUDA_CHECK(cudaEventCreateWithFlags(&ev_w2[i], cudaEventDisableTiming));
            }
        }
    }

    void ensure(int slots, int n_cohorts) {
        if (!d_cur) {
            cudaDeviceProp prop{};
            if (cudaGetDeviceProperties(&prop, 0) == cudaSuccess) {
                sm_count = prop.multiProcessorCount;
                persist_limit = static_cast<size_t>(prop.persistingL2CacheMaxSize);
                // CRITICAL GB10 SILICON CLIFF: 18 MiB regresses L2/cuBLAS by +70%; 16 MiB is the sweet spot!
                // On RTX PRO 6000 (188 SMs, 96 MiB L2), allow up to 64 MiB for 12K-row cohorts!
                size_t cap_l2 = (sm_count <= 96) ? (16ULL << 20) : (64ULL << 20);
                if (persist_limit > cap_l2) persist_limit = cap_l2;
                has_persist = (persist_limit >= (14ULL << 20));
            }
            NC_CUDA_CHECK(cudaMalloc(&d_cur,        512 * sizeof(int32_t)));
            NC_CUDA_CHECK(cudaMalloc(&d_counts,     4 * sizeof(int32_t)));
            NC_CUDA_CHECK(cudaMalloc(&d_small_ids,  512 * sizeof(int32_t)));
            NC_CUDA_CHECK(cudaMalloc(&d_small_offs, 512 * sizeof(int32_t)));
            NC_CUDA_CHECK(cudaMalloc(&d_small_cnts, 512 * sizeof(int32_t)));
            NC_CUDA_CHECK(cudaMalloc(&d_hist,       512 * sizeof(int32_t)));
            NC_CUDA_CHECK(cudaMemset(d_hist, 0,     512 * sizeof(int32_t)));
            cudaFuncSetAttribute(moe_mxfp4_tc_v2_tiles_kernel_cutlass<64, 128, 8, true>,        cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaFuncSetAttribute(moe_mxfp4_tc_v2_tiles_kernel_cutlass<64, 128, 8, false>,       cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaFuncSetAttribute(moe_mxfp4_tc_v2_tiles_kernel_cutlass<96, 128, 8, true>,        cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaFuncSetAttribute(moe_mxfp4_tc_v2_tiles_kernel_cutlass<96, 128, 8, false>,       cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaFuncSetAttribute(moe_mxfp4_tc_v2_tiles_kernel_cutlass<96, 64,  4, false>,       cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaFuncSetAttribute(moe_mxfp4_qmma_tiles_kernel_cutlass<64, 128, 8, true,  false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaFuncSetAttribute(moe_mxfp4_qmma_tiles_kernel_cutlass<64, 128, 8, true,  true>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaFuncSetAttribute(moe_mxfp4_qmma_tiles_kernel_cutlass<64, 128, 8, true,  false, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaFuncSetAttribute(moe_mxfp4_qmma_tiles_kernel_cutlass<64, 128, 8, true,  true,  true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaFuncSetAttribute(moe_mxfp4_qmma_tiles_kernel_cutlass<64, 128, 8, false, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaFuncSetAttribute(moe_mxfp4_qmma_tiles_kernel_cutlass<64, 64,  4, false, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaFuncSetAttribute(moe_mxfp4_qmma_tiles_kernel_cutlass<96, 128, 8, true,  false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaFuncSetAttribute(moe_mxfp4_qmma_tiles_kernel_cutlass<96, 128, 8, true,  true>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaFuncSetAttribute(moe_mxfp4_qmma_tiles_kernel_cutlass<96, 128, 8, true,  false, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaFuncSetAttribute(moe_mxfp4_qmma_tiles_kernel_cutlass<96, 128, 8, true,  true,  true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaFuncSetAttribute(moe_mxfp4_qmma_tiles_kernel_cutlass<96, 128, 8, false, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaFuncSetAttribute(moe_mxfp4_qmma_tiles_kernel_cutlass<96, 64,  4, false, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaFuncSetAttribute(moe_w2_kmajor_bf16_tc_tiles_kernel_cutlass<64>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaFuncSetAttribute(moe_w2_kmajor_bf16_tc_tiles_kernel_cutlass<96>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaFuncSetAttribute(moe_w2_kmajor_qmma_tiles_kernel_cutlass<64, true>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaFuncSetAttribute(moe_w2_kmajor_qmma_tiles_kernel_cutlass<64, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaFuncSetAttribute(moe_w2_kmajor_qmma_tiles_kernel_cutlass<96, true>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaFuncSetAttribute(moe_w2_kmajor_qmma_tiles_kernel_cutlass<96, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaFuncSetAttribute(moe_w2_kmajor_qmma_tiles_bn128_k<64, true>,        cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaFuncSetAttribute(moe_w2_kmajor_qmma_tiles_bn128_k<64, false>,       cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaFuncSetAttribute(moe_w2_kmajor_qmma_tiles_bn128_k<96, true>,        cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaFuncSetAttribute(moe_w2_kmajor_qmma_tiles_bn128_k<96, false>,       cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaFuncSetAttribute(moe_mxfp4_qmma_w1_2x4_k<96, true>,                 cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaFuncSetAttribute(moe_mxfp4_qmma_w1_2x4_k<96, true, true>,           cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaFuncSetAttribute(moe_mxfp4_qmma_w1_2x4_k<96, false>,                cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaFuncSetAttribute(moe_w2_kmajor_qmma_tiles_bn128_r10_k<96>,          cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        }
        if (slots > cap_slots) {
            if (d_slot_to_pos) cudaFree(d_slot_to_pos);
            cap_slots = std::max(slots, 65536);
            NC_CUDA_CHECK(cudaMalloc(&d_slot_to_pos, cap_slots * sizeof(int32_t)));
        }
        int need_tiles = (slots / 64) + 1024;
        if (need_tiles > cap_tiles) {
            if (d_tiles)     cudaFree(d_tiles);
            if (d_tile_mask) cudaFree(d_tile_mask);
            cap_tiles = std::max(need_tiles, 4096);
            NC_CUDA_CHECK(cudaMalloc(&d_tiles,     cap_tiles * sizeof(MoeCohortTile)));
            NC_CUDA_CHECK(cudaMalloc(&d_tile_mask, static_cast<size_t>(cap_tiles) * 128 * sizeof(uint32_t)));
        }
        if (n_cohorts > cap_cohorts) {
            if (d_cohort_start) cudaFree(d_cohort_start);
            if (d_cohort_cnt)   cudaFree(d_cohort_cnt);
            cap_cohorts = std::max(n_cohorts, 128);
            NC_CUDA_CHECK(cudaMalloc(&d_cohort_start, cap_cohorts * sizeof(int32_t)));
            NC_CUDA_CHECK(cudaMalloc(&d_cohort_cnt,   cap_cohorts * sizeof(int32_t)));
        }
    }
    void check_capacity_no_resize(int slots, int n_cohorts) const {
        int need_tiles = (slots / 64) + 1024;
        if (!d_cur || !d_slot_to_pos || !d_tiles || !d_tile_mask || !d_cohort_start || !d_cohort_cnt ||
            slots > cap_slots || need_tiles > cap_tiles || n_cohorts > cap_cohorts) {
            throw std::runtime_error(
                "launch_moe_mxfp4_latent: deterministic prefill cohort workspace capacity exceeded (no dynamic resize)");
        }
    }
    size_t byte_footprint() const {
        if (!d_cur) return 0ULL;
        return (512ULL * 4 + 4ULL + static_cast<size_t>(cap_slots) + static_cast<size_t>(cap_cohorts) * 2) * sizeof(int32_t)
             + static_cast<size_t>(cap_tiles) * (sizeof(MoeCohortTile) + 128ULL * sizeof(uint32_t));
    }
    void release() {
        auto cf = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
        cf(d_cur); cf(d_counts); cf(d_small_ids); cf(d_small_offs); cf(d_small_cnts);
        cf(d_slot_to_pos); cf(d_tiles); cf(d_tile_mask); cf(d_cohort_start); cf(d_cohort_cnt);
        cap_slots = cap_tiles = cap_cohorts = 0;
    }
};
static GpuPrefillCohortBuf g_cbuf;

struct GpuPrefillBucketBuf {
    int cap_slots = 0;
    int cap_tiles = 0;
    int32_t*       d_cur         = nullptr; // [512]
    int32_t*       d_counts      = nullptr; // [4]: small, t64/n_tc, t32, t16
    int32_t*       d_small_ids   = nullptr; // [512]
    int32_t*       d_small_offs  = nullptr; // [512]
    int32_t*       d_small_cnts  = nullptr; // [512]
    int32_t*       d_slot_to_pos = nullptr; // [cap_slots]
    MoeTcTile*     d_t64         = nullptr; // [cap_tiles]
    MoeTcTile*     d_t32         = nullptr; // [512]
    MoeTcTile*     d_t16         = nullptr; // [512]
    MoeExpertSpan* d_tc_spans    = nullptr; // [512]
    void ensure(int slots) {
        if (!d_cur) {
            NC_CUDA_CHECK(cudaMalloc(&d_cur,        512 * sizeof(int32_t)));
            NC_CUDA_CHECK(cudaMalloc(&d_counts,     4 * sizeof(int32_t)));
            NC_CUDA_CHECK(cudaMalloc(&d_small_ids,  512 * sizeof(int32_t)));
            NC_CUDA_CHECK(cudaMalloc(&d_small_offs, 512 * sizeof(int32_t)));
            NC_CUDA_CHECK(cudaMalloc(&d_small_cnts, 512 * sizeof(int32_t)));
            NC_CUDA_CHECK(cudaMalloc(&d_t32,        512 * sizeof(MoeTcTile)));
            NC_CUDA_CHECK(cudaMalloc(&d_t16,        512 * sizeof(MoeTcTile)));
            NC_CUDA_CHECK(cudaMalloc(&d_tc_spans,   512 * sizeof(MoeExpertSpan)));
        }
        if (slots > cap_slots) {
            if (d_slot_to_pos) cudaFree(d_slot_to_pos);
            cap_slots = std::max(slots, 65536);
            NC_CUDA_CHECK(cudaMalloc(&d_slot_to_pos, cap_slots * sizeof(int32_t)));
        }
        int need_t64 = (slots / 33) + 512;
        if (need_t64 > cap_tiles) {
            if (d_t64) cudaFree(d_t64);
            cap_tiles = std::max(need_t64, 4096);
            NC_CUDA_CHECK(cudaMalloc(&d_t64, cap_tiles * sizeof(MoeTcTile)));
        }
    }
    void check_capacity_no_resize(int slots) const {
        int need_t64 = (slots / 33) + 512;
        if (!d_cur || !d_slot_to_pos || !d_t64 || slots > cap_slots || need_t64 > cap_tiles) {
            throw std::runtime_error(
                "launch_moe_mxfp4_latent: deterministic prefill bucket workspace capacity exceeded (no dynamic resize)");
        }
    }
    size_t byte_footprint() const {
        if (!d_cur) return 0ULL;
        return (512ULL * 4 + 4ULL + static_cast<size_t>(cap_slots)) * sizeof(int32_t)
             + (1024ULL + static_cast<size_t>(cap_tiles)) * sizeof(MoeTcTile)
             + 512ULL * sizeof(MoeExpertSpan);
    }
    void release() {
        auto cf = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
        cf(d_cur); cf(d_counts); cf(d_small_ids); cf(d_small_offs); cf(d_small_cnts);
        cf(d_slot_to_pos); cf(d_t64); cf(d_t32); cf(d_t16); cf(d_tc_spans);
        cap_slots = cap_tiles = 0;
    }
};
static GpuPrefillBucketBuf g_pbuf;

} // namespace

static constexpr int MOE_SUPPORTED_TOP_K = 10;

static inline bool checked_mul_size(size_t a, size_t b, size_t* out) {
    if (a != 0 && b > (std::numeric_limits<size_t>::max() / a)) return false;
    *out = a * b;
    return true;
}

void warmup_moe_prefill_workspace(int max_batch_tokens) {
    g_dedup.ensure();
    g_cbuf.ensure(std::max(4096, max_batch_tokens) * 10, 64);
}

void set_w1_nano_fast_override(int mode) { g_w1_nano_fast_ovr = mode; }
void set_w2_wc_override(int mode)        { g_w2_wc_ovr = mode; }
bool moe_deterministic_required_floats(
    int max_T_small, int max_T_rowmajor, int top_k, int latent_dim, int max_split_k,
    size_t* out_floats)
{
    if (!out_floats) return false;
    if (top_k != MOE_SUPPORTED_TOP_K || max_T_small < 0 || max_T_rowmajor < 0 ||
        max_split_k <= 0 || latent_dim <= 0 || (latent_dim % 32) != 0) {
        return false;
    }
    size_t small_slices = 0;
    if (!checked_mul_size(static_cast<size_t>(std::max(1, max_T_small)),
                          static_cast<size_t>(max_split_k), &small_slices)) {
        return false;
    }
    const size_t row_slices = static_cast<size_t>(std::max(1, max_T_rowmajor));
    const size_t eff_slices = (small_slices > row_slices) ? small_slices : row_slices;
    size_t p1 = 0, p2 = 0;
    if (!checked_mul_size(eff_slices, static_cast<size_t>(top_k), &p1)) return false;
    if (!checked_mul_size(p1, static_cast<size_t>(latent_dim), &p2)) return false;
    *out_floats = p2;
    return true;
}

bool alloc_moe_deterministic_workspace(
    MoeDeterministicWorkspace& ws,
    int max_T_small, int max_T_rowmajor, int max_T_prefill,
    int top_k, int latent_dim, int max_split_k)
{
    if (ws.d_det_split_f32 != nullptr || ws.d_slot_to_pos != nullptr || ws.dedup_buf != nullptr || ws.prefill_cbuf != nullptr || ws.prefill_pbuf != nullptr || ws.enabled) {
        std::fprintf(stderr, "[moe] Error: MoeDeterministicWorkspace already allocated; free before re-allocating.\n");
        return false;
    }
    if (max_T_prefill < 0) return false;
    size_t req_floats = 0;
    if (!moe_deterministic_required_floats(
            max_T_small, max_T_rowmajor, top_k, latent_dim, max_split_k, &req_floats)) {
        return false;
    }
    size_t split_bytes = 0;
    if (!checked_mul_size(req_floats, sizeof(float), &split_bytes)) return false;
    const int eff_max_T = std::max(std::max(max_T_small, max_T_rowmajor), std::max(1, max_T_prefill));
    if (eff_max_T > (std::numeric_limits<int>::max() / MOE_SUPPORTED_TOP_K)) return false;
    const int max_prefill_slots = std::max(eff_max_T * MOE_SUPPORTED_TOP_K, 65536);
    const int max_cohorts       = std::max(128, (max_prefill_slots / 64) + 16);

    int dev = -1;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) return false;

    float* split_ptr = nullptr;
    int32_t* map_ptr = nullptr;
    GpuSmallDedupBuf*    owned_dedup = nullptr;
    GpuPrefillCohortBuf* owned_cbuf  = nullptr;
    GpuPrefillBucketBuf* owned_pbuf  = nullptr;
    try {
        NC_CUDA_CHECK(cudaMalloc(&split_ptr, split_bytes));
        NC_CUDA_CHECK(cudaMalloc(&map_ptr, 512ULL * sizeof(int32_t)));
        owned_dedup = new GpuSmallDedupBuf();
        owned_dedup->ensure();
        owned_cbuf = new GpuPrefillCohortBuf();
        owned_cbuf->ensure(max_prefill_slots, max_cohorts);
        owned_pbuf = new GpuPrefillBucketBuf();
        owned_pbuf->ensure(max_prefill_slots);
        // Set kernel dynamic SMEM / carveout attributes once outside CUDA graph capture.
        cudaFuncSetAttribute(moe_grouped_mxfp4_w1_dedup_flash1536_kernel_cutlass<16>,
            cudaFuncAttributeMaxDynamicSharedMemorySize, 65536);
        cudaFuncSetAttribute(moe_grouped_mxfp4_w1_dedup_flash1536_kernel_cutlass<16>,
            cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(moe_mxfp4_tc_pipelined_kernel_cutlass<64, 128, 8, true>,
            cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(moe_mxfp4_tc_pipelined_kernel_cutlass<64, 128, 8, false>,
            cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(moe_mxfp4_tc_pipelined_kernel_cutlass<32, 128, 8, true>,
            cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(moe_mxfp4_tc_pipelined_kernel_cutlass<32, 128, 8, false>,
            cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(moe_mxfp4_qmma_kernel_cutlass<64, 128, 8, true>,
            cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(moe_mxfp4_qmma_kernel_cutlass<64, 128, 8, false>,
            cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(moe_mxfp4_qmma_kernel_cutlass<96, 128, 8, true>,
            cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(moe_mxfp4_qmma_kernel_cutlass<96, 128, 8, false>,
            cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(moe_mxfp4_tc_v2_kernel_cutlass<64, 128, 8, true>,
            cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(moe_mxfp4_tc_v2_kernel_cutlass<64, 128, 8, false>,
            cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(moe_mxfp4_tc_v2_kernel_cutlass<80, 128, 8, true>,
            cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(moe_mxfp4_tc_v2_kernel_cutlass<80, 128, 8, false>,
            cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(moe_mxfp4_tc_v2_kernel_cutlass<96, 128, 8, true>,
            cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(moe_mxfp4_tc_v2_kernel_cutlass<96, 128, 8, false>,
            cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    } catch (...) {
        if (owned_pbuf)  { owned_pbuf->release();  delete owned_pbuf; }
        if (owned_cbuf)  { owned_cbuf->release();  delete owned_cbuf; }
        if (owned_dedup) { owned_dedup->release(); delete owned_dedup; }
        if (map_ptr)   cudaFree(map_ptr);
        if (split_ptr) cudaFree(split_ptr);
        return false;
    }

    ws.d_det_split_f32   = split_ptr;
    ws.d_slot_to_pos     = map_ptr;
    ws.dedup_buf         = owned_dedup;
    ws.prefill_cbuf      = owned_cbuf;
    ws.prefill_pbuf      = owned_pbuf;
    ws.cap_floats        = req_floats;
    ws.allocated_bytes   = split_bytes + 512ULL * sizeof(int32_t)
                         + owned_dedup->byte_footprint()
                         + owned_cbuf->byte_footprint()
                         + owned_pbuf->byte_footprint();
    ws.max_tokens        = eff_max_T;
    ws.cap_prefill_slots = owned_cbuf->cap_slots;
    ws.cap_prefill_tiles = owned_cbuf->cap_tiles;
    ws.cap_cohorts       = owned_cbuf->cap_cohorts;
    ws.device_id         = dev;
    ws.enabled           = true;
    return true;
}

void free_moe_deterministic_workspace(MoeDeterministicWorkspace& ws) {
    if (ws.prefill_pbuf) {
        auto* p = static_cast<GpuPrefillBucketBuf*>(ws.prefill_pbuf);
        p->release();
        delete p;
    }
    if (ws.prefill_cbuf) {
        auto* c = static_cast<GpuPrefillCohortBuf*>(ws.prefill_cbuf);
        c->release();
        delete c;
    }
    if (ws.dedup_buf) {
        auto* d = static_cast<GpuSmallDedupBuf*>(ws.dedup_buf);
        d->release();
        delete d;
    }
    if (ws.d_det_split_f32) cudaFree(ws.d_det_split_f32);
    if (ws.d_slot_to_pos)   cudaFree(ws.d_slot_to_pos);
    ws = MoeDeterministicWorkspace{};
}

namespace {

void dispatch_moe_prefill_v4_impl(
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
    int cohort_rows_req,
    bool persist_l2,
    cudaStream_t stream,
    int w2_bn_override,
    GpuPrefillCohortBuf& cbuf,
    bool allow_resize)
{
    constexpr int TOP_K = MOE_SUPPORTED_TOP_K;
    const int total_slots = T * TOP_K;
    const int E = experts.num_experts;
    const int H = experts.hidden_dim;
    const int L = experts.latent_dim;
    const bool use_bm96 = (T > 2457);
    const int bm_sel = use_bm96 ? 96 : 64;
    const int w1_nb = (H + 127) / 128;
    const int w2_nb = (L + 127) / 128;

    // Only activate cohorts when total_slots actually exceeds 1 cohort + overflow (so small T stays 1 launch!)
    const int eff_cr_req = (g_moe_pf_cohort_rows_ovr > 0) ? g_moe_pf_cohort_rows_ovr : cohort_rows_req;
    const int cohort_rows = (eff_cr_req > 0 && total_slots > (eff_cr_req + bm_sel))
        ? eff_cr_req : 0;
    const int n_cohorts = (cohort_rows > 0) ? ((total_slots + cohort_rows - 1) / cohort_rows) : 1;

    if (allow_resize) {
        cbuf.ensure(total_slots, n_cohorts);
    } else {
        cbuf.check_capacity_no_resize(total_slots, n_cohorts);
    }

    const int small_max = qmma_mode ? 0 : MOE_SMALL_MAX_M;
    const bool fast_glue = use_moe_pf_fast_glue();
    if (fast_glue) {
        moe_prefill_bucket_hist_k<<<48, 256, 0, stream>>>(topk_ids, total_slots, E, cbuf.d_hist);
        moe_prefill_bucket_emit_par_k<<<1, 256, 0, stream>>>(
            cbuf.d_hist, E, small_max, bm_sel, cohort_rows, n_cohorts,
            cbuf.d_cur, cbuf.d_counts,
            cbuf.d_small_ids, cbuf.d_small_offs, cbuf.d_small_cnts,
            cbuf.d_tiles, cbuf.d_cohort_start, cbuf.d_cohort_cnt);
    } else {
        moe_prefill_bucket_cohort_kernel_cutlass<<<1, 256, 0, stream>>>(
            topk_ids, total_slots, E, small_max, bm_sel, cohort_rows, n_cohorts,
            cbuf.d_cur, cbuf.d_counts,
            cbuf.d_small_ids, cbuf.d_small_offs, cbuf.d_small_cnts,
            cbuf.d_tiles, cbuf.d_cohort_start, cbuf.d_cohort_cnt);
    }

    // v4 reads topk_weights directly in moe_combine_grouped_kernel -> pass nullptr to skip unused gather_wt writes!
    moe_prefill_scatter_kernel_cutlass<<<(total_slots + 255) / 256, 256, 0, stream>>>(
        topk_ids, topk_weights, total_slots, TOP_K, E,
        cbuf.d_cur, gather_idx_scratch, nullptr, cbuf.d_slot_to_pos);

    if (qmma_mode) {
        uint8_t* x_grp_fp8 = reinterpret_cast<uint8_t*>(x_grouped_scratch);
        size_t grp_fp8_bytes = static_cast<size_t>(total_slots) * L;
        size_t grp_sc_bytes  = static_cast<size_t>(total_slots) * (L / 32);
        size_t grp_sc_off    = (grp_fp8_bytes + 255) & ~size_t(255);
        size_t pre_fp8_off   = (grp_sc_off + grp_sc_bytes + 255) & ~size_t(255);
        size_t pre_sc_off    = (pre_fp8_off + static_cast<size_t>(T) * L + 255) & ~size_t(255);
        uint8_t* x_grp_sc  = x_grp_fp8 + grp_sc_off;
        uint8_t* x_pre_fp8 = x_grp_fp8 + pre_fp8_off;
        uint8_t* x_pre_sc  = x_grp_fp8 + pre_sc_off;

        const bool ind_a = use_moe_w1_ind_a();
        moe_quantize_x_mxfp8_perm_kernel_cutlass<<<T, 128, 0, stream>>>(x_latent, x_pre_fp8, x_pre_sc, T, L);
        if (!ind_a) {
            moe_gather_mxfp8_perm_kernel_cutlass<<<total_slots, 128, 0, stream>>>(
                x_pre_fp8, x_pre_sc, gather_idx_scratch, x_grp_fp8, x_grp_sc, total_slots, L);
        }

        const int inter_rows_cap = (cohort_rows > 0) ? (cohort_rows + bm_sel) : total_slots;
        uint8_t* inter_fp8 = reinterpret_cast<uint8_t*>(inter_scratch);
        size_t inter_sc_off = (static_cast<size_t>(inter_rows_cap) * H + 255) & ~size_t(255);
        size_t inter_ws_bytes = (inter_sc_off + static_cast<size_t>(inter_rows_cap) * (H / 32) + 255) & ~size_t(255);
        uint8_t* inter_sc = inter_fp8 + inter_sc_off;

        bool set_persist = false;
        if (persist_l2 && cohort_rows > 0 && cbuf.has_persist && inter_ws_bytes <= cbuf.persist_limit) {
            size_t cur_lim = 0;
            if (allow_resize && cudaDeviceGetLimit(&cur_lim, cudaLimitPersistingL2CacheSize) == cudaSuccess && cur_lim < cbuf.persist_limit) {
                cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, cbuf.persist_limit);
            }
            cudaStreamAttrValue attr{};
            attr.accessPolicyWindow.base_ptr  = inter_fp8;
            attr.accessPolicyWindow.num_bytes = inter_ws_bytes;
            attr.accessPolicyWindow.hitRatio  = 1.0f;
            attr.accessPolicyWindow.hitProp   = cudaAccessPropertyPersisting;
            attr.accessPolicyWindow.missProp  = cudaAccessPropertyStreaming;
            if (cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr) == cudaSuccess) {
                set_persist = true;
            }
        }

        // Round 7 Bet C: W2 BN=64 (128 threads, 39,168 B SMEM -> 2 CTAs/SM) eliminates GB10 6-N-tile wave tails!
        const bool use_qmma_w2_bn64 = (w2_bn_override == 64) ||
                                      (w2_bn_override == 0 && cbuf.sm_count <= 96);
        const int w2_nb_q = use_qmma_w2_bn64 ? ((L + 63) / 64) : w2_nb;

        const bool use_kmajor_w2 = (experts.w2_kmajor != nullptr) && (L % 256 == 0) && (H % 32 == 0) && (H <= 4096);
        uint32_t* tmask_ptr = use_kmajor_w2 ? cbuf.d_tile_mask : nullptr;

        const bool use_pp = allow_resize && (g_moe_pf_pingpong_ovr != 0) && (cohort_rows > 0) && (n_cohorts >= 2) &&
                            use_bm96 && use_kmajor_w2 && (get_w2_qmma_bn(cbuf.sm_count) == 128) &&
                            use_moe_w1_2x4() && pair_epi && ind_a && use_w2_qmma_ctg();
        const bool use_r10_fast = allow_resize && use_moe_pf_r10_fast() && !use_pp && use_bm96 && use_kmajor_w2 &&
                                  (get_w2_qmma_bn(cbuf.sm_count) == 128) && use_moe_w1_2x4() &&
                                  pair_epi && ind_a && use_w2_qmma_ctg() &&
                                  ((H & 127) == 0) && ((L & 127) == 0);
        const int max_tiles_global = std::min(E, total_slots) + (total_slots / bm_sel) + 1;
        // R10 nsys fix: avoid gy=48 tail spikes on 49..60-tile cohorts! Use 1 CTA/tile (90 / 136).
        const int w1_ty = (cohort_rows > 0) ? std::min(max_tiles_global, std::max(32, (cohort_rows / 48) + 16)) : max_tiles_global;
        const int w2_ty = (cohort_rows > 0) ? std::min(max_tiles_global, std::max(48, (cohort_rows / 32) + 24)) : max_tiles_global;
        if (use_pp) {
            // Round 9 (Opus #4b opt-in): Two-stream W1(c+1)/W2(c) ping-pong across 2x inter_ws_bytes buffers!
            if (set_persist) {
                cudaStreamAttrValue attr{}; attr.accessPolicyWindow.num_bytes = 0;
                cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr);
                set_persist = false;
            }
            cbuf.ensure_pp_streams();
            const size_t pp_bytes = 2 * inter_ws_bytes;
            bool pp_persist = false;
            if (persist_l2 && cbuf.has_persist && pp_bytes <= cbuf.persist_limit) {
                size_t cur_lim = 0;
                if (cudaDeviceGetLimit(&cur_lim, cudaLimitPersistingL2CacheSize) == cudaSuccess && cur_lim < cbuf.persist_limit) {
                    cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, cbuf.persist_limit);
                }
                cudaStreamAttrValue attr{};
                attr.accessPolicyWindow.base_ptr  = inter_fp8;
                attr.accessPolicyWindow.num_bytes = pp_bytes;
                attr.accessPolicyWindow.hitRatio  = 1.0f;
                attr.accessPolicyWindow.hitProp   = cudaAccessPropertyPersisting;
                attr.accessPolicyWindow.missProp  = cudaAccessPropertyStreaming;
                if (cudaStreamSetAttribute(cbuf.s_w1, cudaStreamAttributeAccessPolicyWindow, &attr) == cudaSuccess) {
                    cudaStreamSetAttribute(cbuf.s_w2, cudaStreamAttributeAccessPolicyWindow, &attr);
                    pp_persist = true;
                }
            }
            NC_CUDA_CHECK(cudaEventRecord(cbuf.ev_prep, stream));
            NC_CUDA_CHECK(cudaStreamWaitEvent(cbuf.s_w1, cbuf.ev_prep, 0));
            NC_CUDA_CHECK(cudaStreamWaitEvent(cbuf.s_w2, cbuf.ev_prep, 0));
            for (int cid = 0; cid < n_cohorts; ++cid) {
                int buf = cid & 1;
                uint8_t* ifp8 = inter_fp8 + static_cast<size_t>(buf) * inter_ws_bytes;
                uint8_t* isc  = ifp8 + inter_sc_off;
                const int32_t* d_start = cbuf.d_cohort_start + cid;
                const int32_t* d_cnt   = cbuf.d_cohort_cnt + cid;
                if (cid >= 2) NC_CUDA_CHECK(cudaStreamWaitEvent(cbuf.s_w1, cbuf.ev_w2[buf], 0));
                moe_mxfp4_qmma_w1_2x4_k<96, true><<<dim3(w1_nb, w1_ty), 256, 0, cbuf.s_w1>>>(
                    x_pre_fp8, x_pre_sc, d_start, d_cnt, cbuf.d_tiles,
                    experts.w1_data, experts.w1_scale, ifp8, isc, H, L, clamp_scale, 1.0f / clamp_scale,
                    tmask_ptr, gather_idx_scratch);
                NC_CUDA_CHECK(cudaEventRecord(cbuf.ev_w1[buf], cbuf.s_w1));
                NC_CUDA_CHECK(cudaStreamWaitEvent(cbuf.s_w2, cbuf.ev_w1[buf], 0));
                moe_w2_kmajor_qmma_tiles_bn128_k<96, true><<<dim3(L / 128, w2_ty), 256, 0, cbuf.s_w2>>>(
                    ifp8, isc, d_start, d_cnt, cbuf.d_tiles,
                    experts.w2_kmajor, o_grouped_scratch, L, H, tmask_ptr);
                NC_CUDA_CHECK(cudaEventRecord(cbuf.ev_w2[buf], cbuf.s_w2));
            }
            NC_CUDA_CHECK(cudaStreamWaitEvent(stream, cbuf.ev_w2[(n_cohorts - 1) & 1], 0));
            NC_CUDA_CHECK(cudaStreamWaitEvent(stream, cbuf.ev_w2[(n_cohorts - 2) & 1], 0));
            if (pp_persist) {
                cudaStreamAttrValue attr{}; attr.accessPolicyWindow.num_bytes = 0;
                cudaStreamSetAttribute(cbuf.s_w1, cudaStreamAttributeAccessPolicyWindow, &attr);
                cudaStreamSetAttribute(cbuf.s_w2, cudaStreamAttributeAccessPolicyWindow, &attr);
            }
        } else if (use_r10_fast) {
            for (int cid = 0; cid < n_cohorts; ++cid) {
                const int32_t* d_start = (cohort_rows > 0) ? (cbuf.d_cohort_start + cid) : nullptr;
                const int32_t* d_cnt   = (cohort_rows > 0) ? (cbuf.d_cohort_cnt + cid)   : (cbuf.d_counts + 1);
                moe_mxfp4_qmma_w1_2x4_k<96, true, true><<<dim3(w1_nb, w1_ty), 256, 0, stream>>>(
                    x_pre_fp8, x_pre_sc, d_start, d_cnt, cbuf.d_tiles,
                    experts.w1_data, experts.w1_scale, inter_fp8, inter_sc, H, L, clamp_scale, 1.0f / clamp_scale,
                    tmask_ptr, gather_idx_scratch, inter_rows_cap);
                moe_w2_kmajor_qmma_tiles_bn128_r10_k<96><<<dim3(L / 128, w2_ty), 256, 0, stream>>>(
                    inter_fp8, inter_sc, d_start, d_cnt, cbuf.d_tiles,
                    experts.w2_kmajor, o_grouped_scratch, L, H, tmask_ptr, inter_rows_cap);
            }
        } else for (int cid = 0; cid < n_cohorts; ++cid) {
            const int32_t* d_start = (cohort_rows > 0) ? (cbuf.d_cohort_start + cid) : nullptr;
            const int32_t* d_cnt   = (cohort_rows > 0) ? (cbuf.d_cohort_cnt + cid)   : (cbuf.d_counts + 1);
            if (use_bm96) {
                const bool use_2x4 = use_moe_w1_2x4() && pair_epi;
                if (ind_a) {
                    if (use_2x4) {
                        moe_mxfp4_qmma_w1_2x4_k<96, true><<<dim3(w1_nb, w1_ty), 256, 0, stream>>>(
                            x_pre_fp8, x_pre_sc, d_start, d_cnt, cbuf.d_tiles,
                            experts.w1_data, experts.w1_scale, inter_fp8, inter_sc, H, L, clamp_scale, 1.0f / clamp_scale,
                            tmask_ptr, gather_idx_scratch);
                    } else if (pair_epi) {
                        moe_mxfp4_qmma_tiles_kernel_cutlass<96, 128, 8, true, true, true><<<dim3(w1_nb, w1_ty), 256, 0, stream>>>(
                            x_pre_fp8, x_pre_sc, d_start, d_cnt, cbuf.d_tiles,
                            experts.w1_data, experts.w1_scale, inter_fp8, inter_sc, H, L, clamp_scale, 1.0f / clamp_scale,
                            tmask_ptr, gather_idx_scratch);
                    } else {
                        moe_mxfp4_qmma_tiles_kernel_cutlass<96, 128, 8, true, false, true><<<dim3(w1_nb, w1_ty), 256, 0, stream>>>(
                            x_pre_fp8, x_pre_sc, d_start, d_cnt, cbuf.d_tiles,
                            experts.w1_data, experts.w1_scale, inter_fp8, inter_sc, H, L, clamp_scale, 1.0f / clamp_scale,
                            tmask_ptr, gather_idx_scratch);
                    }
                } else if (use_2x4) {
                    moe_mxfp4_qmma_w1_2x4_k<96, false><<<dim3(w1_nb, w1_ty), 256, 0, stream>>>(
                        x_grp_fp8, x_grp_sc, d_start, d_cnt, cbuf.d_tiles,
                        experts.w1_data, experts.w1_scale, inter_fp8, inter_sc, H, L, clamp_scale, 1.0f / clamp_scale,
                        tmask_ptr);
                } else if (pair_epi) {
                    moe_mxfp4_qmma_tiles_kernel_cutlass<96, 128, 8, true, true><<<dim3(w1_nb, w1_ty), 256, 0, stream>>>(
                        x_grp_fp8, x_grp_sc, d_start, d_cnt, cbuf.d_tiles,
                        experts.w1_data, experts.w1_scale, inter_fp8, inter_sc, H, L, clamp_scale, 1.0f / clamp_scale,
                        tmask_ptr);
                } else {
                    moe_mxfp4_qmma_tiles_kernel_cutlass<96, 128, 8, true, false><<<dim3(w1_nb, w1_ty), 256, 0, stream>>>(
                        x_grp_fp8, x_grp_sc, d_start, d_cnt, cbuf.d_tiles,
                        experts.w1_data, experts.w1_scale, inter_fp8, inter_sc, H, L, clamp_scale, 1.0f / clamp_scale,
                        tmask_ptr);
                }
                if (use_kmajor_w2) {
                    const bool use_bn128 = (get_w2_qmma_bn(cbuf.sm_count) == 128) && ((L % 128) == 0);
                    if (use_bn128) {
                        if (use_w2_qmma_ctg()) {
                            moe_w2_kmajor_qmma_tiles_bn128_k<96, true><<<dim3(L / 128, w2_ty), 256, 0, stream>>>(
                                inter_fp8, inter_sc, d_start, d_cnt, cbuf.d_tiles,
                                experts.w2_kmajor, o_grouped_scratch, L, H, tmask_ptr);
                        } else {
                            moe_w2_kmajor_qmma_tiles_bn128_k<96, false><<<dim3(L / 128, w2_ty), 256, 0, stream>>>(
                                inter_fp8, inter_sc, d_start, d_cnt, cbuf.d_tiles,
                                experts.w2_kmajor, o_grouped_scratch, L, H, tmask_ptr);
                        }
                    } else if (use_w2_qmma_ctg()) {
                        moe_w2_kmajor_qmma_tiles_kernel_cutlass<96, true><<<dim3(L / 64, w2_ty), 128, 0, stream>>>(
                            inter_fp8, inter_sc, d_start, d_cnt, cbuf.d_tiles,
                            experts.w2_kmajor, o_grouped_scratch, L, H, tmask_ptr);
                    } else {
                        moe_w2_kmajor_qmma_tiles_kernel_cutlass<96, false><<<dim3(L / 64, w2_ty), 128, 0, stream>>>(
                            inter_fp8, inter_sc, d_start, d_cnt, cbuf.d_tiles,
                            experts.w2_kmajor, o_grouped_scratch, L, H, tmask_ptr);
                    }
                } else if (use_qmma_w2_bn64) {
                    moe_mxfp4_qmma_tiles_kernel_cutlass<96, 64, 4, false, false><<<dim3(w2_nb_q, w2_ty), 128, 0, stream>>>(
                        inter_fp8, inter_sc, d_start, d_cnt, cbuf.d_tiles,
                        experts.w2_data, experts.w2_scale, o_grouped_scratch, nullptr, L, H, 0.0f, 0.0f);
                } else {
                    moe_mxfp4_qmma_tiles_kernel_cutlass<96, 128, 8, false, false><<<dim3(w2_nb, w2_ty), 256, 0, stream>>>(
                        inter_fp8, inter_sc, d_start, d_cnt, cbuf.d_tiles,
                        experts.w2_data, experts.w2_scale, o_grouped_scratch, nullptr, L, H, 0.0f, 0.0f);
                }
            } else {
                if (ind_a) {
                    if (pair_epi) {
                        moe_mxfp4_qmma_tiles_kernel_cutlass<64, 128, 8, true, true, true><<<dim3(w1_nb, w1_ty), 256, 0, stream>>>(
                            x_pre_fp8, x_pre_sc, d_start, d_cnt, cbuf.d_tiles,
                            experts.w1_data, experts.w1_scale, inter_fp8, inter_sc, H, L, clamp_scale, 1.0f / clamp_scale,
                            tmask_ptr, gather_idx_scratch);
                    } else {
                        moe_mxfp4_qmma_tiles_kernel_cutlass<64, 128, 8, true, false, true><<<dim3(w1_nb, w1_ty), 256, 0, stream>>>(
                            x_pre_fp8, x_pre_sc, d_start, d_cnt, cbuf.d_tiles,
                            experts.w1_data, experts.w1_scale, inter_fp8, inter_sc, H, L, clamp_scale, 1.0f / clamp_scale,
                            tmask_ptr, gather_idx_scratch);
                    }
                } else if (pair_epi) {
                    moe_mxfp4_qmma_tiles_kernel_cutlass<64, 128, 8, true, true><<<dim3(w1_nb, w1_ty), 256, 0, stream>>>(
                        x_grp_fp8, x_grp_sc, d_start, d_cnt, cbuf.d_tiles,
                        experts.w1_data, experts.w1_scale, inter_fp8, inter_sc, H, L, clamp_scale, 1.0f / clamp_scale,
                        tmask_ptr);
                } else {
                    moe_mxfp4_qmma_tiles_kernel_cutlass<64, 128, 8, true, false><<<dim3(w1_nb, w1_ty), 256, 0, stream>>>(
                        x_grp_fp8, x_grp_sc, d_start, d_cnt, cbuf.d_tiles,
                        experts.w1_data, experts.w1_scale, inter_fp8, inter_sc, H, L, clamp_scale, 1.0f / clamp_scale,
                        tmask_ptr);
                }
                if (use_kmajor_w2) {
                    const bool use_bn128 = (get_w2_qmma_bn(cbuf.sm_count) == 128) && ((L % 128) == 0);
                    if (use_bn128) {
                        if (use_w2_qmma_ctg()) {
                            moe_w2_kmajor_qmma_tiles_bn128_k<64, true><<<dim3(L / 128, w2_ty), 256, 0, stream>>>(
                                inter_fp8, inter_sc, d_start, d_cnt, cbuf.d_tiles,
                                experts.w2_kmajor, o_grouped_scratch, L, H, tmask_ptr);
                        } else {
                            moe_w2_kmajor_qmma_tiles_bn128_k<64, false><<<dim3(L / 128, w2_ty), 256, 0, stream>>>(
                                inter_fp8, inter_sc, d_start, d_cnt, cbuf.d_tiles,
                                experts.w2_kmajor, o_grouped_scratch, L, H, tmask_ptr);
                        }
                    } else if (use_w2_qmma_ctg()) {
                        moe_w2_kmajor_qmma_tiles_kernel_cutlass<64, true><<<dim3(L / 64, w2_ty), 128, 0, stream>>>(
                            inter_fp8, inter_sc, d_start, d_cnt, cbuf.d_tiles,
                            experts.w2_kmajor, o_grouped_scratch, L, H, tmask_ptr);
                    } else {
                        moe_w2_kmajor_qmma_tiles_kernel_cutlass<64, false><<<dim3(L / 64, w2_ty), 128, 0, stream>>>(
                            inter_fp8, inter_sc, d_start, d_cnt, cbuf.d_tiles,
                            experts.w2_kmajor, o_grouped_scratch, L, H, tmask_ptr);
                    }
                } else if (use_qmma_w2_bn64) {
                    moe_mxfp4_qmma_tiles_kernel_cutlass<64, 64, 4, false, false><<<dim3(w2_nb_q, w2_ty), 128, 0, stream>>>(
                        inter_fp8, inter_sc, d_start, d_cnt, cbuf.d_tiles,
                        experts.w2_data, experts.w2_scale, o_grouped_scratch, nullptr, L, H, 0.0f, 0.0f);
                } else {
                    moe_mxfp4_qmma_tiles_kernel_cutlass<64, 128, 8, false, false><<<dim3(w2_nb, w2_ty), 256, 0, stream>>>(
                        inter_fp8, inter_sc, d_start, d_cnt, cbuf.d_tiles,
                        experts.w2_data, experts.w2_scale, o_grouped_scratch, nullptr, L, H, 0.0f, 0.0f);
                }
            }
        }

        if (set_persist) {
            cudaStreamAttrValue attr{};
            attr.accessPolicyWindow.num_bytes = 0;
            cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr);
        }
    } else {
        static const bool env_direct_w1_gather = []() {
            const char* e = std::getenv("NC_MOE_DIRECT_W1_GATHER");
            return e ? (std::atoi(e) != 0) : true;
        }();
        const __nv_bfloat16* w1_in = env_direct_w1_gather ? x_latent : x_grouped_scratch;
        const int32_t* w1_gidx     = env_direct_w1_gather ? gather_idx_scratch : nullptr;
        if (!env_direct_w1_gather) {
            moe_gather_latent_kernel_cutlass<<<total_slots, 128, 0, stream>>>(
                x_latent, gather_idx_scratch, x_grouped_scratch, total_slots, L);
        }

        // Run small-count experts (<=8) FIRST so inter_scratch is 100% free for the TC cohort loop!
        const int max_small = std::min(E, total_slots);
        {
            constexpr int WARPS_S = 4;
            // Compact small-W1 grid (gridDim.y <= 32) avoids launching 229,376 empty CTAs per layer at T=4K/8K!
            const int small_gy = (T >= 1024) ? std::min(max_small, 32) : max_small;
            dim3 gw1((H + WARPS_S - 1) / WARPS_S, small_gy);
            moe_grouped_mxfp4_w1_small_dev_kernel_cutlass<<<gw1, WARPS_S * 32, 0, stream>>>(
                w1_in, cbuf.d_counts + 0,
                cbuf.d_small_ids, cbuf.d_small_offs, cbuf.d_small_cnts,
                experts.w1_data, experts.w1_scale, inter_scratch,
                H, L, clamp_scale, 1.0f / clamp_scale, w1_gidx);

            if (experts.w2_kmajor != nullptr && (L % 256 == 0)) {
                dim3 gw2_k(L / 256, max_small);
                moe_w2_kmajor_prefill_small_kernel_cutlass<<<gw2_k, 256, 0, stream>>>(
                    inter_scratch, cbuf.d_counts + 0,
                    cbuf.d_small_ids, cbuf.d_small_offs, cbuf.d_small_cnts,
                    experts.w2_kmajor, o_grouped_scratch, H, L);
            } else {
                dim3 gw2((L + WARPS_S - 1) / WARPS_S, max_small);
                moe_grouped_mxfp4_w2_small_dev_kernel_cutlass<<<gw2, WARPS_S * 32, 0, stream>>>(
                    inter_scratch, cbuf.d_counts + 0,
                    cbuf.d_small_ids, cbuf.d_small_offs, cbuf.d_small_cnts,
                    experts.w2_data, experts.w2_scale, o_grouped_scratch,
                    H, L);
            }
        }

        const int inter_rows_cap = (cohort_rows > 0) ? (cohort_rows + bm_sel) : total_slots;
        const size_t inter_ws_bytes = static_cast<size_t>(inter_rows_cap) * H * sizeof(__nv_bfloat16);

        bool set_persist = false;
        if (persist_l2 && cohort_rows > 0 && cbuf.has_persist && inter_ws_bytes <= cbuf.persist_limit) {
            size_t cur_lim = 0;
            if (allow_resize && cudaDeviceGetLimit(&cur_lim, cudaLimitPersistingL2CacheSize) == cudaSuccess && cur_lim < cbuf.persist_limit) {
                cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, cbuf.persist_limit);
            }
            cudaStreamAttrValue attr{};
            attr.accessPolicyWindow.base_ptr  = inter_scratch;
            attr.accessPolicyWindow.num_bytes = inter_ws_bytes;
            attr.accessPolicyWindow.hitRatio  = 1.0f;
            attr.accessPolicyWindow.hitProp   = cudaAccessPropertyPersisting;
            attr.accessPolicyWindow.missProp  = cudaAccessPropertyStreaming;
            if (cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr) == cudaSuccess) {
                set_persist = true;
            }
        }

        const int max_tiles_global = std::min(E, (total_slots / (MOE_SMALL_MAX_M + 1)) + 1) + (total_slots / bm_sel) + 1;
        const int w1_ty = (cohort_rows > 0) ? std::min(max_tiles_global, std::max(32, (cohort_rows / 48) + 16)) : max_tiles_global;
        const int w2_ty = (cohort_rows > 0) ? std::min(max_tiles_global, std::max(48, (cohort_rows / 32) + 24)) : max_tiles_global;

        const bool use_w2_bn64 = (!qmma_mode && pair_epi && use_bm96); // borrow pair_epi flag for Track A W2 BN=64 ablation!
        const int w2_nb_eff = use_w2_bn64 ? ((L + 63) / 64) : w2_nb;
        const bool use_kmajor_w2 = (experts.w2_kmajor != nullptr) && (L % 256 == 0) && (H % 32 == 0) && (H <= 4096);
        uint32_t* tmask_ptr = use_kmajor_w2 ? cbuf.d_tile_mask : nullptr;
        for (int cid = 0; cid < n_cohorts; ++cid) {
            const int32_t* d_start = (cohort_rows > 0) ? (cbuf.d_cohort_start + cid) : nullptr;
            const int32_t* d_cnt   = (cohort_rows > 0) ? (cbuf.d_cohort_cnt + cid)   : (cbuf.d_counts + 1);
            if (use_bm96) {
                moe_mxfp4_tc_v2_tiles_kernel_cutlass<96, 128, 8, true><<<dim3(w1_nb, w1_ty), 256, 0, stream>>>(
                    w1_in, d_start, d_cnt, cbuf.d_tiles,
                    experts.w1_data, experts.w1_scale, inter_scratch, H, L, clamp_scale, 1.0f / clamp_scale,
                    tmask_ptr, w1_gidx);
                if (use_kmajor_w2) {
                    moe_w2_kmajor_bf16_tc_tiles_kernel_cutlass<96><<<dim3(L / 128, w2_ty), 256, 0, stream>>>(
                        inter_scratch, d_start, d_cnt, cbuf.d_tiles,
                        experts.w2_kmajor, o_grouped_scratch, L, H, tmask_ptr);
                } else if (use_w2_bn64) {
                    moe_mxfp4_tc_v2_tiles_kernel_cutlass<96, 64, 4, false><<<dim3(w2_nb_eff, w2_ty), 128, 0, stream>>>(
                        inter_scratch, d_start, d_cnt, cbuf.d_tiles,
                        experts.w2_data, experts.w2_scale, o_grouped_scratch, L, H, 0.0f, 0.0f);
                } else {
                    moe_mxfp4_tc_v2_tiles_kernel_cutlass<96, 128, 8, false><<<dim3(w2_nb, w2_ty), 256, 0, stream>>>(
                        inter_scratch, d_start, d_cnt, cbuf.d_tiles,
                        experts.w2_data, experts.w2_scale, o_grouped_scratch, L, H, 0.0f, 0.0f);
                }
            } else {
                moe_mxfp4_tc_v2_tiles_kernel_cutlass<64, 128, 8, true><<<dim3(w1_nb, w1_ty), 256, 0, stream>>>(
                    w1_in, d_start, d_cnt, cbuf.d_tiles,
                    experts.w1_data, experts.w1_scale, inter_scratch, H, L, clamp_scale, 1.0f / clamp_scale,
                    tmask_ptr, w1_gidx);
                if (use_kmajor_w2) {
                    moe_w2_kmajor_bf16_tc_tiles_kernel_cutlass<64><<<dim3(L / 128, w2_ty), 256, 0, stream>>>(
                        inter_scratch, d_start, d_cnt, cbuf.d_tiles,
                        experts.w2_kmajor, o_grouped_scratch, L, H, tmask_ptr);
                } else {
                    moe_mxfp4_tc_v2_tiles_kernel_cutlass<64, 128, 8, false><<<dim3(w2_nb, w2_ty), 256, 0, stream>>>(
                        inter_scratch, d_start, d_cnt, cbuf.d_tiles,
                        experts.w2_data, experts.w2_scale, o_grouped_scratch, L, H, 0.0f, 0.0f);
                }
            }
        }

        if (set_persist) {
            cudaStreamAttrValue attr{};
            attr.accessPolicyWindow.num_bytes = 0;
            cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr);
        }
    }

    if (fast_glue && L == 768 && TOP_K == 10) {
        moe_combine_grouped_vec8_2x96_k<<<(T + 1) / 2, 192, 0, stream>>>(
            o_grouped_scratch, cbuf.d_slot_to_pos, topk_weights, out_latent, T, L);
    } else {
        moe_combine_grouped_kernel_cutlass<<<T, 192, 0, stream>>>(
            o_grouped_scratch, cbuf.d_slot_to_pos, topk_weights, out_latent, T, TOP_K, L);
    }
}
} // namespace

static int32_t* g_moe_small_uniq_counter = nullptr;
static bool     g_moe_allow_persist_l2   = true;
static bool     g_moe_qmma_default       = false;
static int      g_moe_track_a_cohort_rows = 0;

void set_moe_small_uniq_counter(int32_t* d_counter) {
    g_moe_small_uniq_counter = d_counter;
}

void set_moe_w2_lean128_override(int mode) {
    g_w2_lean128_ovr = mode;
}

void set_moe_w2_qmma_ctg_override(int mode) {
    g_w2_qmma_ctg_ovr = mode;
}

void set_moe_w2_qmma_bn_override(int bn) {
    g_w2_qmma_bn_ovr = bn;
}

// Round 7 Suite 68B: Exact 0 bit_diffs parity test for QMMA prefill W2 BN=128 vs BN=64
// across BM=64 & BM=96, n_live=128, sparse n_live<128, n_live==0, non-multiple-of-16 m_cnt, and d_tile_start!=0!
int launch_test_r7_w2_bn128_parity(cudaStream_t stream) {
    constexpr int E = 8, L = 768, K = 4096, NB = 128, NS = 3;
    std::vector<W2StripeK32> hw(size_t(E) * NB * NS);
    uint32_t rng = 0x7128BEEFu;
    auto nx = [&]() { rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5; return rng; };
    for (auto& blk : hw) {
        for (int ki = 0; ki < 32; ++ki)
            for (int p = 0; p < 128; ++p) blk.code[ki][p] = static_cast<uint8_t>(nx() & 0xFFu);
        for (int n = 0; n < 256; ++n) blk.scale[n] = static_cast<uint8_t>(120 + (nx() % 12));
    }
    const std::vector<MoeCohortTile> h_tiles = {
        {0,   0,   0, 96}, // full BM96, n_live=128
        {1,  96,  96, 64}, // BM64 exact
        {2, 160, 160, 17}, // odd m_cnt, sparse n_live<128
        {3, 177, 177, 63}, // tail m_cnt
        {4, 240, 240,  1}, // single row
        {5, 241, 241, 45}, // n_live == 0 all-zero tile!
        {6, 286, 286, 75}, // non-multiple-of-16, sparse
    };
    const int n_tiles = static_cast<int>(h_tiles.size());
    const int tot_rows = 361;
    std::vector<uint32_t> h_mask(size_t(n_tiles) * NB, 0u);
    for (int ti = 0; ti < n_tiles; ++ti) {
        for (int bk = 0; bk < NB; ++bk) {
            if (ti == 0 || ti == 1) {
                h_mask[ti * NB + bk] = 0xFFFFFFFFu; // n_live=128
            } else if (ti == 5) {
                h_mask[ti * NB + bk] = 0u; // n_live=0
            } else {
                h_mask[ti * NB + bk] = ((nx() % 100) < 40) ? 0u : (nx() | 1u);
            }
        }
    }
    std::vector<uint8_t> hA(size_t(tot_rows) * K), hSA(size_t(tot_rows) * NB);
    for (auto& v : hA) v = static_cast<uint8_t>(nx() & 0x3Fu);
    for (auto& v : hSA) v = static_cast<uint8_t>(120 + (nx() % 10));

    W2StripeK32* dw2 = nullptr; uint8_t *dA = nullptr, *dSA = nullptr;
    MoeCohortTile* dt = nullptr; int32_t *ds = nullptr, *dc = nullptr;
    uint32_t* dm = nullptr; __nv_bfloat16 *dC0 = nullptr, *dC1 = nullptr;
    NC_CUDA_CHECK(cudaMalloc(&dw2, hw.size() * sizeof(W2StripeK32)));
    NC_CUDA_CHECK(cudaMemcpy(dw2, hw.data(), hw.size() * sizeof(W2StripeK32), cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMalloc(&dA, hA.size()));
    NC_CUDA_CHECK(cudaMemcpy(dA, hA.data(), hA.size(), cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMalloc(&dSA, hSA.size()));
    NC_CUDA_CHECK(cudaMemcpy(dSA, hSA.data(), hSA.size(), cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMalloc(&dt, h_tiles.size() * sizeof(MoeCohortTile)));
    NC_CUDA_CHECK(cudaMemcpy(dt, h_tiles.data(), h_tiles.size() * sizeof(MoeCohortTile), cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMalloc(&dm, h_mask.size() * 4));
    NC_CUDA_CHECK(cudaMemcpy(dm, h_mask.data(), h_mask.size() * 4, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMalloc(&ds, 4));
    NC_CUDA_CHECK(cudaMalloc(&dc, 4));
    NC_CUDA_CHECK(cudaMalloc(&dC0, size_t(tot_rows) * L * 2));
    NC_CUDA_CHECK(cudaMalloc(&dC1, size_t(tot_rows) * L * 2));

    cudaFuncSetAttribute(moe_w2_kmajor_qmma_tiles_kernel_cutlass<64, true>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(moe_w2_kmajor_qmma_tiles_kernel_cutlass<96, true>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(moe_w2_kmajor_qmma_tiles_bn128_k<64, true>,        cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(moe_w2_kmajor_qmma_tiles_bn128_k<96, true>,        cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(moe_w2_kmajor_qmma_tiles_bn128_k<96, false>,       cudaFuncAttributePreferredSharedMemoryCarveout, 100);

    int diffs = 0;
    auto check_range = [&](int start_ti, int cnt_ti, bool use_bm96, bool fast_ctg) {
        NC_CUDA_CHECK(cudaMemcpy(ds, &start_ti, 4, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(dc, &cnt_ti, 4, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemsetAsync(dC0, 0, size_t(tot_rows) * L * 2, stream));
        NC_CUDA_CHECK(cudaMemsetAsync(dC1, 0, size_t(tot_rows) * L * 2, stream));
        if (use_bm96) {
            moe_w2_kmajor_qmma_tiles_kernel_cutlass<96, true><<<dim3(L / 64, cnt_ti), 128, 0, stream>>>(dA, dSA, ds, dc, dt, dw2, dC0, L, K, dm);
            if (fast_ctg) moe_w2_kmajor_qmma_tiles_bn128_k<96, true><<<dim3(L / 128, cnt_ti), 256, 0, stream>>>(dA, dSA, ds, dc, dt, dw2, dC1, L, K, dm);
            else          moe_w2_kmajor_qmma_tiles_bn128_k<96, false><<<dim3(L / 128, cnt_ti), 256, 0, stream>>>(dA, dSA, ds, dc, dt, dw2, dC1, L, K, dm);
        } else {
            moe_w2_kmajor_qmma_tiles_kernel_cutlass<64, true><<<dim3(L / 64, cnt_ti), 128, 0, stream>>>(dA, dSA, ds, dc, dt, dw2, dC0, L, K, dm);
            moe_w2_kmajor_qmma_tiles_bn128_k<64, true><<<dim3(L / 128, cnt_ti), 256, 0, stream>>>(dA, dSA, ds, dc, dt, dw2, dC1, L, K, dm);
        }
        NC_CUDA_CHECK(cudaStreamSynchronize(stream));
        std::vector<uint16_t> h0(size_t(tot_rows) * L), h1(size_t(tot_rows) * L);
        NC_CUDA_CHECK(cudaMemcpy(h0.data(), dC0, h0.size() * 2, cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(h1.data(), dC1, h1.size() * 2, cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < h0.size(); ++i) if (h0[i] != h1[i]) ++diffs;
    };
    check_range(0, n_tiles, true, true);
    check_range(0, n_tiles, true, false);
    check_range(2, n_tiles - 2, true, true);  // non-zero d_tile_start cohort!
    check_range(1, 5, false, true); // BM64 (tiles 1..5 all have m_cnt <= 64!)
    cudaFree(dw2); cudaFree(dA); cudaFree(dSA); cudaFree(dt); cudaFree(dm); cudaFree(ds); cudaFree(dc); cudaFree(dC0); cudaFree(dC1);
    return diffs;
}

void set_moe_decode_stats_ptr(unsigned long long* d_stats6) {
    g_moe_stats_ptr = d_stats6;
}

void set_moe_w1_sc2_override(int mode) {
    g_w1_sc2_ovr = mode;
}

void set_moe_w1_grid_y_override(int grid_y) {
    g_w1_grid_y_ovr = grid_y;
}

void set_moe_w2_sc4_override(int mode) {
    g_w2_sc4_ovr = mode;
}

void set_moe_w2_sx_override(int mode) {
    g_w2_sx_ovr = mode;
}

int launch_test_r5_w2_sx_parity(cudaStream_t stream) {
    constexpr int E = 12, H = 4096, L = 768, NBK = H / 32, NS = L / 256, SK = 8;
    std::vector<W2StripeK32> hw(static_cast<size_t>(E) * NBK * NS);
    std::vector<uint8_t> hpk(static_cast<size_t>(E) * NS * NBK * 128);
    std::vector<uint32_t> hmt(static_cast<size_t>(E) * NS * NBK);
    uint32_t rng = 0x51A7C0DEu;
    auto nx = [&]() { rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5; return rng; };
    for (int e = 0; e < E; ++e) {
        for (int ns = 0; ns < NS; ++ns) {
            for (int kb = 0; kb < NBK; ++kb) {
                auto& b = hw[(e * NBK + kb) * NS + ns];
                for (int k = 0; k < 32; ++k) for (int p = 0; p < 128; ++p) b.code[k][p] = static_cast<uint8_t>(nx() & 0xFFu);
                int base = 95 + static_cast<int>(nx() % 130u);
                int span = static_cast<int>(nx() % 16u);
                for (int n = 0; n < 256; ++n) b.scale[n] = static_cast<uint8_t>(base + (nx() % (span + 1)));
                size_t idx = (static_cast<size_t>(e) * NS + ns) * NBK + kb;
                hmt[idx] = static_cast<uint32_t>(base);
                for (int t = 0; t < 128; ++t) {
                    int nlo = ((t >> 3) << 4) | (t & 7), nhi = nlo + 8;
                    hpk[idx * 128 + t] = static_cast<uint8_t>((b.scale[nlo] - base) | ((b.scale[nhi] - base) << 4));
                }
            }
        }
    }
    int32_t hnu = E, hids[E], hoffs[E], hcnts[E], htok[E * 4];
    float hwt[E * 4];
    int tot = 0;
    for (int i = 0; i < E; ++i) {
        hids[i] = i; hoffs[i] = tot;
        int c = (i % 4) + 1;
        hcnts[i] = c;
        for (int m = 0; m < c; ++m) { htok[tot + m] = (i * 3 + m) % 16; hwt[tot + m] = 0.1f + 0.05f * m; }
        tot += c;
    }
    std::vector<__nv_bfloat16> hi(static_cast<size_t>(tot) * H);
    for (auto& v : hi) v = __float2bfloat16(static_cast<float>(static_cast<int>(nx() % 2001u) - 1000) / 333.0f);
    std::vector<uint32_t> hm(static_cast<size_t>(tot) * NBK, 0u);
    for (auto& m : hm) { uint32_t v = 0u; for (int b = 0; b < 32; ++b) if ((nx() % 100u) < 18u) v |= (1u << b); m = v; }

    W2StripeK32* dw; uint8_t* dpk; uint32_t* dmt; __nv_bfloat16* di; uint32_t* dm;
    int32_t *dnu, *dids, *doffs, *dcnts, *dtok; float *dwt, *dref, *dgot;
    size_t out_n = static_cast<size_t>(E) * SK * L;
    NC_CUDA_CHECK(cudaMalloc(&dw, hw.size() * sizeof(W2StripeK32)));
    NC_CUDA_CHECK(cudaMalloc(&dpk, hpk.size()));
    NC_CUDA_CHECK(cudaMalloc(&dmt, hmt.size() * 4));
    NC_CUDA_CHECK(cudaMalloc(&di, hi.size() * 2));
    NC_CUDA_CHECK(cudaMalloc(&dm, hm.size() * 4));
    NC_CUDA_CHECK(cudaMalloc(&dnu, 4)); NC_CUDA_CHECK(cudaMalloc(&dids, sizeof(hids)));
    NC_CUDA_CHECK(cudaMalloc(&doffs, sizeof(hoffs))); NC_CUDA_CHECK(cudaMalloc(&dcnts, sizeof(hcnts)));
    NC_CUDA_CHECK(cudaMalloc(&dtok, tot * 4)); NC_CUDA_CHECK(cudaMalloc(&dwt, tot * 4));
    NC_CUDA_CHECK(cudaMalloc(&dref, out_n * 4)); NC_CUDA_CHECK(cudaMalloc(&dgot, out_n * 4));
    NC_CUDA_CHECK(cudaMemcpy(dw, hw.data(), hw.size() * sizeof(W2StripeK32), cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(dpk, hpk.data(), hpk.size(), cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(dmt, hmt.data(), hmt.size() * 4, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(di, hi.data(), hi.size() * 2, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(dm, hm.data(), hm.size() * 4, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(dnu, &hnu, 4, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(dids, hids, sizeof(hids), cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(doffs, hoffs, sizeof(hoffs), cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(dcnts, hcnts, sizeof(hcnts), cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(dtok, htok, tot * 4, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(dwt, hwt, tot * 4, cudaMemcpyHostToDevice));

    int diffs = 0;
    int32_t hcnt1[E], hoff1[E];
    for (int i = 0; i < E; ++i) { hcnt1[i] = 1; hoff1[i] = i; }
    NC_CUDA_CHECK(cudaMemcpy(dcnts, hcnt1, sizeof(hcnt1), cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(doffs, hoff1, sizeof(hoff1), cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemset(dref, 0, out_n * 4));
    NC_CUDA_CHECK(cudaMemset(dgot, 0, out_n * 4));
    moe_w2_kmajor_sparse_dedup_lean128_k<4, 16, 16, 9, true, true, false><<<dim3(NS * SK, E), 128, 0, stream>>>(
        di, dm, dnu, dids, doffs, dcnts, dtok, dwt, dw, dref, H, L, SK, nullptr, dpk, dmt);
    moe_w2_kmajor_sparse_dedup_lean128_k<4, 16, 16, 8, true, true, true><<<dim3(NS * SK, E), 128, 0, stream>>>(
        di, dm, dnu, dids, doffs, dcnts, dtok, dwt, dw, dgot, H, L, SK, nullptr, dpk, dmt);
    NC_CUDA_CHECK(cudaStreamSynchronize(stream));
    std::vector<uint32_t> hr(out_n), hg(out_n);
    NC_CUDA_CHECK(cudaMemcpy(hr.data(), dref, out_n * 4, cudaMemcpyDeviceToHost));
    NC_CUDA_CHECK(cudaMemcpy(hg.data(), dgot, out_n * 4, cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < out_n; ++i) if (hr[i] != hg[i]) ++diffs;
    int d_p1 = diffs;

    // Mixed cnt=1..4 with unique token IDs: mask out all splits except one split at a time -> zero atomicAdd
    // contention, strictly verifying 0 BIT DIFFS across ALL m=0..cnt-1 (cnt=1,2,3,4) AND T=1!
    NC_CUDA_CHECK(cudaMemcpy(dcnts, hcnts, sizeof(hcnts), cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(doffs, hoffs, sizeof(hoffs), cudaMemcpyHostToDevice));
    std::vector<int32_t> htok_u(tot);
    std::vector<float> hwt_u(tot, 0.25f);
    for (int i = 0; i < tot; ++i) htok_u[i] = i;
    float *dref2, *dgot2;
    size_t out2 = static_cast<size_t>(tot) * L;
    NC_CUDA_CHECK(cudaMalloc(&dref2, out2 * 4));
    NC_CUDA_CHECK(cudaMalloc(&dgot2, out2 * 4));
    NC_CUDA_CHECK(cudaMemcpy(dtok, htok_u.data(), tot * 4, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(dwt, hwt_u.data(), tot * 4, cudaMemcpyHostToDevice));
    std::vector<uint32_t> hm_sp(hm.size(), 0u);
    std::vector<uint32_t> ur(out2), ug(out2);
    int d_m = 0;
    for (int sp_keep : {0, 3, 7}) {
        std::fill(hm_sp.begin(), hm_sp.end(), 0u);
        int bk0 = (sp_keep * NBK) / SK;
        int bk1 = ((sp_keep + 1) * NBK) / SK;
        for (int r = 0; r < tot; ++r) {
            for (int bk = bk0; bk < bk1; ++bk) hm_sp[static_cast<size_t>(r) * NBK + bk] = hm[static_cast<size_t>(r) * NBK + bk];
        }
        NC_CUDA_CHECK(cudaMemcpy(dm, hm_sp.data(), hm_sp.size() * 4, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemset(dref2, 0, out2 * 4));
        NC_CUDA_CHECK(cudaMemset(dgot2, 0, out2 * 4));
        moe_w2_kmajor_sparse_dedup_lean128_k<4, 16, 16, 9, false, true, false><<<dim3(NS * SK, E), 128, 0, stream>>>(
            di, dm, dnu, dids, doffs, dcnts, dtok, dwt, dw, dref2, H, L, SK, nullptr, dpk, dmt);
        moe_w2_kmajor_sparse_dedup_lean128_k<4, 16, 16, 8, false, true, true><<<dim3(NS * SK, E), 128, 0, stream>>>(
            di, dm, dnu, dids, doffs, dcnts, dtok, dwt, dw, dgot2, H, L, SK, nullptr, dpk, dmt);
        NC_CUDA_CHECK(cudaStreamSynchronize(stream));
        NC_CUDA_CHECK(cudaMemcpy(ur.data(), dref2, out2 * 4, cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(ug.data(), dgot2, out2 * 4, cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < out2; ++i) if (ur[i] != ug[i]) { ++d_m; ++diffs; }
    }

    // T=1 test (single slot, single split masked -> exact 0 bit diffs!)
    int32_t h1 = 0; float w1 = 0.5f;
    NC_CUDA_CHECK(cudaMemcpy(dids, &h1, 4, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(dwt, &w1, 4, cudaMemcpyHostToDevice));
    int d_t1 = 0;
    for (int sp_keep : {0, 4, 7}) {
        std::fill(hm_sp.begin(), hm_sp.end(), 0u);
        int bk0 = (sp_keep * NBK) / SK;
        int bk1 = ((sp_keep + 1) * NBK) / SK;
        for (int bk = bk0; bk < bk1; ++bk) hm_sp[bk] = hm[bk];
        NC_CUDA_CHECK(cudaMemcpy(dm, hm_sp.data(), NBK * 4, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemset(dref2, 0, L * 4));
        NC_CUDA_CHECK(cudaMemset(dgot2, 0, L * 4));
        moe_w2_kmajor_sparse_t1_lean128_k<16, 16, 10, true, false><<<dim3(NS * SK, 1), 128, 0, stream>>>(
            di, dm, dids, dwt, dw, dref2, 1, H, L, SK, nullptr, dpk, dmt);
        moe_w2_kmajor_sparse_t1_lean128_k<16, 16, 10, true, true><<<dim3(NS * SK, 1), 128, 0, stream>>>(
            di, dm, dids, dwt, dw, dgot2, 1, H, L, SK, nullptr, dpk, dmt);
        NC_CUDA_CHECK(cudaStreamSynchronize(stream));
        NC_CUDA_CHECK(cudaMemcpy(ur.data(), dref2, L * 4, cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(ug.data(), dgot2, L * 4, cudaMemcpyDeviceToHost));
        for (int i = 0; i < L; ++i) if (ur[i] != ug[i]) { ++d_t1; ++diffs; }
    }
    std::printf("    [66A detail] per_split_bit_diffs=%d  mixed_cnt1..4_bit_diffs=%d  t1_bit_diffs=%d\n",
                d_p1, d_m, d_t1);
    cudaFree(dref2); cudaFree(dgot2);
    cudaFree(dw); cudaFree(dpk); cudaFree(dmt); cudaFree(di); cudaFree(dm);
    cudaFree(dnu); cudaFree(dids); cudaFree(doffs); cudaFree(dcnts); cudaFree(dtok);
    cudaFree(dwt); cudaFree(dref); cudaFree(dgot);
    return diffs;
}

void set_moe_w1_pair_pref_override(int mode) {
    g_w1_pair_pref_ovr = mode;
}

void set_moe_w1_npw_override(int npw) {
    g_w1_npw_ovr = npw;
}

void set_moe_w1_ind_a_override(int mode) {
    g_moe_w1_ind_a_ovr = mode;
}

int launch_test_r6_w1_2np_parity(cudaStream_t stream) {
    constexpr int E = 16, H = 4096, L = 768, NBK = 24, U = 12, MS = 160;
    std::vector<uint8_t> hw(size_t(E) * H * (L / 2));
    std::vector<uint8_t> hs(size_t(E) * H * NBK);
    std::vector<uint64_t> hs2(size_t(E) * H, 0);
    uint32_t rng = 0x61A7BEEFu;
    auto nx = [&]() { rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5; return rng; };
    for (auto& b : hw) b = static_cast<uint8_t>(nx() & 0x77u);
    for (int r = 0; r < E * H; ++r) {
        uint8_t base = static_cast<uint8_t>(118u + (nx() % 6u));
        uint64_t pk = base;
        for (int k = 0; k < NBK; ++k) {
            uint8_t d = static_cast<uint8_t>(nx() & 3u);
            hs[size_t(r) * NBK + k] = static_cast<uint8_t>(base + d);
            pk |= static_cast<uint64_t>(d) << (8 + 2 * k);
        }
        hs2[r] = pk;
    }
    std::vector<__nv_bfloat16> hx(size_t(16) * L);
    for (auto& v : hx) v = __float2bfloat16((static_cast<float>(nx() % 200) - 100.0f) * 0.01f);
    std::vector<int32_t> hids(U), hoffs(U), hcnts(U), hgt(MS);
    int off = 0;
    for (int u = 0; u < U; ++u) {
        hids[u] = (u * 3) % E;
        int cnt = (u == 0) ? 16 : ((u % 4 == 1) ? 1 : ((u % 4 == 2) ? 3 : ((u % 4 == 3) ? 5 : 2)));
        hoffs[u] = off; hcnts[u] = cnt;
        for (int m = 0; m < cnt; ++m) hgt[off + m] = (u + m) % 16;
        off += cnt;
    }
    uint8_t *dw, *ds, *dm0, *dm1; uint64_t* ds2; __nv_bfloat16 *dx, *do0, *do1;
    int32_t *dnu, *di, *dof, *dc, *dg;
    NC_CUDA_CHECK(cudaMalloc(&dw, hw.size())); NC_CUDA_CHECK(cudaMemcpy(dw, hw.data(), hw.size(), cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMalloc(&ds, hs.size())); NC_CUDA_CHECK(cudaMemcpy(ds, hs.data(), hs.size(), cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMalloc(&ds2, hs2.size() * 8)); NC_CUDA_CHECK(cudaMemcpy(ds2, hs2.data(), hs2.size() * 8, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMalloc(&dx, hx.size() * 2)); NC_CUDA_CHECK(cudaMemcpy(dx, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMalloc(&do0, size_t(off) * H * 2)); NC_CUDA_CHECK(cudaMalloc(&do1, size_t(off) * H * 2));
    NC_CUDA_CHECK(cudaMalloc(&dm0, size_t(off) * (H / 8))); NC_CUDA_CHECK(cudaMalloc(&dm1, size_t(off) * (H / 8)));
    NC_CUDA_CHECK(cudaMalloc(&dnu, 4)); NC_CUDA_CHECK(cudaMemcpy(dnu, &U, 4, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMalloc(&di, U * 4)); NC_CUDA_CHECK(cudaMemcpy(di, hids.data(), U * 4, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMalloc(&dof, U * 4)); NC_CUDA_CHECK(cudaMemcpy(dof, hoffs.data(), U * 4, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMalloc(&dc, U * 4)); NC_CUDA_CHECK(cudaMemcpy(dc, hcnts.data(), U * 4, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMalloc(&dg, off * 4)); NC_CUDA_CHECK(cudaMemcpy(dg, hgt.data(), off * 4, cudaMemcpyHostToDevice));

    moe_w1_n768_k<4, false, true, 4096, true, true, true, true><<<dim3(512, 16), 256, 0, stream>>>(
        dx, dnu, di, dof, dc, dg, dw, ds, do0, 16.0f, 1.0f / 16.0f, dm0, ds2);
    NC_CUDA_CHECK(cudaStreamSynchronize(stream));
    std::vector<uint16_t> r0(size_t(off) * H), r1(size_t(off) * H);
    std::vector<uint8_t> m0(size_t(off) * (H / 8)), m1(size_t(off) * (H / 8));
    NC_CUDA_CHECK(cudaMemcpy(r0.data(), do0, r0.size() * 2, cudaMemcpyDeviceToHost));
    NC_CUDA_CHECK(cudaMemcpy(m0.data(), dm0, m0.size(), cudaMemcpyDeviceToHost));

    int diffs = 0;
    for (int gy : {4, 8, 16, 24, 32}) {
        NC_CUDA_CHECK(cudaMemsetAsync(do1, 0, r1.size() * 2, stream));
        NC_CUDA_CHECK(cudaMemsetAsync(dm1, 0, m1.size(), stream));
        moe_w1_n768_2np_k<2, 4, true, true><<<dim3(256, gy), 256, 0, stream>>>(
            dx, dnu, di, dof, dc, dg, dw, do1, 16.0f, 1.0f / 16.0f, dm1, ds2);
        NC_CUDA_CHECK(cudaStreamSynchronize(stream));
        NC_CUDA_CHECK(cudaMemcpy(r1.data(), do1, r1.size() * 2, cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(m1.data(), dm1, m1.size(), cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < r0.size(); ++i) if (r0[i] != r1[i]) ++diffs;
        for (size_t i = 0; i < m0.size(); ++i) if (m0[i] != m1[i]) ++diffs;
    }
    cudaFree(dw); cudaFree(ds); cudaFree(ds2); cudaFree(dx);
    cudaFree(do0); cudaFree(do1); cudaFree(dm0); cudaFree(dm1);
    cudaFree(dnu); cudaFree(di); cudaFree(dof); cudaFree(dc); cudaFree(dg);
    return diffs;
}

int launch_test_r6_qmma_ind_a_parity(cudaStream_t stream) {
    constexpr int T = 192, TOP_K = 10, SLOTS = T * TOP_K, E = 8, H = 512, L = 768;
    std::vector<__nv_bfloat16> hx(size_t(T) * L);
    std::vector<int32_t> htopk(SLOTS);
    std::vector<float> hwt(SLOTS, 0.1f);
    std::vector<uint8_t> hw1(size_t(E) * H * (L / 2));
    std::vector<uint8_t> hs1(size_t(E) * H * (L / 32));
    uint32_t rng = 0x7F4A7C15u;
    auto nx = [&]() { rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5; return rng; };
    for (auto& v : hx) v = __float2bfloat16((static_cast<float>(nx() % 200) - 100.0f) * 0.01f);
    for (int t = 0; t < T; ++t) {
        for (int k = 0; k < TOP_K; ++k) htopk[t * TOP_K + k] = static_cast<int32_t>((t * 3 + k) % E);
    }
    for (auto& b : hw1) b = static_cast<uint8_t>(nx() & 0x77u);
    for (auto& b : hs1) b = static_cast<uint8_t>(118u + (nx() & 7u));

    g_cbuf.ensure(SLOTS, 1);
    __nv_bfloat16* dx = nullptr; int32_t *dtopk = nullptr, *dgidx = nullptr; float* dwt = nullptr;
    uint8_t *dw1 = nullptr, *ds1 = nullptr, *dxp = nullptr, *dxps = nullptr, *dxg = nullptr, *dxgs = nullptr;
    uint8_t *do0 = nullptr, *do1 = nullptr, *do0s = nullptr, *do1s = nullptr;
    uint32_t *dm0 = nullptr, *dm1 = nullptr;
    NC_CUDA_CHECK(cudaMalloc(&dx, hx.size() * 2)); NC_CUDA_CHECK(cudaMemcpy(dx, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMalloc(&dtopk, SLOTS * 4)); NC_CUDA_CHECK(cudaMemcpy(dtopk, htopk.data(), SLOTS * 4, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMalloc(&dgidx, SLOTS * 4));
    NC_CUDA_CHECK(cudaMalloc(&dwt, SLOTS * 4)); NC_CUDA_CHECK(cudaMemcpy(dwt, hwt.data(), SLOTS * 4, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMalloc(&dw1, hw1.size())); NC_CUDA_CHECK(cudaMemcpy(dw1, hw1.data(), hw1.size(), cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMalloc(&ds1, hs1.size())); NC_CUDA_CHECK(cudaMemcpy(ds1, hs1.data(), hs1.size(), cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMalloc(&dxp, size_t(T) * L)); NC_CUDA_CHECK(cudaMalloc(&dxps, size_t(T) * (L / 32)));
    NC_CUDA_CHECK(cudaMalloc(&dxg, size_t(SLOTS) * L)); NC_CUDA_CHECK(cudaMalloc(&dxgs, size_t(SLOTS) * (L / 32)));
    size_t ob = size_t(SLOTS) * H, osb = size_t(SLOTS) * (H / 32), mb = size_t(g_cbuf.cap_tiles) * 128 * 4;
    NC_CUDA_CHECK(cudaMalloc(&do0, ob)); NC_CUDA_CHECK(cudaMalloc(&do1, ob));
    NC_CUDA_CHECK(cudaMalloc(&do0s, osb)); NC_CUDA_CHECK(cudaMalloc(&do1s, osb));
    NC_CUDA_CHECK(cudaMalloc(&dm0, mb)); NC_CUDA_CHECK(cudaMalloc(&dm1, mb));

    int diffs = 0;
    for (int bm : {64, 96}) {
        moe_prefill_bucket_cohort_kernel_cutlass<<<1, 256, 0, stream>>>(
            dtopk, SLOTS, E, 0, bm, 0, 1,
            g_cbuf.d_cur, g_cbuf.d_counts,
            g_cbuf.d_small_ids, g_cbuf.d_small_offs, g_cbuf.d_small_cnts,
            g_cbuf.d_tiles, g_cbuf.d_cohort_start, g_cbuf.d_cohort_cnt);
        moe_prefill_scatter_kernel_cutlass<<<(SLOTS + 255) / 256, 256, 0, stream>>>(
            dtopk, dwt, SLOTS, TOP_K, E, g_cbuf.d_cur, dgidx, nullptr, g_cbuf.d_slot_to_pos);
        moe_quantize_x_mxfp8_perm_kernel_cutlass<<<T, 128, 0, stream>>>(dx, dxp, dxps, T, L);
        moe_gather_mxfp8_perm_kernel_cutlass<<<SLOTS, 128, 0, stream>>>(dxp, dxps, dgidx, dxg, dxgs, SLOTS, L);
        NC_CUDA_CHECK(cudaMemsetAsync(do0, 0, ob, stream)); NC_CUDA_CHECK(cudaMemsetAsync(do1, 0, ob, stream));
        NC_CUDA_CHECK(cudaMemsetAsync(do0s, 0, osb, stream)); NC_CUDA_CHECK(cudaMemsetAsync(do1s, 0, osb, stream));
        NC_CUDA_CHECK(cudaMemsetAsync(dm0, 0, mb, stream)); NC_CUDA_CHECK(cudaMemsetAsync(dm1, 0, mb, stream));
        int ty = E + SLOTS / bm + 1;
        if (bm == 96) {
            moe_mxfp4_qmma_tiles_kernel_cutlass<96, 128, 8, true, true, false><<<dim3(H / 128, ty), 256, 0, stream>>>(
                dxg, dxgs, nullptr, g_cbuf.d_counts + 1, g_cbuf.d_tiles, dw1, ds1, do0, do0s, H, L, 16.0f, 1.0f / 16.0f, dm0, nullptr);
            moe_mxfp4_qmma_tiles_kernel_cutlass<96, 128, 8, true, true, true><<<dim3(H / 128, ty), 256, 0, stream>>>(
                dxp, dxps, nullptr, g_cbuf.d_counts + 1, g_cbuf.d_tiles, dw1, ds1, do1, do1s, H, L, 16.0f, 1.0f / 16.0f, dm1, dgidx);
        } else {
            moe_mxfp4_qmma_tiles_kernel_cutlass<64, 128, 8, true, true, false><<<dim3(H / 128, ty), 256, 0, stream>>>(
                dxg, dxgs, nullptr, g_cbuf.d_counts + 1, g_cbuf.d_tiles, dw1, ds1, do0, do0s, H, L, 16.0f, 1.0f / 16.0f, dm0, nullptr);
            moe_mxfp4_qmma_tiles_kernel_cutlass<64, 128, 8, true, true, true><<<dim3(H / 128, ty), 256, 0, stream>>>(
                dxp, dxps, nullptr, g_cbuf.d_counts + 1, g_cbuf.d_tiles, dw1, ds1, do1, do1s, H, L, 16.0f, 1.0f / 16.0f, dm1, dgidx);
        }
        NC_CUDA_CHECK(cudaStreamSynchronize(stream));
        std::vector<uint8_t> h0(ob), h1(ob), hs0(osb), hs1(osb);
        std::vector<uint32_t> hm0(mb / 4), hm1(mb / 4);
        NC_CUDA_CHECK(cudaMemcpy(h0.data(), do0, ob, cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(h1.data(), do1, ob, cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(hs0.data(), do0s, osb, cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(hs1.data(), do1s, osb, cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(hm0.data(), dm0, mb, cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(hm1.data(), dm1, mb, cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < ob; ++i) if (h0[i] != h1[i]) ++diffs;
        for (size_t i = 0; i < osb; ++i) if (hs0[i] != hs1[i]) ++diffs;
        for (size_t i = 0; i < hm0.size(); ++i) if (hm0[i] != hm1[i]) ++diffs;
    }
    cudaFree(dx); cudaFree(dtopk); cudaFree(dgidx); cudaFree(dwt); cudaFree(dw1); cudaFree(ds1);
    cudaFree(dxp); cudaFree(dxps); cudaFree(dxg); cudaFree(dxgs);
    cudaFree(do0); cudaFree(do1); cudaFree(do0s); cudaFree(do1s); cudaFree(dm0); cudaFree(dm1);
    return diffs;
}

int launch_test_r4_w1_pair_pref_parity(cudaStream_t stream) {
    constexpr int E = 16, H = 4096, L = 768, NBK = 24, U = 12;
    std::vector<uint8_t> hw(size_t(E) * H * (L / 2));
    std::vector<uint8_t> hs(size_t(E) * H * NBK);
    std::vector<uint64_t> hs2(size_t(E) * H, 0);
    uint32_t rng = 0x51A7BEEFu;
    auto nx = [&]() { rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5; return rng; };
    for (auto& b : hw) b = static_cast<uint8_t>(nx() & 0x77u);
    for (int r = 0; r < E * H; ++r) {
        uint8_t base = static_cast<uint8_t>(118u + (nx() % 6u));
        uint64_t pk = base;
        for (int k = 0; k < NBK; ++k) {
            uint8_t d = static_cast<uint8_t>(nx() & 3u);
            hs[size_t(r) * NBK + k] = static_cast<uint8_t>(base + d);
            pk |= static_cast<uint64_t>(d) << (8 + 2 * k);
        }
        hs2[r] = pk;
    }
    int32_t h_ids[U], h_offs[U], h_cnts[U];
    std::vector<int32_t> h_gtok;
    int off = 0;
    for (int u = 0; u < U; ++u) {
        h_ids[u] = u; h_offs[u] = off; h_cnts[u] = 1 + (u % 6);
        for (int m = 0; m < h_cnts[u]; ++m) h_gtok.push_back((u * 3 + m) % 12);
        off += h_cnts[u];
    }
    std::vector<__nv_bfloat16> hx(12 * L);
    for (auto& v : hx) v = __float2bfloat16((static_cast<float>(nx() % 200) - 100.0f) * 0.01f);
    uint8_t *dw, *ds, *dm_ref, *dm_got; uint64_t* ds2;
    __nv_bfloat16 *dx, *do_ref, *do_got;
    int32_t *dnu, *di, *dof, *dc, *dg;
    NC_CUDA_CHECK(cudaMalloc(&dw, hw.size())); NC_CUDA_CHECK(cudaMalloc(&ds, hs.size()));
    NC_CUDA_CHECK(cudaMalloc(&ds2, hs2.size() * 8));
    NC_CUDA_CHECK(cudaMalloc(&dx, hx.size() * 2));
    NC_CUDA_CHECK(cudaMalloc(&do_ref, size_t(off) * H * 2));
    NC_CUDA_CHECK(cudaMalloc(&do_got, size_t(off) * H * 2));
    NC_CUDA_CHECK(cudaMalloc(&dm_ref, size_t(off) * (H / 8)));
    NC_CUDA_CHECK(cudaMalloc(&dm_got, size_t(off) * (H / 8)));
    NC_CUDA_CHECK(cudaMalloc(&dnu, 4)); NC_CUDA_CHECK(cudaMalloc(&di, U * 4));
    NC_CUDA_CHECK(cudaMalloc(&dof, U * 4)); NC_CUDA_CHECK(cudaMalloc(&dc, U * 4));
    NC_CUDA_CHECK(cudaMalloc(&dg, h_gtok.size() * 4));
    NC_CUDA_CHECK(cudaMemcpy(dw, hw.data(), hw.size(), cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(ds, hs.data(), hs.size(), cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(ds2, hs2.data(), hs2.size() * 8, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(dx, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
    int nu = U;
    NC_CUDA_CHECK(cudaMemcpy(dnu, &nu, 4, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(di, h_ids, U * 4, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(dof, h_offs, U * 4, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(dc, h_cnts, U * 4, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(dg, h_gtok.data(), h_gtok.size() * 4, cudaMemcpyHostToDevice));
    moe_w1_n768_k<4, false, true, 4096, true, true, false, false><<<dim3(512, 16), 256, 0, stream>>>(
        dx, dnu, di, dof, dc, dg, dw, ds, do_ref, 16.0f, 1.0f / 16.0f, dm_ref, ds2);
    NC_CUDA_CHECK(cudaStreamSynchronize(stream));
    std::vector<uint16_t> ho_ref(size_t(off) * H), ho_got(size_t(off) * H);
    std::vector<uint8_t> hm_ref(size_t(off) * (H / 8)), hm_got(size_t(off) * (H / 8));
    NC_CUDA_CHECK(cudaMemcpy(ho_ref.data(), do_ref, ho_ref.size() * 2, cudaMemcpyDeviceToHost));
    NC_CUDA_CHECK(cudaMemcpy(hm_ref.data(), dm_ref, hm_ref.size(), cudaMemcpyDeviceToHost));
    int diffs = 0;
    for (int gy : {4, 8, 12, 16, 24}) {
        for (int mode = 1; mode <= 3; ++mode) {
            NC_CUDA_CHECK(cudaMemsetAsync(do_got, 0, ho_got.size() * 2, stream));
            NC_CUDA_CHECK(cudaMemsetAsync(dm_got, 0, hm_got.size(), stream));
            if (mode == 1)      moe_w1_n768_k<4, false, true, 4096, true, true, true,  true ><<<dim3(512, gy), 256, 0, stream>>>(dx, dnu, di, dof, dc, dg, dw, ds, do_got, 16.0f, 1.0f / 16.0f, dm_got, ds2);
            else if (mode == 2) moe_w1_n768_k<4, false, true, 4096, true, true, true,  false><<<dim3(512, gy), 256, 0, stream>>>(dx, dnu, di, dof, dc, dg, dw, ds, do_got, 16.0f, 1.0f / 16.0f, dm_got, ds2);
            else                moe_w1_n768_k<4, false, true, 4096, true, true, false, true ><<<dim3(512, gy), 256, 0, stream>>>(dx, dnu, di, dof, dc, dg, dw, ds, do_got, 16.0f, 1.0f / 16.0f, dm_got, ds2);
            NC_CUDA_CHECK(cudaStreamSynchronize(stream));
            NC_CUDA_CHECK(cudaMemcpy(ho_got.data(), do_got, ho_got.size() * 2, cudaMemcpyDeviceToHost));
            NC_CUDA_CHECK(cudaMemcpy(hm_got.data(), dm_got, hm_got.size(), cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < ho_ref.size(); ++i) if (ho_ref[i] != ho_got[i]) ++diffs;
            for (size_t i = 0; i < hm_ref.size(); ++i) if (hm_ref[i] != hm_got[i]) ++diffs;
        }
    }
    cudaFree(dw); cudaFree(ds); cudaFree(ds2); cudaFree(dx);
    cudaFree(do_ref); cudaFree(do_got); cudaFree(dm_ref); cudaFree(dm_got);
    cudaFree(dnu); cudaFree(di); cudaFree(dof); cudaFree(dc); cudaFree(dg);
    return diffs;
}

int launch_test_r3_w2_sc4_parity(cudaStream_t stream) {
    constexpr int E = 8, H = 4096, L = 768, NBK = H / 32, NS = L / 256, SK = 8;
    std::vector<W2StripeK32> hw(static_cast<size_t>(E) * NBK * NS);
    std::vector<uint8_t> hpk(static_cast<size_t>(E) * NS * NBK * 128);
    std::vector<uint32_t> hmt(static_cast<size_t>(E) * NS * NBK);
    uint32_t rng = 0x98765431u;
    auto nx = [&]() { rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5; return rng; };
    for (int e = 0; e < E; ++e) {
        for (int ns = 0; ns < NS; ++ns) {
            for (int kb = 0; kb < NBK; ++kb) {
                auto& b = hw[(e * NBK + kb) * NS + ns];
                for (int k = 0; k < 32; ++k) for (int p = 0; p < 128; ++p) b.code[k][p] = static_cast<uint8_t>(nx() & 0xFFu);
                int base = (e == 7 && kb == 0) ? 235 : (95 + (nx() % 130)); // exercises high bases up to 250!
                int span = (kb % 5 == 0) ? 15 : (nx() % 16);
                for (int n = 0; n < 256; ++n) b.scale[n] = static_cast<uint8_t>(base + (nx() % (span + 1)));
                size_t idx = (static_cast<size_t>(e) * NS + ns) * NBK + kb;
                hmt[idx] = static_cast<uint32_t>(base);
                for (int t = 0; t < 128; ++t) {
                    int nlo = ((t >> 3) << 4) | (t & 7), nhi = nlo + 8;
                    hpk[idx * 128 + t] = static_cast<uint8_t>((b.scale[nlo] - base) | ((b.scale[nhi] - base) << 4));
                }
            }
        }
    }
    std::vector<__nv_bfloat16> hi(static_cast<size_t>(E) * H);
    for (auto& v : hi) v = __float2bfloat16(static_cast<float>(static_cast<int>(nx() % 2001u) - 1000) / 333.0f);
    std::vector<uint32_t> hm(static_cast<size_t>(E) * NBK, 0u);
    for (auto& m : hm) { uint32_t v = 0u; for (int b = 0; b < 32; ++b) if ((nx() % 100u) < 25u) v |= (1u << b); m = v; }
    int32_t hnu = E, hids[E], hoffs[E], hcnts[E], htok[E]; float hwt[E];
    for (int i = 0; i < E; ++i) { hids[i] = i; hoffs[i] = i; hcnts[i] = 1; htok[i] = i; hwt[i] = 0.3f; }
    W2StripeK32* dw; uint8_t* dpk; uint32_t* dmt; __nv_bfloat16* di; uint32_t* dm;
    int32_t *dnu, *dids, *doffs, *dcnts, *dtok; float *dwt, *dref, *dgot;
    size_t out_n = static_cast<size_t>(E) * SK * L;
    NC_CUDA_CHECK(cudaMalloc(&dw, hw.size() * sizeof(W2StripeK32)));
    NC_CUDA_CHECK(cudaMalloc(&dpk, hpk.size()));
    NC_CUDA_CHECK(cudaMalloc(&dmt, hmt.size() * 4));
    NC_CUDA_CHECK(cudaMalloc(&di, hi.size() * 2));
    NC_CUDA_CHECK(cudaMalloc(&dm, hm.size() * 4));
    NC_CUDA_CHECK(cudaMalloc(&dnu, 4)); NC_CUDA_CHECK(cudaMalloc(&dids, sizeof(hids)));
    NC_CUDA_CHECK(cudaMalloc(&doffs, sizeof(hoffs))); NC_CUDA_CHECK(cudaMalloc(&dcnts, sizeof(hcnts)));
    NC_CUDA_CHECK(cudaMalloc(&dtok, sizeof(htok))); NC_CUDA_CHECK(cudaMalloc(&dwt, sizeof(hwt)));
    NC_CUDA_CHECK(cudaMalloc(&dref, out_n * 4)); NC_CUDA_CHECK(cudaMalloc(&dgot, out_n * 4));
    NC_CUDA_CHECK(cudaMemcpyAsync(dw, hw.data(), hw.size() * sizeof(W2StripeK32), cudaMemcpyHostToDevice, stream));
    NC_CUDA_CHECK(cudaMemcpyAsync(dpk, hpk.data(), hpk.size(), cudaMemcpyHostToDevice, stream));
    NC_CUDA_CHECK(cudaMemcpyAsync(dmt, hmt.data(), hmt.size() * 4, cudaMemcpyHostToDevice, stream));
    NC_CUDA_CHECK(cudaMemcpyAsync(di, hi.data(), hi.size() * 2, cudaMemcpyHostToDevice, stream));
    NC_CUDA_CHECK(cudaMemcpyAsync(dm, hm.data(), hm.size() * 4, cudaMemcpyHostToDevice, stream));
    NC_CUDA_CHECK(cudaMemcpyAsync(dnu, &hnu, 4, cudaMemcpyHostToDevice, stream));
    NC_CUDA_CHECK(cudaMemcpyAsync(dids, hids, sizeof(hids), cudaMemcpyHostToDevice, stream));
    NC_CUDA_CHECK(cudaMemcpyAsync(doffs, hoffs, sizeof(hoffs), cudaMemcpyHostToDevice, stream));
    NC_CUDA_CHECK(cudaMemcpyAsync(dcnts, hcnts, sizeof(hcnts), cudaMemcpyHostToDevice, stream));
    NC_CUDA_CHECK(cudaMemcpyAsync(dtok, htok, sizeof(htok), cudaMemcpyHostToDevice, stream));
    NC_CUDA_CHECK(cudaMemcpyAsync(dwt, hwt, sizeof(hwt), cudaMemcpyHostToDevice, stream));
    NC_CUDA_CHECK(cudaMemsetAsync(dref, 0, out_n * 4, stream));
    NC_CUDA_CHECK(cudaMemsetAsync(dgot, 0, out_n * 4, stream));
    moe_w2_kmajor_sparse_dedup_lean128_k<4, 16, 16, 9, true, false><<<dim3(NS * SK, E), 128, 0, stream>>>(
        di, dm, dnu, dids, doffs, dcnts, dtok, dwt, dw, dref, H, L, SK, nullptr, nullptr, nullptr);
    moe_w2_kmajor_sparse_dedup_lean128_k<4, 16, 16, 9, true, true><<<dim3(NS * SK, E), 128, 0, stream>>>(
        di, dm, dnu, dids, doffs, dcnts, dtok, dwt, dw, dgot, H, L, SK, nullptr, dpk, dmt);
    NC_CUDA_CHECK(cudaStreamSynchronize(stream));
    std::vector<uint32_t> hr(out_n), hg(out_n);
    NC_CUDA_CHECK(cudaMemcpy(hr.data(), dref, out_n * 4, cudaMemcpyDeviceToHost));
    NC_CUDA_CHECK(cudaMemcpy(hg.data(), dgot, out_n * 4, cudaMemcpyDeviceToHost));
    int diffs = 0;
    for (size_t i = 0; i < out_n; ++i) if (hr[i] != hg[i]) ++diffs;
    cudaFree(dw); cudaFree(dpk); cudaFree(dmt); cudaFree(di); cudaFree(dm);
    cudaFree(dnu); cudaFree(dids); cudaFree(doffs); cudaFree(dcnts); cudaFree(dtok);
    cudaFree(dwt); cudaFree(dref); cudaFree(dgot);
    return diffs;
}

int launch_test_r3_w1_sc2_parity(cudaStream_t stream) {
    constexpr int E = 40, T = 16, H = 4096, L = 768, NBK = 24;
    // Build cnts mixing 1..7 to stress M_CHUNK=4 loop AND BOUNDED grid-stride reuse of s_x/s_nz!
    std::vector<int32_t> hids(E), hoffs(E), hcnts(E), htok;
    int off = 0;
    for (int i = 0; i < E; ++i) {
        hids[i] = i; hoffs[i] = off;
        int c = (i % 7 == 0) ? 6 : ((i % 5 == 0) ? 4 : ((i % 3 == 0) ? 2 : 1));
        hcnts[i] = c;
        for (int m = 0; m < c; ++m) htok.push_back((off + m) % T);
        off += c;
    }
    int tot = off;
    std::vector<uint8_t> hw(size_t(E) * H * (L / 2));
    std::vector<uint8_t> hs(size_t(E) * H * NBK);
    std::vector<uint64_t> hs2(size_t(E) * H);
    uint32_t rng = 0x2468ACE1u;
    auto nx = [&]() { rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5; return rng; };
    for (size_t i = 0; i < hw.size(); i += 4) { uint32_t v = nx(); std::memcpy(&hw[i], &v, 4); }
    for (size_t r = 0; r < size_t(E) * H; ++r) {
        uint8_t base = static_cast<uint8_t>(61 + (nx() % 64u));
        uint64_t pk = base;
        for (int k = 0; k < NBK; ++k) {
            uint8_t d = static_cast<uint8_t>(nx() & 3u);
            hs[r * NBK + k] = base + d;
            pk |= (static_cast<uint64_t>(d) << (8 + 2 * k));
        }
        hs2[r] = pk;
    }
    std::vector<__nv_bfloat16> hx(size_t(T) * L);
    for (auto& v : hx) v = __float2bfloat16(static_cast<float>(static_cast<int>(nx() % 2001u) - 1000) / 400.0f);
    uint8_t *dw, *ds, *dm0, *dm1; uint64_t* ds2; __nv_bfloat16 *dx, *do0, *do1;
    int32_t *dnu, *dids, *doffs, *dcnts, *dtok;
    int32_t hnu = E;
    NC_CUDA_CHECK(cudaMalloc(&dw, hw.size())); NC_CUDA_CHECK(cudaMemcpy(dw, hw.data(), hw.size(), cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMalloc(&ds, hs.size())); NC_CUDA_CHECK(cudaMemcpy(ds, hs.data(), hs.size(), cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMalloc(&ds2, hs2.size() * 8)); NC_CUDA_CHECK(cudaMemcpy(ds2, hs2.data(), hs2.size() * 8, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMalloc(&dx, hx.size() * 2)); NC_CUDA_CHECK(cudaMemcpy(dx, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMalloc(&dnu, 4)); NC_CUDA_CHECK(cudaMemcpy(dnu, &hnu, 4, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMalloc(&dids, hids.size() * 4)); NC_CUDA_CHECK(cudaMemcpy(dids, hids.data(), hids.size() * 4, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMalloc(&doffs, hoffs.size() * 4)); NC_CUDA_CHECK(cudaMemcpy(doffs, hoffs.data(), hoffs.size() * 4, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMalloc(&dcnts, hcnts.size() * 4)); NC_CUDA_CHECK(cudaMemcpy(dcnts, hcnts.data(), hcnts.size() * 4, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMalloc(&dtok, htok.size() * 4)); NC_CUDA_CHECK(cudaMemcpy(dtok, htok.data(), htok.size() * 4, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMalloc(&do0, size_t(tot) * H * 2)); NC_CUDA_CHECK(cudaMalloc(&do1, size_t(tot) * H * 2));
    NC_CUDA_CHECK(cudaMalloc(&dm0, size_t(tot) * (H >> 3))); NC_CUDA_CHECK(cudaMalloc(&dm1, size_t(tot) * (H >> 3)));
    moe_w1_n768_k<4, false, true, 4096, false, false><<<dim3(512, E), 256, 0, stream>>>(
        dx, dnu, dids, doffs, dcnts, dtok, dw, ds, do0, 16.0f, 1.0f / 16.0f, dm0, nullptr);
    int diffs = 0;
    std::vector<uint16_t> h0(size_t(tot) * H), h1(size_t(tot) * H);
    std::vector<uint8_t> m0(size_t(tot) * (H >> 3)), m1(size_t(tot) * (H >> 3));
    NC_CUDA_CHECK(cudaMemcpyAsync(h0.data(), do0, h0.size() * 2, cudaMemcpyDeviceToHost, stream));
    NC_CUDA_CHECK(cudaMemcpyAsync(m0.data(), dm0, m0.size(), cudaMemcpyDeviceToHost, stream));
    NC_CUDA_CHECK(cudaStreamSynchronize(stream));
    for (int gy : {8, 16, 24, E}) {
        NC_CUDA_CHECK(cudaMemsetAsync(do1, 0, size_t(tot) * H * 2, stream));
        NC_CUDA_CHECK(cudaMemsetAsync(dm1, 0, size_t(tot) * (H >> 3), stream));
        if (gy == E) {
            moe_w1_n768_k<4, false, true, 4096, true, false><<<dim3(512, gy), 256, 0, stream>>>(
                dx, dnu, dids, doffs, dcnts, dtok, dw, ds, do1, 16.0f, 1.0f / 16.0f, dm1, ds2);
        } else {
            moe_w1_n768_k<4, false, true, 4096, true, true><<<dim3(512, gy), 256, 0, stream>>>(
                dx, dnu, dids, doffs, dcnts, dtok, dw, ds, do1, 16.0f, 1.0f / 16.0f, dm1, ds2);
        }
        NC_CUDA_CHECK(cudaMemcpyAsync(h1.data(), do1, h1.size() * 2, cudaMemcpyDeviceToHost, stream));
        NC_CUDA_CHECK(cudaMemcpyAsync(m1.data(), dm1, m1.size(), cudaMemcpyDeviceToHost, stream));
        NC_CUDA_CHECK(cudaStreamSynchronize(stream));
        for (size_t i = 0; i < h0.size(); ++i) if (h0[i] != h1[i]) ++diffs;
        for (size_t i = 0; i < m0.size(); ++i) if (m0[i] != m1[i]) ++diffs;
    }
    cudaFree(dw); cudaFree(ds); cudaFree(ds2); cudaFree(dx); cudaFree(dnu); cudaFree(dids);
    cudaFree(doffs); cudaFree(dcnts); cudaFree(dtok); cudaFree(do0); cudaFree(do1); cudaFree(dm0); cudaFree(dm1);
    return diffs;
}

int launch_test_w2_lean128_parity(cudaStream_t stream) {
    constexpr int E = 8, H = 4096, L = 768, NBK = H / 32, NS = L / 256, SK = 8;
    std::vector<W2StripeK32> hw(static_cast<size_t>(E) * NBK * NS);
    uint32_t rng = 0x12345678u;
    auto nx = [&]() { rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5; return rng; };
    for (auto& b : hw) {
        for (int k = 0; k < 32; ++k) for (int p = 0; p < 128; ++p) b.code[k][p] = static_cast<uint8_t>(nx() & 0xFFu);
        for (int n = 0; n < 256; ++n) b.scale[n] = static_cast<uint8_t>(120u + (nx() % 11u));
    }
    std::vector<__nv_bfloat16> hi(static_cast<size_t>(E) * H);
    for (auto& v : hi) v = __float2bfloat16(static_cast<float>(static_cast<int>(nx() % 2001u) - 1000) / 333.0f);
    std::vector<uint32_t> hm(static_cast<size_t>(E) * NBK, 0u);
    for (auto& m : hm) {
        uint32_t v = 0u;
        for (int b = 0; b < 32; ++b) if ((nx() % 100u) < 25u) v |= (1u << b);
        m = v;
    }
    int32_t hnu = E, hids[E], hoffs[E], hcnts[E], htok[E];
    float hwt[E];
    for (int i = 0; i < E; ++i) { hids[i] = i; hoffs[i] = i; hcnts[i] = 1; htok[i] = i; hwt[i] = 0.3f; }
    W2StripeK32* dw = nullptr; __nv_bfloat16* di = nullptr; uint32_t* dm = nullptr;
    int32_t *dnu = nullptr, *dids = nullptr, *doffs = nullptr, *dcnts = nullptr, *dtok = nullptr;
    float *dwt = nullptr, *dref = nullptr, *dgot = nullptr;
    size_t out_n = static_cast<size_t>(E) * SK * L;
    NC_CUDA_CHECK(cudaMalloc(&dw, hw.size() * sizeof(W2StripeK32)));
    NC_CUDA_CHECK(cudaMalloc(&di, hi.size() * sizeof(__nv_bfloat16)));
    NC_CUDA_CHECK(cudaMalloc(&dm, hm.size() * sizeof(uint32_t)));
    NC_CUDA_CHECK(cudaMalloc(&dnu, sizeof(int32_t)));
    NC_CUDA_CHECK(cudaMalloc(&dids, sizeof(hids)));
    NC_CUDA_CHECK(cudaMalloc(&doffs, sizeof(hoffs)));
    NC_CUDA_CHECK(cudaMalloc(&dcnts, sizeof(hcnts)));
    NC_CUDA_CHECK(cudaMalloc(&dtok, sizeof(htok)));
    NC_CUDA_CHECK(cudaMalloc(&dwt, sizeof(hwt)));
    NC_CUDA_CHECK(cudaMalloc(&dref, out_n * sizeof(float)));
    NC_CUDA_CHECK(cudaMalloc(&dgot, out_n * sizeof(float)));
    NC_CUDA_CHECK(cudaMemcpyAsync(dw, hw.data(), hw.size() * sizeof(W2StripeK32), cudaMemcpyHostToDevice, stream));
    NC_CUDA_CHECK(cudaMemcpyAsync(di, hi.data(), hi.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
    NC_CUDA_CHECK(cudaMemcpyAsync(dm, hm.data(), hm.size() * sizeof(uint32_t), cudaMemcpyHostToDevice, stream));
    NC_CUDA_CHECK(cudaMemcpyAsync(dnu, &hnu, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    NC_CUDA_CHECK(cudaMemcpyAsync(dids, hids, sizeof(hids), cudaMemcpyHostToDevice, stream));
    NC_CUDA_CHECK(cudaMemcpyAsync(doffs, hoffs, sizeof(hoffs), cudaMemcpyHostToDevice, stream));
    NC_CUDA_CHECK(cudaMemcpyAsync(dcnts, hcnts, sizeof(hcnts), cudaMemcpyHostToDevice, stream));
    NC_CUDA_CHECK(cudaMemcpyAsync(dtok, htok, sizeof(htok), cudaMemcpyHostToDevice, stream));
    NC_CUDA_CHECK(cudaMemcpyAsync(dwt, hwt, sizeof(hwt), cudaMemcpyHostToDevice, stream));
    NC_CUDA_CHECK(cudaMemsetAsync(dref, 0, out_n * sizeof(float), stream));
    NC_CUDA_CHECK(cudaMemsetAsync(dgot, 0, out_n * sizeof(float), stream));
    moe_w2_kmajor_ref_split_k<<<dim3(NS * SK, E), 256, 0, stream>>>(
        di, dm, dnu, dids, doffs, dcnts, dw, dref, H, L, SK);
    moe_w2_kmajor_sparse_dedup_lean128_k<4, 16, 16, 9, true><<<dim3(NS * SK, E), 128, 0, stream>>>(
        di, dm, dnu, dids, doffs, dcnts, dtok, dwt, dw, dgot, H, L, SK, nullptr);
    NC_CUDA_CHECK(cudaStreamSynchronize(stream));
    std::vector<uint32_t> hr(out_n), hg(out_n);
    NC_CUDA_CHECK(cudaMemcpy(hr.data(), dref, out_n * sizeof(float), cudaMemcpyDeviceToHost));
    NC_CUDA_CHECK(cudaMemcpy(hg.data(), dgot, out_n * sizeof(float), cudaMemcpyDeviceToHost));
    int diffs = 0;
    for (size_t i = 0; i < out_n; ++i) if (hr[i] != hg[i]) ++diffs;
    cudaFree(dw); cudaFree(di); cudaFree(dm); cudaFree(dnu); cudaFree(dids);
    cudaFree(doffs); cudaFree(dcnts); cudaFree(dtok); cudaFree(dwt); cudaFree(dref); cudaFree(dgot);
    return diffs;
}

void set_moe_prefill_qmma_default(bool enable) {
    g_moe_qmma_default = enable;
}

void set_moe_prefill_track_a_cohort_default(int rows) {
    g_moe_track_a_cohort_rows = rows;
}

void set_moe_prefill_allow_persist_l2(bool allow) {
    g_moe_allow_persist_l2 = allow;
}

void launch_sigmoid_bias_topk(
    const float* logits,
    const float* router_bias,
    int32_t* topk_ids,
    float* topk_weights,
    int T, int num_experts, int top_k, float routed_scale,
    cudaStream_t stream,
    bool bias_in_logit_space)
{
    if (T == 0) return;
    if (T < 0) {
        throw std::invalid_argument("launch_sigmoid_bias_topk: negative T");
    }
    if (top_k != MOE_SUPPORTED_TOP_K || num_experts < top_k || num_experts > 512) {
        throw std::invalid_argument("launch_sigmoid_bias_topk: require top_k==10 and 10<=num_experts<=512");
    }
    if (!logits || !router_bias || !topk_ids || !topk_weights) {
        throw std::invalid_argument("launch_sigmoid_bias_topk: null required buffer");
    }
    sigmoid_bias_topk_kernel_cutlass<<<T, 128, 0, stream>>>(
        logits, router_bias, topk_ids, topk_weights, T, num_experts, top_k, routed_scale, bias_in_logit_space);
}

void launch_moe_mxfp4_latent(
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
    __nv_bfloat16* w_dequant_scratch,
    size_t w_dequant_bytes,
    __nv_bfloat16* x_grouped_scratch,
    __nv_bfloat16* o_grouped_scratch,
    int32_t* gather_idx_scratch,
    float* gather_wt_scratch,
    bool skip_f32_to_bf16,
    bool* out_deferred_og10,
    const MoeDeterministicWorkspace* det_ws)
{
    if (out_deferred_og10 != nullptr) *out_deferred_og10 = false;
    if (T == 0) return;
    if (T < 0) {
        throw std::invalid_argument("launch_moe_mxfp4_latent: negative T");
    }
    if (experts.is_fitq2) {
        launch_moe_fitq2_latent(
            x_latent, topk_ids, topk_weights, experts,
            inter_scratch, out_accum_f32, out_latent,
            T, clamp_scale, stream,
            x_grouped_scratch, o_grouped_scratch,
            gather_idx_scratch, gather_wt_scratch,
            skip_f32_to_bf16, out_deferred_og10);
        return;
    }
    constexpr int TOP_K = MOE_SUPPORTED_TOP_K;
    if (experts.num_experts < TOP_K || experts.num_experts > 512 ||
        experts.latent_dim <= 0 || (experts.latent_dim % 32) != 0 ||
        experts.hidden_dim <= 0 || (experts.hidden_dim % 32) != 0) {
        throw std::invalid_argument("launch_moe_mxfp4_latent: unsupported MoE shape (require 10<=E<=512, L>0%32==0, H>0%32==0)");
    }
    if (!x_latent || !topk_ids || !topk_weights || !inter_scratch ||
        !experts.w1_data || !experts.w1_scale) {
        throw std::invalid_argument("launch_moe_mxfp4_latent: null required input/W1 buffer");
    }
    const bool det = (det_ws != nullptr);
    const bool is_grouped_prefill = (T > 32 && x_grouped_scratch && o_grouped_scratch &&
                                     gather_idx_scratch && gather_wt_scratch);
    const bool supports_skip_bf16 = det && !is_grouped_prefill;
    if (skip_f32_to_bf16) {
        if (!supports_skip_bf16) {
            throw std::invalid_argument("launch_moe_mxfp4_latent: skip_f32_to_bf16 is not supported on this MoE path");
        }
        if (!out_accum_f32) {
            throw std::invalid_argument("launch_moe_mxfp4_latent: skip_f32_to_bf16 requires non-null out_accum_f32");
        }
    } else if (!out_latent) {
        throw std::invalid_argument("launch_moe_mxfp4_latent: null out_latent when skip_f32_to_bf16 is false");
    }

    GpuSmallDedupBuf*    det_dedup = nullptr;
    GpuPrefillCohortBuf* det_cbuf  = nullptr;
    GpuPrefillBucketBuf* det_pbuf  = nullptr;
    if (det) {
        if (!det_ws->enabled) {
            throw std::invalid_argument("launch_moe_mxfp4_latent: non-null MoeDeterministicWorkspace has enabled=false");
        }
        if (experts.latent_dim != 768 && experts.latent_dim != 1536) {
            throw std::invalid_argument("launch_moe_mxfp4_latent: deterministic mode requires latent_dim in {768, 1536}");
        }
        if (T > det_ws->max_tokens) {
            throw std::runtime_error("launch_moe_mxfp4_latent: T exceeds deterministic workspace max_tokens (no dynamic resize)");
        }
        if ((reinterpret_cast<uintptr_t>(x_latent) & 15u) != 0u ||
            (reinterpret_cast<uintptr_t>(inter_scratch) & 15u) != 0u ||
            (out_accum_f32 != nullptr && (reinterpret_cast<uintptr_t>(out_accum_f32) & 15u) != 0u) ||
            (!skip_f32_to_bf16 && (reinterpret_cast<uintptr_t>(out_latent) & 15u) != 0u)) {
            throw std::invalid_argument("launch_moe_mxfp4_latent: 16-byte alignment required for vectorized buffers");
        }
        det_dedup = static_cast<GpuSmallDedupBuf*>(det_ws->dedup_buf);
        det_cbuf  = static_cast<GpuPrefillCohortBuf*>(det_ws->prefill_cbuf);
        det_pbuf  = static_cast<GpuPrefillBucketBuf*>(det_ws->prefill_pbuf);
        if (!det_ws->d_det_split_f32 || !det_ws->d_slot_to_pos || !det_dedup || !det_dedup->d_num_uniq ||
            !det_cbuf || !det_pbuf) {
            throw std::runtime_error("launch_moe_mxfp4_latent: deterministic workspace not allocated");
        }
        int cur_dev = -1;
        if (cudaGetDevice(&cur_dev) != cudaSuccess || cur_dev != det_ws->device_id) {
            throw std::runtime_error("launch_moe_mxfp4_latent: deterministic workspace belongs to a different CUDA device");
        }
    } else if (!out_accum_f32 && !is_grouped_prefill) {
        throw std::invalid_argument("launch_moe_mxfp4_latent: null out_accum_f32 on non-deterministic path");
    }
    if (T > (std::numeric_limits<int>::max() / TOP_K)) {
        throw std::overflow_error("launch_moe_mxfp4_latent: T * TOP_K overflow");
    }
    int total_slots = T * TOP_K;
    auto check_det_cap = [&](int split_k) {
        size_t need = 0, p1 = 0;
        if (!checked_mul_size(static_cast<size_t>(total_slots), static_cast<size_t>(split_k), &p1) ||
            !checked_mul_size(p1, static_cast<size_t>(experts.latent_dim), &need) ||
            need > det_ws->cap_floats) {
            throw std::runtime_error(
                "launch_moe_mxfp4_latent: deterministic workspace capacity exceeded (must reserve before capture; no dynamic resize)");
        }
    };

    // Zero-Sync GPU-Only Deduplicated MoE Path (T = 2..32):
    // Eliminates ALL 28 CPU-GPU stream syncs per decode/verify step AND deduplicates
    // hot shared experts across up to R=32 concurrent verify rows (C=16 K=1 / C=32 K=0)!
    if (T >= 2 && T <= 32 && experts.num_experts <= 512) {
        GpuSmallDedupBuf& dedup = det ? *det_dedup : g_dedup;
        if (!det) dedup.ensure();

        int32_t* gtok = gather_idx_scratch ? gather_idx_scratch : dedup.d_gtok;
        float*   gwt  = gather_wt_scratch  ? gather_wt_scratch  : dedup.d_gwt;
        const bool use_kmajor = (experts.w2_kmajor != nullptr) &&
                                ((experts.latent_dim % 256) == 0) &&
                                ((experts.hidden_dim % 32) == 0) &&
                                (experts.hidden_dim <= 4096);
        uint32_t* act_mask    = use_kmajor ? dedup.d_act_mask : nullptr;
        uint8_t*  act_mask_u8 = use_kmajor ? reinterpret_cast<uint8_t*>(dedup.d_act_mask) : nullptr;

        // Round 7 Bet A: Flash TP=4 (L=1536, H=1792) switches — Nano 95B (L=768, H=4096) stays 100% untouched!
        static const int env_v7_w2_direct = []() {
            const char* e = std::getenv("NC_FLASH_V7_W2_DIRECT");
            return e ? std::atoi(e) : 1; // 0=legacy A0, 1=direct 8out SK14 cs p4 (def), 2=direct 4out SK14 cs p4
        }();
        static const bool env_v7_moe_tile4 = []() {
            const char* e = std::getenv("NC_FLASH_V7_MOE_TILE4");
            return e ? (std::atoi(e) != 0) : true; // LPT-ordered 4/8-token execution tiles (eliminates W1<16> cliff!)
        }();
        const bool is_flash_1536_1792 = (experts.latent_dim == 1536 && experts.hidden_dim == 1792);
        const bool is_nano_768_4096   = (experts.latent_dim == 768  && experts.hidden_dim == 4096);
        const bool want_nano_t4 = use_kmajor && is_nano_768_4096 && use_w2_lean128();
        const bool want_v7_t4 = is_flash_1536_1792 && (env_v7_w2_direct != 0) && (T > 4);
        const bool want_t4    = want_v7_t4 || want_nano_t4;
        const bool want_v7_t8 = is_flash_1536_1792 && env_v7_moe_tile4 && (T > 8);

        const int det_split_k_small = (use_kmajor && is_flash_1536_1792 && env_v7_w2_direct != 0) ? 14 : (use_kmajor ? 4 : 1);
        if (!use_kmajor && (!experts.w2_data || !experts.w2_scale)) {
            throw std::invalid_argument("launch_moe_mxfp4_latent: missing row-major W2 weights on small-batch fallback");
        }
        if (det) check_det_cap(det_split_k_small);

        // 1. 1-block GPU dedup + zero out_accum_f32 (~2 us parallel warp-scan, ZERO CPU syncs!)
        if (det) {
            moe_dedup_small_batch_kernel_cutlass<true><<<1, 256, 0, stream>>>(
                topk_ids, topk_weights,
                dedup.d_num_uniq, dedup.d_ids, dedup.d_offs, dedup.d_cnts,
                gtok, gwt, out_accum_f32, g_moe_small_uniq_counter,
                T, TOP_K, experts.num_experts, experts.latent_dim,
                want_v7_t4 ? dedup.d_num_t4  : nullptr,
                want_v7_t4 ? dedup.d_t4_ids  : nullptr,
                want_v7_t4 ? dedup.d_t4_offs : nullptr,
                want_v7_t4 ? dedup.d_t4_cnts : nullptr,
                want_v7_t8 ? dedup.d_num_t8  : nullptr,
                want_v7_t8 ? dedup.d_t8_ids  : nullptr,
                want_v7_t8 ? dedup.d_t8_offs : nullptr,
                want_v7_t8 ? dedup.d_t8_cnts : nullptr,
                nullptr, nullptr, det_ws->d_slot_to_pos);
        } else {
            moe_dedup_small_batch_kernel_cutlass<false><<<1, 256, 0, stream>>>(
                topk_ids, topk_weights,
                dedup.d_num_uniq, dedup.d_ids, dedup.d_offs, dedup.d_cnts,
                gtok, gwt, out_accum_f32, g_moe_small_uniq_counter,
                T, TOP_K, experts.num_experts, experts.latent_dim,
                want_t4 ? dedup.d_num_t4  : nullptr,
                want_t4 ? dedup.d_t4_ids  : nullptr,
                want_t4 ? dedup.d_t4_offs : nullptr,
                want_t4 ? dedup.d_t4_cnts : nullptr,
                want_v7_t8 ? dedup.d_num_t8  : nullptr,
                want_v7_t8 ? dedup.d_t8_ids  : nullptr,
                want_v7_t8 ? dedup.d_t8_offs : nullptr,
                want_v7_t8 ? dedup.d_t8_cnts : nullptr,
                is_nano_768_4096 ? g_moe_stats_ptr : nullptr);
        }

        // 2. Deduplicated W1 + clamped_relu2(16.0): single-launch monolithic with cnt==1 & cnt==2 fast paths!
        static const bool env_w1_flash1536 = []() {
            const char* e = std::getenv("NC_MOE_W1_FLASH1536");
            return e ? (std::atoi(e) != 0) : true;
        }();
        if (env_w1_flash1536 && experts.latent_dim == 1536 && (experts.hidden_dim & 31) == 0 &&
            (T <= 16 || want_v7_t8)) {
            dim3 grid_w1(experts.hidden_dim >> 5, total_slots);
            if (T <= 4) {
                size_t smem_w1 = static_cast<size_t>(T) * 1536 * sizeof(__nv_bfloat16);
                moe_grouped_mxfp4_w1_dedup_flash1536_kernel_cutlass<4><<<grid_w1, 256, smem_w1, stream>>>(
                    x_latent, dedup.d_num_uniq, dedup.d_ids, dedup.d_offs, dedup.d_cnts,
                    gtok, experts.w1_data, experts.w1_scale, inter_scratch,
                    experts.hidden_dim, clamp_scale, 1.0f / clamp_scale, act_mask);
            } else if (T <= 8 || want_v7_t8) {
                size_t smem_w1 = static_cast<size_t>(std::min(T, 8)) * 1536 * sizeof(__nv_bfloat16);
                moe_grouped_mxfp4_w1_dedup_flash1536_kernel_cutlass<8><<<grid_w1, 256, smem_w1, stream>>>(
                    x_latent,
                    want_v7_t8 ? dedup.d_num_t8  : dedup.d_num_uniq,
                    want_v7_t8 ? dedup.d_t8_ids  : dedup.d_ids,
                    want_v7_t8 ? dedup.d_t8_offs : dedup.d_offs,
                    want_v7_t8 ? dedup.d_t8_cnts : dedup.d_cnts,
                    gtok, experts.w1_data, experts.w1_scale, inter_scratch,
                    experts.hidden_dim, clamp_scale, 1.0f / clamp_scale, act_mask);
            } else {
                size_t smem_w1 = static_cast<size_t>(T) * 1536 * sizeof(__nv_bfloat16);
                static bool s_m16_attr = false;
                if (!det && !s_m16_attr) {
                    cudaFuncSetAttribute(moe_grouped_mxfp4_w1_dedup_flash1536_kernel_cutlass<16>,
                        cudaFuncAttributeMaxDynamicSharedMemorySize, 65536);
                    cudaFuncSetAttribute(moe_grouped_mxfp4_w1_dedup_flash1536_kernel_cutlass<16>,
                        cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                    s_m16_attr = true;
                }
                moe_grouped_mxfp4_w1_dedup_flash1536_kernel_cutlass<16><<<grid_w1, 256, smem_w1, stream>>>(
                    x_latent, dedup.d_num_uniq, dedup.d_ids, dedup.d_offs, dedup.d_cnts,
                    gtok, experts.w1_data, experts.w1_scale, inter_scratch,
                    experts.hidden_dim, clamp_scale, 1.0f / clamp_scale, act_mask);
            }
        } else if (experts.latent_dim == 768 && experts.hidden_dim == 4096 && use_w1_nano_fast()) {
            const bool sc2_on = use_w1_sc2() && (experts.w1_sc2_u64 != nullptr);
            const int  gy_cfg = get_w1_grid_y();
            const bool bounded_on = (gy_cfg > 0) && (gy_cfg < total_slots);
            const int  gy = bounded_on ? gy_cfg : total_slots;
            dim3 grid_w1(4096 >> 3, gy);
            if (act_mask_u8 != nullptr) {
                const int pp_mode = get_w1_pair_pref();
                // Round 8 (Astra #2): Decouple 2-neurons/warp specialization from bounded_on so T=1,2 (total_slots<=gy_cfg)
                // also run 2np (halves CTAs: 5,120 vs 10,240 at T=2, -0.413 ms/28L, -0.256 ms/28L at T=1, 0 bit_diffs!).
                if (sc2_on && pp_mode == 1 && get_w1_npw() == 2) {
                    if (bounded_on) {
                        moe_w1_n768_2np_k<2, 4, true, true><<<dim3(4096 >> 4, gy), 256, 0, stream>>>(
                            x_latent, g_dedup.d_num_uniq, g_dedup.d_ids, g_dedup.d_offs, g_dedup.d_cnts,
                            gtok, experts.w1_data, inter_scratch,
                            clamp_scale, 1.0f / clamp_scale, act_mask_u8, experts.w1_sc2_u64);
                    } else {
                        moe_w1_n768_2np_k<2, 4, true, false><<<dim3(4096 >> 4, total_slots), 256, 0, stream>>>(
                            x_latent, g_dedup.d_num_uniq, g_dedup.d_ids, g_dedup.d_offs, g_dedup.d_cnts,
                            gtok, experts.w1_data, inter_scratch,
                            clamp_scale, 1.0f / clamp_scale, act_mask_u8, experts.w1_sc2_u64);
                    }
                } else if (sc2_on && bounded_on) {
                    if (pp_mode == 1) {
                        moe_w1_n768_k<4, false, true, 4096, true, true, true, true><<<grid_w1, 256, 0, stream>>>(
                            x_latent, g_dedup.d_num_uniq, g_dedup.d_ids, g_dedup.d_offs, g_dedup.d_cnts,
                            gtok, experts.w1_data, experts.w1_scale, inter_scratch,
                            clamp_scale, 1.0f / clamp_scale, act_mask_u8, experts.w1_sc2_u64);
                    } else if (pp_mode == 2) {
                        moe_w1_n768_k<4, false, true, 4096, true, true, true, false><<<grid_w1, 256, 0, stream>>>(
                            x_latent, g_dedup.d_num_uniq, g_dedup.d_ids, g_dedup.d_offs, g_dedup.d_cnts,
                            gtok, experts.w1_data, experts.w1_scale, inter_scratch,
                            clamp_scale, 1.0f / clamp_scale, act_mask_u8, experts.w1_sc2_u64);
                    } else if (pp_mode == 3) {
                        moe_w1_n768_k<4, false, true, 4096, true, true, false, true><<<grid_w1, 256, 0, stream>>>(
                            x_latent, g_dedup.d_num_uniq, g_dedup.d_ids, g_dedup.d_offs, g_dedup.d_cnts,
                            gtok, experts.w1_data, experts.w1_scale, inter_scratch,
                            clamp_scale, 1.0f / clamp_scale, act_mask_u8, experts.w1_sc2_u64);
                    } else {
                        moe_w1_n768_k<4, false, true, 4096, true, true, false, false><<<grid_w1, 256, 0, stream>>>(
                            x_latent, g_dedup.d_num_uniq, g_dedup.d_ids, g_dedup.d_offs, g_dedup.d_cnts,
                            gtok, experts.w1_data, experts.w1_scale, inter_scratch,
                            clamp_scale, 1.0f / clamp_scale, act_mask_u8, experts.w1_sc2_u64);
                    }
                } else if (sc2_on) {
                    moe_w1_n768_k<4, false, true, 4096, true, false><<<grid_w1, 256, 0, stream>>>(
                        x_latent, g_dedup.d_num_uniq, g_dedup.d_ids, g_dedup.d_offs, g_dedup.d_cnts,
                        gtok, experts.w1_data, experts.w1_scale, inter_scratch,
                        clamp_scale, 1.0f / clamp_scale, act_mask_u8, experts.w1_sc2_u64);
                } else if (bounded_on) {
                    moe_w1_n768_k<4, false, true, 4096, false, true><<<grid_w1, 256, 0, stream>>>(
                        x_latent, g_dedup.d_num_uniq, g_dedup.d_ids, g_dedup.d_offs, g_dedup.d_cnts,
                        gtok, experts.w1_data, experts.w1_scale, inter_scratch,
                        clamp_scale, 1.0f / clamp_scale, act_mask_u8, nullptr);
                } else {
                    moe_w1_n768_k<4, false, true, 4096, false, false><<<grid_w1, 256, 0, stream>>>(
                        x_latent, g_dedup.d_num_uniq, g_dedup.d_ids, g_dedup.d_offs, g_dedup.d_cnts,
                        gtok, experts.w1_data, experts.w1_scale, inter_scratch,
                        clamp_scale, 1.0f / clamp_scale, act_mask_u8, nullptr);
                }
            } else {
                if (sc2_on) {
                    moe_w1_n768_k<4, false, false, 4096, true, false><<<dim3(4096 >> 3, total_slots), 256, 0, stream>>>(
                        x_latent, g_dedup.d_num_uniq, g_dedup.d_ids, g_dedup.d_offs, g_dedup.d_cnts,
                        gtok, experts.w1_data, experts.w1_scale, inter_scratch,
                        clamp_scale, 1.0f / clamp_scale, nullptr, experts.w1_sc2_u64);
                } else {
                    moe_w1_n768_k<4, false, false, 4096, false, false><<<dim3(4096 >> 3, total_slots), 256, 0, stream>>>(
                        x_latent, g_dedup.d_num_uniq, g_dedup.d_ids, g_dedup.d_offs, g_dedup.d_cnts,
                        gtok, experts.w1_data, experts.w1_scale, inter_scratch,
                        clamp_scale, 1.0f / clamp_scale, nullptr, nullptr);
                }
            }
        } else {
            constexpr int WARPS_W1 = 8;
            dim3 grid_w1((experts.hidden_dim + WARPS_W1 - 1) / WARPS_W1, total_slots);
            const bool single_pass_k = (experts.latent_dim <= 1024);
            const int m_chunk_w1 = single_pass_k ? 16 : 8;
            size_t smem_w1 = static_cast<size_t>(std::min(T, m_chunk_w1)) * experts.latent_dim * sizeof(__nv_bfloat16);
            auto* w1_kernel = single_pass_k ? moe_grouped_mxfp4_w1_dedup_kernel<true>
                                            : moe_grouped_mxfp4_w1_dedup_kernel<false>;
            w1_kernel<<<grid_w1, WARPS_W1 * 32, smem_w1, stream>>>(
                x_latent, dedup.d_num_uniq, dedup.d_ids, dedup.d_offs, dedup.d_cnts,
                gtok, experts.w1_data, experts.w1_scale, inter_scratch,
                experts.hidden_dim, experts.latent_dim, clamp_scale, 1.0f / clamp_scale,
                act_mask_u8);
        }

        // 3. Deduplicated W2 + weighted FP32 reduction (atomicAdd by default; fixed-order split-reduce when deterministic):
        if (det) {
            if (use_kmajor && is_flash_1536_1792 && env_v7_w2_direct != 0) {
                const int32_t* w2_nu   = want_v7_t4 ? dedup.d_num_t4  : dedup.d_num_uniq;
                const int32_t* w2_ids  = want_v7_t4 ? dedup.d_t4_ids  : dedup.d_ids;
                const int32_t* w2_offs = want_v7_t4 ? dedup.d_t4_offs : dedup.d_offs;
                const int32_t* w2_cnts = want_v7_t4 ? dedup.d_t4_cnts : dedup.d_cnts;
                if (env_v7_w2_direct == 2) {
                    dim3 grid_w2(28, total_slots);
                    moe_w2_kmajor_sparse_dedup_direct_4out_kernel_cutlass<6, 14, 4, true><<<grid_w2, 192, 0, stream>>>(
                        inter_scratch, act_mask, w2_nu, w2_ids, w2_offs, w2_cnts,
                        gtok, gwt, experts.w2_kmajor, out_accum_f32,
                        experts.hidden_dim, experts.latent_dim, det_ws->d_det_split_f32);
                } else {
                    dim3 grid_w2(14, total_slots);
                    moe_w2_kmajor_sparse_dedup_direct_8out_kernel_cutlass<6, 14, 4, true><<<grid_w2, 192, 0, stream>>>(
                        inter_scratch, act_mask, w2_nu, w2_ids, w2_offs, w2_cnts,
                        gtok, gwt, experts.w2_kmajor, out_accum_f32,
                        experts.hidden_dim, experts.latent_dim, det_ws->d_det_split_f32);
                }
            } else if (use_kmajor) {
                const int num_stripes = experts.latent_dim >> 8;
                dim3 grid_w2(num_stripes * det_split_k_small, total_slots);
                if (T <= 4) {
                    moe_w2_kmajor_sparse_dedup_kernel_cutlass<4, 256, true, true><<<grid_w2, 256, 0, stream>>>(
                        inter_scratch, act_mask, dedup.d_num_uniq, dedup.d_ids, dedup.d_offs, dedup.d_cnts,
                        gtok, gwt, experts.w2_kmajor, out_accum_f32,
                        experts.hidden_dim, experts.latent_dim, det_split_k_small, det_ws->d_det_split_f32);
                } else if (T <= 16) {
                    moe_w2_kmajor_sparse_dedup_kernel_cutlass<16, 256, true, true><<<grid_w2, 256, 0, stream>>>(
                        inter_scratch, act_mask, dedup.d_num_uniq, dedup.d_ids, dedup.d_offs, dedup.d_cnts,
                        gtok, gwt, experts.w2_kmajor, out_accum_f32,
                        experts.hidden_dim, experts.latent_dim, det_split_k_small, det_ws->d_det_split_f32);
                } else {
                    moe_w2_kmajor_sparse_dedup_kernel_cutlass<32, 256, true, true><<<grid_w2, 256, 0, stream>>>(
                        inter_scratch, act_mask, dedup.d_num_uniq, dedup.d_ids, dedup.d_offs, dedup.d_cnts,
                        gtok, gwt, experts.w2_kmajor, out_accum_f32,
                        experts.hidden_dim, experts.latent_dim, det_split_k_small, det_ws->d_det_split_f32);
                }
            } else {
                constexpr int WARPS_W2 = 8;
                dim3 grid_w2((experts.latent_dim + WARPS_W2 - 1) / WARPS_W2, total_slots);
                moe_grouped_mxfp4_w2_dedup_accum_kernel_cutlass<true><<<grid_w2, WARPS_W2 * 32, 0, stream>>>(
                    inter_scratch, dedup.d_num_uniq, dedup.d_ids, dedup.d_offs, dedup.d_cnts,
                    gtok, gwt, experts.w2_data, experts.w2_scale, out_accum_f32,
                    experts.hidden_dim, experts.latent_dim, det_ws->d_det_split_f32);
            }
            dim3 grid_comb((experts.latent_dim + 255) / 256, T);
            moe_combine_split_f32_kernel<<<grid_comb, 256, 0, stream>>>(
                det_ws->d_det_split_f32, det_ws->d_slot_to_pos, topk_ids, topk_weights,
                out_accum_f32, out_latent, T, TOP_K, experts.num_experts, det_split_k_small,
                experts.latent_dim, skip_f32_to_bf16);
            return;
        }

        if (use_kmajor && is_flash_1536_1792 && env_v7_w2_direct != 0) {
            const int32_t* w2_nu   = want_v7_t4 ? dedup.d_num_t4  : dedup.d_num_uniq;
            const int32_t* w2_ids  = want_v7_t4 ? dedup.d_t4_ids  : dedup.d_ids;
            const int32_t* w2_offs = want_v7_t4 ? dedup.d_t4_offs : dedup.d_offs;
            const int32_t* w2_cnts = want_v7_t4 ? dedup.d_t4_cnts : dedup.d_cnts;
            if (env_v7_w2_direct == 2) {
                dim3 grid_w2(28, total_slots);
                moe_w2_kmajor_sparse_dedup_direct_4out_kernel_cutlass<6, 14, 4><<<grid_w2, 192, 0, stream>>>(
                    inter_scratch, act_mask, w2_nu, w2_ids, w2_offs, w2_cnts,
                    gtok, gwt, experts.w2_kmajor, out_accum_f32,
                    experts.hidden_dim, experts.latent_dim);
            } else {
                dim3 grid_w2(14, total_slots);
                moe_w2_kmajor_sparse_dedup_direct_8out_kernel_cutlass<6, 14, 4><<<grid_w2, 192, 0, stream>>>(
                    inter_scratch, act_mask, w2_nu, w2_ids, w2_offs, w2_cnts,
                    gtok, gwt, experts.w2_kmajor, out_accum_f32,
                    experts.hidden_dim, experts.latent_dim);
            }
        } else if (want_nano_t4) {
            constexpr int NUM_STRIPES = 3;
            constexpr int SPLIT_K     = 8;
            dim3 grid_w2(NUM_STRIPES * SPLIT_K, total_slots);
            const bool sc4_on = use_w2_sc4() && (experts.w2_sc4_pk != nullptr) && (experts.w2_sc4_meta != nullptr);
            const bool sx_on  = use_w2_sx();
            if (sc4_on && sx_on) {
                moe_w2_kmajor_sparse_dedup_lean128_k<4, 16, 16, 8, false, true, true><<<grid_w2, 128, 0, stream>>>(
                    inter_scratch, act_mask, g_dedup.d_num_t4, g_dedup.d_t4_ids, g_dedup.d_t4_offs, g_dedup.d_t4_cnts,
                    gtok, gwt, experts.w2_kmajor, out_accum_f32,
                    experts.hidden_dim, experts.latent_dim, SPLIT_K, g_moe_stats_ptr,
                    experts.w2_sc4_pk, experts.w2_sc4_meta);
            } else if (sc4_on) {
                moe_w2_kmajor_sparse_dedup_lean128_k<4, 16, 16, 9, false, true, false><<<grid_w2, 128, 0, stream>>>(
                    inter_scratch, act_mask, g_dedup.d_num_t4, g_dedup.d_t4_ids, g_dedup.d_t4_offs, g_dedup.d_t4_cnts,
                    gtok, gwt, experts.w2_kmajor, out_accum_f32,
                    experts.hidden_dim, experts.latent_dim, SPLIT_K, g_moe_stats_ptr,
                    experts.w2_sc4_pk, experts.w2_sc4_meta);
            } else if (sx_on) {
                moe_w2_kmajor_sparse_dedup_lean128_k<4, 16, 16, 8, false, false, true><<<grid_w2, 128, 0, stream>>>(
                    inter_scratch, act_mask, g_dedup.d_num_t4, g_dedup.d_t4_ids, g_dedup.d_t4_offs, g_dedup.d_t4_cnts,
                    gtok, gwt, experts.w2_kmajor, out_accum_f32,
                    experts.hidden_dim, experts.latent_dim, SPLIT_K, g_moe_stats_ptr,
                    nullptr, nullptr);
            } else {
                moe_w2_kmajor_sparse_dedup_lean128_k<4, 16, 16, 9, false, false, false><<<grid_w2, 128, 0, stream>>>(
                    inter_scratch, act_mask, g_dedup.d_num_t4, g_dedup.d_t4_ids, g_dedup.d_t4_offs, g_dedup.d_t4_cnts,
                    gtok, gwt, experts.w2_kmajor, out_accum_f32,
                    experts.hidden_dim, experts.latent_dim, SPLIT_K, g_moe_stats_ptr,
                    nullptr, nullptr);
            }
        } else if (use_kmajor) {
            const int num_stripes = experts.latent_dim >> 8; // 3 on Nano (768), 6 on Flash (1536)
            static const int env_sk8_max_t = []() {
                const char* e = std::getenv("NC_W2_SK8_MAX_T");
                return e ? std::atoi(e) : 4;
            }();
            const bool wc_on = use_w2_wc();
            const int split_k = (wc_on && T <= env_sk8_max_t) ? 8 : 4;
            dim3 grid_w2(num_stripes * split_k, total_slots);
            if (wc_on) {
                if (T <= 4) {
                    moe_w2_kmajor_sparse_dedup_kernel_cutlass<4, 128, true><<<grid_w2, 256, 0, stream>>>(
                        inter_scratch, act_mask, dedup.d_num_uniq, dedup.d_ids, dedup.d_offs, dedup.d_cnts,
                        gtok, gwt, experts.w2_kmajor, out_accum_f32,
                        experts.hidden_dim, experts.latent_dim, split_k);
                } else if (T <= 16) {
                    moe_w2_kmajor_sparse_dedup_kernel_cutlass<16, 128, true><<<grid_w2, 256, 0, stream>>>(
                        inter_scratch, act_mask, dedup.d_num_uniq, dedup.d_ids, dedup.d_offs, dedup.d_cnts,
                        gtok, gwt, experts.w2_kmajor, out_accum_f32,
                        experts.hidden_dim, experts.latent_dim, split_k);
                } else {
                    moe_w2_kmajor_sparse_dedup_kernel_cutlass<32, 128, true><<<grid_w2, 256, 0, stream>>>(
                        inter_scratch, act_mask, dedup.d_num_uniq, dedup.d_ids, dedup.d_offs, dedup.d_cnts,
                        gtok, gwt, experts.w2_kmajor, out_accum_f32,
                        experts.hidden_dim, experts.latent_dim, split_k);
                }
            } else {
                if (T <= 4) {
                    moe_w2_kmajor_sparse_dedup_kernel_cutlass<4, 256, false><<<grid_w2, 256, 0, stream>>>(
                        inter_scratch, act_mask, dedup.d_num_uniq, dedup.d_ids, dedup.d_offs, dedup.d_cnts,
                        gtok, gwt, experts.w2_kmajor, out_accum_f32,
                        experts.hidden_dim, experts.latent_dim, split_k);
                } else if (T <= 16) {
                    moe_w2_kmajor_sparse_dedup_kernel_cutlass<16, 256, false><<<grid_w2, 256, 0, stream>>>(
                        inter_scratch, act_mask, dedup.d_num_uniq, dedup.d_ids, dedup.d_offs, dedup.d_cnts,
                        gtok, gwt, experts.w2_kmajor, out_accum_f32,
                        experts.hidden_dim, experts.latent_dim, split_k);
                } else {
                    moe_w2_kmajor_sparse_dedup_kernel_cutlass<32, 256, false><<<grid_w2, 256, 0, stream>>>(
                        inter_scratch, act_mask, dedup.d_num_uniq, dedup.d_ids, dedup.d_offs, dedup.d_cnts,
                        gtok, gwt, experts.w2_kmajor, out_accum_f32,
                        experts.hidden_dim, experts.latent_dim, split_k);
                }
            }
        } else {
            constexpr int WARPS_W2 = 8;
            dim3 grid_w2((experts.latent_dim + WARPS_W2 - 1) / WARPS_W2, total_slots);
            moe_grouped_mxfp4_w2_dedup_accum_kernel_cutlass<false><<<grid_w2, WARPS_W2 * 32, 0, stream>>>(
                inter_scratch, dedup.d_num_uniq, dedup.d_ids, dedup.d_offs, dedup.d_cnts,
                gtok, gwt, experts.w2_data, experts.w2_scale, out_accum_f32,
                experts.hidden_dim, experts.latent_dim);
        }

        int64_t out_numel = static_cast<int64_t>(T) * experts.latent_dim;
        f32_to_bf16_kernel_cutlass<<<static_cast<int>((out_numel + 255) / 256), 256, 0, stream>>>(
            out_accum_f32, out_latent, out_numel);
        return;
    }

    // P0.4 / Round 2 Bet 1A: Zero-Sync GPU-Scheduled Pipelined Direct TC Prefill MoE (T > 32)!
    if (T > 32 && experts.num_experts <= 512 && x_grouped_scratch && o_grouped_scratch &&
        gather_idx_scratch && gather_wt_scratch)
    {
        const int E = experts.num_experts;
        const int H = experts.hidden_dim;
        const int L = experts.latent_dim;

        // NC_MOE_PREFILL_QMMA: Native Blackwell QMMA.SF.16832 (E4M3 x E2M1)!
        // Default OFF on Nano (strict BF16 Track A), auto-ON on Flash TP=4 via set_moe_prefill_qmma_default(true).
        static const int env_moe_qmma_override = []() {
            const char* e = std::getenv("NC_MOE_PREFILL_QMMA");
            return e ? (std::atoi(e) != 0 ? 1 : 0) : -1;
        }();
        const bool env_moe_qmma = (env_moe_qmma_override >= 0) ? (env_moe_qmma_override != 0) : g_moe_qmma_default;
        static const bool env_moe_compact = []() {
            const char* e = std::getenv("NC_MOE_TC_COMPACT");
            return e ? (std::atoi(e) != 0) : true; // Round 4 Bet 2B compact tile schedule
        }();
        static const bool env_moe_pair_epi = []() {
            const char* e = std::getenv("NC_MOE_QMMA_EPI");
            if (!e) return true; // Round 4 Bet 2A 2-barrier paired-warp epilogue
            return std::strcmp(e, "legacy") != 0 && std::strcmp(e, "0") != 0;
        }();
        static const int env_moe_cohort_override = []() {
            const char* e = std::getenv("NC_MOE_COHORT_ROWS");
            return e ? std::atoi(e) : -1;
        }();
        static const int cached_sm_count = []() {
            cudaDeviceProp prop{};
            int sms = 48;
            if (cudaGetDeviceProperties(&prop, 0) == cudaSuccess) sms = prop.multiProcessorCount;
            return sms;
        }();
        const int env_moe_cohort_rows = (env_moe_cohort_override >= 0)
            ? env_moe_cohort_override
            : (env_moe_qmma ? ((cached_sm_count > 96) ? 12288 : 3584) : g_moe_track_a_cohort_rows);
        static const int env_moe_persist_override = []() {
            const char* e = std::getenv("NC_MOE_PERSIST_L2");
            return e ? (std::atoi(e) != 0 ? 1 : 0) : -1;
        }();
        const bool env_moe_persist_l2 = (env_moe_persist_override >= 0)
            ? (env_moe_persist_override != 0)
            : env_moe_qmma;
        static const int env_moe_w2_bn = []() {
            const char* e = std::getenv("NC_MOE_W2_BN");
            return e ? std::atoi(e) : 0; // 0 = auto (64 on GB10, 128 on RTX)
        }();
        // NC_MOE_PREFILL_V2: 0 = v1, 1 = v2 BM=64, 2 = v2 BM=80, 3 = v2 BM=96, 4 = auto (BM=64 if T<=2457 else BM=96)
        static const int env_moe_v2 = []() {
            const char* e = std::getenv("NC_MOE_PREFILL_V2");
            return e ? std::atoi(e) : 4;
        }();

        const bool has_rowmajor_w2 = (experts.w2_data != nullptr && experts.w2_scale != nullptr);
        const bool can_kmajor_w2   = (experts.w2_kmajor != nullptr) && (L % 256 == 0) && (H % 32 == 0) && (H <= 4096);
        const bool must_use_v4     = !has_rowmajor_w2; // K-major single-copy layout has no row-major w2_data/w2_scale
        const bool select_v4       = (must_use_v4 || (env_moe_compact && (env_moe_qmma || env_moe_v2 == 4)))
                                     && (L % 128 == 0) && (H % 128 == 0);
        if (select_v4) {
            if (!can_kmajor_w2 && !has_rowmajor_w2) {
                throw std::invalid_argument("launch_moe_mxfp4_latent: missing W2 weights on grouped prefill v4 path");
            }
            GpuPrefillCohortBuf& cbuf = det ? *det_cbuf : g_cbuf;
            dispatch_moe_prefill_v4_impl(
                x_latent, topk_ids, topk_weights, experts, inter_scratch, out_latent,
                x_grouped_scratch, o_grouped_scratch, gather_idx_scratch, gather_wt_scratch,
                T, clamp_scale, env_moe_qmma, env_moe_pair_epi, env_moe_cohort_rows,
                env_moe_persist_l2 && g_moe_allow_persist_l2, stream, env_moe_w2_bn,
                cbuf, /*allow_resize=*/!det);
            return;
        }
        if (!has_rowmajor_w2) {
            throw std::invalid_argument("launch_moe_mxfp4_latent: missing row-major W2 weights on grouped prefill path");
        }
        GpuPrefillBucketBuf& pbuf = det ? *det_pbuf : g_pbuf;
        if (det) {
            pbuf.check_capacity_no_resize(total_slots);
        } else {
            pbuf.ensure(total_slots);
        }

        if (env_moe_qmma && (L % 128 == 0) && (H % 128 == 0)) {
            // Bet 1B Experimental Path: Native Blackwell QMMA.SF.16832 (E4M3 x E2M1)
            // Zero extra VRAM: reuses x_grouped_scratch and inter_scratch for FP8 + UE8M0 scales!
            moe_prefill_bucket_v2_kernel_cutlass<<<1, 256, 0, stream>>>(
                topk_ids, total_slots, E, 0,
                pbuf.d_cur, pbuf.d_counts,
                pbuf.d_small_ids, pbuf.d_small_offs, pbuf.d_small_cnts,
                pbuf.d_tc_spans);

            moe_prefill_scatter_kernel_cutlass<<<(total_slots + 255) / 256, 256, 0, stream>>>(
                topk_ids, topk_weights, total_slots, TOP_K, E,
                pbuf.d_cur, gather_idx_scratch, gather_wt_scratch, pbuf.d_slot_to_pos);

            // Layout inside x_grouped_scratch (size = total_slots * L * 2 bytes):
            //   [0 .. total_slots*L)                          : grouped_x_fp8  (1x slots*L bytes)
            //   [total_slots*L .. +total_slots*(L/32))        : grouped_x_sc
            //   [total_slots*(L+L/32) .. +T*L + T*(L/32))     : pre-routing x_fp8 + x_sc (fits since TOP_K=10!)
            uint8_t* x_grp_fp8 = reinterpret_cast<uint8_t*>(x_grouped_scratch);
            size_t grp_fp8_bytes = static_cast<size_t>(total_slots) * L;
            size_t grp_sc_bytes  = static_cast<size_t>(total_slots) * (L / 32);
            size_t grp_sc_off    = (grp_fp8_bytes + 255) & ~size_t(255);
            size_t pre_fp8_off   = (grp_sc_off + grp_sc_bytes + 255) & ~size_t(255);
            size_t pre_sc_off    = (pre_fp8_off + static_cast<size_t>(T) * L + 255) & ~size_t(255);
            uint8_t* x_grp_sc  = x_grp_fp8 + grp_sc_off;
            uint8_t* x_pre_fp8 = x_grp_fp8 + pre_fp8_off;
            uint8_t* x_pre_sc  = x_grp_fp8 + pre_sc_off;

            // Quantize & permute x_latent [T, L] ONCE before top-10 routing!
            moe_quantize_x_mxfp8_perm_kernel_cutlass<<<T, 128, 0, stream>>>(x_latent, x_pre_fp8, x_pre_sc, T, L);
            moe_gather_mxfp8_perm_kernel_cutlass<<<total_slots, 128, 0, stream>>>(
                x_pre_fp8, x_pre_sc, gather_idx_scratch, x_grp_fp8, x_grp_sc, total_slots, L);

            // Layout inside inter_scratch (size = total_slots * H * 2 bytes):
            //   [0 .. total_slots*H) : inter_fp8_perm (1x slots*H bytes)
            //   [aligned .. +total_slots*(H/32)) : inter_sc
            uint8_t* inter_fp8 = reinterpret_cast<uint8_t*>(inter_scratch);
            size_t inter_sc_off = (static_cast<size_t>(total_slots) * H + 255) & ~size_t(255);
            uint8_t* inter_sc   = inter_fp8 + inter_sc_off;

            // Handle any tiny small-count experts (cnt <= 8) via BF16 small GEMV on x_latent?
            // Simpler & cleaner: route ALL experts (cnt >= 1) through QMMA if small, OR gather BF16 only if needed.
            // Wait: at T > 16, small-count experts (<=8) are rare; let's handle them accurately via a tiny dedicated small path!
            // Actually, in bucket_v2, small experts go to d_small_* -> run them on BF16? No, x_grouped_scratch holds FP8!
            // Better: run small experts with QMMA too (active_frags=1 -> 16-row MMA!) by putting ALL c > 0 into d_tc_spans!
            // Wait: let's keep d_small untouched by calling moe_prefill_bucket_all_tc_kernel? Or reuse bucket_v2 with small_max=0!
            // Quick clean check: only launch small path if we didn't overwrite x_grouped_scratch. Here we launch QMMA for ALL experts:
            // Let's handle small experts (cnt <= 8) via a tiny BF16 gather into o_grouped_scratch? No — even cleaner:
            // Emit ALL c > 0 into d_tc_spans when using QMMA (zero separate small launch, 100% uniform!).
            // Let's do that cleanly by checking d_counts[0] == 0 via passing small_max = 0? We'll make bucket_v2 take `small_max`!
            static bool s_qmma_carveout = false;
            if (!det && !s_qmma_carveout) {
                cudaFuncSetAttribute(moe_mxfp4_qmma_kernel_cutlass<64, 128, 8, true>,
                    cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                cudaFuncSetAttribute(moe_mxfp4_qmma_kernel_cutlass<64, 128, 8, false>,
                    cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                cudaFuncSetAttribute(moe_mxfp4_qmma_kernel_cutlass<96, 128, 8, true>,
                    cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                cudaFuncSetAttribute(moe_mxfp4_qmma_kernel_cutlass<96, 128, 8, false>,
                    cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                s_qmma_carveout = true;
            }
            const int w1_nb = (H + 127) / 128;
            const int w2_nb = (L + 127) / 128;
            const bool use_bm96 = (T > 2457);
            const int bm_sel = use_bm96 ? 96 : 64;
            const int max_tc_e = std::min(E, total_slots);
            const int m_sub_grid = std::max(1, std::min(4, ((total_slots / std::max(1, E)) * 2 + bm_sel - 1) / bm_sel));

            if (use_bm96) {
                moe_mxfp4_qmma_kernel_cutlass<96, 128, 8, true><<<dim3(m_sub_grid, w1_nb, max_tc_e), 256, 0, stream>>>(
                    x_grp_fp8, x_grp_sc, pbuf.d_counts + 1, pbuf.d_tc_spans,
                    experts.w1_data, experts.w1_scale, inter_fp8, inter_sc, H, L, clamp_scale, 1.0f / clamp_scale);
                moe_mxfp4_qmma_kernel_cutlass<96, 128, 8, false><<<dim3(m_sub_grid, w2_nb, max_tc_e), 256, 0, stream>>>(
                    inter_fp8, inter_sc, pbuf.d_counts + 1, pbuf.d_tc_spans,
                    experts.w2_data, experts.w2_scale, o_grouped_scratch, nullptr, L, H, 0.0f, 0.0f);
            } else {
                moe_mxfp4_qmma_kernel_cutlass<64, 128, 8, true><<<dim3(m_sub_grid, w1_nb, max_tc_e), 256, 0, stream>>>(
                    x_grp_fp8, x_grp_sc, pbuf.d_counts + 1, pbuf.d_tc_spans,
                    experts.w1_data, experts.w1_scale, inter_fp8, inter_sc, H, L, clamp_scale, 1.0f / clamp_scale);
                moe_mxfp4_qmma_kernel_cutlass<64, 128, 8, false><<<dim3(m_sub_grid, w2_nb, max_tc_e), 256, 0, stream>>>(
                    inter_fp8, inter_sc, pbuf.d_counts + 1, pbuf.d_tc_spans,
                    experts.w2_data, experts.w2_scale, o_grouped_scratch, nullptr, L, H, 0.0f, 0.0f);
            }
            moe_combine_grouped_kernel_cutlass<<<T, 192, 0, stream>>>(
                o_grouped_scratch, pbuf.d_slot_to_pos, topk_weights, out_latent, T, TOP_K, L);
            return;
        }

        if (env_moe_v2 >= 1) {
            // 1. Unified 2-bucket histogram (small <= 8 vs TC > 8)
            moe_prefill_bucket_v2_kernel_cutlass<<<1, 256, 0, stream>>>(
                topk_ids, total_slots, E, MOE_SMALL_MAX_M,
                pbuf.d_cur, pbuf.d_counts,
                pbuf.d_small_ids, pbuf.d_small_offs, pbuf.d_small_cnts,
                pbuf.d_tc_spans);

            // 2. Parallel scatter + contiguous gather of x_latent
            moe_prefill_scatter_kernel_cutlass<<<(total_slots + 255) / 256, 256, 0, stream>>>(
                topk_ids, topk_weights, total_slots, TOP_K, E,
                pbuf.d_cur, gather_idx_scratch, gather_wt_scratch, pbuf.d_slot_to_pos);

            moe_gather_latent_kernel_cutlass<<<total_slots, 128, 0, stream>>>(
                x_latent, gather_idx_scratch, x_grouped_scratch, total_slots, L);

            // 3. Small-count experts (cnt <= 8)
            const int max_small = std::min(E, total_slots);
            {
                constexpr int WARPS_S = 4;
                dim3 gw1((H + WARPS_S - 1) / WARPS_S, max_small);
                moe_grouped_mxfp4_w1_small_dev_kernel_cutlass<<<gw1, WARPS_S * 32, 0, stream>>>(
                    x_grouped_scratch, pbuf.d_counts + 0,
                    pbuf.d_small_ids, pbuf.d_small_offs, pbuf.d_small_cnts,
                    experts.w1_data, experts.w1_scale, inter_scratch,
                    H, L, clamp_scale, 1.0f / clamp_scale);

                dim3 gw2((L + WARPS_S - 1) / WARPS_S, max_small);
                moe_grouped_mxfp4_w2_small_dev_kernel_cutlass<<<gw2, WARPS_S * 32, 0, stream>>>(
                    inter_scratch, pbuf.d_counts + 0,
                    pbuf.d_small_ids, pbuf.d_small_offs, pbuf.d_small_cnts,
                    experts.w2_data, experts.w2_scale, o_grouped_scratch,
                    H, L);
            }

            // 4. Unified Expert-Major 2-Stage cp.async BK_W=128 LUT+HMUL2 Direct TC (1 launch each for W1 & W2!)
            static bool s_v2_carveout = false;
            if (!det && !s_v2_carveout) {
                cudaFuncSetAttribute(moe_mxfp4_tc_v2_kernel_cutlass<64, 128, 8, true>,
                    cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                cudaFuncSetAttribute(moe_mxfp4_tc_v2_kernel_cutlass<64, 128, 8, false>,
                    cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                cudaFuncSetAttribute(moe_mxfp4_tc_v2_kernel_cutlass<80, 128, 8, true>,
                    cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                cudaFuncSetAttribute(moe_mxfp4_tc_v2_kernel_cutlass<80, 128, 8, false>,
                    cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                cudaFuncSetAttribute(moe_mxfp4_tc_v2_kernel_cutlass<96, 128, 8, true>,
                    cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                cudaFuncSetAttribute(moe_mxfp4_tc_v2_kernel_cutlass<96, 128, 8, false>,
                    cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                s_v2_carveout = true;
            }
            const int w1_nb = (H + 127) / 128;
            const int w2_nb = (L + 127) / 128;
            const int max_tc_e = std::min(E, (total_slots / (MOE_SMALL_MAX_M + 1)) + 1);
            const int eff_mode = (env_moe_v2 == 4) ? ((T > 2457) ? 3 : 1) : env_moe_v2;
            const int bm_sel = (eff_mode >= 3) ? 96 : ((eff_mode == 2) ? 80 : 64);
            const int m_sub_grid = std::max(1, std::min(4, ((total_slots / std::max(1, E)) * 2 + bm_sel - 1) / bm_sel));

            if (eff_mode >= 3) {
                moe_mxfp4_tc_v2_kernel_cutlass<96, 128, 8, true><<<dim3(m_sub_grid, w1_nb, max_tc_e), 256, 0, stream>>>(
                    x_grouped_scratch, pbuf.d_counts + 1, pbuf.d_tc_spans,
                    experts.w1_data, experts.w1_scale, inter_scratch, H, L, clamp_scale, 1.0f / clamp_scale);
                moe_mxfp4_tc_v2_kernel_cutlass<96, 128, 8, false><<<dim3(m_sub_grid, w2_nb, max_tc_e), 256, 0, stream>>>(
                    inter_scratch, pbuf.d_counts + 1, pbuf.d_tc_spans,
                    experts.w2_data, experts.w2_scale, o_grouped_scratch, L, H, 0.0f, 0.0f);
            } else if (eff_mode == 2) {
                moe_mxfp4_tc_v2_kernel_cutlass<80, 128, 8, true><<<dim3(m_sub_grid, w1_nb, max_tc_e), 256, 0, stream>>>(
                    x_grouped_scratch, pbuf.d_counts + 1, pbuf.d_tc_spans,
                    experts.w1_data, experts.w1_scale, inter_scratch, H, L, clamp_scale, 1.0f / clamp_scale);
                moe_mxfp4_tc_v2_kernel_cutlass<80, 128, 8, false><<<dim3(m_sub_grid, w2_nb, max_tc_e), 256, 0, stream>>>(
                    inter_scratch, pbuf.d_counts + 1, pbuf.d_tc_spans,
                    experts.w2_data, experts.w2_scale, o_grouped_scratch, L, H, 0.0f, 0.0f);
            } else {
                moe_mxfp4_tc_v2_kernel_cutlass<64, 128, 8, true><<<dim3(m_sub_grid, w1_nb, max_tc_e), 256, 0, stream>>>(
                    x_grouped_scratch, pbuf.d_counts + 1, pbuf.d_tc_spans,
                    experts.w1_data, experts.w1_scale, inter_scratch, H, L, clamp_scale, 1.0f / clamp_scale);
                moe_mxfp4_tc_v2_kernel_cutlass<64, 128, 8, false><<<dim3(m_sub_grid, w2_nb, max_tc_e), 256, 0, stream>>>(
                    inter_scratch, pbuf.d_counts + 1, pbuf.d_tc_spans,
                    experts.w2_data, experts.w2_scale, o_grouped_scratch, L, H, 0.0f, 0.0f);
            }

            // 5. Zero-atomic deterministic FP32 weighted top-10 combine directly into out_latent [T, 768]!
            moe_combine_grouped_kernel_cutlass<<<T, 192, 0, stream>>>(
                o_grouped_scratch, pbuf.d_slot_to_pos, topk_weights, out_latent, T, TOP_K, L);
            return;
        }

        // 1. GPU-only 512-bin histogram + prefix scan + mixed-tile (small/64/32/16) emission (ZERO CPU sync!)
        moe_prefill_bucket_tiles_kernel_cutlass<<<1, 256, 0, stream>>>(
            topk_ids, total_slots, E,
            pbuf.d_cur, pbuf.d_counts,
            pbuf.d_small_ids, pbuf.d_small_offs, pbuf.d_small_cnts,
            pbuf.d_t64, pbuf.d_t32, pbuf.d_t16);

        // 2. Parallel scatter + contiguous gather of x_latent
        moe_prefill_scatter_kernel_cutlass<<<(total_slots + 255) / 256, 256, 0, stream>>>(
            topk_ids, topk_weights, total_slots, TOP_K, E,
            pbuf.d_cur, gather_idx_scratch, gather_wt_scratch, pbuf.d_slot_to_pos);

        moe_gather_latent_kernel_cutlass<<<total_slots, 128, 0, stream>>>(
            x_latent, gather_idx_scratch, x_grouped_scratch, total_slots, L);

        // 3. Small-count experts (cnt <= 8): register-resident MXFP4 GEMV -> o_grouped
        const int max_small = std::min(E, total_slots);
        {
            constexpr int WARPS_S = 4;
            // Compact small-W1 grid (gridDim.y <= 32) avoids launching 229,376 empty CTAs per layer at T=4K/8K!
            const int small_gy = (T >= 1024) ? std::min(max_small, 32) : max_small;
            dim3 gw1((H + WARPS_S - 1) / WARPS_S, small_gy);
            moe_grouped_mxfp4_w1_small_dev_kernel_cutlass<<<gw1, WARPS_S * 32, 0, stream>>>(
                x_grouped_scratch, pbuf.d_counts + 0,
                pbuf.d_small_ids, pbuf.d_small_offs, pbuf.d_small_cnts,
                experts.w1_data, experts.w1_scale, inter_scratch,
                H, L, clamp_scale, 1.0f / clamp_scale);

            dim3 gw2((L + WARPS_S - 1) / WARPS_S, max_small);
            moe_grouped_mxfp4_w2_small_dev_kernel_cutlass<<<gw2, WARPS_S * 32, 0, stream>>>(
                inter_scratch, pbuf.d_counts + 0,
                pbuf.d_small_ids, pbuf.d_small_offs, pbuf.d_small_cnts,
                experts.w2_data, experts.w2_scale, o_grouped_scratch,
                H, L);
        }

        // 4. Mixed-Tile Pipelined cp.async Direct MXFP4 -> BF16 TC (W1 & W2: BN=128, WARPS_N=8!)
        //    Using BN=128 for W2 cuts inter_scratch [40960, 4096] (335 MB) L2/DRAM reads in half (6 vs 12 N-tiles)!
        static bool s_carveout_set = false;
        if (!det && !s_carveout_set) {
            cudaFuncSetAttribute(moe_mxfp4_tc_pipelined_kernel_cutlass<64, 128, 8, true>,
                cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaFuncSetAttribute(moe_mxfp4_tc_pipelined_kernel_cutlass<64, 128, 8, false>,
                cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaFuncSetAttribute(moe_mxfp4_tc_pipelined_kernel_cutlass<32, 128, 8, true>,
                cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaFuncSetAttribute(moe_mxfp4_tc_pipelined_kernel_cutlass<32, 128, 8, false>,
                cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            s_carveout_set = true;
        }
        const int max_t64 = (total_slots / 33) + 1;
        const int max_t32 = std::min(E, (total_slots / 17) + 1);
        const int max_t16 = std::min(E, total_slots);
        const int w1_nb = (H + 127) / 128;
        const int w2_nb = (L + 127) / 128;

        // BM=64 main tiles (4x FP4 decode reuse!)
        moe_mxfp4_tc_pipelined_kernel_cutlass<64, 128, 8, true><<<dim3(w1_nb, max_t64), 256, 0, stream>>>(
            x_grouped_scratch, pbuf.d_counts + 1, pbuf.d_t64,
            experts.w1_data, experts.w1_scale, inter_scratch, H, L, clamp_scale, 1.0f / clamp_scale);
        moe_mxfp4_tc_pipelined_kernel_cutlass<64, 128, 8, false><<<dim3(w2_nb, max_t64), 256, 0, stream>>>(
            inter_scratch, pbuf.d_counts + 1, pbuf.d_t64,
            experts.w2_data, experts.w2_scale, o_grouped_scratch, L, H, 0.0f, 0.0f);

        // BM=32 medium tiles
        moe_mxfp4_tc_pipelined_kernel_cutlass<32, 128, 8, true><<<dim3(w1_nb, max_t32), 256, 0, stream>>>(
            x_grouped_scratch, pbuf.d_counts + 2, pbuf.d_t32,
            experts.w1_data, experts.w1_scale, inter_scratch, H, L, clamp_scale, 1.0f / clamp_scale);
        moe_mxfp4_tc_pipelined_kernel_cutlass<32, 128, 8, false><<<dim3(w2_nb, max_t32), 256, 0, stream>>>(
            inter_scratch, pbuf.d_counts + 2, pbuf.d_t32,
            experts.w2_data, experts.w2_scale, o_grouped_scratch, L, H, 0.0f, 0.0f);

        // BM=16 tail tiles (zero padding waste for remainder rows!)
        moe_mxfp4_tc_pipelined_kernel_cutlass<16, 128, 8, true><<<dim3(w1_nb, max_t16), 256, 0, stream>>>(
            x_grouped_scratch, pbuf.d_counts + 3, pbuf.d_t16,
            experts.w1_data, experts.w1_scale, inter_scratch, H, L, clamp_scale, 1.0f / clamp_scale);
        moe_mxfp4_tc_pipelined_kernel_cutlass<16, 128, 8, false><<<dim3(w2_nb, max_t16), 256, 0, stream>>>(
            inter_scratch, pbuf.d_counts + 3, pbuf.d_t16,
            experts.w2_data, experts.w2_scale, o_grouped_scratch, L, H, 0.0f, 0.0f);

        // 5. Zero-atomic deterministic FP32 weighted top-10 combine directly into out_latent [T, 768]!
        moe_combine_grouped_kernel_cutlass<<<T, 192, 0, stream>>>(
            o_grouped_scratch, pbuf.d_slot_to_pos, topk_weights, out_latent, T, TOP_K, L);
        return;
    }

    const bool use_kmajor_t1 = (experts.w2_kmajor != nullptr) &&
                               ((experts.latent_dim % 256) == 0) &&
                               ((experts.hidden_dim % 32) == 0) &&
                               (experts.hidden_dim <= 4096) &&
                               (total_slots <= 320);
    if (!use_kmajor_t1 && (!experts.w2_data || !experts.w2_scale)) {
        throw std::invalid_argument("launch_moe_mxfp4_latent: missing row-major W2 weights on T=1/fallback path");
    }
    const int det_split_k_t1 = use_kmajor_t1 ? 8 : 1;
    if (det) {
        check_det_cap(det_split_k_t1);
    } else {
        // Zero output accumulator [T, 768] (only needed for non-deterministic atomicAdd path!)
        NC_CUDA_CHECK(cudaMemsetAsync(
            out_accum_f32, 0, static_cast<size_t>(T) * experts.latent_dim * sizeof(float), stream));
    }
    uint32_t* act_mask_t1    = nullptr;
    uint8_t*  act_mask_t1_u8 = nullptr;
    if (use_kmajor_t1) {
        GpuSmallDedupBuf& dedup = det ? *det_dedup : g_dedup;
        if (!det) dedup.ensure();
        act_mask_t1    = dedup.d_act_mask;
        act_mask_t1_u8 = reinterpret_cast<uint8_t*>(dedup.d_act_mask);
    }

    // Low-batch Decode / MTP Verify Path (T == 1): native Blackwell cvt.rn.f16x2.e2m1x2 GEMV!
    static const bool env_w1_t1_flash1536 = []() {
        const char* e = std::getenv("NC_MOE_W1_FLASH1536");
        return e ? (std::atoi(e) != 0) : true;
    }();
    if (env_w1_t1_flash1536 && experts.latent_dim == 1536 && (experts.hidden_dim & 31) == 0) {
        dim3 grid_w1(experts.hidden_dim >> 5, total_slots);
        moe_mxfp4_w1_clamped_relu2_flash1536_kernel_cutlass<<<grid_w1, 256, 0, stream>>>(
            x_latent, topk_ids, experts.w1_data, experts.w1_scale, inter_scratch,
            TOP_K, experts.num_experts, experts.hidden_dim, clamp_scale, 1.0f / clamp_scale, act_mask_t1);
    } else {
        constexpr int WARPS_W1 = 8; // 8 output rows per block -> 512 blocks along N=4096
        dim3 grid_w1((experts.hidden_dim + WARPS_W1 - 1) / WARPS_W1, total_slots);
        moe_mxfp4_w1_clamped_relu2_kernel_cutlass<<<grid_w1, WARPS_W1 * 32, 0, stream>>>(
            x_latent, topk_ids, experts.w1_data, experts.w1_scale, inter_scratch,
            T, TOP_K, experts.num_experts, experts.hidden_dim, experts.latent_dim, clamp_scale, 1.0f / clamp_scale,
            act_mask_t1_u8);
    }

    if (det) {
        if (use_kmajor_t1) {
            const int num_stripes = experts.latent_dim >> 8;
            dim3 grid_w2(num_stripes * det_split_k_t1, total_slots);
            moe_w2_kmajor_sparse_t1_kernel_cutlass<256, true, true><<<grid_w2, 256, 0, stream>>>(
                inter_scratch, act_mask_t1, topk_ids, topk_weights,
                experts.w2_kmajor, out_accum_f32,
                TOP_K, experts.num_experts, experts.hidden_dim, experts.latent_dim, det_split_k_t1,
                det_ws->d_det_split_f32);
        } else {
            constexpr int WARPS_W2 = 4;
            dim3 grid_w2((experts.latent_dim + WARPS_W2 - 1) / WARPS_W2, total_slots);
            moe_mxfp4_w2_accum_kernel_cutlass<true><<<grid_w2, WARPS_W2 * 32, 0, stream>>>(
                inter_scratch, topk_ids, topk_weights, experts.w2_data, experts.w2_scale,
                out_accum_f32, T, TOP_K, experts.hidden_dim, experts.latent_dim,
                experts.num_experts, det_ws->d_det_split_f32);
        }
        dim3 grid_comb((experts.latent_dim + 255) / 256, T);
        moe_combine_split_f32_kernel<<<grid_comb, 256, 0, stream>>>(
            det_ws->d_det_split_f32, nullptr, topk_ids, topk_weights,
            out_accum_f32, out_latent, T, TOP_K, experts.num_experts, det_split_k_t1,
            experts.latent_dim, skip_f32_to_bf16);
        return;
    }

    if (use_kmajor_t1) {
        const int num_stripes = experts.latent_dim >> 8; // 3 on Nano (768), 6 on Flash (1536)
        const int split_k = 8; // 10 experts * 3 stripes * 8 = 240 CTAs -> saturates GB10 & RTX!
        dim3 grid_w2(num_stripes * split_k, total_slots);
        if (experts.latent_dim == 768 && experts.hidden_dim == 4096 && use_w2_lean128() && split_k == 8) {
            const bool sc4_on = use_w2_sc4() && (experts.w2_sc4_pk != nullptr) && (experts.w2_sc4_meta != nullptr);
            const bool sx_on  = use_w2_sx();
            if (sc4_on && sx_on) {
                moe_w2_kmajor_sparse_t1_lean128_k<16, 16, 10, true, true><<<grid_w2, 128, 0, stream>>>(
                    inter_scratch, act_mask_t1, topk_ids, topk_weights,
                    experts.w2_kmajor, out_accum_f32,
                    TOP_K, experts.hidden_dim, experts.latent_dim, split_k, g_moe_stats_ptr,
                    experts.w2_sc4_pk, experts.w2_sc4_meta);
            } else if (sc4_on) {
                moe_w2_kmajor_sparse_t1_lean128_k<16, 16, 10, true, false><<<grid_w2, 128, 0, stream>>>(
                    inter_scratch, act_mask_t1, topk_ids, topk_weights,
                    experts.w2_kmajor, out_accum_f32,
                    TOP_K, experts.hidden_dim, experts.latent_dim, split_k, g_moe_stats_ptr,
                    experts.w2_sc4_pk, experts.w2_sc4_meta);
            } else if (sx_on) {
                moe_w2_kmajor_sparse_t1_lean128_k<16, 16, 10, false, true><<<grid_w2, 128, 0, stream>>>(
                    inter_scratch, act_mask_t1, topk_ids, topk_weights,
                    experts.w2_kmajor, out_accum_f32,
                    TOP_K, experts.hidden_dim, experts.latent_dim, split_k, g_moe_stats_ptr,
                    nullptr, nullptr);
            } else {
                moe_w2_kmajor_sparse_t1_lean128_k<16, 16, 10, false, false><<<grid_w2, 128, 0, stream>>>(
                    inter_scratch, act_mask_t1, topk_ids, topk_weights,
                    experts.w2_kmajor, out_accum_f32,
                    TOP_K, experts.hidden_dim, experts.latent_dim, split_k, g_moe_stats_ptr,
                    nullptr, nullptr);
            }
        } else if (use_w2_wc()) {
            moe_w2_kmajor_sparse_t1_kernel_cutlass<128, true><<<grid_w2, 256, 0, stream>>>(
                inter_scratch, act_mask_t1, topk_ids, topk_weights,
                experts.w2_kmajor, out_accum_f32,
                TOP_K, experts.num_experts, experts.hidden_dim, experts.latent_dim, split_k);
        } else {
            moe_w2_kmajor_sparse_t1_kernel_cutlass<256, false><<<grid_w2, 256, 0, stream>>>(
                inter_scratch, act_mask_t1, topk_ids, topk_weights,
                experts.w2_kmajor, out_accum_f32,
                TOP_K, experts.num_experts, experts.hidden_dim, experts.latent_dim, split_k);
        }
    } else {
        constexpr int WARPS_W2 = 4; // 4 output rows per block -> 192 blocks along N=768
        dim3 grid_w2((experts.latent_dim + WARPS_W2 - 1) / WARPS_W2, total_slots);
        moe_mxfp4_w2_accum_kernel_cutlass<false><<<grid_w2, WARPS_W2 * 32, 0, stream>>>(
            inter_scratch, topk_ids, topk_weights, experts.w2_data, experts.w2_scale,
            out_accum_f32, T, TOP_K, experts.hidden_dim, experts.latent_dim, experts.num_experts);
    }

    int64_t out_numel = static_cast<int64_t>(T) * experts.latent_dim;
    int blocks = static_cast<int>((out_numel + 255) / 256);
    f32_to_bf16_kernel_cutlass<<<blocks, 256, 0, stream>>>(out_accum_f32, out_latent, out_numel);
}

int launch_test_fp4_bf16_lut_parity(cudaStream_t stream) {
    int32_t* d_mm = nullptr;
    NC_CUDA_CHECK(cudaMalloc(&d_mm, sizeof(int32_t)));
    NC_CUDA_CHECK(cudaMemsetAsync(d_mm, 0, sizeof(int32_t), stream));
    test_fp4_lut_parity_kernel_cutlass<<<256, 256, 0, stream>>>(d_mm);
    int32_t h_mm = 0;
    NC_CUDA_CHECK(cudaMemcpyAsync(&h_mm, d_mm, sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
    NC_CUDA_CHECK(cudaStreamSynchronize(stream));
    cudaFree(d_mm);
    return h_mm;
}

int launch_test_qmma_mxf8f4_impulse(cudaStream_t stream) {
    int32_t* d_mm = nullptr;
    NC_CUDA_CHECK(cudaMalloc(&d_mm, sizeof(int32_t)));
    NC_CUDA_CHECK(cudaMemsetAsync(d_mm, 0, sizeof(int32_t), stream));
    test_qmma_mxf8f4_impulse_kernel_cutlass<<<1, 32, 0, stream>>>(d_mm);
    int32_t h_mm = 0;
    NC_CUDA_CHECK(cudaMemcpyAsync(&h_mm, d_mm, sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
    NC_CUDA_CHECK(cudaStreamSynchronize(stream));
    cudaFree(d_mm);
    return h_mm;
}

void repack_w2_to_kmajor_host(
    const uint8_t* w2_src,
    const uint8_t* s2_src,
    W2StripeK32* dst,
    int hidden_dim,
    int latent_dim)
{
    const int num_k_blks  = hidden_dim >> 5;
    const int num_stripes = latent_dim >> 8;
    const size_t row_bytes = static_cast<size_t>(hidden_dim >> 1);
    for (int ns = 0; ns < num_stripes; ++ns) {
        const int n0 = ns << 8;
        for (int kb = 0; kb < num_k_blks; ++kb) {
            W2StripeK32& blk = dst[kb * num_stripes + ns];
            for (int nl = 0; nl < 256; ++nl) {
                blk.scale[nl] = s2_src[static_cast<size_t>(n0 + nl) * num_k_blks + kb];
            }
            const size_t kb_byte_off = static_cast<size_t>(kb) * 16;
            for (int p = 0; p < 128; ++p) {
                const int n_lo = n0 + ((p >> 3) << 4) + (p & 7);
                const int n_hi = n_lo + 8;
                const uint8_t* src_lo = w2_src + static_cast<size_t>(n_lo) * row_bytes + kb_byte_off;
                const uint8_t* src_hi = w2_src + static_cast<size_t>(n_hi) * row_bytes + kb_byte_off;
                for (int b = 0; b < 16; ++b) {
                    uint8_t vlo = src_lo[b];
                    uint8_t vhi = src_hi[b];
                    blk.code[2 * b    ][p] = static_cast<uint8_t>((vlo & 0x0Fu) | ((vhi & 0x0Fu) << 4));
                    blk.code[2 * b + 1][p] = static_cast<uint8_t>((vlo >> 4)    | (vhi & 0xF0u));
                }
            }
        }
    }
}

int launch_test_w2_kmajor_impulse(cudaStream_t stream) {
    int32_t* d_mm = nullptr;
    NC_CUDA_CHECK(cudaMalloc(&d_mm, sizeof(int32_t)));
    NC_CUDA_CHECK(cudaMemsetAsync(d_mm, 0, sizeof(int32_t), stream));
    test_w2_kmajor_impulse_kernel_cutlass<<<1, 32, 0, stream>>>(d_mm);
    int32_t h_mm = 0;
    NC_CUDA_CHECK(cudaMemcpyAsync(&h_mm, d_mm, sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
    NC_CUDA_CHECK(cudaStreamSynchronize(stream));
    cudaFree(d_mm);
    return h_mm;
}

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
    int w2_bn_override)
{
    if (T <= 16) return;
    if (!compact_tile) {
        // Legacy Round 3 baseline path (span grid with m_sub_grid dead CTAs) for clean A/B benchmarking!
        constexpr int TOP_K = 10;
        const int total_slots = T * TOP_K;
        const int E = experts.num_experts;
        const int H = experts.hidden_dim;
        const int L = experts.latent_dim;
        g_cbuf.ensure(total_slots, 1);
        static MoeExpertSpan* d_leg_spans = nullptr;
        if (!d_leg_spans) NC_CUDA_CHECK(cudaMalloc(&d_leg_spans, 512 * sizeof(MoeExpertSpan)));
        const int small_max = qmma_mode ? 0 : MOE_SMALL_MAX_M;
        moe_prefill_bucket_v2_kernel_cutlass<<<1, 256, 0, stream>>>(
            topk_ids, total_slots, E, small_max,
            g_cbuf.d_cur, g_cbuf.d_counts,
            g_cbuf.d_small_ids, g_cbuf.d_small_offs, g_cbuf.d_small_cnts, d_leg_spans);
        moe_prefill_scatter_kernel_cutlass<<<(total_slots + 255) / 256, 256, 0, stream>>>(
            topk_ids, topk_weights, total_slots, TOP_K, E,
            g_cbuf.d_cur, gather_idx_scratch, gather_wt_scratch, g_cbuf.d_slot_to_pos);
        const int w1_nb = (H + 127) / 128;
        const int w2_nb = (L + 127) / 128;
        const bool use_bm96 = (T > 2457);
        const int bm_sel = use_bm96 ? 96 : 64;
        const int m_sub_grid = std::max(1, std::min(4, ((total_slots / std::max(1, E)) * 2 + bm_sel - 1) / bm_sel));
        if (qmma_mode) {
            uint8_t* x_grp_fp8 = reinterpret_cast<uint8_t*>(x_grouped_scratch);
            size_t grp_sc_off  = (static_cast<size_t>(total_slots) * L + 255) & ~size_t(255);
            size_t pre_fp8_off = (grp_sc_off + static_cast<size_t>(total_slots) * (L / 32) + 255) & ~size_t(255);
            size_t pre_sc_off  = (pre_fp8_off + static_cast<size_t>(T) * L + 255) & ~size_t(255);
            uint8_t* x_grp_sc  = x_grp_fp8 + grp_sc_off;
            uint8_t* x_pre_fp8 = x_grp_fp8 + pre_fp8_off;
            uint8_t* x_pre_sc  = x_grp_fp8 + pre_sc_off;
            moe_quantize_x_mxfp8_perm_kernel_cutlass<<<T, 128, 0, stream>>>(x_latent, x_pre_fp8, x_pre_sc, T, L);
            moe_gather_mxfp8_perm_kernel_cutlass<<<total_slots, 128, 0, stream>>>(
                x_pre_fp8, x_pre_sc, gather_idx_scratch, x_grp_fp8, x_grp_sc, total_slots, L);
            uint8_t* inter_fp8 = reinterpret_cast<uint8_t*>(inter_scratch);
            uint8_t* inter_sc  = inter_fp8 + ((static_cast<size_t>(total_slots) * H + 255) & ~size_t(255));
            const int max_tc_e = std::min(E, total_slots);
            if (use_bm96) {
                moe_mxfp4_qmma_kernel_cutlass<96, 128, 8, true><<<dim3(m_sub_grid, w1_nb, max_tc_e), 256, 0, stream>>>(
                    x_grp_fp8, x_grp_sc, g_cbuf.d_counts + 1, d_leg_spans,
                    experts.w1_data, experts.w1_scale, inter_fp8, inter_sc, H, L, clamp_scale, 1.0f / clamp_scale);
                moe_mxfp4_qmma_kernel_cutlass<96, 128, 8, false><<<dim3(m_sub_grid, w2_nb, max_tc_e), 256, 0, stream>>>(
                    inter_fp8, inter_sc, g_cbuf.d_counts + 1, d_leg_spans,
                    experts.w2_data, experts.w2_scale, o_grouped_scratch, nullptr, L, H, 0.0f, 0.0f);
            } else {
                moe_mxfp4_qmma_kernel_cutlass<64, 128, 8, true><<<dim3(m_sub_grid, w1_nb, max_tc_e), 256, 0, stream>>>(
                    x_grp_fp8, x_grp_sc, g_cbuf.d_counts + 1, d_leg_spans,
                    experts.w1_data, experts.w1_scale, inter_fp8, inter_sc, H, L, clamp_scale, 1.0f / clamp_scale);
                moe_mxfp4_qmma_kernel_cutlass<64, 128, 8, false><<<dim3(m_sub_grid, w2_nb, max_tc_e), 256, 0, stream>>>(
                    inter_fp8, inter_sc, g_cbuf.d_counts + 1, d_leg_spans,
                    experts.w2_data, experts.w2_scale, o_grouped_scratch, nullptr, L, H, 0.0f, 0.0f);
            }
        } else {
            moe_gather_latent_kernel_cutlass<<<total_slots, 128, 0, stream>>>(
                x_latent, gather_idx_scratch, x_grouped_scratch, total_slots, L);
            const int max_small = std::min(E, total_slots);
            constexpr int WARPS_S = 4;
            moe_grouped_mxfp4_w1_small_dev_kernel_cutlass<<<dim3((H + WARPS_S - 1) / WARPS_S, max_small), WARPS_S * 32, 0, stream>>>(
                x_grouped_scratch, g_cbuf.d_counts + 0, g_cbuf.d_small_ids, g_cbuf.d_small_offs, g_cbuf.d_small_cnts,
                experts.w1_data, experts.w1_scale, inter_scratch, H, L, clamp_scale, 1.0f / clamp_scale);
            moe_grouped_mxfp4_w2_small_dev_kernel_cutlass<<<dim3((L + WARPS_S - 1) / WARPS_S, max_small), WARPS_S * 32, 0, stream>>>(
                inter_scratch, g_cbuf.d_counts + 0, g_cbuf.d_small_ids, g_cbuf.d_small_offs, g_cbuf.d_small_cnts,
                experts.w2_data, experts.w2_scale, o_grouped_scratch, H, L);
            const int max_tc_e = std::min(E, (total_slots / (MOE_SMALL_MAX_M + 1)) + 1);
            if (use_bm96) {
                moe_mxfp4_tc_v2_kernel_cutlass<96, 128, 8, true><<<dim3(m_sub_grid, w1_nb, max_tc_e), 256, 0, stream>>>(
                    x_grouped_scratch, g_cbuf.d_counts + 1, d_leg_spans,
                    experts.w1_data, experts.w1_scale, inter_scratch, H, L, clamp_scale, 1.0f / clamp_scale);
                moe_mxfp4_tc_v2_kernel_cutlass<96, 128, 8, false><<<dim3(m_sub_grid, w2_nb, max_tc_e), 256, 0, stream>>>(
                    inter_scratch, g_cbuf.d_counts + 1, d_leg_spans,
                    experts.w2_data, experts.w2_scale, o_grouped_scratch, L, H, 0.0f, 0.0f);
            } else {
                moe_mxfp4_tc_v2_kernel_cutlass<64, 128, 8, true><<<dim3(m_sub_grid, w1_nb, max_tc_e), 256, 0, stream>>>(
                    x_grouped_scratch, g_cbuf.d_counts + 1, d_leg_spans,
                    experts.w1_data, experts.w1_scale, inter_scratch, H, L, clamp_scale, 1.0f / clamp_scale);
                moe_mxfp4_tc_v2_kernel_cutlass<64, 128, 8, false><<<dim3(m_sub_grid, w2_nb, max_tc_e), 256, 0, stream>>>(
                    inter_scratch, g_cbuf.d_counts + 1, d_leg_spans,
                    experts.w2_data, experts.w2_scale, o_grouped_scratch, L, H, 0.0f, 0.0f);
            }
        }
        moe_combine_grouped_kernel_cutlass<<<T, 192, 0, stream>>>(
            o_grouped_scratch, g_cbuf.d_slot_to_pos, topk_weights, out_latent, T, TOP_K, L);
        return;
    }
    dispatch_moe_prefill_v4_impl(
        x_latent, topk_ids, topk_weights, experts, inter_scratch, out_latent,
        x_grouped_scratch, o_grouped_scratch, gather_idx_scratch, gather_wt_scratch,
        T, clamp_scale, qmma_mode, pair_epi, cohort_rows, persist_l2, stream, w2_bn_override,
        g_cbuf, /*allow_resize=*/true);
}

void set_moe_w1_2x4_override(int mode) {
    g_moe_w1_2x4_ovr = (mode < 0) ? -1 : (mode != 0 ? 1 : 0);
}
void set_moe_pf_pingpong_override(int mode)    { g_moe_pf_pingpong_ovr = (mode != 0) ? 1 : 0; }
void set_moe_pf_cohort_rows_override(int rows) { g_moe_pf_cohort_rows_ovr = std::max(0, rows); }
void set_moe_pf_fast_glue_override(int mode)   { g_moe_pf_fast_glue_ovr = (mode < 0) ? -1 : (mode != 0 ? 1 : 0); }
void set_moe_pf_r10_fast_override(int mode)    { g_moe_pf_r10_fast_ovr  = (mode < 0) ? -1 : (mode != 0 ? 1 : 0); }

int launch_test_r10_moe_pf_fast_parity(cudaStream_t stream) {
    // Tests W1 TRANS_SC=true + A L2::256B and W2 r10 (all-live m=96, all-live m=37, sparse k_in bits,
    // dead bk fallback n_live=60, empty tile n_live=0) vs R9 kernels -> require 0 bit diffs!
    constexpr int T = 512, E = 8, H = 4096, L = 768, NT = 6, CAP = 640;
    uint32_t rng = 0x10B0E777u;
    auto nx = [&]() { rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5; return rng; };
    std::vector<MoeCohortTile> ht = {
        {0, 0,   0,   96}, // full 96, all live (0xFFFFFFFF)
        {1, 96,  96,  96}, // full 96, all bk live with sparse zero k_in bits
        {2, 192, 192, 37}, // partial m=37, all live
        {3, 229, 229, 96}, // full 96, half bk dead (fallback path)
        {4, 325, 325, 19}, // partial m=19, all bk dead (n_live=0)
        {5, 344, 344, 96}, // full 96, all live (real W1->W2 chained!)
    };
    std::vector<int32_t> h_gidx(T);
    for (int i = 0; i < T; ++i) h_gidx[i] = static_cast<int32_t>(nx() % T);
    std::vector<uint8_t> hA(size_t(T) * L), hAs(size_t(T) * (L / 32));
    for (auto& v : hA) v = static_cast<uint8_t>(nx() & 0x7Fu); // positive finite E4M3
    for (auto& v : hAs) v = static_cast<uint8_t>(124 + (nx() % 4));
    std::vector<uint8_t> hW1(size_t(E) * H * (L / 2)), hW1s(size_t(E) * H * (L / 32));
    for (auto& v : hW1) v = static_cast<uint8_t>(nx() & 0xFFu);
    for (auto& v : hW1s) v = static_cast<uint8_t>(123 + (nx() % 5));
    std::vector<W2StripeK32> hW2(size_t(E) * (H / 32) * (L / 256));
    for (auto& st : hW2) {
        for (int k = 0; k < 32; ++k) for (int p = 0; p < 128; ++p) st.code[k][p] = static_cast<uint8_t>(nx() & 0xFFu);
        for (int n = 0; n < 256; ++n) st.scale[n] = static_cast<uint8_t>(122 + (nx() % 6));
    }
    uint8_t *dA, *dAs, *dW1, *dW1s, *dC0, *dCs0, *dC1, *dCs1;
    W2StripeK32* dW2; __nv_bfloat16 *dO0, *dO1; uint32_t *dmsk0, *dmsk1;
    int32_t *dgidx, *dtcnt; MoeCohortTile* dt;
    NC_CUDA_CHECK(cudaMalloc(&dA, hA.size())); NC_CUDA_CHECK(cudaMemcpy(dA, hA.data(), hA.size(), cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMalloc(&dAs, hAs.size())); NC_CUDA_CHECK(cudaMemcpy(dAs, hAs.data(), hAs.size(), cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMalloc(&dW1, hW1.size())); NC_CUDA_CHECK(cudaMemcpy(dW1, hW1.data(), hW1.size(), cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMalloc(&dW1s, hW1s.size())); NC_CUDA_CHECK(cudaMemcpy(dW1s, hW1s.data(), hW1s.size(), cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMalloc(&dW2, hW2.size() * sizeof(W2StripeK32))); NC_CUDA_CHECK(cudaMemcpy(dW2, hW2.data(), hW2.size() * sizeof(W2StripeK32), cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMalloc(&dC0, size_t(CAP) * H)); NC_CUDA_CHECK(cudaMalloc(&dCs0, size_t(CAP) * (H / 32)));
    NC_CUDA_CHECK(cudaMalloc(&dC1, size_t(CAP) * H)); NC_CUDA_CHECK(cudaMalloc(&dCs1, size_t(CAP) * (H / 32)));
    NC_CUDA_CHECK(cudaMalloc(&dO0, size_t(CAP) * L * 2)); NC_CUDA_CHECK(cudaMalloc(&dO1, size_t(CAP) * L * 2));
    NC_CUDA_CHECK(cudaMalloc(&dmsk0, size_t(NT) * (H / 32) * 4)); NC_CUDA_CHECK(cudaMalloc(&dmsk1, size_t(NT) * (H / 32) * 4));
    NC_CUDA_CHECK(cudaMalloc(&dgidx, h_gidx.size() * 4)); NC_CUDA_CHECK(cudaMemcpy(dgidx, h_gidx.data(), h_gidx.size() * 4, cudaMemcpyHostToDevice));
    int tcnt = NT;
    NC_CUDA_CHECK(cudaMalloc(&dtcnt, 4)); NC_CUDA_CHECK(cudaMemcpy(dtcnt, &tcnt, 4, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMalloc(&dt, ht.size() * sizeof(MoeCohortTile))); NC_CUDA_CHECK(cudaMemcpy(dt, ht.data(), ht.size() * sizeof(MoeCohortTile), cudaMemcpyHostToDevice));

    cudaFuncSetAttribute(moe_mxfp4_qmma_w1_2x4_k<96, true, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(moe_mxfp4_qmma_w1_2x4_k<96, true, true>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(moe_w2_kmajor_qmma_tiles_bn128_k<96, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(moe_w2_kmajor_qmma_tiles_bn128_r10_k<96>,   cudaFuncAttributePreferredSharedMemoryCarveout, 100);

    // 1. W1 TRANS_SC=false vs true
    moe_mxfp4_qmma_w1_2x4_k<96, true, false><<<dim3(H / 128, 6), 256, 0, stream>>>(
        dA, dAs, nullptr, dtcnt, dt, dW1, dW1s, dC0, dCs0, H, L, 16.0f, 1.0f / 16.0f, dmsk0, dgidx, CAP);
    moe_mxfp4_qmma_w1_2x4_k<96, true, true><<<dim3(H / 128, 6), 256, 0, stream>>>(
        dA, dAs, nullptr, dtcnt, dt, dW1, dW1s, dC1, dCs1, H, L, 16.0f, 1.0f / 16.0f, dmsk1, dgidx, CAP);
    NC_CUDA_CHECK(cudaStreamSynchronize(stream));

    int diffs = 0;
    std::vector<uint8_t> c0(size_t(CAP) * H), c1(size_t(CAP) * H), s0(size_t(CAP) * 128), s1(size_t(CAP) * 128);
    std::vector<uint32_t> m0(NT * 128), m1(NT * 128);
    NC_CUDA_CHECK(cudaMemcpy(c0.data(), dC0, c0.size(), cudaMemcpyDeviceToHost));
    NC_CUDA_CHECK(cudaMemcpy(c1.data(), dC1, c1.size(), cudaMemcpyDeviceToHost));
    NC_CUDA_CHECK(cudaMemcpy(s0.data(), dCs0, s0.size(), cudaMemcpyDeviceToHost));
    NC_CUDA_CHECK(cudaMemcpy(s1.data(), dCs1, s1.size(), cudaMemcpyDeviceToHost));
    NC_CUDA_CHECK(cudaMemcpy(m0.data(), dmsk0, m0.size() * 4, cudaMemcpyDeviceToHost));
    NC_CUDA_CHECK(cudaMemcpy(m1.data(), dmsk1, m1.size() * 4, cudaMemcpyDeviceToHost));
    for (int ti = 0; ti < NT; ++ti) {
        for (int b = 0; b < 128; ++b) if (m0[ti * 128 + b] != m1[ti * 128 + b]) ++diffs;
        for (int r = 0; r < ht[ti].m_cnt; ++r) {
            int row = ht[ti].inter_row + r;
            for (int k = 0; k < H; ++k) if (c0[size_t(row) * H + k] != c1[size_t(row) * H + k]) ++diffs;
            for (int kb = 0; kb < 128; ++kb) {
                if (s0[size_t(row) * 128 + kb] != s1[(size_t(kb >> 2) * CAP + row) * 4 + (kb & 3)]) ++diffs;
            }
        }
    }

    // 2. Construct exact tile masks exercising all 5 W2 scenarios (incl. sparse k_in bits zeroed in c0/c1!)
    std::vector<uint32_t> hm(NT * 128, 0xFFFFFFFFu);
    for (int bk = 0; bk < 128; ++bk) {
        hm[1 * 128 + bk] = 0x55555555u | (1u << (bk & 31)); // all bk live, ~half k_in bits zero!
        hm[3 * 128 + bk] = (bk & 1) ? 0x0F0F0F0Fu : 0u;     // half bk dead (n_live=64 fallback!)
        hm[4 * 128 + bk] = 0u;                              // empty tile (n_live=0!)
    }
    // Zero activations wherever hm bit is 0 so tile_mask accurately reflects W1 output!
    for (int ti : {1, 3, 4}) {
        for (int bk = 0; bk < 128; ++bk) {
            uint32_t m = hm[ti * 128 + bk];
            for (int kk = 0; kk < 32; ++kk) {
                if ((m & (1u << kk)) == 0u) {
                    for (int r = 0; r < ht[ti].m_cnt; ++r) {
                        int row = ht[ti].inter_row + r;
                        c0[size_t(row) * H + bk * 32 + kk] = 0u;
                        c1[size_t(row) * H + bk * 32 + kk] = 0u;
                    }
                }
            }
        }
    }
    // Force tile 0/2/5 mask to 0xFFFFFFFFu for W2 fast-path check while keeping real W1 values (note tile 5 already real!)
    for (int ti : {0, 2}) for (int bk = 0; bk < 128; ++bk) hm[ti * 128 + bk] = 0xFFFFFFFFu;
    for (int bk = 0; bk < 128; ++bk) hm[5 * 128 + bk] = m0[5 * 128 + bk];

    NC_CUDA_CHECK(cudaMemcpy(dC0, c0.data(), c0.size(), cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(dC1, c1.data(), c1.size(), cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(dmsk0, hm.data(), hm.size() * 4, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemsetAsync(dO0, 0, size_t(CAP) * L * 2, stream));
    NC_CUDA_CHECK(cudaMemsetAsync(dO1, 0, size_t(CAP) * L * 2, stream));

    moe_w2_kmajor_qmma_tiles_bn128_k<96, true><<<dim3(L / 128, 6), 256, 0, stream>>>(
        dC0, dCs0, nullptr, dtcnt, dt, dW2, dO0, L, H, dmsk0);
    moe_w2_kmajor_qmma_tiles_bn128_r10_k<96><<<dim3(L / 128, 6), 256, 0, stream>>>(
        dC1, dCs1, nullptr, dtcnt, dt, dW2, dO1, L, H, dmsk0, CAP);
    NC_CUDA_CHECK(cudaStreamSynchronize(stream));
    std::vector<uint16_t> o0(size_t(CAP) * L), o1(size_t(CAP) * L);
    NC_CUDA_CHECK(cudaMemcpy(o0.data(), dO0, o0.size() * 2, cudaMemcpyDeviceToHost));
    NC_CUDA_CHECK(cudaMemcpy(o1.data(), dO1, o1.size() * 2, cudaMemcpyDeviceToHost));
    for (int ti = 0; ti < NT; ++ti) {
        for (int r = 0; r < ht[ti].m_cnt; ++r) {
            int row = ht[ti].global_row + r;
            for (int c = 0; c < L; ++c) {
                if (o0[size_t(row) * L + c] != o1[size_t(row) * L + c]) ++diffs;
            }
        }
    }

    cudaFree(dA); cudaFree(dAs); cudaFree(dW1); cudaFree(dW1s); cudaFree(dW2);
    cudaFree(dC0); cudaFree(dCs0); cudaFree(dC1); cudaFree(dCs1);
    cudaFree(dO0); cudaFree(dO1); cudaFree(dmsk0); cudaFree(dmsk1);
    cudaFree(dgidx); cudaFree(dtcnt); cudaFree(dt);
    return diffs;
}

int launch_test_r9_moe_glue_parity(cudaStream_t stream) {
    constexpr int T = 8193, E = 512, TOP_K = 10, L = 768, SLOTS = T * TOP_K, BM = 96, CR = 1792;
    constexpr int NC = (SLOTS + CR - 1) / CR;
    int diffs = 0;
    uint32_t rng = 0x99B0E111u;
    auto nx = [&]() { rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5; return rng; };
    std::vector<int32_t> htk(SLOTS), hs2p(SLOTS);
    std::vector<float> htw(SLOTS);
    // Deliberately put >CR (2500) slots onto expert 17 to test multi-cohort span!
    for (int i = 0; i < SLOTS; ++i) {
        htk[i] = (i < 2500) ? 17 : static_cast<int32_t>(nx() % E);
        hs2p[i] = i;
        htw[i] = 0.01f * static_cast<float>(1 + (nx() % 20));
    }
    for (int i = SLOTS - 1; i > 0; --i) std::swap(hs2p[i], hs2p[nx() % (i + 1)]);
    std::vector<__nv_bfloat16> hog(size_t(SLOTS) * L);
    for (auto& v : hog) v = __float2bfloat16((static_cast<float>(nx() % 2001u) - 1000.0f) * 0.001f);

    int32_t *dtk, *ds2p, *dhist, *dc0, *dc1, *dn0, *dn1, *dsi, *dso, *dsc, *dcs0, *dcs1, *dcc0, *dcc1;
    MoeCohortTile *dt0, *dt1; float *dtw; __nv_bfloat16 *dog, *do0, *do1;
    NC_CUDA_CHECK(cudaMalloc(&dtk, SLOTS * 4)); NC_CUDA_CHECK(cudaMemcpy(dtk, htk.data(), SLOTS * 4, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMalloc(&ds2p, SLOTS * 4)); NC_CUDA_CHECK(cudaMemcpy(ds2p, hs2p.data(), SLOTS * 4, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMalloc(&dtw, SLOTS * 4)); NC_CUDA_CHECK(cudaMemcpy(dtw, htw.data(), SLOTS * 4, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMalloc(&dhist, E * 4)); NC_CUDA_CHECK(cudaMemset(dhist, 0, E * 4));
    NC_CUDA_CHECK(cudaMalloc(&dc0, E * 4)); NC_CUDA_CHECK(cudaMalloc(&dc1, E * 4));
    NC_CUDA_CHECK(cudaMalloc(&dn0, 16)); NC_CUDA_CHECK(cudaMalloc(&dn1, 16));
    NC_CUDA_CHECK(cudaMalloc(&dsi, E * 4)); NC_CUDA_CHECK(cudaMalloc(&dso, E * 4)); NC_CUDA_CHECK(cudaMalloc(&dsc, E * 4));
    NC_CUDA_CHECK(cudaMalloc(&dcs0, NC * 4)); NC_CUDA_CHECK(cudaMalloc(&dcs1, NC * 4));
    NC_CUDA_CHECK(cudaMalloc(&dcc0, NC * 4)); NC_CUDA_CHECK(cudaMalloc(&dcc1, NC * 4));
    NC_CUDA_CHECK(cudaMalloc(&dt0, 4096 * sizeof(MoeCohortTile))); NC_CUDA_CHECK(cudaMalloc(&dt1, 4096 * sizeof(MoeCohortTile)));
    NC_CUDA_CHECK(cudaMalloc(&dog, hog.size() * 2)); NC_CUDA_CHECK(cudaMemcpy(dog, hog.data(), hog.size() * 2, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMalloc(&do0, size_t(T) * L * 2)); NC_CUDA_CHECK(cudaMalloc(&do1, size_t(T) * L * 2));

    moe_prefill_bucket_cohort_kernel_cutlass<<<1, 256, 0, stream>>>(dtk, SLOTS, E, 0, BM, CR, NC, dc0, dn0, dsi, dso, dsc, dt0, dcs0, dcc0);
    moe_prefill_bucket_hist_k<<<48, 256, 0, stream>>>(dtk, SLOTS, E, dhist);
    moe_prefill_bucket_emit_par_k<<<1, 256, 0, stream>>>(dhist, E, 0, BM, CR, NC, dc1, dn1, dsi, dso, dsc, dt1, dcs1, dcc1);
    moe_combine_grouped_kernel_cutlass<<<T, 192, 0, stream>>>(dog, ds2p, dtw, do0, T, TOP_K, L);
    moe_combine_grouped_vec8_2x96_k<<<(T + 1) / 2, 192, 0, stream>>>(dog, ds2p, dtw, do1, T, L);
    NC_CUDA_CHECK(cudaStreamSynchronize(stream));

    int32_t n0[2], n1[2];
    NC_CUDA_CHECK(cudaMemcpy(n0, dn0, 8, cudaMemcpyDeviceToHost));
    NC_CUDA_CHECK(cudaMemcpy(n1, dn1, 8, cudaMemcpyDeviceToHost));
    if (n0[0] != n1[0] || n0[1] != n1[1]) ++diffs;
    std::vector<MoeCohortTile> t0(n0[1]), t1(n0[1]);
    NC_CUDA_CHECK(cudaMemcpy(t0.data(), dt0, t0.size() * sizeof(MoeCohortTile), cudaMemcpyDeviceToHost));
    NC_CUDA_CHECK(cudaMemcpy(t1.data(), dt1, t1.size() * sizeof(MoeCohortTile), cudaMemcpyDeviceToHost));
    for (int i = 0; i < n0[1]; ++i) if (std::memcmp(&t0[i], &t1[i], sizeof(MoeCohortTile)) != 0) ++diffs;
    std::vector<int32_t> cs0(NC), cs1(NC), cc0(NC), cc1(NC), cur0(E), cur1(E);
    NC_CUDA_CHECK(cudaMemcpy(cs0.data(), dcs0, NC * 4, cudaMemcpyDeviceToHost));
    NC_CUDA_CHECK(cudaMemcpy(cs1.data(), dcs1, NC * 4, cudaMemcpyDeviceToHost));
    NC_CUDA_CHECK(cudaMemcpy(cc0.data(), dcc0, NC * 4, cudaMemcpyDeviceToHost));
    NC_CUDA_CHECK(cudaMemcpy(cc1.data(), dcc1, NC * 4, cudaMemcpyDeviceToHost));
    NC_CUDA_CHECK(cudaMemcpy(cur0.data(), dc0, E * 4, cudaMemcpyDeviceToHost));
    NC_CUDA_CHECK(cudaMemcpy(cur1.data(), dc1, E * 4, cudaMemcpyDeviceToHost));
    for (int i = 0; i < NC; ++i) if (cs0[i] != cs1[i] || cc0[i] != cc1[i]) ++diffs;
    for (int i = 0; i < E; ++i) if (cur0[i] != cur1[i]) ++diffs;
    std::vector<uint16_t> o0(size_t(T) * L), o1(size_t(T) * L);
    NC_CUDA_CHECK(cudaMemcpy(o0.data(), do0, o0.size() * 2, cudaMemcpyDeviceToHost));
    NC_CUDA_CHECK(cudaMemcpy(o1.data(), do1, o1.size() * 2, cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < o0.size(); ++i) if (o0[i] != o1[i]) ++diffs;

    // Verify d_hist was cleanly reset to 0 for reuse
    std::vector<int32_t> hh(E);
    NC_CUDA_CHECK(cudaMemcpy(hh.data(), dhist, E * 4, cudaMemcpyDeviceToHost));
    for (int i = 0; i < E; ++i) if (hh[i] != 0) ++diffs;

    cudaFree(dtk); cudaFree(ds2p); cudaFree(dtw); cudaFree(dhist); cudaFree(dc0); cudaFree(dc1);
    cudaFree(dn0); cudaFree(dn1); cudaFree(dsi); cudaFree(dso); cudaFree(dsc);
    cudaFree(dcs0); cudaFree(dcs1); cudaFree(dcc0); cudaFree(dcc1); cudaFree(dt0); cudaFree(dt1);
    cudaFree(dog); cudaFree(do0); cudaFree(do1);
    return diffs;
}

// Test-only deterministic split-indexed W2 oracle (Astra §4 / R10 P0 fix):
// Uses exact K-major [expert][bk][n_stripe] layout and preserved original top-k route rank!
__global__ void moe_w2_det_split_oracle_k(
    const __nv_bfloat16* __restrict__ inter_in,
    const uint32_t* __restrict__ act_mask,
    const int32_t* __restrict__ uniq_ids,
    const int32_t* __restrict__ uniq_offs,
    const int32_t* __restrict__ uniq_cnts,
    const int32_t* __restrict__ gather_tok,
    const int32_t* __restrict__ gather_rank,
    const float* __restrict__ gather_wt,
    const W2StripeK32* __restrict__ w2_kmajor,
    float* __restrict__ partials, // [T, TOP_K, split_k, L]
    int num_uniq, int hidden_dim, int latent_dim, int split_k, int top_k)
{
    int ui = blockIdx.y;
    if (ui >= num_uniq) return;
    int expert_id = uniq_ids[ui], off = uniq_offs[ui], cnt = uniq_cnts[ui];
    int num_stripes = latent_dim >> 8;
    int sp = blockIdx.x / num_stripes, n_stripe = blockIdx.x - sp * num_stripes;
    int tid = threadIdx.x;
    int n_lo = ((tid >> 3) << 4) | (tid & 7), n_hi = n_lo + 8;
    int n_abs_lo = (n_stripe << 8) + n_lo, n_abs_hi = n_abs_lo + 8;
    int num_bk = hidden_dim >> 5;
    int bk_start = (sp * num_bk) / split_k, bk_end = ((sp + 1) * num_bk) / split_k;
    int64_t exp_base = static_cast<int64_t>(expert_id) * num_bk * num_stripes;
    for (int m = 0; m < cnt; ++m) {
        int slot = off + m;
        int tok = gather_tok[slot];
        int rank = gather_rank[slot];
        float wt = gather_wt[slot];
        float acc_lo = 0.0f, acc_hi = 0.0f;
        for (int bk = bk_start; bk < bk_end; ++bk) {
            uint32_t msk = act_mask[static_cast<int64_t>(slot) * num_bk + bk];
            if (msk == 0u) continue;
            const W2StripeK32& st = w2_kmajor[exp_base + static_cast<int64_t>(bk) * num_stripes + n_stripe];
            float sc_lo = ue8m0_to_float(st.scale[n_lo]);
            float sc_hi = ue8m0_to_float(st.scale[n_hi]);
            for (int kk = 0; kk < 32; ++kk) {
                if ((msk & (1u << kk)) == 0u) continue;
                float2 wf = decode_fp4x2_hw(st.code[kk][tid]);
                float xv = __bfloat162float(inter_in[static_cast<int64_t>(slot) * hidden_dim + bk * 32 + kk]);
                acc_lo = fmaf(wf.x * sc_lo, xv, acc_lo);
                acc_hi = fmaf(wf.y * sc_hi, xv, acc_hi);
            }
        }
        size_t base = (static_cast<size_t>(tok) * top_k + rank) * split_k + sp;
        partials[base * latent_dim + n_abs_lo] = acc_lo * wt;
        partials[base * latent_dim + n_abs_hi] = acc_hi * wt;
    }
}

int launch_test_r9_w2_det_oracle(cudaStream_t stream) {
    // R10 P0 fix (Astra §2): exercises real dedup + preserved route ranks, all 10R routes,
    // nonuniform FP4 codes & UE8M0 scales, cnt=1..6 (>4 tokens/expert!), empty splits, AND
    // validates the active lean128 SC4+SX specialization (plus an independent CPU double check!).
    constexpr int T = 8, E = 24, H = 4096, L = 768, TOP_K = 10, SLOTS = T * TOP_K, SK = 8;
    const int num_bk = H / 32, num_stripes = L / 256;
    uint32_t rng = 0xA57A4001u;
    auto nx = [&]() { rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5; return rng; };

    std::vector<int32_t> h_tk(SLOTS);
    std::vector<float> h_tw(SLOTS);
    // Guarantee experts with cnt=6, 5, 4, 3, 2, 1 across all 80 routes (all routes occupied, unique per token!)
    for (int t = 0; t < T; ++t) {
        std::vector<int> chosen;
        if (t < 6) chosen.push_back(3); // cnt = 6 (>4!)
        if (t < 5) chosen.push_back(5); // cnt = 5 (>4!)
        if (t < 4) chosen.push_back(6); // cnt = 4
        if (t < 3) chosen.push_back(4); // cnt = 3
        if (t < 2) chosen.push_back(2); // cnt = 2
        if (t < 1) chosen.push_back(1); // cnt = 1
        int cand = 7 + t;
        while (static_cast<int>(chosen.size()) < TOP_K) {
            int e = (cand++ * 5 + t) % E;
            if (e <= 6) e = 7 + (e % (E - 7));
            if (std::find(chosen.begin(), chosen.end(), e) == chosen.end()) chosen.push_back(e);
        }
        for (int r = 0; r < TOP_K; ++r) {
            h_tk[t * TOP_K + r] = chosen[r];
            h_tw[t * TOP_K + r] = 0.02f * static_cast<float>(1 + ((t * 7 + r * 3) % 13));
        }
    }

    std::vector<__nv_bfloat16> h_in(size_t(SLOTS) * H, __float2bfloat16(0.0f));
    std::vector<uint32_t> h_msk(size_t(SLOTS) * num_bk, 0u);
    for (int s = 0; s < SLOTS; ++s) {
        for (int bk = 0; bk < num_bk; ++bk) {
            // Deliberately leave split 1 (bk 16..31) and random blocks completely empty!
            if ((bk >= 16 && bk < 32) || (nx() & 3u) == 0u) continue;
            uint32_t m = nx() & 0x35A70F1Du;
            if (m == 0u) m = (1u << (s & 31));
            h_msk[size_t(s) * num_bk + bk] = m;
            for (int kk = 0; kk < 32; ++kk) {
                if (m & (1u << kk)) {
                    h_in[size_t(s) * H + bk * 32 + kk] =
                        __float2bfloat16((static_cast<int>(nx() % 201u) - 100) * 0.01f);
                }
            }
        }
    }

    // Build nonuniform K-major weights [E][bk][ns] AND matching w2_sc4_pk/meta [E][ns][bk]
    std::vector<W2StripeK32> hw(size_t(E) * num_bk * num_stripes);
    std::vector<uint8_t> h_sc4_pk(size_t(E) * num_stripes * num_bk * 128);
    std::vector<uint32_t> h_sc4_meta(size_t(E) * num_stripes * num_bk);
    for (int e = 0; e < E; ++e) {
        for (int bk = 0; bk < num_bk; ++bk) {
            for (int ns = 0; ns < num_stripes; ++ns) {
                W2StripeK32& st = hw[(size_t(e) * num_bk + bk) * num_stripes + ns];
                for (int kk = 0; kk < 32; ++kk) {
                    for (int p = 0; p < 128; ++p) {
                        st.code[kk][p] = static_cast<uint8_t>(nx() & 0xFFu);
                    }
                }
                uint8_t mn = static_cast<uint8_t>(120 + (nx() % 8));
                for (int nl = 0; nl < 256; ++nl) {
                    st.scale[nl] = static_cast<uint8_t>(mn + (nx() % 12)); // range <= 11 <= 15
                }
                uint8_t actual_mn = st.scale[0];
                for (int nl = 1; nl < 256; ++nl) if (st.scale[nl] < actual_mn) actual_mn = st.scale[nl];
                size_t sidx = (size_t(e) * num_stripes + ns) * num_bk + bk;
                h_sc4_meta[sidx] = static_cast<uint32_t>(actual_mn);
                uint8_t* dst128 = h_sc4_pk.data() + sidx * 128;
                for (int t = 0; t < 128; ++t) {
                    int nlo = ((t >> 3) << 4) | (t & 7);
                    int nhi = nlo + 8;
                    dst128[t] = static_cast<uint8_t>((st.scale[nlo] - actual_mn) | ((st.scale[nhi] - actual_mn) << 4));
                }
            }
        }
    }

    int32_t *d_tk, *d_nu, *d_ids, *d_offs, *d_cnts, *d_gtok, *d_grank, *d_nt4, *d_t4i, *d_t4o, *d_t4c;
    float *d_tw, *d_gwt, *d_ref, *d_ref2, *d_prod, *d_dum_acc;
    __nv_bfloat16 *d_in; uint32_t *d_msk, *d_sc4_meta; uint8_t *d_sc4_pk; W2StripeK32 *d_w;
    size_t part_n = size_t(T) * TOP_K * SK * L;
    NC_CUDA_CHECK(cudaMalloc(&d_tk, SLOTS * 4)); NC_CUDA_CHECK(cudaMemcpy(d_tk, h_tk.data(), SLOTS * 4, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMalloc(&d_tw, SLOTS * 4)); NC_CUDA_CHECK(cudaMemcpy(d_tw, h_tw.data(), SLOTS * 4, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMalloc(&d_nu, 4));
    NC_CUDA_CHECK(cudaMalloc(&d_ids, 512 * 4)); NC_CUDA_CHECK(cudaMalloc(&d_offs, 512 * 4)); NC_CUDA_CHECK(cudaMalloc(&d_cnts, 512 * 4));
    NC_CUDA_CHECK(cudaMalloc(&d_gtok, 512 * 4)); NC_CUDA_CHECK(cudaMalloc(&d_grank, 512 * 4)); NC_CUDA_CHECK(cudaMalloc(&d_gwt, 512 * 4));
    NC_CUDA_CHECK(cudaMalloc(&d_nt4, 4));
    NC_CUDA_CHECK(cudaMalloc(&d_t4i, 512 * 4)); NC_CUDA_CHECK(cudaMalloc(&d_t4o, 512 * 4)); NC_CUDA_CHECK(cudaMalloc(&d_t4c, 512 * 4));
    NC_CUDA_CHECK(cudaMalloc(&d_dum_acc, size_t(T) * L * 4));
    NC_CUDA_CHECK(cudaMalloc(&d_in, h_in.size() * 2)); NC_CUDA_CHECK(cudaMemcpy(d_in, h_in.data(), h_in.size() * 2, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMalloc(&d_msk, h_msk.size() * 4)); NC_CUDA_CHECK(cudaMemcpy(d_msk, h_msk.data(), h_msk.size() * 4, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMalloc(&d_w, hw.size() * sizeof(W2StripeK32))); NC_CUDA_CHECK(cudaMemcpy(d_w, hw.data(), hw.size() * sizeof(W2StripeK32), cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMalloc(&d_sc4_pk, h_sc4_pk.size())); NC_CUDA_CHECK(cudaMemcpy(d_sc4_pk, h_sc4_pk.data(), h_sc4_pk.size(), cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMalloc(&d_sc4_meta, h_sc4_meta.size() * 4)); NC_CUDA_CHECK(cudaMemcpy(d_sc4_meta, h_sc4_meta.data(), h_sc4_meta.size() * 4, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMalloc(&d_ref, part_n * 4)); NC_CUDA_CHECK(cudaMemsetAsync(d_ref, 0, part_n * 4, stream));
    NC_CUDA_CHECK(cudaMalloc(&d_ref2, part_n * 4)); NC_CUDA_CHECK(cudaMemsetAsync(d_ref2, 0, part_n * 4, stream));
    NC_CUDA_CHECK(cudaMalloc(&d_prod, size_t(T) * L * 4)); NC_CUDA_CHECK(cudaMemsetAsync(d_prod, 0, size_t(T) * L * 4, stream));

    // Real dedup kernel populates unique + t4 descriptors AND preserves exact original route rank!
    moe_dedup_small_batch_kernel_cutlass<false><<<1, 256, 0, stream>>>(
        d_tk, d_tw, d_nu, d_ids, d_offs, d_cnts, d_gtok, d_gwt, d_dum_acc, nullptr,
        T, TOP_K, E, L, d_nt4, d_t4i, d_t4o, d_t4c, nullptr, nullptr, nullptr, nullptr, nullptr, d_grank);
    NC_CUDA_CHECK(cudaStreamSynchronize(stream));
    int h_nu = 0, h_nt4 = 0;
    NC_CUDA_CHECK(cudaMemcpy(&h_nu, d_nu, 4, cudaMemcpyDeviceToHost));
    NC_CUDA_CHECK(cudaMemcpy(&h_nt4, d_nt4, 4, cudaMemcpyDeviceToHost));
    int bad = 0;
    if (h_nu <= 0 || h_nt4 <= h_nu) ++bad; // must have split cnt=5,6 experts into >=2 t4 tiles!

    dim3 g_ref(num_stripes * SK, h_nu);
    dim3 g_prod(num_stripes * SK, SLOTS);
    moe_w2_det_split_oracle_k<<<g_ref, 128, 0, stream>>>(
        d_in, d_msk, d_ids, d_offs, d_cnts, d_gtok, d_grank, d_gwt, d_w, d_ref, h_nu, H, L, SK, TOP_K);
    moe_w2_det_split_oracle_k<<<g_ref, 128, 0, stream>>>(
        d_in, d_msk, d_ids, d_offs, d_cnts, d_gtok, d_grank, d_gwt, d_w, d_ref2, h_nu, H, L, SK, TOP_K);
    // Active production lean128 SC4+SX specialization!
    moe_w2_kmajor_sparse_dedup_lean128_k<4, 16, 16, 8, false, true, true><<<g_prod, 128, 0, stream>>>(
        d_in, d_msk, d_nt4, d_t4i, d_t4o, d_t4c, d_gtok, d_gwt, d_w, d_prod, H, L, SK, nullptr, d_sc4_pk, d_sc4_meta);
    NC_CUDA_CHECK(cudaStreamSynchronize(stream));

    std::vector<float> hp(part_n), ho(size_t(T) * L);
    std::vector<uint32_t> u0(part_n), u1(part_n);
    std::vector<int32_t> h_ids(h_nu), h_offs(h_nu), h_cnts(h_nu), h_gtok(SLOTS), h_grank(SLOTS);
    NC_CUDA_CHECK(cudaMemcpy(hp.data(), d_ref, part_n * 4, cudaMemcpyDeviceToHost));
    NC_CUDA_CHECK(cudaMemcpy(ho.data(), d_prod, ho.size() * 4, cudaMemcpyDeviceToHost));
    NC_CUDA_CHECK(cudaMemcpy(u0.data(), d_ref, part_n * 4, cudaMemcpyDeviceToHost));
    NC_CUDA_CHECK(cudaMemcpy(u1.data(), d_ref2, part_n * 4, cudaMemcpyDeviceToHost));
    NC_CUDA_CHECK(cudaMemcpy(h_ids.data(), d_ids, h_nu * 4, cudaMemcpyDeviceToHost));
    NC_CUDA_CHECK(cudaMemcpy(h_offs.data(), d_offs, h_nu * 4, cudaMemcpyDeviceToHost));
    NC_CUDA_CHECK(cudaMemcpy(h_cnts.data(), d_cnts, h_nu * 4, cudaMemcpyDeviceToHost));
    NC_CUDA_CHECK(cudaMemcpy(h_gtok.data(), d_gtok, SLOTS * 4, cudaMemcpyDeviceToHost));
    NC_CUDA_CHECK(cudaMemcpy(h_grank.data(), d_grank, SLOTS * 4, cudaMemcpyDeviceToHost));

    // Verify all 80 (tok, rank) pairs are uniquely represented and match original topk_ids & weights!
    std::vector<int> seen(SLOTS, 0);
    for (int ui = 0; ui < h_nu; ++ui) {
        int e = h_ids[ui];
        for (int m = 0; m < h_cnts[ui]; ++m) {
            int slot = h_offs[ui] + m;
            int tok = h_gtok[slot], rank = h_grank[slot];
            if (tok < 0 || tok >= T || rank < 0 || rank >= TOP_K) { ++bad; continue; }
            if (seen[tok * TOP_K + rank]++) ++bad;
            if (h_tk[tok * TOP_K + rank] != e) ++bad;
        }
    }
    for (int i = 0; i < SLOTS; ++i) if (seen[i] != 1) ++bad;

    // Self-determinism of oracle partials (0 bit diffs)
    for (size_t i = 0; i < part_n; ++i) if (u0[i] != u1[i]) ++bad;

    // Fixed-order reduction vs active lean128 SC4+SX output (IEEE-754 cancellation-aware bound!)
    double max_abs = 0.0, max_rel = 0.0, max_srel = 0.0;
    for (int t = 0; t < T; ++t) {
        for (int n = 0; n < L; ++n) {
            double ref = 0.0, sum_abs = 0.0;
            for (int r = 0; r < TOP_K; ++r) {
                for (int sp = 0; sp < SK; ++sp) {
                    double pv = static_cast<double>(hp[((size_t(t) * TOP_K + r) * SK + sp) * L + n]);
                    ref += pv;
                    sum_abs += std::abs(pv);
                }
            }
            double got = static_cast<double>(ho[size_t(t) * L + n]);
            double ae = std::abs(ref - got);
            double denom = std::max(1.0, std::max(std::abs(ref), std::abs(got)));
            double sdenom = std::max(1.0, sum_abs);
            if (ae > max_abs) max_abs = ae;
            if (ae / denom > max_rel) max_rel = ae / denom;
            if (ae / sdenom > max_srel) max_srel = ae / sdenom;
            if (ae > std::max(2e-4, 1e-5 * sdenom)) {
                if (bad < 5) std::printf("    [70C diff] t=%d n=%d ref=%.6f got=%.6f sum_abs=%.2f ae=%.3e\n", t, n, ref, got, sum_abs, ae);
                ++bad;
            }
        }
    }

    // Independent CPU double spot-check across 8 random (t, n) outputs directly from raw h_tk/hw/h_in/h_msk
    static const float fp4_lut[16] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
                                      -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};
    std::vector<int> slot_of_tr(SLOTS, -1);
    for (int ui = 0; ui < h_nu; ++ui) {
        for (int m = 0; m < h_cnts[ui]; ++m) {
            int s = h_offs[ui] + m;
            if (h_gtok[s] >= 0 && h_gtok[s] < T && h_grank[s] >= 0 && h_grank[s] < TOP_K)
                slot_of_tr[h_gtok[s] * TOP_K + h_grank[s]] = s;
        }
    }
    for (int c = 0; c < 8; ++c) {
        int t = c % T;
        int n = (c * 97 + 13) % L;
        int ns = n >> 8, nl = n & 255;
        int grp = nl >> 4, in16 = nl & 15;
        int p = (grp << 3) | (in16 & 7);
        bool is_hi = (in16 >= 8);
        double cpu_ref = 0.0;
        for (int r = 0; r < TOP_K; ++r) {
            int e = h_tk[t * TOP_K + r];
            int s = slot_of_tr[t * TOP_K + r];
            float wt = h_tw[t * TOP_K + r];
            if (s < 0) { ++bad; continue; }
            double acc = 0.0;
            for (int bk = 0; bk < num_bk; ++bk) {
                uint32_t msk = h_msk[size_t(s) * num_bk + bk];
                if (msk == 0u) continue;
                const W2StripeK32& st = hw[(size_t(e) * num_bk + bk) * num_stripes + ns];
                float sc = std::ldexp(1.0f, static_cast<int>(st.scale[nl]) - 127);
                for (int kk = 0; kk < 32; ++kk) {
                    if ((msk & (1u << kk)) == 0u) continue;
                    uint8_t byte = st.code[kk][p];
                    int nib = is_hi ? (byte >> 4) : (byte & 0xF);
                    float xv = __bfloat162float(h_in[size_t(s) * H + bk * 32 + kk]);
                    acc += static_cast<double>(fp4_lut[nib] * sc) * static_cast<double>(xv);
                }
            }
            cpu_ref += acc * static_cast<double>(wt);
        }
        double got = static_cast<double>(ho[size_t(t) * L + n]);
        double sabs = 0.0;
        for (int r = 0; r < TOP_K; ++r)
            for (int sp = 0; sp < SK; ++sp)
                sabs += std::abs(static_cast<double>(hp[((size_t(t) * TOP_K + r) * SK + sp) * L + n]));
        if (std::abs(cpu_ref - got) > std::max(2e-4, 1e-5 * std::max(1.0, sabs))) {
            std::printf("    [70C cpu diff] t=%d n=%d cpu=%.6f got=%.6f sabs=%.2f\n", t, n, cpu_ref, got, sabs);
            ++bad;
        }
    }
    std::printf("    [70C detail] nu=%d nt4=%d max_abs=%.3e max_rel=%.3e max_sum_rel=%.3e\n", h_nu, h_nt4, max_abs, max_rel, max_srel);

    cudaFree(d_tk); cudaFree(d_tw); cudaFree(d_nu);
    cudaFree(d_ids); cudaFree(d_offs); cudaFree(d_cnts);
    cudaFree(d_gtok); cudaFree(d_grank); cudaFree(d_gwt);
    cudaFree(d_nt4); cudaFree(d_t4i); cudaFree(d_t4o); cudaFree(d_t4c);
    cudaFree(d_dum_acc); cudaFree(d_ref2); cudaFree(d_in); cudaFree(d_msk);
    cudaFree(d_w); cudaFree(d_sc4_pk); cudaFree(d_sc4_meta);
    cudaFree(d_ref); cudaFree(d_prod);
    return bad;
}

int launch_test_r8_w1_2np_parity(cudaStream_t stream) {
    constexpr int E = 32, H = 4096, L = 768, TOPK = 10;
    int diffs = 0;
    uint32_t rng = 0x812AB001u;
    auto nx = [&]() { rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5; return rng; };
    std::vector<uint8_t> hw(size_t(E) * H * (L / 2));
    for (auto& v : hw) v = static_cast<uint8_t>(nx() & 0xFFu);
    std::vector<uint8_t> hsc(size_t(E) * H * (L / 32));
    std::vector<uint64_t> hsc2(size_t(E) * H);
    for (size_t r = 0; r < size_t(E) * H; ++r) {
        uint8_t bs = static_cast<uint8_t>(120 + (nx() % 6));
        uint64_t pk = bs;
        for (int b = 0; b < 24; ++b) {
            uint8_t d = static_cast<uint8_t>(nx() & 3u);
            hsc[r * 24 + b] = static_cast<uint8_t>(bs + d);
            pk |= (uint64_t(d) << (8 + 2 * b));
        }
        hsc2[r] = pk;
    }
    uint8_t *dw, *ds, *dm0, *dm1; uint64_t *ds2;
    __nv_bfloat16 *dx, *do0, *do1;
    int32_t *dnu, *dids, *doffs, *dcnts, *dgt;
    NC_CUDA_CHECK(cudaMalloc(&dw, hw.size()));
    NC_CUDA_CHECK(cudaMalloc(&ds, hsc.size()));
    NC_CUDA_CHECK(cudaMalloc(&ds2, hsc2.size() * 8));
    NC_CUDA_CHECK(cudaMalloc(&dx, 4 * L * 2));
    NC_CUDA_CHECK(cudaMalloc(&do0, 4 * TOPK * H * 2));
    NC_CUDA_CHECK(cudaMalloc(&do1, 4 * TOPK * H * 2));
    NC_CUDA_CHECK(cudaMalloc(&dm0, 4 * TOPK * (H / 8)));
    NC_CUDA_CHECK(cudaMalloc(&dm1, 4 * TOPK * (H / 8)));
    NC_CUDA_CHECK(cudaMalloc(&dnu, 4));
    NC_CUDA_CHECK(cudaMalloc(&dids, 4 * TOPK * 4));
    NC_CUDA_CHECK(cudaMalloc(&doffs, 4 * TOPK * 4));
    NC_CUDA_CHECK(cudaMalloc(&dcnts, 4 * TOPK * 4));
    NC_CUDA_CHECK(cudaMalloc(&dgt, 4 * TOPK * 4));
    NC_CUDA_CHECK(cudaMemcpy(dw, hw.data(), hw.size(), cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(ds, hsc.data(), hsc.size(), cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(ds2, hsc2.data(), hsc2.size() * 8, cudaMemcpyHostToDevice));
    std::vector<__nv_bfloat16> hx(4 * L);
    for (auto& v : hx) v = __float2bfloat16((static_cast<float>(nx() % 2001u) - 1000.0f) * 0.001f);
    NC_CUDA_CHECK(cudaMemcpy(dx, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));

    for (int T : {1, 2, 3}) {
        int slots = T * TOPK;
        std::vector<int32_t> ids, offs, cnts, gt;
        int off = 0;
        for (int s = 0; s < slots && off < slots; ++s) {
            int c = (s % 5 == 0 && off + 2 <= slots) ? 2 : 1;
            ids.push_back((s * 7 + T * 3) % E);
            offs.push_back(off);
            cnts.push_back(c);
            for (int j = 0; j < c; ++j) gt.push_back((off + j) % T);
            off += c;
        }
        int nu = static_cast<int>(ids.size());
        NC_CUDA_CHECK(cudaMemcpy(dnu, &nu, 4, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(dids, ids.data(), nu * 4, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(doffs, offs.data(), nu * 4, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(dcnts, cnts.data(), nu * 4, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(dgt, gt.data(), slots * 4, cudaMemcpyHostToDevice));
        moe_w1_n768_k<4, false, true, 4096, true, false><<<dim3(4096 >> 3, slots), 256, 0, stream>>>(
            dx, dnu, dids, doffs, dcnts, dgt, dw, ds, do0, 16.0f, 1.0f / 16.0f, dm0, ds2);
        moe_w1_n768_2np_k<2, 4, true, false><<<dim3(4096 >> 4, slots), 256, 0, stream>>>(
            dx, dnu, dids, doffs, dcnts, dgt, dw, do1, 16.0f, 1.0f / 16.0f, dm1, ds2);
        NC_CUDA_CHECK(cudaStreamSynchronize(stream));
        std::vector<uint16_t> o0(size_t(slots) * H), o1(size_t(slots) * H);
        std::vector<uint8_t> m0(size_t(slots) * (H / 8)), m1(size_t(slots) * (H / 8));
        NC_CUDA_CHECK(cudaMemcpy(o0.data(), do0, o0.size() * 2, cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(o1.data(), do1, o1.size() * 2, cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(m0.data(), dm0, m0.size(), cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(m1.data(), dm1, m1.size(), cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < o0.size(); ++i) if (o0[i] != o1[i]) ++diffs;
        for (size_t i = 0; i < m0.size(); ++i) if (m0[i] != m1[i]) ++diffs;
    }
    cudaFree(dw); cudaFree(ds); cudaFree(ds2); cudaFree(dx);
    cudaFree(do0); cudaFree(do1); cudaFree(dm0); cudaFree(dm1);
    cudaFree(dnu); cudaFree(dids); cudaFree(doffs); cudaFree(dcnts); cudaFree(dgt);
    return diffs;
}

int launch_test_r8_w1_2x4_parity(cudaStream_t stream) {
    constexpr int E = 16, N = 4096, K = 768, NBK = K / 32, NNB = N / 32, T = 512;
    int diffs = 0;
    std::vector<MoeCohortTile> ht = {
        {0, 0,   0,   1},   // tiny tail m_cnt=1
        {3, 1,   1,   15},  // 1 frag partial
        {7, 16,  16,  17},  // 2 frags (odd wm=0/1!)
        {11, 33, 33,  48},  // 3 frags
        {14, 81, 81,  95},  // odd near-full tile
        {15, 176, 176, 96}, // exact full BM=96 tile
    };
    int nt = static_cast<int>(ht.size());
    int total_rows = 272;
    std::vector<int32_t> hgt(total_rows);
    uint32_t rng = 0x82461357u;
    auto nx = [&]() { rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5; return rng; };
    for (int i = 0; i < total_rows; ++i) hgt[i] = static_cast<int32_t>(nx() % T);

    uint8_t *dA, *dAS, *dW, *dWS, *dC0, *dC1, *dCS0, *dCS1;
    uint32_t *dM0, *dM1; int32_t *dnt, *dgt; MoeCohortTile *dt;
    NC_CUDA_CHECK(cudaMalloc(&dA, size_t(T) * K));
    NC_CUDA_CHECK(cudaMalloc(&dAS, size_t(T) * NBK));
    NC_CUDA_CHECK(cudaMalloc(&dW, size_t(E) * N * (K / 2)));
    NC_CUDA_CHECK(cudaMalloc(&dWS, size_t(E) * N * NBK));
    NC_CUDA_CHECK(cudaMalloc(&dC0, size_t(total_rows) * N));
    NC_CUDA_CHECK(cudaMalloc(&dC1, size_t(total_rows) * N));
    NC_CUDA_CHECK(cudaMalloc(&dCS0, size_t(total_rows) * NNB));
    NC_CUDA_CHECK(cudaMalloc(&dCS1, size_t(total_rows) * NNB));
    NC_CUDA_CHECK(cudaMalloc(&dM0, size_t(nt) * NNB * 4));
    NC_CUDA_CHECK(cudaMalloc(&dM1, size_t(nt) * NNB * 4));
    NC_CUDA_CHECK(cudaMalloc(&dnt, 4));
    NC_CUDA_CHECK(cudaMalloc(&dgt, size_t(total_rows) * 4));
    NC_CUDA_CHECK(cudaMalloc(&dt, ht.size() * sizeof(MoeCohortTile)));

    std::vector<uint8_t> hA(size_t(T) * K), hAS(size_t(T) * NBK);
    for (auto& v : hA) v = static_cast<uint8_t>(nx() & 0x3Fu);
    for (auto& v : hAS) v = static_cast<uint8_t>(124 + (nx() % 4));
    std::vector<uint8_t> hW(size_t(E) * N * (K / 2)), hWS(size_t(E) * N * NBK);
    for (auto& v : hW) v = static_cast<uint8_t>(nx() & 0xFFu);
    for (auto& v : hWS) v = static_cast<uint8_t>(123 + (nx() % 4));
    NC_CUDA_CHECK(cudaMemcpy(dA, hA.data(), hA.size(), cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(dAS, hAS.data(), hAS.size(), cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(dW, hW.data(), hW.size(), cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(dWS, hWS.data(), hWS.size(), cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(dnt, &nt, 4, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(dgt, hgt.data(), hgt.size() * 4, cudaMemcpyHostToDevice));
    NC_CUDA_CHECK(cudaMemcpy(dt, ht.data(), ht.size() * sizeof(MoeCohortTile), cudaMemcpyHostToDevice));
    cudaFuncSetAttribute(moe_mxfp4_qmma_tiles_kernel_cutlass<96, 128, 8, true, true, true>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(moe_mxfp4_qmma_tiles_kernel_cutlass<96, 128, 8, true, true, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(moe_mxfp4_qmma_w1_2x4_k<96, true>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(moe_mxfp4_qmma_w1_2x4_k<96, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);

    for (int ind = 0; ind <= 1; ++ind) {
        NC_CUDA_CHECK(cudaMemset(dC0, 0x11, size_t(total_rows) * N));
        NC_CUDA_CHECK(cudaMemset(dC1, 0x22, size_t(total_rows) * N));
        NC_CUDA_CHECK(cudaMemset(dCS0, 0x33, size_t(total_rows) * NNB));
        NC_CUDA_CHECK(cudaMemset(dCS1, 0x44, size_t(total_rows) * NNB));
        NC_CUDA_CHECK(cudaMemset(dM0, 0x55, size_t(nt) * NNB * 4));
        NC_CUDA_CHECK(cudaMemset(dM1, 0x66, size_t(nt) * NNB * 4));
        dim3 g(N / 128, nt);
        if (ind) {
            moe_mxfp4_qmma_tiles_kernel_cutlass<96, 128, 8, true, true, true><<<g, 256, 0, stream>>>(
                dA, dAS, nullptr, dnt, dt, dW, dWS, dC0, dCS0, N, K, 16.0f, 1.0f / 16.0f, dM0, dgt);
            moe_mxfp4_qmma_w1_2x4_k<96, true><<<g, 256, 0, stream>>>(
                dA, dAS, nullptr, dnt, dt, dW, dWS, dC1, dCS1, N, K, 16.0f, 1.0f / 16.0f, dM1, dgt);
        } else {
            moe_mxfp4_qmma_tiles_kernel_cutlass<96, 128, 8, true, true, false><<<g, 256, 0, stream>>>(
                dA, dAS, nullptr, dnt, dt, dW, dWS, dC0, dCS0, N, K, 16.0f, 1.0f / 16.0f, dM0, nullptr);
            moe_mxfp4_qmma_w1_2x4_k<96, false><<<g, 256, 0, stream>>>(
                dA, dAS, nullptr, dnt, dt, dW, dWS, dC1, dCS1, N, K, 16.0f, 1.0f / 16.0f, dM1, nullptr);
        }
        NC_CUDA_CHECK(cudaStreamSynchronize(stream));
        std::vector<uint8_t> c0(size_t(total_rows) * N), c1(size_t(total_rows) * N);
        std::vector<uint8_t> s0(size_t(total_rows) * NNB), s1(size_t(total_rows) * NNB);
        std::vector<uint32_t> m0(size_t(nt) * NNB), m1(size_t(nt) * NNB);
        NC_CUDA_CHECK(cudaMemcpy(c0.data(), dC0, c0.size(), cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(c1.data(), dC1, c1.size(), cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(s0.data(), dCS0, s0.size(), cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(s1.data(), dCS1, s1.size(), cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(m0.data(), dM0, m0.size() * 4, cudaMemcpyDeviceToHost));
        NC_CUDA_CHECK(cudaMemcpy(m1.data(), dM1, m1.size() * 4, cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < c0.size(); ++i) if (c0[i] != c1[i]) ++diffs;
        for (size_t i = 0; i < s0.size(); ++i) if (s0[i] != s1[i]) ++diffs;
        for (size_t i = 0; i < m0.size(); ++i) if (m0[i] != m1[i]) ++diffs;
    }
    cudaFree(dA); cudaFree(dAS); cudaFree(dW); cudaFree(dWS); cudaFree(dC0); cudaFree(dC1);
    cudaFree(dCS0); cudaFree(dCS1); cudaFree(dM0); cudaFree(dM1); cudaFree(dnt); cudaFree(dgt); cudaFree(dt);
    return diffs;
}

} // namespace nc
