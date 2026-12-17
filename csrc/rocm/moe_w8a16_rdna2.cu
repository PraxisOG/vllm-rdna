// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// Fused MoE W8A16 (INT8 weight + fp16 act) kernel for AMD RDNA2 (gfx1030).
//
// Uses v_dot2_f32_f16 for the inner dot product (native RDNA2 fp16 dot).
// fp32 accumulator, packed CAS-64 atomic-write epilogue. Block grid and
// per-thread N mapping mirror moe_q_gemm_rdna2 (W4A16) so we share the
// (num_token_blocks, n_blocks, k_tiles) launch shape.
//
// Storage: int8 [E, K, N] (one byte per element, no nibble packing).
// Per-group fp16 scale and zero (block_shape=[0, group_size]).
//
// gfx1030 lacks v_dot2_f32_bf16; bf16 inputs are rejected at host.

#include <cstdint>

#include <torch/all.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <ATen/cuda/CUDAContext.h>

#include "q_gemm_rdna2_common.cuh"  // dot22_8_f, atomic_add_pk4_f16, epilogue
#include "ops.h"

namespace vllm {
namespace w8a16_rdna2 {

constexpr int THREADS = 64;
constexpr int BLOCK_KN_SIZE = 256;
constexpr int LDS_PAD = 8;

// For a large prefill, reuse each dequantized weight across 16 routed
// rows. Keep the full K sum in FP32 and round once at the epilogue.
// Each thread owns four consecutive output columns, as in the decode op.
constexpr int PREFILL_M = 16;
constexpr int PREFILL_K = 128;

__device__ __forceinline__ half2 signed_byte_pair(uint32_t lo, uint32_t hi,
                                                  int col) {
  // Select the same byte from two adjacent K rows. 0x0c inserts zero.
  // XOR flips the INT8 sign bit and sets the two FP16 exponents, yielding
  // exactly 1024 + (q + 128). The subtraction is exact for all 256 values.
  const uint32_t pair =
      __builtin_amdgcn_perm(hi, lo, 0x0c040c00u + col * 0x00010001u);
  return __hsub2(__builtin_bit_cast(half2, pair ^ 0x64806480u),
                 __float2half2_rn(1152.0f));
}

__global__ __launch_bounds__(THREADS) void channel_prefill_kernel(
    const half* __restrict__ a, half* __restrict__ c,
    const int8_t* __restrict__ b_q, const half* __restrict__ scales,
    const float* __restrict__ topk_w, const int* __restrict__ sorted_ids,
    const int* __restrict__ expert_ids, const int* __restrict__ padded,
    int size_m, int size_n, int size_k, int top_k, int output_topk) {
  const int first = blockIdx.x * PREFILL_M;
  if (first >= padded[0]) return;
  const int expert = expert_ids[blockIdx.x];
  if (expert == -1) return;
  const int t = threadIdx.x;
  const int n = (blockIdx.y * THREADS + t) * 4;
  const int8_t* weights = b_q + (int64_t)expert * size_k * size_n + n;
  half2 scale[4];
#pragma unroll
  for (int j = 0; j < 4; ++j)
    scale[j] = __half2half2(scales[(int64_t)expert * size_n + n + j]);

  constexpr int lanes = PREFILL_K / 8;
  constexpr int rows_per_load = THREADS / lanes;
  __shared__ __attribute__((aligned(16))) half tile[PREFILL_M][PREFILL_K];
  const int row = t / lanes;
  const int col = (t % lanes) * 8;
  int src[PREFILL_M / rows_per_load];
#pragma unroll
  for (int i = 0; i < PREFILL_M / rows_per_load; ++i)
    src[i] = sorted_ids[first + row + i * rows_per_load] / top_k;

  float acc[PREFILL_M][4] = {};
  for (int k0 = 0; k0 < size_k; k0 += PREFILL_K) {
    if (k0) __syncthreads();
#pragma unroll
    for (int i = 0; i < PREFILL_M / rows_per_load; ++i) {
      uint4 v = make_uint4(0, 0, 0, 0);
      if (src[i] < size_m)
        v = *reinterpret_cast<const uint4*>(a + (int64_t)src[i] * size_k + k0 +
                                            col);
      *reinterpret_cast<uint4*>(&tile[row + i * rows_per_load][col]) = v;
    }
    __syncthreads();

#pragma unroll 1
    for (int k = 0; k < PREFILL_K; k += 8) {
      uint32_t w[8];
#pragma unroll
      for (int i = 0; i < 8; ++i)
        w[i] = *reinterpret_cast<const uint32_t*>(
            weights + (int64_t)(k0 + k + i) * size_n);
      half2 dq[4][4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
#pragma unroll
        for (int i = 0; i < 4; ++i)
          dq[j][i] =
              __hmul2(signed_byte_pair(w[2 * i], w[2 * i + 1], j), scale[j]);
      }
#pragma unroll
      for (int m = 0; m < PREFILL_M; ++m) {
#pragma unroll
        for (int j = 0; j < 4; ++j)
          acc[m][j] =
              vllm::gptq_rdna2::dot22_8_acc(dq[j], tile[m] + k, acc[m][j]);
      }
    }
  }

#pragma unroll
  for (int m = 0; m < PREFILL_M; ++m) {
    const int id = sorted_ids[first + m];
    if (id / top_k >= size_m) continue;
    if (topk_w) {
#pragma unroll
      for (int j = 0; j < 4; ++j) acc[m][j] *= topk_w[id];
    }
    const int dst = output_topk ? id / output_topk : id;
    vllm::gptq_rdna2::atomic_add_pk4_f16(
        c + (int64_t)dst * size_n + n, __floats2half2_rn(acc[m][0], acc[m][1]),
        __floats2half2_rn(acc[m][2], acc[m][3]));
  }
}

template <int BLOCK_SIZE_M>
__global__ void moe_w8a16_gemm_kernel(
    const half* __restrict__ a,         // [M, K] fp16
    half* __restrict__ c,               // [M, N] fp16
    const int8_t* __restrict__ b_q,     // [E, K, N] int8
    const half* __restrict__ b_scales,  // [E, groups, N] fp16
    const half* __restrict__ b_zeros,   // [E, groups, N] fp16 or nullptr
    const float* __restrict__ topk_w, const int* __restrict__ sorted_token_ids,
    const int* __restrict__ expert_ids,
    const int* __restrict__ num_tokens_post_padded, int num_token_blocks,
    int size_m, int size_n, int size_k, int groups, int top_k,
    int expert_weight_stride, int expert_scales_stride, int expert_zeros_stride,
    bool mul_topk_weight, int output_topk) {
  const int t = threadIdx.x;
  const int token_block = blockIdx.x;
  const int n_block = blockIdx.y;
  const int k_tile_idx = blockIdx.z;

  if (token_block * BLOCK_SIZE_M >= num_tokens_post_padded[0]) return;

  const int expert_id = expert_ids[token_block];
  if (expert_id == -1) return;

  const int n = (n_block * THREADS + t) * 4;
  const int offset_k = k_tile_idx * BLOCK_KN_SIZE;
  const int end_k = min(offset_k + BLOCK_KN_SIZE, size_k);
  const int group_size = size_k / groups;
  const int8_t* expert_b = b_q + (int64_t)expert_id * expert_weight_stride;
  const half* expert_scales =
      b_scales + (int64_t)expert_id * expert_scales_stride;
  const half* expert_zeros =
      b_zeros ? b_zeros + (int64_t)expert_id * expert_zeros_stride : nullptr;

  // Stage the whole K tile once. Inactive columns must join this barrier.
  __shared__ half block_a[BLOCK_SIZE_M][BLOCK_KN_SIZE + LDS_PAD];
#pragma unroll
  for (int m = 0; m < BLOCK_SIZE_M; ++m) {
    const int row = sorted_token_ids[token_block * BLOCK_SIZE_M + m] / top_k;
#pragma unroll
    for (int i = t; i < BLOCK_KN_SIZE; i += THREADS) {
      if (offset_k + i < end_k) {
        block_a[m][i] = row < size_m ? a[(int64_t)row * size_k + offset_k + i]
                                     : __float2half_rn(0.0f);
      }
    }
  }
  __syncthreads();
  if (n >= size_n) return;

  float block_c[BLOCK_SIZE_M][4] = {};
  for (int k = offset_k; k < end_k; k += 8) {
    // Adjacent threads read adjacent four-byte columns. A scale belongs
    // to the output column and K group, never to the producing thread.
    uint32_t rows[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      rows[i] = *reinterpret_cast<const uint32_t*>(
          expert_b + (int64_t)(k + i) * size_n + n);
    }
    const int scale_base = (k / group_size) * size_n + n;
#pragma unroll
    for (int col = 0; col < 4; ++col) {
      const half2 scale = __half2half2(expert_scales[scale_base + col]);
      const half2 zero =
          __half2half2(expert_zeros ? expert_zeros[scale_base + col]
                                    : __float2half_rn(0.0f));
      half2 dq[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int8_t lo = static_cast<int8_t>(rows[2 * i] >> (8 * col));
        const int8_t hi = static_cast<int8_t>(rows[2 * i + 1] >> (8 * col));
        const half2 pair = __halves2half2(__int2half_rn(lo), __int2half_rn(hi));
        dq[i] = __hfma2(pair, scale, zero);
      }
#pragma unroll
      for (int m = 0; m < BLOCK_SIZE_M; ++m) {
        block_c[m][col] = vllm::gptq_rdna2::dot22_8_acc(
            dq, block_a[m] + (k - offset_k), block_c[m][col]);
      }
    }
  }

// --- Epilogue: apply topk_weight and atomic-add to output ---
#pragma unroll
  for (int m = 0; m < BLOCK_SIZE_M; ++m) {
    int32_t token_id = sorted_token_ids[token_block * BLOCK_SIZE_M + m];
    if (token_id / top_k >= size_m) continue;

    if (mul_topk_weight && topk_w != nullptr) {
      float tw = topk_w[token_id];
#pragma unroll
      for (int j = 0; j < 4; ++j) block_c[m][j] *= tw;
    }

    int64_t out_row = (output_topk > 0) ? (int64_t)(token_id / output_topk)
                                        : (int64_t)token_id;
    half* out = c + out_row * size_n + n;
    if (n + 3 < size_n) {
      half2 r01 = __halves2half2(__float2half_rn(block_c[m][0]),
                                 __float2half_rn(block_c[m][1]));
      half2 r23 = __halves2half2(__float2half_rn(block_c[m][2]),
                                 __float2half_rn(block_c[m][3]));
      vllm::gptq_rdna2::atomic_add_pk4_f16(out, r01, r23);
    }
  }
}

template <int BLOCK_SIZE_M>
void launch_w8a16_moe(const half* a, half* c, const int8_t* b_q,
                      const half* b_scales, const half* b_zeros,
                      const float* topk_w, const int* sorted_token_ids,
                      const int* expert_ids, const int* num_tokens_post_padded,
                      int num_token_blocks, int size_m, int size_n, int size_k,
                      int groups, int top_k, int expert_weight_stride,
                      int expert_scales_stride, int expert_zeros_stride,
                      bool mul_topk_weight, int output_topk,
                      cudaStream_t stream) {
  const int n_blocks = (size_n + THREADS * 4 - 1) / (THREADS * 4);
  const int k_tiles = (size_k + BLOCK_KN_SIZE - 1) / BLOCK_KN_SIZE;
  dim3 grid(num_token_blocks, n_blocks, k_tiles);
  dim3 block(THREADS);
  moe_w8a16_gemm_kernel<BLOCK_SIZE_M><<<grid, block, 0, stream>>>(
      a, c, b_q, b_scales, b_zeros, topk_w, sorted_token_ids, expert_ids,
      num_tokens_post_padded, num_token_blocks, size_m, size_n, size_k, groups,
      top_k, expert_weight_stride, expert_scales_stride, expert_zeros_stride,
      mul_topk_weight, output_topk);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void dispatch_moe_w8a16(const half* a, half* c, const int8_t* b_q,
                        const half* b_scales, const half* b_zeros,
                        const float* topk_w, const int* sorted_token_ids,
                        const int* expert_ids,
                        const int* num_tokens_post_padded, int num_token_blocks,
                        int size_m, int size_n, int size_k, int groups,
                        int top_k, int block_size_m, int expert_weight_stride,
                        int expert_scales_stride, int expert_zeros_stride,
                        bool mul_topk_weight, int output_topk,
                        cudaStream_t stream) {
  switch (block_size_m) {
    case PREFILL_M:
      TORCH_CHECK(groups == 1 && b_zeros == nullptr &&
                      size_k % PREFILL_K == 0 && size_n % (THREADS * 4) == 0 &&
                      reinterpret_cast<uintptr_t>(a) % 16 == 0,
                  "RDNA2 W8A16 prefill needs aligned, symmetric per-channel "
                  "weights with K divisible by 128 and N divisible by 256");
      channel_prefill_kernel<<<dim3(num_token_blocks, size_n / (THREADS * 4)),
                               THREADS, 0, stream>>>(
          a, c, b_q, b_scales, mul_topk_weight ? topk_w : nullptr,
          sorted_token_ids, expert_ids, num_tokens_post_padded, size_m, size_n,
          size_k, top_k, output_topk);
      C10_CUDA_KERNEL_LAUNCH_CHECK();
      break;
    case 1:
      launch_w8a16_moe<1>(
          a, c, b_q, b_scales, b_zeros, topk_w, sorted_token_ids, expert_ids,
          num_tokens_post_padded, num_token_blocks, size_m, size_n, size_k,
          groups, top_k, expert_weight_stride, expert_scales_stride,
          expert_zeros_stride, mul_topk_weight, output_topk, stream);
      break;
    case 2:
      launch_w8a16_moe<2>(
          a, c, b_q, b_scales, b_zeros, topk_w, sorted_token_ids, expert_ids,
          num_tokens_post_padded, num_token_blocks, size_m, size_n, size_k,
          groups, top_k, expert_weight_stride, expert_scales_stride,
          expert_zeros_stride, mul_topk_weight, output_topk, stream);
      break;
    case 4:
      launch_w8a16_moe<4>(
          a, c, b_q, b_scales, b_zeros, topk_w, sorted_token_ids, expert_ids,
          num_tokens_post_padded, num_token_blocks, size_m, size_n, size_k,
          groups, top_k, expert_weight_stride, expert_scales_stride,
          expert_zeros_stride, mul_topk_weight, output_topk, stream);
      break;
    case 8:
      launch_w8a16_moe<8>(
          a, c, b_q, b_scales, b_zeros, topk_w, sorted_token_ids, expert_ids,
          num_tokens_post_padded, num_token_blocks, size_m, size_n, size_k,
          groups, top_k, expert_weight_stride, expert_scales_stride,
          expert_zeros_stride, mul_topk_weight, output_topk, stream);
      break;
    default:
      TORCH_CHECK(false,
                  "moe_w8a16_gemm_rdna2: block_size_m must be in "
                  "{1, 2, 4, 8, 16}; got ",
                  block_size_m);
  }
}

}  // namespace w8a16_rdna2
}  // namespace vllm

void moe_w8a16_gemm_rdna2(torch::Tensor a, torch::Tensor c,
                          torch::Tensor b_q_weight, torch::Tensor b_scales,
                          torch::Tensor b_qzeros, torch::Tensor topk_weights,
                          torch::Tensor sorted_token_ids,
                          torch::Tensor expert_ids,
                          torch::Tensor num_tokens_post_padded, int64_t top_k,
                          int64_t block_size_m, bool mul_topk_weight,
                          int64_t output_topk) {
  TORCH_CHECK(a.is_cuda(), "a must be CUDA/HIP");
  TORCH_CHECK(c.is_cuda(), "c must be CUDA/HIP");
  TORCH_CHECK(b_q_weight.is_cuda(), "b_q_weight must be CUDA/HIP");
  TORCH_CHECK(b_scales.is_cuda(), "b_scales must be CUDA/HIP");
  TORCH_CHECK(a.dim() == 2, "a must be 2D [M, K]");
  TORCH_CHECK(c.dim() == 2, "c must be 2D");
  TORCH_CHECK(b_q_weight.dim() == 3, "b_q_weight must be 3D [E, K, N] (int8)");
  TORCH_CHECK(b_scales.dim() == 3, "b_scales must be 3D [E, groups, N]");
  TORCH_CHECK(b_qzeros.dim() == 3 || b_qzeros.numel() == 0,
              "b_qzeros must be 3D [E, groups, N] or empty");
  TORCH_CHECK(a.scalar_type() == torch::kHalf,
              "moe_w8a16_gemm_rdna2 only supports fp16 activations");
  TORCH_CHECK(b_q_weight.scalar_type() == torch::kInt8,
              "b_q_weight must be int8");
  TORCH_CHECK(a.scalar_type() == b_scales.scalar_type(),
              "b_scales dtype must match a");
  TORCH_CHECK(
      b_qzeros.numel() == 0 || b_qzeros.scalar_type() == b_scales.scalar_type(),
      "b_qzeros dtype must match b_scales");

  TORCH_CHECK(topk_weights.numel() == 0 ||
                  topk_weights.scalar_type() == torch::kFloat32,
              "topk_weights must be fp32 or empty");

  const at::cuda::OptionalCUDAGuard device_guard(device_of(a));
  auto stream = at::cuda::getCurrentCUDAStream();

  int size_m = (int)a.size(0);
  int size_k = (int)a.size(1);
  int size_n = (int)b_q_weight.size(2);
  int groups = (int)b_scales.size(1);

  TORCH_CHECK(size_k % 8 == 0,
              "moe_w8a16_gemm_rdna2: size_k must be a multiple of 8; got ",
              size_k);
  TORCH_CHECK(size_n % 4 == 0,
              "moe_w8a16_gemm_rdna2: size_n must be a multiple of 4; got ",
              size_n);
  TORCH_CHECK(groups > 0, "moe_w8a16_gemm_rdna2: groups must be > 0");
  TORCH_CHECK(size_k % groups == 0, "moe_w8a16_gemm_rdna2: size_k (", size_k,
              ") must be divisible by groups (", groups, ")");
  const int group_size = size_k / groups;
  TORCH_CHECK(group_size % 8 == 0,
              "moe_w8a16_gemm_rdna2: group_size must be a multiple of 8; got ",
              group_size);

  TORCH_CHECK(top_k > 0 && block_size_m > 0 && output_topk >= 0,
              "invalid routing dimensions");
  TORCH_CHECK(b_q_weight.size(1) == size_k && b_scales.size(2) == size_n &&
                  b_q_weight.size(0) == b_scales.size(0),
              "inconsistent expert weight and scale shapes");
  TORCH_CHECK(b_qzeros.numel() == 0 || b_qzeros.sizes() == b_scales.sizes(),
              "zero point shape must match scales");
  TORCH_CHECK(a.is_contiguous() && c.is_contiguous() &&
                  b_q_weight.is_contiguous() && b_scales.is_contiguous() &&
                  b_qzeros.is_contiguous() && topk_weights.is_contiguous(),
              "expected contiguous W8A16 inputs");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(b_q_weight.data_ptr()) % 4 == 0 &&
                  reinterpret_cast<uintptr_t>(c.data_ptr()) % 8 == 0,
              "unaligned W8A16 weights or output");
  const int64_t routes = a.size(0) * top_k;
  TORCH_CHECK(c.scalar_type() == torch::kHalf && c.size(1) == size_n &&
                  c.size(0) * (output_topk ? output_topk : 1) == routes,
              "invalid W8A16 output shape or dtype");
  TORCH_CHECK(!mul_topk_weight || topk_weights.numel() == routes,
              "expected one routing weight per route");
  if (!routes) return;

  int expert_weight_stride = (int)(b_q_weight.size(1) * b_q_weight.size(2));
  int expert_scales_stride = (int)(b_scales.size(1) * b_scales.size(2));
  int expert_zeros_stride =
      (b_qzeros.numel() > 0) ? (int)(b_qzeros.size(1) * b_qzeros.size(2)) : 0;

  int num_token_blocks = (int)(sorted_token_ids.size(0) / block_size_m);

  const float* topk_w_ptr =
      (topk_weights.numel() > 0) ? topk_weights.data_ptr<float>() : nullptr;
  // data_ptr<at::Half>() returns c10::Half*, cast to __half* (alias
  // for the AMD half type). at::Half and __half are layout-compatible
  // (both are 16-bit IEEE-754 fp16).
  const half* zeros_ptr =
      (b_qzeros.numel() > 0)
          ? reinterpret_cast<const half*>(b_qzeros.data_ptr<at::Half>())
          : nullptr;

  vllm::w8a16_rdna2::dispatch_moe_w8a16(
      (const half*)a.data_ptr(), (half*)c.data_ptr(),
      (const int8_t*)b_q_weight.data_ptr(), (const half*)b_scales.data_ptr(),
      zeros_ptr, topk_w_ptr, sorted_token_ids.data_ptr<int>(),
      expert_ids.data_ptr<int>(), num_tokens_post_padded.data_ptr<int>(),
      num_token_blocks, size_m, size_n, size_k, groups, (int)top_k,
      (int)block_size_m, expert_weight_stride, expert_scales_stride,
      expert_zeros_stride, mul_topk_weight, (int)output_topk, stream);
}
