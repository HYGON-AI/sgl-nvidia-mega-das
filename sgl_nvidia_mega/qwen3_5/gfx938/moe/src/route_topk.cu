// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// Modified by Hygon Information Technology Co., Ltd., 2026.
// The MoE front behind SGLang's router GEMM for verify steps wider than slot route serves (rows 17+): per token, the
// top-10 of its 512 bf16 router logits with the softmax renormalized over them (expert ids and bf16 weights, in the
// order and with the bits of FlashInfer's trtllm-gen routing, RenormalizeNaive), and the NVFP4 quantization of its
// bf16 row (16-element blocks, e4m3 scales, linear layout, the trtllm runner's quantizer), in one launch. The routed
// trtllm-gen MoE then takes the materialized routing and skips its own top-k kernel.
//
// One CTA per token: warp 0 ranks the logits (mkm_moe_m16.cu's routing, bit-exact with the single-block routing), the
// other 7 warps quantize the row (router_front.cu's quantize_block). Launched as a programmatic dependent; it waits
// before reading anything and releases its dependents at once (they read its outputs after their own wait).
//
// With routing tables the last CTA to finish its token also writes the trtllm-gen MoE body's routing
// tables for tile_n and the rank's window of local experts (what its routingIndicesCluster kernel writes, which the body
// then skips; route_tables.cuh), rows of one expert in the order of shared-memory atomics, as there.
//
// Built with NVRTC.

#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
#include <cuda_bf16.h>

// NVRTC has no <cstdint>
#if !defined(__HIP_PLATFORM_AMD__)  // HIP-PORT: hipcc's headers define these
typedef unsigned char uint8_t;
typedef unsigned short uint16_t;
typedef int int32_t;
typedef unsigned int uint32_t;
#endif  // HIP-PORT

#include "route_tables.cuh"

namespace q35_route_topk {

using namespace q35_route_tables;

constexpr uint32_t kHidden = 4096, kSfVec = 16;
constexpr uint32_t kBlocksPerRow = kHidden / kSfVec;  // 256

struct Params {
  const __nv_bfloat16* logits;  // [M, 512]
  const __nv_bfloat16* x;       // [M, 4096]
  const float* global_scale;    // [1]
  int32_t* topk_ids;            // [M, 10]
  uint16_t* topk_weights;       // [M, 10] bf16
  uint8_t* x_fp4;               // [M, 2048]
  uint8_t* x_sf;                // [M, 256]
  // routing tables (null counter: none); the counter is 0 between launches, the last CTA resets it
  Tables tables;
  int32_t num_tokens;  // M
};

// The routing tables from every token's top-10 (in global memory, visible to this CTA), by the whole CTA.
constexpr uint32_t kMaxRows = 896;  // router.py TOPK_MAX_ROWS
__device__ __forceinline__ void write_tables(const Params& p) {
  __shared__ uint16_t s_local[kMaxRows * kTopK];
  __shared__ int32_t s_count[kExperts], s_next[kExperts], s_warp[kThreads / 32];
  const uint32_t n = static_cast<uint32_t>(p.num_tokens) * kTopK;
  for (uint32_t i = threadIdx.x; i < n; i += kThreads) s_local[i] = local_slot(__ldcg(p.topk_ids + i), p.tables);
  q35_route_tables::write_tables<false>(p.tables, n, s_local, s_count, s_next, s_warp);
}

// ---- the NVFP4 quantizer (router_front.cu)
__device__ __forceinline__ float bf16_lo(uint32_t v) { return __uint_as_float(v << 16); }
__device__ __forceinline__ float bf16_hi(uint32_t v) { return __uint_as_float(v & 0xFFFF0000u); }
__device__ __forceinline__ float rcp_approx_ftz(float a) {
  // HIP-PORT: rcp.approx.ftz.f32 -> the device reciprocal instruction.
  return __builtin_amdgcn_rcpf(a);
}
__device__ __forceinline__ uint32_t cvt_e4m3(float a) {
  // HIP-PORT: cvt.rn.satfinite.e4m3x2.f32 -> OCP e4m3 round-to-nearest-even, satfinite
  // (max 448, NaN = S.1111.111), packed into the low byte.
  const uint32_t sign = (__float_as_uint(a) >> 24) & 0x80u;
  float ax = __uint_as_float(__float_as_uint(a) & 0x7FFFFFFFu);
  if (ax != ax) return sign | 0x7Fu;
  if (ax > 448.0f) ax = 448.0f;
  if (ax < 0.001953125f) {              // subnormal: m * 2^-9
    uint32_t m = static_cast<uint32_t>(rintf(ax * 512.0f));
    return sign | (m >= 8u ? 8u : m);
  }
  const int e = static_cast<int>((__float_as_uint(ax) >> 23) & 0xFFu) - 127;
  uint32_t m = static_cast<uint32_t>(rintf(ldexpf(ax, -(e - 3))));
  int biased = e + 7;
  if (m == 16u) {
    m = 8u;
    ++biased;
  }
  return sign | (static_cast<uint32_t>(biased) << 3) | (m - 8u);
}
__device__ __forceinline__ float e4m3_to_f32(uint32_t v) {
  // HIP-PORT: cvt.rn.f16x2.e4m3x2.f32 + cvt.f32.f16 -> the OCP e4m3 decode.
  const uint32_t e = (v >> 3) & 0xFu, m = v & 0x7u;
  float out;
  if (e == 0) {
    out = ldexpf(static_cast<float>(m), -9);
  } else if (e == 15u && m == 7u) {
    out = __uint_as_float(0x7FC00000u);
  } else {
    out = ldexpf(1.0f + static_cast<float>(m) / 8.0f, static_cast<int>(e) - 7);
  }
  return __uint_as_float(__float_as_uint(out) | ((v & 0x80u) ? 0x80000000u : 0u));
}
__device__ __forceinline__ uint32_t cvt_e2m1x8(const float (&v)[8]) {
  // HIP-PORT: cvt.rn.satfinite.e2m1x2.f32 -> OCP e2m1 round-to-nearest-even, satfinite,
  // one 4-bit code a value, v[0] in the low nibble.
  const float magnitude[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
  uint32_t out = 0u;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const float x = v[i];
    const uint32_t sign = (__float_as_uint(x) >> 28) & 0x8u;
    const float ax = __uint_as_float(__float_as_uint(x) & 0x7FFFFFFFu);
    uint32_t code = 7u;
    float best = 1e30f;
#pragma unroll
    for (uint32_t c = 0u; c < 8u; ++c) {
      const float d = fabsf(ax - magnitude[c]);
      // ties go to the even code, as the hardware conversion does
      if (d < best || (d == best && (c & 1u) == 0u)) {
        best = d;
        code = c;
      }
    }
    out |= (sign | code) << (4 * i);
  }
  return out;
}
__device__ __forceinline__ uint32_t bf16x2_abs_max(uint32_t a, uint32_t b) {
  // HIP-PORT: and.b32 (drop the sign bits) + max.bf16x2 -> a per-half max; the masked
  // halves are non-negative, so their bit patterns order like the values.
  const uint32_t lo = max(a & 0x7FFFu, b & 0x7FFFu);
  const uint32_t hi = max((a >> 16) & 0x7FFFu, (b >> 16) & 0x7FFFu);
  return lo | (hi << 16);
}
__device__ __forceinline__ uint32_t bf16x2_max(uint32_t a, uint32_t b) {
  // HIP-PORT: max.bf16x2, on the non-negative halves bf16x2_abs_max produces.
  const uint32_t lo = max(a & 0x7FFFu, b & 0x7FFFu);
  const uint32_t hi = max((a >> 16) & 0x7FFFu, (b >> 16) & 0x7FFFu);
  return lo | (hi << 16);
}
__device__ __forceinline__ void quantize_block(const uint4& a, const uint4& b, float gs, uint32_t& sf, uint2& packed) {
  const uint32_t w[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
  const uint32_t m = bf16x2_max(bf16x2_max(bf16x2_abs_max(w[0], w[1]), bf16x2_abs_max(w[2], w[3])),
                                bf16x2_max(bf16x2_abs_max(w[4], w[5]), bf16x2_abs_max(w[6], w[7])));
  const float amax = fmaxf(bf16_lo(m), bf16_hi(m));
  const float scale = __fmul_rn(gs, __fmul_rn(amax, rcp_approx_ftz(6.0f)));
  sf = cvt_e4m3(scale);
  const float sf_f = e4m3_to_f32(sf);
  const float out_scale = (sf_f == 0.0f) ? 0.0f : rcp_approx_ftz(__fmul_rn(sf_f, rcp_approx_ftz(gs)));
  float lo[8], hi[8];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    lo[2 * i] = __fmul_rn(bf16_lo(w[i]), out_scale);
    lo[2 * i + 1] = __fmul_rn(bf16_hi(w[i]), out_scale);
    hi[2 * i] = __fmul_rn(bf16_lo(w[4 + i]), out_scale);
    hi[2 * i + 1] = __fmul_rn(bf16_hi(w[4 + i]), out_scale);
  }
  packed.x = cvt_e2m1x8(lo);
  packed.y = cvt_e2m1x8(hi);
}

__device__ __forceinline__ void route_topk_quant(const Params& p) {
  __shared__ __align__(16) uint32_t s_cand[32];
  __shared__ int32_t s_last;
  const uint32_t t = blockIdx.x, warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    // HIP-PORT: griddepcontrol.wait -- the HCU has no programmatic dependent launch, so the
  // step is a no-op; ordering is left to the stream.
    // HIP-PORT: griddepcontrol.launch_dependents -- the HCU has no programmatic dependent launch, so the
  // step is a no-op; ordering is left to the stream.
  if (warp == 0) {
    const uint4* src = reinterpret_cast<const uint4*>(p.logits + static_cast<size_t>(t) * kExperts + lane * 16);
    uint32_t expert;
    uint16_t wbits;
    route_row(src[0], src[1], lane, s_cand, expert, wbits);
    if (lane < kTopK) {
      p.topk_ids[t * kTopK + lane] = static_cast<int32_t>(expert);
      p.topk_weights[t * kTopK + lane] = wbits;
    }
    if (p.tables.counter != nullptr) __threadfence();
  } else if (p.x_fp4 != nullptr) {  // null: the router front already quantized the rows
    const float gs = p.global_scale[0];
    const __nv_bfloat16* row = p.x + static_cast<size_t>(t) * kHidden;
    for (uint32_t blk = threadIdx.x - 32; blk < kBlocksPerRow; blk += kThreads - 32) {
      const uint4* src = reinterpret_cast<const uint4*>(row + blk * kSfVec);
      uint32_t sf;
      uint2 packed;
      quantize_block(src[0], src[1], gs, sf, packed);
      *reinterpret_cast<uint2*>(p.x_fp4 + static_cast<size_t>(t) * (kHidden / 2) + blk * 8) = packed;
      p.x_sf[static_cast<size_t>(t) * kBlocksPerRow + blk] = static_cast<uint8_t>(sf);
    }
  }
  if (p.tables.counter == nullptr) return;
  __syncthreads();
  if (threadIdx.x == 0) s_last = atomicAdd(p.tables.counter, 1) == p.num_tokens - 1;
  __syncthreads();
  if (!s_last) return;
  __threadfence();
  write_tables(p);
  if (threadIdx.x == 0) *p.tables.counter = 0;
}

}  // namespace q35_route_topk

extern "C" __global__ __launch_bounds__(q35_route_topk::kThreads, 1) void q35_route_topk_quant(
    const __grid_constant__ q35_route_topk::Params p) {
  q35_route_topk::route_topk_quant(p);
}
