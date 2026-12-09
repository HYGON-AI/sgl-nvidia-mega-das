// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// Modified by Hygon Information Technology Co., Ltd., 2026.
//
// The CUDA headers the megakernel sources include, resolved to HIP's types when the
// kernels are built for a HCU (``jit.py``'s HIP path puts this directory on the
// include path).

#pragma once

#include <hip/hip_bfloat16.h>

using __nv_bfloat16 = hip_bfloat16;

// CUDA's packed pair: the low 16 bits are x, the high 16 bits y, so a kernel can write
// it as one 32-bit word.
struct __nv_bfloat162 {
  __nv_bfloat16 x;
  __nv_bfloat16 y;
};

__device__ __forceinline__ __nv_bfloat162 __floats2bfloat162_rn(float low,
                                                                float high) {
  __nv_bfloat162 pair;
  pair.x = hip_bfloat16(low);
  pair.y = hip_bfloat16(high);
  return pair;
}
__device__ __forceinline__ __nv_bfloat162 __float22bfloat162_rn(float2 value) {
  __nv_bfloat162 pair;
  pair.x = hip_bfloat16(value.x);
  pair.y = hip_bfloat16(value.y);
  return pair;
}

__device__ __forceinline__ float __bfloat162float(__nv_bfloat16 value) {
  return static_cast<float>(value);
}

__device__ __forceinline__ float __low2float(__nv_bfloat162 value) {
  return static_cast<float>(value.x);
}

__device__ __forceinline__ float __high2float(__nv_bfloat162 value) {
  return static_cast<float>(value.y);
}

__device__ __forceinline__ __nv_bfloat16 __float2bfloat16(float value) {
  return hip_bfloat16(value);
}

__device__ __forceinline__ unsigned short __bfloat16_as_ushort(
    __nv_bfloat16 value) {
  return value.data;
}

__device__ __forceinline__ __nv_bfloat16 __ushort_as_bfloat16(
    unsigned short bits) {
  __nv_bfloat16 value;
  value.data = bits;
  return value;
}

__device__ __forceinline__ float2 __bfloat1622float2(__nv_bfloat162 value) {
  return make_float2(static_cast<float>(value.x), static_cast<float>(value.y));
}

__device__ __forceinline__ __nv_bfloat162 __floats2bfloat162_rn_bits(
    unsigned int bits) {
  __nv_bfloat162 pair;
  pair.x = hip_bfloat16(__uint_as_float(bits << 16));
  pair.y = hip_bfloat16(__uint_as_float(bits & 0xFFFF0000u));
  return pair;
}
