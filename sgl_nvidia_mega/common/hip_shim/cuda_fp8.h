// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// Modified by Hygon Information Technology Co., Ltd., 2026.
//
// CUDA's <cuda_fp8.h> on a HCU: the storage types, the saturation and interpretation
// constants, and the conversions, on an OCP e4m3/e5m2 codec (HIP-PORT).

#pragma once

#include <hip/hip_runtime.h>
#include <cuda_fp16.h>

enum __nv_saturation_t { __NV_NOSAT, __NV_SATFINITE };
enum __nv_fp8_interpretation_t { __NV_E4M3, __NV_E5M2 };

typedef unsigned char __nv_fp8_storage_t;
typedef unsigned short __nv_fp8x2_storage_t;

namespace megakernel_hip_fp8 {

// OCP e4m3 (1-4-3, bias 7, no inf), round to nearest even, satfinite to 448.
__device__ __forceinline__ unsigned char e4m3(float value) {
  const unsigned int sign = (__float_as_uint(value) >> 24) & 0x80u;
  float ax = __uint_as_float(__float_as_uint(value) & 0x7FFFFFFFu);
  if (ax != ax) return static_cast<unsigned char>(sign | 0x7Fu);
  if (ax > 448.0f) ax = 448.0f;
  if (ax < 0.001953125f) {
    const unsigned int m = static_cast<unsigned int>(rintf(ax * 512.0f));
    return static_cast<unsigned char>(sign | (m >= 8u ? 8u : m));
  }
  const int e = static_cast<int>((__float_as_uint(ax) >> 23) & 0xFFu) - 127;
  unsigned int m = static_cast<unsigned int>(rintf(ldexpf(ax, -(e - 3))));
  int biased = e + 7;
  if (m == 16u) {
    m = 8u;
    ++biased;
  }
  return static_cast<unsigned char>(sign | (static_cast<unsigned int>(biased) << 3) |
                                    (m - 8u));
}

__device__ __forceinline__ float e4m3_to_float(unsigned char v) {
  const unsigned int e = (v >> 3) & 0xFu, m = v & 0x7u;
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

// OCP e5m2 (1-5-2, bias 15, inf and NaN), round to nearest even.
__device__ __forceinline__ unsigned char e5m2(float value) {
  const unsigned int sign = (__float_as_uint(value) >> 24) & 0x80u;
  float ax = __uint_as_float(__float_as_uint(value) & 0x7FFFFFFFu);
  if (ax != ax) return static_cast<unsigned char>(sign | 0x7Fu);
  if (ax > 57344.0f) return static_cast<unsigned char>(sign | 0x7Bu);
  const int e = ax < 6.103515625e-05f
                    ? -15
                    : static_cast<int>((__float_as_uint(ax) >> 23) & 0xFFu) - 127;
  unsigned int m = static_cast<unsigned int>(rintf(ldexpf(ax, -(e - 2))));
  int biased = e + 15;
  if (m == 8u) {
    m = 4u;
    ++biased;
  }
  return static_cast<unsigned char>(sign | (static_cast<unsigned int>(biased) << 2) |
                                    (m - 4u));
}

}  // namespace megakernel_hip_fp8

struct __nv_fp8_e4m3 {
  __nv_fp8_storage_t __x;
  __device__ __nv_fp8_e4m3() = default;
  __device__ explicit __nv_fp8_e4m3(float value)
      : __x(megakernel_hip_fp8::e4m3(value)) {}
  __device__ explicit operator float() const {
    return megakernel_hip_fp8::e4m3_to_float(__x);
  }
};

struct __nv_fp8_e5m2 {
  __nv_fp8_storage_t __x;
  __device__ __nv_fp8_e5m2() = default;
  __device__ explicit __nv_fp8_e5m2(float value)
      : __x(megakernel_hip_fp8::e5m2(value)) {}
};

__device__ __forceinline__ __nv_fp8_storage_t __nv_cvt_float_to_fp8(
    float value, __nv_saturation_t, __nv_fp8_interpretation_t type) {
  return type == __NV_E4M3 ? megakernel_hip_fp8::e4m3(value)
                           : megakernel_hip_fp8::e5m2(value);
}

__device__ __forceinline__ __half __nv_cvt_fp8_to_halfraw(
    __nv_fp8_storage_t value, __nv_fp8_interpretation_t type) {
  return type == __NV_E4M3
             ? __float2half(megakernel_hip_fp8::e4m3_to_float(value))
             : __float2half(0.0f);
}

__device__ __forceinline__ __half2 __nv_cvt_fp8x2_to_halfraw2(
    __nv_fp8x2_storage_t value, __nv_fp8_interpretation_t) {
  const float low = megakernel_hip_fp8::e4m3_to_float(
      static_cast<unsigned char>(value & 0xFFu));
  const float high = megakernel_hip_fp8::e4m3_to_float(
      static_cast<unsigned char>((value >> 8) & 0xFFu));
  return __floats2half2_rn(low, high);
}
