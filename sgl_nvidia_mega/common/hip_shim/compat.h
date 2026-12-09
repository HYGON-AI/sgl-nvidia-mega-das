// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// Modified by Hygon Information Technology Co., Ltd., 2026.
//
// CUDA built-ins the megakernel sources use that HIP spells differently. ``jit.py``
// passes this header with ``-include`` ahead of every source it builds for a HCU, so
// the sources stay the ones the NVIDIA path compiles.

#pragma once

#include <hip/hip_runtime.h>
#include <hip/hip_bfloat16.h>
#include <hip/hip_cooperative_groups.h>

// Warp collectives: HIP has the same shuffles without the CUDA ``_sync`` width form.
#ifndef __shfl_sync
#define __shfl_sync(mask, ...) __shfl(__VA_ARGS__)
#endif
#ifndef __shfl_up_sync
#define __shfl_up_sync(mask, ...) __shfl_up(__VA_ARGS__)
#endif
#ifndef __shfl_down_sync
#define __shfl_down_sync(mask, ...) __shfl_down(__VA_ARGS__)
#endif
#ifndef __shfl_xor_sync
#define __shfl_xor_sync(mask, ...) __shfl_xor(__VA_ARGS__)
#endif
#ifndef __ballot_sync
#define __ballot_sync(mask, pred) __ballot(pred)
#endif
#ifndef __any_sync
#define __any_sync(mask, pred) __any(pred)
#endif
#ifndef __all_sync
#define __all_sync(mask, pred) __all(pred)
#endif
#ifndef __syncwarp
#define __syncwarp(...) __builtin_amdgcn_wave_barrier()
#endif

// ``__grid_constant__`` marks a kernel parameter the driver passes by pointer; HIP
// passes it by value, so the qualifier has no meaning.
#ifndef __grid_constant__
#define __grid_constant__
#endif

// The read-only cache load shared by the routing kernels. A function, not a macro:
// HIP's headers declare __ldcg overloads of their own.
#ifndef __ldcg
template <typename T>
__device__ __forceinline__ T __ldcg(const T* pointer) {
  return __ldg(pointer);
}
#endif

// CUDA's spin hint: the HCU sleeps in ~64 ns units.
#ifndef __nanosleep
__device__ __forceinline__ void __nanosleep(unsigned ns) {
  (void)ns;  // s_sleep takes a constant: one ~64 ns step, the shortest hint
  __builtin_amdgcn_s_sleep(1);
}
#endif

// CUDA's infinity constant, from <math_constants.h>.
#ifndef CUDART_INF_F
#define CUDART_INF_F (__int_as_float(0x7f800000))
#endif

// A workgroup cannot hold more than 64 KB here, so a kernel whose staging buffer is
// larger takes it from global memory: the host binds this pointer after loading the
// module, and MEGAKERNEL_DYNAMIC_SMEM names the buffer the kernel indexes (HIP-PORT).
extern "C" {
__device__ void* __megakernel_dynamic_smem = nullptr;
}

#define MEGAKERNEL_DYNAMIC_SMEM(alignment, name) \
  uint8_t* name = reinterpret_cast<uint8_t*>(__megakernel_dynamic_smem)

// CUDA's device trap; clang's builtin compiles to the target's trap instruction.
#ifndef __trap
#define __trap() __builtin_trap()
#endif

// Thread-block clusters: AMD's clang has no cluster attribute or builtins. The
// megakernel's 2-CTA pairs are disabled with their TMA helpers; the placeholder rank
// is the block index's low bit, which is what the kernels' `pair = blockIdx.x / 2`
// split implies. Part of the port.
#ifndef __cluster_dims__
#define __cluster_dims__(...)
#endif

__device__ __forceinline__ unsigned int cluster_rank() {
  return blockIdx.x & 1u;
}

__device__ __forceinline__ unsigned int cluster_size() { return 2u; }

// cooperative_groups' cluster interface: CTAs do not see each other (HIP-PORT).
namespace cooperative_groups {
struct cluster_group {
  __device__ void sync() const {}
  __device__ unsigned int num_blocks() const { return 1u; }
  __device__ unsigned int block_rank() const { return 0u; }
  template <typename T>
  __device__ T* map_shared_rank(T* pointer, unsigned int) const {
    return pointer;  // HIP-PORT: a HCU CTA's own copy
  }
  template <typename T>
  __device__ const T* map_shared_rank(const T* pointer, unsigned int) const {
    return pointer;
  }
};
__device__ __forceinline__ cluster_group this_cluster() {
  return cluster_group{};
}
}  // namespace cooperative_groups

// The LDS address of a generic pointer. The TMA and mbarrier helpers that use it are
// disabled until their instructions are re-implemented; the HCU address them.
template <typename T>
__device__ __forceinline__ unsigned long long __cvta_generic_to_shared(T pointer) {
  return static_cast<unsigned long long>(
      reinterpret_cast<unsigned long>(pointer));
}

// Warp-wide reductions (CUDA SM80+): HIP's <cooperative_groups/reduce.h> calls these
// but this DTK's device functions do not define them. The wave is 64 lanes on a HCU,
// so this reduces over the lanes NVIDIA's 32-lane warp would not see; the kernels'
// warp-level logic is part of the port.
template <typename T>
__device__ __forceinline__ T __reduce_max_sync(unsigned mask, T value) {
  (void)mask;
  for (int offset = 16; offset > 0; offset /= 2) {
    const T other = __shfl_xor(value, offset);
    value = other > value ? other : value;
  }
  return value;
}

template <typename T>
__device__ __forceinline__ T __reduce_min_sync(unsigned mask, T value) {
  (void)mask;
  for (int offset = 16; offset > 0; offset /= 2) {
    const T other = __shfl_xor(value, offset);
    value = other < value ? other : value;
  }
  return value;
}

template <typename T>
__device__ __forceinline__ T __reduce_add_sync(unsigned mask, T value) {
  (void)mask;
  for (int offset = 16; offset > 0; offset /= 2) {
    value += __shfl_xor(value, offset);
  }
  return value;
}

template <typename T>
__device__ __forceinline__ T __reduce_or_sync(unsigned mask, T value) {
  (void)mask;
  for (int offset = 16; offset > 0; offset /= 2) {
    value |= __shfl_xor(value, offset);
  }
  return value;
}

template <typename T>
__device__ __forceinline__ T __reduce_and_sync(unsigned mask, T value) {
  (void)mask;
  for (int offset = 16; offset > 0; offset /= 2) {
    value &= __shfl_xor(value, offset);
  }
  return value;
}

template <typename T>
__device__ __forceinline__ T __reduce_xor_sync(unsigned mask, T value) {
  (void)mask;
  for (int offset = 16; offset > 0; offset /= 2) {
    value ^= __shfl_xor(value, offset);
  }
  return value;
}

__device__ __forceinline__ hip_bfloat16 __float2bfloat16_rn(float value) {
  return hip_bfloat16(value);
}

// HIP 6.3's <cooperative_groups/reduce.h> includes a header its install does not ship.
// The reductions the routing kernels use are the warp ones, so they are here.
namespace cooperative_groups {

template <typename T>
struct plus {
  __device__ __forceinline__ T operator()(T a, T b) const { return a + b; }
};

template <typename T>
struct greater {
  __device__ __forceinline__ T operator()(T a, T b) const { return a > b ? a : b; }
};

template <typename T>
struct less {
  __device__ __forceinline__ T operator()(T a, T b) const { return a < b ? a : b; }
};

template <typename Group, typename T, typename Operation>
__device__ __forceinline__ T reduce(Group group, T value, Operation operation) {
  const int width = static_cast<int>(group.size());
  for (int offset = width / 2; offset > 0; offset /= 2) {
    value = operation(value, __shfl_xor(value, offset, width));
  }
  return value;
}

}  // namespace cooperative_groups