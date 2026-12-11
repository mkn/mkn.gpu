// IWYU pragma: private, include "mkn/gpu.hpp"
// IWYU pragma: friend ".*mkn/gpu/(cpu|cuda|rocm|any)(/.*|\.hpp)"

#ifndef MKN_GPU_CUDA_API_HPP
#define MKN_GPU_CUDA_API_HPP

#include "mkn/gpu/cuda/def.hpp"  // IWYU pragma: export

#include <cuda_runtime.h>
#include <cstdint>
#include <cstddef>

namespace mkn::gpu::cuda {

template <typename Size_t = std::uint32_t /*max 4294967296*/>
__device__ Size_t idx() {
  Size_t width = gridDim.x * blockDim.x;
  Size_t height = gridDim.y * blockDim.y;
  Size_t x = blockDim.x * blockIdx.x + threadIdx.x;
  Size_t y = blockDim.y * blockIdx.y + threadIdx.y;
  Size_t z = blockDim.z * blockIdx.z + threadIdx.z;
  return x + (y * width) + (z * width * height);
}

template <typename Size_t = std::uint32_t /*max 4294967296*/>
__device__ Size_t block_idx_x() {
  return blockIdx.x;
}

}  // namespace mkn::gpu::cuda

namespace MKN_GPU_NS {

template <typename F, typename... Args>
__global__ static void global_d_kernel(F f, Args... args) {
  MKN_KUL_INLINE_CALL f(args...);
}

//

template <typename F, typename... Args>
__global__ static void global_gd_kernel(F f, std::size_t s, Args... args) {
  if (auto i = mkn::gpu::cuda::idx(); i < s) MKN_KUL_INLINE_CALL f(args...);
}

}  // namespace MKN_GPU_NS

//

#endif /*MKN_GPU_CUDA_API_HPP*/
