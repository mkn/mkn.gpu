// IWYU pragma: private, include "mkn/gpu.hpp"
// IWYU pragma: friend ".*mkn/gpu/(cpu|cuda|rocm|any)(/.*|\.hpp)"

#ifndef MKN_GPU_CPU_DEF_HPP
#define MKN_GPU_CPU_DEF_HPP

#include "mkn/kul/log.hpp"
#include "mkn/kul/assert.hpp"
#include "mkn/gpu/def.hpp"

#include <string>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>

#if defined(MKN_GPU_FN_PER_NS) && MKN_GPU_FN_PER_NS
#define MKN_GPU_NS mkn::gpu::cpu
#else
#define MKN_GPU_NS mkn::gpu
#endif  // MKN_GPU_FN_PER_NS

#if defined(__device__)
#pragma message("__device__ already defined")
#error  // check your compiler
#endif

#if defined(__host__)
#pragma message("__host__ already defined")
#error  // check your compiler
#endif

#if defined(__global__)
#pragma message("__global__ already defined")
#error  // check your compiler
#endif

// we need to exclude these for CPU only operations
#define __shared__
#define __device__
#define __host__
#define __global__
#define __launch_bounds__(...)
#define __syncthreads(...)

#if !defined(MKN_CPU_DO_NOT_DEFINE_DIM3)
#define MKN_CPU_DO_NOT_DEFINE_DIM3 0
#endif

#if !defined(dim3) and !MKN_CPU_DO_NOT_DEFINE_DIM3
struct dim3 {
  dim3() {}
  dim3(std::size_t x) : x{x} {}
  dim3(std::size_t x, std::size_t y) : x{x}, y{y} {}
  dim3(std::size_t x, std::size_t y, std::size_t z) : x{x}, y{y}, z{z} {}

  std::size_t x = 1, y = 1, z = 1;
};
// thread_local: host threads (e.g. one per stream) run kernels concurrently
dim3 static inline thread_local threadIdx, blockIdx, blockDim, gridDim;
#endif  // MKN_CPU_DO_NOT_DEFINE_DIM3

// a pseudo gpu block runs its threads one after the other, so plain updates are atomic
template <typename T>
T atomicAdd(T* const address, T const value) {
  T const old = *address;
  *address += value;
  return old;
}

template <typename T>
T atomicSub(T* const address, T const value) {
  T const old = *address;
  *address -= value;
  return old;
}

template <typename T>
T atomicCAS(T* const address, T const compare, T const value) {
  T const old = *address;
  if (old == compare) *address = value;
  return old;
}

namespace MKN_GPU_NS {

#define MKN_GPU_ASSERT(x) (KASSERT((x)))

std::size_t inline getMaxThreadsPerBlock(std::size_t const /*dev*/ = 0) { return 1024; }

// the host, one pseudo device: launches run one element at a time
DeviceProperties inline const& getDeviceProperties(std::size_t const /*dev*/ = 0) {
  static DeviceProperties const props = [] {
    DeviceProperties p;
    p.name = "Pseudo GPU";
    p.runtime = "cpu";
    p.multiProcessorCount = 1;
    p.maxThreadsPerBlock = getMaxThreadsPerBlock();
    p.warpSize = 1;
    return p;
  }();
  return props;
}

std::uint32_t inline getWarpSize(std::size_t const /*dev*/ = 0) { return 1; }

std::uint32_t inline warp_size(std::size_t const /*dev*/) { return 1; }
std::uint32_t inline warp_size() { return 1; }

// launches run one element per block, see launch in cpu/cls.hpp
std::size_t inline getKernelMaxThreadsPerBlock(void const* const /*f*/) { return 1; }

// shared memory is host memory, no limit to opt in to
std::size_t inline getMaxSharedMemoryPerBlock(std::size_t const /*dev*/ = 0) {
  return std::numeric_limits<std::size_t>::max();
}
std::size_t inline getMaxSharedMemoryPerBlockOptin(std::size_t const dev = 0) {
  return getMaxSharedMemoryPerBlock(dev);
}
std::size_t inline getKernelMaxDynamicSharedMemory(void const* const /*f*/) {
  return getMaxSharedMemoryPerBlock();
}
std::size_t inline getKernelStaticSharedMemory(void const* const /*f*/) { return 0; }
void inline setKernelMaxDynamicSharedMemory(void const* const /*f*/, std::size_t const /*bytes*/) {}

auto inline getLimitMallocHeapSize() {
  std::size_t bytes = 0;

  return bytes;
}

void inline setLimitMallocHeapSize(std::size_t const& /*bytes*/) {}

auto inline getLimitStackSize() {
  std::size_t bytes = 0;

  return bytes;
}

void inline setLimitStackSize(std::size_t const& /*bytes*/) {}

std::size_t inline getDevice() { return 0; }
void inline setDevice(std::size_t const& /*dev*/) {} /*noop*/
std::size_t inline deviceCount() { return 1; }

template <typename Size>
void alloc(void*& p, Size size) {
  KLOG(TRC) << "CPU alloced: " << size;
  MKN_GPU_ASSERT(p = std::malloc(size));
}

template <typename T, typename Size>
void alloc(T*& p, Size size) {
  KLOG(TRC) << "CPU alloced: " << size * sizeof(T);
  MKN_GPU_ASSERT(p = reinterpret_cast<T*>(std::malloc(size * sizeof(T))));
}

template <typename T, typename Size>
void alloc_host(T*& p, Size size) {
  KLOG(TRC) << "CPU alloced: " << size * sizeof(T);
  MKN_GPU_ASSERT(p = reinterpret_cast<T*>(std::malloc(size * sizeof(T))));
}

template <typename T, typename Size>
void alloc_managed(T*& p, Size size) {
  KLOG(TRC) << "CPU alloced: " << size * sizeof(T);
  MKN_GPU_ASSERT(p = reinterpret_cast<T*>(std::malloc(size * sizeof(T))));
}

void inline destroy(void* p) {
  KLOG(TRC);
  std::free(p);
}

template <typename T>
void destroy(T* p) {
  KLOG(TRC);
  std::free(p);
}

template <typename T>
void destroy_host(T* p) {
  KLOG(TRC);
  std::free(p);
}

template <typename T, typename Size>
void copy_on_device(T* dst, T const* src, Size size = 1) {
  KLOG(TRC);
  MKN_GPU_ASSERT(std::memcpy(dst, src, size * sizeof(T)));
}

// everything is host memory: copied now
template <typename T, typename Size = std::size_t>
void copy_on_device_async(T* dst, T const* src, Size size = 1) {
  KLOG(TRC);
  MKN_GPU_ASSERT(std::memcpy(dst, src, size * sizeof(T)));
}

template <typename Size>
void send(void* p, void* t, Size size = 1) {
  KLOG(TRC);
  MKN_GPU_ASSERT(std::memcpy(p, t, size));
}

template <typename T, typename Size>
void send(T* p, T const* t, Size size = 1) {
  KLOG(TRC);
  MKN_GPU_ASSERT(std::memcpy(p, t, size * sizeof(T)));
}
template <typename T, typename Size>
void send_async(T* p, T const* t, auto& /*stream*/, Size size = 1) {
  KLOG(TRC);
  send(p, t, size);
}

template <typename T, typename Size>
void take(T const* p, T* t, Size size = 1) {
  KLOG(TRC);
  MKN_GPU_ASSERT(std::memcpy(t, p, size * sizeof(T)));
}

template <typename T, typename Size>
void take_async(T const* p, T* t, auto& /*stream*/, Size size = 1) {
  KLOG(TRC);
  take(p, t, size);
}

// size values src -> dst: everything is host memory, copied now
template <typename T, typename Size>
void copy_async(T* dst, T const* src, auto& /*stream*/, Size size) {
  KLOG(TRC);
  MKN_GPU_ASSERT(std::memcpy(dst, src, size * sizeof(T)));
}

void inline sync() {}
void inline sync(std::size_t const /*stream*/) {}

// managed memory is host memory, always accessible
bool inline getConcurrentManagedAccess(std::size_t const /*dev*/ = 0) { return true; }

// managed memory is host memory, nothing to migrate
template <typename T, typename Size>
void prefetch(T const* /*p*/, Size /*size*/, std::size_t const /*dev*/ = 0,
              std::size_t const /*stream*/ = 0) {}

template <typename T, typename Size>
void prefetch_host(T const* /*p*/, Size /*size*/, std::size_t const /*stream*/ = 0) {}

}  // namespace MKN_GPU_NS

#endif /*MKN_GPU_CPU_DEF_HPP*/
