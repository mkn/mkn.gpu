/**
Copyright (c) 2024, Philip Deegan.
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are
met:

    * Redistributions of source code must retain the above copyright
notice, this list of conditions and the following disclaimer.
    * Redistributions in binary form must reproduce the above
copyright notice, this list of conditions and the following disclaimer
in the documentation and/or other materials provided with the
distribution.
    * Neither the name of Philip Deegan nor the names of its
contributors may be used to endorse or promote products derived from
this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
"AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
(INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
*/
// IWYU pragma: private, include "mkn/gpu.hpp"
#ifndef MKN_GPU_ROCM_HPP
#define MKN_GPU_ROCM_HPP

#include "mkn/kul/log.hpp"

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <type_traits>
#include <mutex>
#include <map>
#include <stdexcept>
#include <string>
#include <cstdio>
// -x hip implicitly includes the angle bracket form
// IWYU pragma: no_include <hip/hip_runtime.h>
#include "hip/hip_runtime.h"     // IWYU pragma: export
#include "mkn/gpu/rocm/def.hpp"  // IWYU pragma: export
#include "mkn/gpu/rocm/api.hpp"  // IWYU pragma: export
#include "mkn/gpu/rocm/cls.hpp"  // IWYU pragma: export

namespace MKN_GPU_NS {

#include "mkn/gpu/any/inc/launchers.ipp"  // IWYU pragma: export

template <typename T, typename V>
__global__ void _vector_fill(T* a, V t, std::size_t s) {
  if (auto i = mkn::gpu::hip::idx(); i < s) a[i] = t;
}

// size values from p set to val, queued on stream (nothing waits): a byte memset when every byte of
//  val is the same (0 of any type, any 1 byte type), hip's 16 / 32 bit memsets for those sizes,
//  else a kernel (no 64 bit memset). T trivially copyable
template <typename T, typename Size>
void fill_async(T* const p, T const val, hipStream_t& stream, Size const size) {
  KLOG(TRC);
  if (size == 0) return;
  if (auto const byte = detail::repeated_byte(val)) {
    MKN_GPU_ASSERT(hipMemsetAsync(p, *byte, size * sizeof(T), stream));
    return;
  }
  if constexpr (sizeof(T) == 2 && detail::no_padding_v<T>) {
    MKN_GPU_ASSERT(hipMemsetD16Async(reinterpret_cast<hipDeviceptr_t>(p),
                                     std::bit_cast<std::uint16_t>(val), size, stream));
  } else if constexpr (sizeof(T) == 4 && detail::no_padding_v<T>) {
    MKN_GPU_ASSERT(hipMemsetD32Async(reinterpret_cast<hipDeviceptr_t>(p),
                                     std::bit_cast<std::int32_t>(val), size, stream));
  } else {
    GLauncher launcher{static_cast<std::size_t>(size)};
    launcher.s = stream;
    launcher(_vector_fill<T, T>, p, val, static_cast<std::size_t>(size));
  }
}

// as above on the default stream: p ready after a sync, or for anything later on the default stream
template <typename T, typename Size = std::size_t>
void fill_async(T* const p, T const val, Size const size = 1) {
  hipStream_t stream = 0;
  fill_async(p, val, stream, size);
}

template <typename Container, typename T>
void fill(Container& c, std::size_t const size, T const val) {
  fill_async(c.data(), static_cast<typename Container::value_type>(val), size);
  sync();
}

template <typename Container, typename T>
void fill(Container& c, T const val) {
  fill(c, c.size(), val);
}

#include "mkn/gpu/any/inc/prinfo.ipp"  // IWYU pragma: export

void inline print_gpu_mem_used() {
  double free_m = 0, total_m = 0, used_m = 0;
  std::size_t free_t = 0, total_t = 0;
  MKN_GPU_ASSERT(hipMemGetInfo(&free_t, &total_t));
  free_m = free_t / 1048576.0;
  total_m = total_t / 1048576.0;
  used_m = total_m - free_m;
  printf("  mem free %zu .... %f MB mem total %zu....%f MB mem used %f MB\n", free_t, free_m,
         total_t, total_m, used_m);
}

#include "mkn/gpu/any/inc/devfunc.ipp"  // IWYU pragma: export

}  // namespace MKN_GPU_NS

#undef MKN_GPU_ASSERT

#endif /* MKN_GPU_ROCM_HPP */
