/**
Copyright (c) 2026, Philip Deegan.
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
#ifndef MKN_GPU_HALF_HPP
#define MKN_GPU_HALF_HPP

// half types for the backend in use:
//
//  mkn::gpu::float16   IEEE-754 binary16, MKN_GPU_HAVE_FLOAT16 1 where declared
//  mkn::gpu::bfloat16  bfloat16, MKN_GPU_HAVE_BFLOAT16 1 where declared
//
//  nvcc: CUDA's __half / __nv_bfloat16, device code refusing _Float16, with mkn::kul::RealBits
//   for both (FixedPoint / Truncated of them in kernels)
//  else (CPU, clang CUDA, HIP): mkn::kul::float16 / bfloat16, the compiler's _Float16 / __bf16
//   where it has them (mkn/kul/lang/cpp/compiler/def/half.hpp)
//
//  is_floating_point_v: std::is_floating_point_v, and these, of std::decay_t<T>

#include "mkn/gpu/def.hpp"

#include "mkn/kul/lang/cpp/compiler/def/half.hpp"

#include <type_traits>

#if defined(__NVCC__)

#include "mkn/kul/precision.hpp"

#include <cstdint>

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#define MKN_GPU_HAVE_FLOAT16 1
#define MKN_GPU_HAVE_BFLOAT16 1

namespace mkn::gpu {
using float16 = __half;
using bfloat16 = __nv_bfloat16;
}  // namespace mkn::gpu

template <>
struct mkn::kul::RealBits<__half> {
  static constexpr std::uint32_t digits = 11;
};

template <>
struct mkn::kul::RealBits<__nv_bfloat16> {
  static constexpr std::uint32_t digits = 8;
};

#else

#define MKN_GPU_HAVE_FLOAT16 MKN_KUL_HAVE_FLOAT16
#define MKN_GPU_HAVE_BFLOAT16 MKN_KUL_HAVE_BFLOAT16

namespace mkn::gpu {
#if MKN_KUL_HAVE_FLOAT16
using float16 = mkn::kul::float16;
#endif
#if MKN_KUL_HAVE_BFLOAT16
using bfloat16 = mkn::kul::bfloat16;
#endif
}  // namespace mkn::gpu

#endif

namespace mkn::gpu::detail {

template <typename T>
constexpr bool is_floating_point_v = std::is_floating_point_v<T>
#if MKN_GPU_HAVE_FLOAT16
                                     or std::is_same_v<float16, T>
#endif
#if MKN_GPU_HAVE_BFLOAT16
                                     or std::is_same_v<bfloat16, T>
#endif
    ;

}  // namespace mkn::gpu::detail

namespace mkn::gpu {

// cv and references ignored
template <typename T>
static constexpr bool is_floating_point_v = detail::is_floating_point_v<std::decay_t<T>>;

}  // namespace mkn::gpu

#endif /* MKN_GPU_HALF_HPP */
