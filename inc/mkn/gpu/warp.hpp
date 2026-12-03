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
#ifndef MKN_GPU_WARP_HPP
#define MKN_GPU_WARP_HPP

#include "mkn/gpu.hpp"

#include <cstdint>

// device warp (wavefront) functions, the same on every backend
//
//   auto const mask = mkn::gpu::warp::active();
//   if (mkn::gpu::warp::add_by_key(mask, node, value)) atomicAdd(field + node, value);
//
// Mask_t: a bit a lane (32 on CUDA, 64 on ROCm: wave32 uses the low 32). mask: the lanes making
//  the call, every one of them making it (active() where lanes diverged before it).
// lane(): the thread's lane, its index in the block (x fastest) modulo warpSize.
// ballot / any: the predicate's lanes / whether any lane's holds. shfl: v from lane src.
// match_any: the lanes whose key equals this lane's. add_peers: the sum of x over peers (lanes
//  with this lane's key, from match_any) in the lowest of them, which gets true; the other
//  peers' x is left undefined. A tree: log2 of the peers steps, one shuffle each. add_by_key:
//  match_any then add_peers, for aggregating atomics (one a key, not a lane).
// CPU: a warp is one lane (blocks run their threads one after the other): every lane its own
//  peer, x unchanged.

namespace mkn::gpu::warp {

#if MKN_GPU_ROCM
using Mask_t = std::uint64_t;
#else
using Mask_t = std::uint32_t;
#endif

__device__ inline std::uint32_t lane() {
#if MKN_GPU_CPU
  return 0;
#else
  return (threadIdx.x + blockDim.x * (threadIdx.y + blockDim.y * threadIdx.z)) % warpSize;
#endif
}

__device__ inline Mask_t active() {
#if MKN_GPU_CUDA
  return __activemask();
#elif MKN_GPU_ROCM
  return __ballot(1);
#else
  return 1;
#endif
}

__device__ inline Mask_t ballot(Mask_t const mask, bool const predicate) {
#if MKN_GPU_CUDA
  return __ballot_sync(mask, predicate);
#elif MKN_GPU_ROCM
  return __ballot(predicate) & mask;
#else
  return predicate ? mask : 0;
#endif
}

__device__ inline bool any(Mask_t const mask, bool const predicate) {
  return ballot(mask, predicate) != 0;
}

template <typename T>
__device__ T shfl(Mask_t const mask, T const v, std::uint32_t const src) {
#if MKN_GPU_CUDA
  return __shfl_sync(mask, v, src);
#elif MKN_GPU_ROCM
  (void)mask;
  return __shfl(v, static_cast<int>(src));
#else
  (void)mask, (void)src;
  return v;
#endif
}

template <typename K>
__device__ Mask_t match_any(Mask_t const mask, K const key) {
#if MKN_GPU_CUDA
  return __match_any_sync(mask, key);
#elif MKN_GPU_ROCM
  return __match_any(key) & mask;
#else
  (void)key;
  return mask;
#endif
}

namespace detail {
__device__ inline std::uint32_t popcount(Mask_t const m) {
#if MKN_GPU_CUDA
  return __popc(m);
#elif MKN_GPU_ROCM
  return __popcll(m);
#else
  return m ? 1 : 0;  // one lane
#endif
}
__device__ inline std::uint32_t lowest(Mask_t const m) {  // m != 0
#if MKN_GPU_CUDA
  return __ffs(m) - 1;
#elif MKN_GPU_ROCM
  return __ffsll(static_cast<unsigned long long>(m)) - 1;
#else
  (void)m;
  return 0;
#endif
}
}  // namespace detail

template <typename T>
__device__ bool add_peers(Mask_t const mask, Mask_t const peers, T& x) {
  auto const me = lane();
  Mask_t const below = (Mask_t{1} << me) - 1;
  auto rank = detail::popcount(peers & below);  // among the peers
  bool const leader = rank == 0;
  Mask_t after = peers & ~below & ~(Mask_t{1} << me);  // the peers still summing, after this one
  // each step: even ranks add the next peer still summing, odd ranks are done, ranks halve
  while (any(mask, after != 0)) {
    auto const next = after ? detail::lowest(after) : me;
    T const t = shfl(mask, x, next);
    if (after and (rank & 1) == 0) x += t;
    bool const done = rank & 1;
    after &= ~ballot(mask, done);
    if (done) after = 0;
    rank >>= 1;
  }
  return leader;
}

template <typename K, typename T>
__device__ bool add_by_key(Mask_t const mask, K const key, T& x) {
  return add_peers(mask, match_any(mask, key), x);
}

}  // namespace mkn::gpu::warp

#endif /* MKN_GPU_WARP_HPP */
