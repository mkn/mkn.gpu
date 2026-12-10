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
#ifndef _MKN_GPU_SPAN_FLOATING_HPP_
#define _MKN_GPU_SPAN_FLOATING_HPP_

// mkn.kul's FloatingSpanLayout over mkn::gpu's memory: its arrays (starts, sizes, head and tail
//  room) and the moves it gives in that memory. Kernels read the layout's view and claim slots (a
//  span a thread); the host's steps run after them only once they are synchronised

#include "mkn/gpu.hpp"
#include "mkn/kul/span/floating.hpp"

#include <cstddef>
#include <vector>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace mkn::gpu::detail {
// a layout's reserve in regions as kernels; flags: two in managed memory (ManagedFloatingSpanOps')
template <typename SIZE>
bool reserve_in_regions(kul::FloatingSpanState<SIZE>& state, std::uint32_t* flags);
}  // namespace mkn::gpu::detail

namespace mkn::gpu {

// managed memory (ManagedAllocator): unified and faulting, it lives on the device and migrates
//  to the host as the host touches it, the host's steps work on it
struct ManagedMemory {
  template <typename T>
  using allocator = ManagedAllocator<T>;
  static constexpr bool local = false;
  static constexpr bool accessible = true;
};
static_assert(kul::FloatingSpanMemory<ManagedMemory>);

// a layout's steps over managed memory: the host's, but a reserve placed in regions is kernels (a
//  thread a span: each span's within its own region, nothing slid), synchronised before it
//  returns. Held by the layout: its two flags kept between reserves (no allocation per reserve)
template <typename SIZE = std::uint32_t>
struct ManagedFloatingSpanOps : kul::FloatingSpanHostOps<SIZE> {
  using Host = kul::FloatingSpanHostOps<SIZE>;
  using State = kul::FloatingSpanState<SIZE>;

  template <typename Moves>
  bool reserve(State& state, Moves& slides) {
    if (state.placement != kul::FloatingSpanPlacement::regions) return Host::reserve(state, slides);
    if (state.expected && !*state.expected) return true;  // nothing to place
    if (!state.regions_laid || !*state.regions_laid) return false;
    return detail::reserve_in_regions(state, flags_.data());
  }

 private:
  // [0] some span short of room, [1] some span's arrivals past SIZE
  std::vector<std::uint32_t, ManagedAllocator<std::uint32_t>> flags_ =
      std::vector<std::uint32_t, ManagedAllocator<std::uint32_t>>(2);
};

template <typename SIZE = std::uint32_t>
using ManagedFloatingSpanLayout = kul::FloatingSpanLayout<SIZE, ManagedMemory>;

}  // namespace mkn::gpu

// a layout over managed memory: ManagedFloatingSpanOps its steps
template <typename SIZE>
struct mkn::kul::floating_span_ops<SIZE, mkn::gpu::ManagedMemory>
    : mkn::gpu::ManagedFloatingSpanOps<SIZE> {};

// the host's reserve in regions (kul::FloatingSpanHostOps) as two kernels: every span's folded
//  count (its arrivals and unclaimed reservations) checked against its region and SIZE first, then
//  each span's split written (fits) or its arrivals folded (short): nothing written past SIZE
template <typename SIZE>
bool mkn::gpu::detail::reserve_in_regions(kul::FloatingSpanState<SIZE>& state,
                                          std::uint32_t* const flags) {
  auto const v = state.view;
  auto* const arrivals = state.arrivals;
  auto const* const regions = state.regions;
  std::size_t const spans = v.spans;
  flags[0] = flags[1] = 0;
  auto const folded = [=] __device__(std::size_t const c) {
    return std::size_t{arrivals[c]} + v.head[c] + v.tail[c];
  };
  // span c's free slots in its region, before it and after it
  auto const room = [=] __device__(std::size_t const c) {
    return std::size_t{regions[c + 1]} - regions[c] - v.sizes[c];
  };
  DLauncher{spans}([=] __device__() {
    auto const c = mkn::gpu::idx();
    if (c >= spans) return;
    auto const a = folded(c);
    if (a > std::size_t{(std::numeric_limits<SIZE>::max)()}) flags[1] = 1;
    if (a > room(c)) flags[0] = 1;  // every writer stores the same
  }).sync();
  if (flags[1]) throw std::length_error("FloatingSpanLayout::reserve: arrivals past SIZE");
  bool const fits = flags[0] == 0;
  DLauncher{spans}([=] __device__() {
    auto const c = mkn::gpu::idx();
    if (c >= spans) return;
    auto const a = folded(c);
    if (fits) {
      std::size_t const start = v.starts[c];
      auto const [h, t] = kul::split_arrivals(a, start - regions[c],
                                              std::size_t{regions[c + 1]} - (start + v.sizes[c]));
      v.head[c] = static_cast<SIZE>(h);
      v.tail[c] = static_cast<SIZE>(t);
      arrivals[c] = 0;
    } else {
      arrivals[c] = static_cast<SIZE>(a);
      v.head[c] = v.tail[c] = 0;
    }
  }).sync();
  if (fits && state.expected) *state.expected = false;
  return fits;
}

#endif /* _MKN_GPU_SPAN_FLOATING_HPP_ */
