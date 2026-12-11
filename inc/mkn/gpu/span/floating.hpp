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
//  span a thread); the host's steps run after them only once they are synchronised. Placed in
//  regions its steps are kernels: nothing faulted over to the host

#include "mkn/gpu.hpp"
#include "mkn/gpu/scan.hpp"
#include "mkn/kul/dao/fn.hpp"
#include "mkn/kul/span/floating.hpp"

#include <cstddef>
#include <array>
#include <vector>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace mkn::gpu::detail {
// a layout's reserve in regions as kernels; flags: two in managed memory (ManagedFloatingSpanOps')
template <typename Size_t>
bool reserve_in_regions(kul::FloatingSpanState<Size_t>& state, std::uint32_t* flags);

// a layout in regions as kernels: what it works on, its size type and moves deduced. gaps
//  (nullptr: none) device readable; scratch two per span, flags the reserve's
//  (ManagedFloatingSpanOps'). Also layout_in_regions(state, gaps, moves, scratch, flags)
template <typename Size_t, typename Moves>
struct RegionsLayout {
  kul::FloatingSpanState<Size_t>& state;
  Size_t const* gaps;
  Moves& moves;
  std::size_t* scratch;
  std::uint32_t* flags;
};
template <typename Size_t, typename Moves>
RegionsLayout(kul::FloatingSpanState<Size_t>&, Size_t const*, Moves&, std::size_t*, std::uint32_t*)
    -> RegionsLayout<Size_t, Moves>;

template <typename Size_t, typename Moves>
void layout_in_regions(RegionsLayout<Size_t, Moves> const& on);
MKN_KUL_DAO_FN(void, layout_in_regions, RegionsLayout)
}  // namespace mkn::gpu::detail

namespace mkn::gpu {

// managed memory: unified and faulting, it lives on the device and migrates to the host as the
//  host touches it, the host's steps work on it. Nothing constructed on the host
//  (NoConstructAllocator: a resize does not touch it), the layout's arrays zeroed by a kernel
struct ManagedMemory {
  template <typename T>
  using allocator = NoConstructAllocator<T>;
  static constexpr bool local = false;
  static constexpr bool accessible = true;
};
static_assert(kul::FloatingSpanMemory<ManagedMemory>);

// a layout's steps over managed memory: the host's, but placed in regions its reserve and layout
//  are kernels (a thread a span: each span's within its own region, nothing slid, a layout's
//  regions a scan), synchronised before they return; zero is a kernel. Held by the layout: its
//  flags and scratch kept between steps (allocated only as the spans grow)
template <typename Size_t = std::uint32_t>
struct ManagedFloatingSpanOps : kul::FloatingSpanHostOps<Size_t> {
  using Host = kul::FloatingSpanHostOps<Size_t>;
  using State = kul::FloatingSpanState<Size_t>;

  template <typename Moves>
  bool reserve(State& state, Moves& slides) {
    if (state.placement != kul::FloatingSpanPlacement::regions) return Host::reserve(state, slides);
    if (state.expected && !*state.expected) return true;  // nothing to place
    if (!state.regions_laid || !*state.regions_laid) return false;
    return detail::reserve_in_regions(state, flags_.data());
  }

  template <typename Moves>
  void layout(State& state, Size_t const* const gaps, Moves& moves) {
    if (state.placement != kul::FloatingSpanPlacement::regions)
      return Host::layout(state, gaps, moves);
    if (scratch_.size() < 2 * state.view.spans) scratch_.resize(2 * state.view.spans);
    detail::layout_in_regions(state, gaps, moves, scratch_.data(), flags_.data());
  }

  // n values zeroed on the device (not faulted over to the host)
  void zero(Size_t* const p, std::size_t const n) {
    if (n == 0) return;
    DLauncher{n}([=] __device__() {
      if (auto const i = mkn::gpu::idx(); i < n) p[i] = 0;
    }).sync();
  }

 private:
  // [0] some span short of room, [1] some span's arrivals past Size_t
  std::vector<std::uint32_t, ManagedAllocator<std::uint32_t>> flags_ =
      std::vector<std::uint32_t, ManagedAllocator<std::uint32_t>>(2);
  // a layout's per span: [0, spans) each region's size then start, [spans, 2 spans) each non empty
  //  span's move's index
  std::vector<std::size_t, NoConstructAllocator<std::size_t>> scratch_;
};

template <typename Size_t = std::uint32_t>
using ManagedFloatingSpanLayout = kul::FloatingSpanLayout<Size_t, ManagedMemory>;

}  // namespace mkn::gpu

// a layout over managed memory: ManagedFloatingSpanOps its steps
template <typename Size_t>
struct mkn::kul::floating_span_ops<Size_t, mkn::gpu::ManagedMemory>
    : mkn::gpu::ManagedFloatingSpanOps<Size_t> {};

// the host's reserve in regions (kul::FloatingSpanHostOps) as two kernels: every span's folded
//  count (its arrivals and unclaimed reservations) checked against its region and Size_t first,
//  then each span's split written (fits) or its arrivals folded (short): nothing written past
//  Size_t
template <typename Size_t>
bool mkn::gpu::detail::reserve_in_regions(kul::FloatingSpanState<Size_t>& state,
                                          std::uint32_t* const flags) {
  auto const v = state.view;
  auto* const arrivals = state.arrivals;
  auto const* const regions = state.regions;
  std::size_t const spans = v.spans;
  DLauncher{1}([=] __device__() {  // zeroed here and read back by a copy: never on the host
    if (mkn::gpu::idx() == 0) flags[0] = flags[1] = 0;
  });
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
    if (a > std::size_t{(std::numeric_limits<Size_t>::max)()}) flags[1] = 1;
    if (a > room(c)) flags[0] = 1;  // every writer stores the same
  });
  std::array<std::uint32_t, 2> checked{};
  mkn::gpu::take(flags, checked.data(), checked.size());  // waits for the kernels before
  if (checked[1]) throw std::length_error("FloatingSpanLayout::reserve: arrivals past Size_t");
  bool const fits = checked[0] == 0;
  DLauncher{spans}([=] __device__() {
    auto const c = mkn::gpu::idx();
    if (c >= spans) return;
    auto const a = folded(c);
    if (fits) {
      std::size_t const start = v.starts[c];
      auto const [h, t] = kul::split_arrivals(a, start - regions[c],
                                              std::size_t{regions[c + 1]} - (start + v.sizes[c]));
      v.head[c] = static_cast<Size_t>(h);
      v.tail[c] = static_cast<Size_t>(t);
      arrivals[c] = 0;
    } else {
      arrivals[c] = static_cast<Size_t>(a);
      v.head[c] = v.tail[c] = 0;
    }
  }).sync();
  if (fits && state.expected) *state.expected = false;
  return fits;
}

// the host's layout in regions (kul::FloatingSpanHostOps) as kernels: each span's region (its
//  values, its arrivals and unclaimed reservations, its gap) and whether it moves, both scanned:
//  the regions' starts and the block's size, the moves' indices and count. Past Size_t throws
//  before anything changes. Then each span centred in its region, its move written, its arrivals
//  reserved in it (reserve_in_regions)
template <typename Size_t, typename Moves>
void mkn::gpu::detail::layout_in_regions(RegionsLayout<Size_t, Moves> const& on) {
  auto& state = on.state;
  auto const v = state.view;
  auto* const arrivals = state.arrivals;
  auto* const regions = state.regions;
  auto const* const gaps = on.gaps;
  std::size_t const spans = v.spans;
  auto* const region = on.scratch;
  auto* const index = on.scratch + spans;
  auto const room = [=] __device__(std::size_t const c) {
    return std::size_t{arrivals[c]} + v.head[c] + v.tail[c];
  };
  std::size_t total = 0, moved = 0;
  if (spans) {
    DLauncher{spans}([=] __device__() {
      auto const c = mkn::gpu::idx();
      if (c >= spans) return;
      region[c] = v.sizes[c] + room(c) + (gaps ? std::size_t{gaps[c]} : 0);
      index[c] = v.sizes[c] > 0;
    });  // the scans after it on the stream, each waiting for its total
    total = exclusive_scan(region, region, spans);
    moved = exclusive_scan(index, index, spans);
  }
  if (total > std::size_t{(std::numeric_limits<Size_t>::max)()})
    throw std::length_error("FloatingSpanLayout::layout: the block past Size_t");
  std::size_t const first = on.moves.size();
  on.moves.resize(first + moved);
  auto* const moves = on.moves.data() + first;
  DLauncher{spans + 1}([=] __device__() {  // the last thread the block's end
    auto const c = mkn::gpu::idx();
    if (c == spans) regions[spans] = static_cast<Size_t>(total);
    if (c >= spans) return;
    std::size_t const pos = region[c], end = c + 1 < spans ? region[c + 1] : total;
    std::size_t const n = v.sizes[c], r = room(c);
    auto const start = static_cast<Size_t>(pos + (end - pos - n) / 2);
    if (n > 0) moves[index[c]] = {v.starts[c], start, static_cast<Size_t>(n)};
    regions[c] = static_cast<Size_t>(pos);
    v.starts[c] = start;
    v.head[c] = v.tail[c] = 0;
    arrivals[c] = static_cast<Size_t>(r);
  });  // the reserve's copy of its flags waits for it
  state.view.capacity = total;
  *state.capacity = total;
  *state.regions_laid = true;
  if (state.expected) *state.expected = true;
  [[maybe_unused]] bool const fits = reserve_in_regions(state, on.flags);  // each region its own
}

#endif /* _MKN_GPU_SPAN_FLOATING_HPP_ */
