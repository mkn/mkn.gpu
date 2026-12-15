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
#include <unordered_set>

namespace mkn::gpu::detail {
// a layout's spans as its reserve in regions reads and writes them, a thread a span: checked
//  (every span), then each span's split written if the layout fits, else its arrivals folded
template <typename Size_t>
struct RegionsReserveSpans {
  kul::FloatingSpanView<Size_t> v;
  Size_t* arrivals = nullptr;
  Size_t const* regions = nullptr;

  // span c's arrivals and unclaimed reservations (past() false: no wrap)
  __device__ std::size_t folded(std::size_t const c) const {
    return std::size_t{arrivals[c]} + v.head[c] + v.tail[c];
  }
  // whether span c's folded count is past Size_t: each term against what is left, a Size_t as
  //  wide as std::size_t would wrap the sum
  __device__ bool past(std::size_t const c) const {
    constexpr std::size_t most = (std::numeric_limits<Size_t>::max)();
    std::size_t const a = arrivals[c], h = v.head[c];
    return h > most - a || v.tail[c] > most - a - h;
  }
  // span c's free slots in its region, before it and after it
  __device__ std::size_t room(std::size_t const c) const {
    return std::size_t{regions[c + 1]} - regions[c] - v.sizes[c];
  }
  // flags (the layout's two): [0] some span short of room, [1] some span's arrivals past Size_t;
  //  every writer stores the same
  __device__ void check(std::size_t const c, std::uint32_t* const flags) const {
    if (past(c))
      flags[1] = 1;
    else if (folded(c) > room(c))
      flags[0] = 1;
  }
  __device__ void apply(std::size_t const c, bool const fits) const {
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
  }
};

// RegionsReserves' queued layout: its spans, its first span of all queued
template <typename Size_t>
struct RegionsReserveEntry {
  RegionsReserveSpans<Size_t> spans;
  std::size_t first;
};
// the queued layout holding span g of all: the last starting at or before it
template <typename Size_t>
__device__ std::size_t entry_of(RegionsReserveEntry<Size_t> const* const E, std::size_t const n,
                                std::size_t const g) {
  std::size_t lo = 0, hi = n;
  while (hi - lo > 1)
    if (auto const mid = (lo + hi) / 2; E[mid].first <= g)
      lo = mid;
    else
      hi = mid;
  return lo;
}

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

// many layouts' reserves in regions as one (each as its own, ManagedFloatingSpanOps::reserve):
//  every span of every layout a thread, checked then written in two kernels, every layout's flags
//  read back by one copy. add the layouts, run (operator()), then fits(i) per layout. Kept by its
//  caller between reserves: its tables in managed memory, allocated only as they grow. A layout's
//  state (layout.state(): addresses) is kept until clear
template <typename Size_t = std::uint32_t>
class RegionsReserves {
 public:
  using State = kul::FloatingSpanState<Size_t>;

  void clear() {
    entries_.clear();
    states_.clear();
    added_.clear();
    queued_.clear();
    fits_.clear();
    spans_ = 0;
  }

  // layout i (those added before it): reserved by the run, or known now: nothing expected or no
  //  spans (fits), its regions not laid (does not: the caller lays it out). Placed in regions
  //  only, each once (by its spans' address: two entries of one layout would race on its spans)
  std::size_t add(State const& state) {
    if (state.placement != kul::FloatingSpanPlacement::regions)
      throw std::logic_error("RegionsReserves: a layout not placed in regions");
    if (state.view.starts && !added_.insert(state.view.starts).second)
      throw std::logic_error("RegionsReserves: a layout added twice");
    std::size_t const i = states_.size();
    states_.push_back(state);
    bool const none = (state.expected && !*state.expected) || state.view.spans == 0;
    bool const laid = state.regions_laid && *state.regions_laid;
    fits_.push_back(none || laid);  // a queued one's set by the run
    if (!none && laid) {
      entries_.push_back({{state.view, state.arrivals, state.regions}, spans_});
      queued_.push_back(i);
      spans_ += state.view.spans;
    }
    return i;
  }

  RegionsReserves& operator()() {
    std::size_t const n = entries_.size(), spans = spans_;
    if (n == 0) return *this;
    if (flags_.size() < 2 * n) flags_.resize(2 * n);
    auto const* const E = entries_.data();
    auto* const F = flags_.data();
    DLauncher{n}([=] __device__() {  // zeroed here and read back by a copy: never on the host
      if (auto const e = mkn::gpu::idx(); e < n) F[2 * e] = F[2 * e + 1] = 0;
    });
    DLauncher{spans}([=] __device__() {
      auto const g = mkn::gpu::idx();
      if (g >= spans) return;
      auto const e = detail::entry_of(E, n, g);
      E[e].spans.check(g - E[e].first, F + 2 * e);
    });
    checked_.resize(2 * n);
    mkn::gpu::take(F, checked_.data(), 2 * n);  // waits for the kernels before
    for (std::size_t e = 0; e < n; ++e)
      if (checked_[2 * e + 1])
        throw std::length_error("FloatingSpanLayout::reserve: arrivals past Size_t");
    DLauncher{spans}([=] __device__() {
      auto const g = mkn::gpu::idx();
      if (g >= spans) return;
      auto const e = detail::entry_of(E, n, g);
      E[e].spans.apply(g - E[e].first, F[2 * e] == 0);
    }).sync();
    for (std::size_t e = 0; e < n; ++e) {
      bool const fits = checked_[2 * e] == 0;
      auto const& state = states_[queued_[e]];
      fits_[queued_[e]] = fits;
      if (fits && state.expected) *state.expected = false;
    }
    return *this;
  }

  bool fits(std::size_t const i) const { return fits_[i]; }
  std::size_t size() const { return fits_.size(); }

 private:
  using Entry = detail::RegionsReserveEntry<Size_t>;  // detail: nvcc captures no private types

  std::vector<Entry, NoConstructAllocator<Entry>> entries_;  // the queued layouts
  // per queued layout two: [0] some span short of room, [1] some span's arrivals past Size_t
  std::vector<std::uint32_t, NoConstructAllocator<std::uint32_t>> flags_;
  std::vector<std::uint32_t> checked_;  // flags_ read back
  std::vector<State> states_;           // per layout (its arrays' and flags' addresses)
  std::unordered_set<Size_t const*> added_;  // the layouts' spans, each layout once
  std::vector<std::size_t> queued_;     // per queued layout its index
  std::vector<bool> fits_;              // per layout
  std::size_t spans_ = 0;               // the queued layouts' spans
};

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
  RegionsReserveSpans<Size_t> const s{state.view, state.arrivals, state.regions};
  std::size_t const spans = s.v.spans;
  DLauncher{1}([=] __device__() {  // zeroed here and read back by a copy: never on the host
    if (mkn::gpu::idx() == 0) flags[0] = flags[1] = 0;
  });
  DLauncher{spans}([=] __device__() {
    if (auto const c = mkn::gpu::idx(); c < spans) s.check(c, flags);
  });
  std::array<std::uint32_t, 2> checked{};
  mkn::gpu::take(flags, checked.data(), checked.size());  // waits for the kernels before
  if (checked[1]) throw std::length_error("FloatingSpanLayout::reserve: arrivals past Size_t");
  bool const fits = checked[0] == 0;
  DLauncher{spans}([=] __device__() {
    if (auto const c = mkn::gpu::idx(); c < spans) s.apply(c, fits);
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
