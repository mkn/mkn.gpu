#include "mkn/gpu.hpp"
#include "mkn/gpu/def.hpp"
#include "mkn/gpu/span/floating.hpp"
#include "mkn/kul/log.hpp"
#include "mkn/kul/span/floating.hpp"
#include "mkn/kul/test.hpp"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>
#include <tuple>

MKN_KUL_TEST_DECLARE();

using Layout = mkn::gpu::ManagedFloatingSpanLayout<>;
static_assert(
    std::is_base_of_v<mkn::gpu::ManagedFloatingSpanOps<>,
                      mkn::kul::floating_span_ops<std::uint32_t, mkn::gpu::ManagedMemory>>);
static_assert(
    std::is_same_v<Layout::Moves,
                   std::vector<Layout::Move, mkn::gpu::NoConstructAllocator<Layout::Move>>>);

static constexpr std::uint32_t SPANS = 1000;  // not warp size divisible

// span k expects k % 5 arrivals, laid out on the host; a kernel (a thread a span) claims them,
//  writing k in each slot: every span's slots its own, the sizes the arrivals
void test_claimed_on_device() {
  Layout l{SPANS};
  std::size_t expected = 0;
  for (std::uint32_t k = 0; k < SPANS; ++k) {
    l.expect(k, k % 5);
    expected += k % 5;
  }
  MKN_KUL_TEST_CHECK(l.layout().empty());
  MKN_KUL_TEST_CHECK(l.capacity() == expected);
  if constexpr (!mkn::gpu::CompileFlags::withCPU)
    MKN_KUL_TEST_CHECK(mkn::gpu::Pointer{l.view().starts}.is_managed_ptr());

  std::vector<std::uint32_t, mkn::gpu::ManagedAllocator<std::uint32_t>> block(l.capacity(), SPANS);
  auto* const slots = block.data();
  auto const view = l.view();
  mkn::gpu::DLauncher{SPANS}([=] __device__() {
    auto const k = mkn::gpu::idx();
    if (k >= SPANS) return;
    for (std::uint32_t i = 0; i < k % 5; ++i) slots[view.claim(k)] = k;
  }).sync();

  bool ok = true;
  for (std::uint32_t k = 0; k < SPANS; ++k) {
    ok = ok and l.size(k) == k % 5 and !view.reserved(k);
    for (std::size_t i = l.start(k); i < l.start(k) + l.size(k); ++i) ok = ok and block[i] == k;
  }
  MKN_KUL_TEST_CHECK(ok, "every span's claimed slots hold it");
}

// placed in regions: the managed layout's reserve and layout (kernels) as the host's, step by
//  step: random arrivals, some claimed, some spans emptied, a layout when short (new gaps, in
//  managed memory: the kernels read them); every span's room and arrivals and every move the same
void test_regions_reserve_as_host() {
  using Host = mkn::kul::FloatingSpanLayout<>;
  auto constexpr regions = mkn::kul::FloatingSpanPlacement::regions;
  Layout dev{SPANS, {}, regions};
  Host host{SPANS, {}, regions};
  std::vector<std::uint32_t, mkn::gpu::ManagedAllocator<std::uint32_t>> gaps(SPANS);
  for (std::uint32_t k = 0; k < SPANS; ++k) gaps[k] = k % 3;
  std::uint32_t seed = 7;
  auto const next = [&](std::uint32_t const n) {
    return (seed = seed * 1664525u + 1013904223u) % n;
  };
  bool same = true;
  std::size_t shorts = 0, moves = 0;
  auto const layout = [&]() {
    auto const dmoves = dev.layout(gaps.data());
    auto const hmoves = host.layout(gaps.data());
    same = same and dev.capacity() == host.capacity() and dmoves.size() == hmoves.size();
    for (std::size_t i = 0; same and i < dmoves.size(); ++i) same = dmoves[i] == hmoves[i];
    for (std::uint32_t k = 0; k <= SPANS; ++k) same = same and dev.region(k) == host.region(k);
    moves += dmoves.size();
  };
  layout();
  for (std::size_t step = 0; step < 200; ++step) {
    for (std::size_t i = 0; i < 20; ++i) {
      auto const k = next(SPANS), n = next(3);
      dev.expect(k, n);
      host.expect(k, n);
    }
    Layout::Moves dslides;
    Host::Moves hslides;
    bool const fits = dev.reserve(dslides);
    same = same and fits == host.reserve(hslides) and dslides.empty() and hslides.empty();
    if (!fits) {
      ++shorts;
      for (std::uint32_t k = 0; k < SPANS; ++k) gaps[k] = next(4);
      layout();
    }
    for (std::uint32_t k = 0; k < SPANS; ++k) {
      same = same and dev.start(k) == host.start(k) and dev.size(k) == host.size(k) and
             dev.head_room(k) == host.head_room(k) and dev.tail_room(k) == host.tail_room(k) and
             dev.state().arrivals[k] == host.state().arrivals[k];
      if (dev.head_room(k) + dev.tail_room(k) and next(2)) {  // some claimed now
        std::ignore = dev.claim(k);
        std::ignore = host.claim(k);
      }
      if (next(40) == 0) {  // some emptied: no move for it in the next layout
        dev.clear(k);
        host.clear(k);
      }
    }
  }
  MKN_KUL_TEST_CHECK(same, "the managed reserve and layout as the host's, every step");
  MKN_KUL_TEST_CHECK(moves > 0, "layouts moved spans");
  MKN_KUL_TEST_CHECK(shorts > 0, "some reserves short, laid out again");
}

// many layouts' reserves as one (RegionsReserves) as each its own (its reserve), step by step:
//  layouts of different sizes (one a single span), random arrivals (some layouts none in a step),
//  one never laid out (short every time), the short ones laid out again (new gaps); every span's
//  room and arrivals, every layout's fit and index the same
void test_regions_reserves_as_each() {
  auto constexpr regions = mkn::kul::FloatingSpanPlacement::regions;
  std::vector<std::uint32_t> const sizes{SPANS, 37, 1, 513, 64};
  std::size_t const n = sizes.size(), unlaid = 3;
  std::vector<Layout> batched, each;
  for (auto const spans : sizes) {
    batched.push_back(Layout{spans, {}, regions});
    each.push_back(Layout{spans, {}, regions});
  }
  std::vector<std::uint32_t, mkn::gpu::ManagedAllocator<std::uint32_t>> gaps(SPANS);
  std::uint32_t seed = 11;
  auto const next = [&](std::uint32_t const m) {
    return (seed = seed * 1664525u + 1013904223u) % m;
  };
  auto const lay_out = [&](std::size_t const i) {
    for (std::uint32_t k = 0; k < sizes[i]; ++k) gaps[k] = next(4);
    std::ignore = batched[i].layout(gaps.data());
    std::ignore = each[i].layout(gaps.data());
  };
  for (std::size_t i = 0; i < n; ++i)
    if (i != unlaid) lay_out(i);

  mkn::gpu::RegionsReserves<> reserves;
  bool same = true;
  std::size_t shorts = 0, none = 0;
  for (std::size_t step = 0; step < 100; ++step) {
    reserves.clear();
    for (std::size_t i = 0; i < n; ++i) {
      if (next(4) == 0)
        ++none;  // nothing expected this step
      else
        for (std::size_t a = 0, m = 1 + next(3 * sizes[i]); a < m; ++a) {
          auto const k = next(sizes[i]), c = next(3);
          batched[i].expect(k, c);
          each[i].expect(k, c);
        }
      same = same and reserves.add(batched[i].state()) == i;
    }
    reserves();
    for (std::size_t i = 0; i < n; ++i) {
      Layout::Moves slides;
      bool const fits = each[i].reserve(slides);
      same = same and reserves.fits(i) == fits;
      for (std::uint32_t k = 0; k < sizes[i]; ++k)
        same = same and batched[i].start(k) == each[i].start(k) and
               batched[i].head_room(k) == each[i].head_room(k) and
               batched[i].tail_room(k) == each[i].tail_room(k) and
               batched[i].state().arrivals[k] == each[i].state().arrivals[k];
      if (!fits) {
        shorts += i != unlaid;
        if (i != unlaid) lay_out(i);
      }
      for (std::uint32_t k = 0; k < sizes[i]; ++k)  // some claimed now
        if (batched[i].head_room(k) + batched[i].tail_room(k) and next(2)) {
          std::ignore = batched[i].claim(k);
          std::ignore = each[i].claim(k);
        }
    }
  }
  MKN_KUL_TEST_CHECK(reserves.size() == n);
  MKN_KUL_TEST_CHECK(same, "the layouts reserved as one as each its own, every step");
  MKN_KUL_TEST_CHECK(shorts > 0, "some laid out layouts short, laid out again");
  MKN_KUL_TEST_CHECK(none > 0, "some layouts expected nothing in a step");

  bool twice = false;  // a layout added again: two entries would race on its spans
  try {
    std::ignore = reserves.add(batched[0].state());
  } catch (std::logic_error const&) {
    twice = true;
  }
  MKN_KUL_TEST_CHECK(twice, "a layout added twice throws");
}

// a 64 bit layout's folded count past Size_t though its sum wraps std::size_t: a reservation
//  unclaimed, then as many arrivals as expect takes. Its reserve and a batch's throw, the span as
//  it was
void test_regions_reserve_past_size_t() {
  using Size_t = std::uint64_t;
  using Layout64 = mkn::gpu::ManagedFloatingSpanLayout<Size_t>;
  auto constexpr regions = mkn::kul::FloatingSpanPlacement::regions;
  auto constexpr most = (std::numeric_limits<Size_t>::max)();
  std::vector<Size_t, mkn::gpu::ManagedAllocator<Size_t>> gaps(1, 1);
  auto const reserved = [&] {  // one slot reserved, unclaimed, then the most arrivals
    Layout64 l{1, {}, regions};
    std::ignore = l.layout(gaps.data());
    l.expect(0, 1);
    typename Layout64::Moves slides;
    std::ignore = l.reserve(slides);
    l.expect(0, most);
    return l;
  };
  auto const throws = [](auto&& fn) {
    try {
      fn();
    } catch (std::length_error const&) {
      return true;
    }
    return false;
  };
  auto const as_was = [&](Layout64& l) {
    return l.state().arrivals[0] == most and l.head_room(0) + l.tail_room(0) == 1;
  };

  auto single = reserved();
  MKN_KUL_TEST_CHECK(throws([&] {
                       typename Layout64::Moves slides;
                       std::ignore = single.reserve(slides);
                     }),
                     "a reserve past Size_t throws");
  MKN_KUL_TEST_CHECK(as_was(single), "the span as it was");

  auto batched = reserved();
  mkn::gpu::RegionsReserves<Size_t> reserves;
  std::ignore = reserves.add(batched.state());
  MKN_KUL_TEST_CHECK(throws([&] { reserves(); }), "a batch past Size_t throws");
  MKN_KUL_TEST_CHECK(as_was(batched), "the span as it was");
}

int main() {
  KOUT(NON) << __FILE__;
  test_claimed_on_device();
  test_regions_reserve_as_host();
  test_regions_reserves_as_each();
  test_regions_reserve_past_size_t();
  return 0;
}
