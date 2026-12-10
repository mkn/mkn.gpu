#include "mkn/gpu.hpp"
#include "mkn/gpu/def.hpp"
#include "mkn/gpu/span/floating.hpp"
#include "mkn/kul/log.hpp"
#include "mkn/kul/test.hpp"

#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <vector>

MKN_KUL_TEST_DECLARE();

using Layout = mkn::gpu::ManagedFloatingSpanLayout<>;
static_assert(std::is_same_v<Layout::Moves,
                             std::vector<Layout::Move, mkn::gpu::ManagedAllocator<Layout::Move>>>);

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

int main() {
  KOUT(NON) << __FILE__;
  test_claimed_on_device();
  return 0;
}
