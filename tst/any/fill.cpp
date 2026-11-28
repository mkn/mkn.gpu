#include "mkn/gpu.hpp"
#include "mkn/kul/log.hpp"
#include "mkn/kul/test.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

MKN_KUL_TEST_DECLARE();

using namespace mkn::gpu;

template <typename T>
using ManagedVector = std::vector<T, ManagedAllocator<T>>;

// padding between tag and value: the kernel fills it, never a memset
struct Padded {
  unsigned char tag;
  int value;
  bool operator==(Padded const&) const = default;
};
static_assert(!detail::no_padding_v<Padded>);

static std::size_t constexpr SIZES[] = {0, 1, 255, 100003};

// the byte memset (0, -1, repeated bytes), the 16 / 32 bit memsets (ROCm) and the kernel: values
//  beyond the fill untouched (guard != val)
template <typename T>
void check(T const val, T const guard, std::string const& name) {
  Stream stream;
  for (auto const n : SIZES) {
    for (bool const on_stream : {false, true}) {
      ManagedVector<T> v(n + 1, guard);
      if (on_stream) {
        fill_async(v.data(), val, stream(), n);
        stream.sync();
      } else {
        fill_async(v.data(), val, n);
        mkn::gpu::sync();
      }
      bool ok = v[n] == guard;
      for (std::size_t i = 0; i < n; ++i) ok = ok and v[i] == val;
      MKN_KUL_TEST_CHECK(ok, name + " n=" + std::to_string(n) + (on_stream ? " stream" : ""));
    }
  }
  ManagedVector<T> v(1000, guard);
  fill(v, val);
  bool ok = true;
  for (auto const& e : v) ok = ok and e == val;
  MKN_KUL_TEST_CHECK(ok, name + " fill");
}

int main() {
  KOUT(NON) << __FILE__;
  check<double>(0.0, 7, "double 0");
  check<double>(1.5, 7, "double 1.5");
  check<float>(-2.25f, 7, "float");
  check<std::int64_t>(-1, 7, "int64 -1");
  check<std::int64_t>(0x0123456789abcdefll, 7, "int64");
  check<std::int32_t>(0x01010101, 7, "int32 repeated bytes");
  check<std::int32_t>(123456, 7, "int32");
  check<std::uint16_t>(0xbeef, 7, "uint16");
  check<std::uint8_t>(0xab, 7, "uint8");
  check<Padded>(Padded{0, 0}, Padded{7, 7}, "padded zero");
  check<Padded>(Padded{3, -5}, Padded{7, 7}, "padded");
}
