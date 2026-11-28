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

static std::size_t constexpr SIZES[] = {0, 1, 255, 100003};

// the byte memset (0, -1, repeated bytes), the 16 / 32 bit memsets (ROCm) and the kernel: values
//  beyond the fill untouched
template <typename T>
void check(T const val, std::string const& name) {
  Stream stream;
  for (auto const n : SIZES) {
    T const guard = val == T{7} ? T{9} : T{7};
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
  ManagedVector<T> v(1000, T{7});
  fill(v, val);
  bool ok = true;
  for (auto const& e : v) ok = ok and e == val;
  MKN_KUL_TEST_CHECK(ok, name + " fill");
}

int main() {
  KOUT(NON) << __FILE__;
  check<double>(0.0, "double 0");
  check<double>(1.5, "double 1.5");
  check<float>(-2.25f, "float");
  check<std::int64_t>(-1, "int64 -1");
  check<std::int64_t>(0x0123456789abcdefll, "int64");
  check<std::int32_t>(0x01010101, "int32 repeated bytes");
  check<std::int32_t>(123456, "int32");
  check<std::uint16_t>(0xbeef, "uint16");
  check<std::uint8_t>(0xab, "uint8");
}
