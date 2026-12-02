// Event: recorded around work on the default stream and on a stream, b - a its time (b waited for)

#include "mkn/gpu.hpp"
#include "mkn/kul/log.hpp"
#include "mkn/kul/test.hpp"

#include <algorithm>
#include <cstddef>
#include <string>
#include <vector>

MKN_KUL_TEST_DECLARE();

using namespace mkn::gpu;

template <typename T>
using ManagedVector = std::vector<T, ManagedAllocator<T>>;

static constexpr std::size_t NUM = 1 << 20;

void check(bool const on_stream) {
  std::string const name = on_stream ? "stream" : "default stream";
  Stream stream;
  ManagedVector<float> v(NUM, 0);
  auto* const p = v.data();
  Event a, b;
  on_stream ? a(stream) : a();
  for (int i = 0; i < 8; ++i) {
    DLauncher launcher{NUM};
    if (on_stream) launcher.s = stream();
    launcher([=] __device__() { p[idx()] += 1; });
  }
  on_stream ? b(stream) : b();
  float const ms = b - a;
  MKN_KUL_TEST_CHECK(ms >= 0, name + " elapsed");
  MKN_KUL_TEST_CHECK(b.finished(), name + " finished");
  MKN_KUL_TEST_CHECK(std::ranges::all_of(v, [](auto const f) { return f == 8; }), name + " work");
}

int main() {
  KOUT(NON) << __FILE__;
  check(false);
  check(true);
}
