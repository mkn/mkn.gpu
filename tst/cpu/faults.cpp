// the faults a GPU would have, see inc/mkn/gpu/cpu/fault.hpp. Run with memory protection keys if
//  there are any, then again without
#undef MKN_GPU_CPU_FAULTS  // whatever the profile
#define MKN_GPU_CPU_FAULTS 1

#include "mkn/gpu.hpp"
#include "mkn/gpu/trace.hpp"
#include "mkn/gpu/stream.hpp"
#include "mkn/kul/log.hpp"
#include "mkn/kul/test.hpp"

#include <unistd.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <numeric>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

MKN_KUL_TEST_DECLARE();

using namespace mkn::gpu;

template <typename T>
using ManagedVector = std::vector<T, ManagedAllocator<T>>;

std::size_t const PAGE = static_cast<std::size_t>(sysconf(_SC_PAGESIZE));
std::size_t constexpr PAGES = 10;
std::size_t const N = PAGES * PAGE / sizeof(float);

void inc(ManagedVector<float>& v) {
  DLauncher{v}([] __device__(float* d) { d[idx()] += 1; }, v).sync();
}

bool is(std::string const& range, std::size_t const host, std::size_t const device,
        std::size_t const invalid = 0) {
  auto const c = fault::counts(range);
  bool const ok = c.host == host and c.device == device and c.invalid == invalid;
  if (!ok) KOUT(NON) << range << ": " << c.host << " " << c.device << " " << c.invalid;
  return ok;
}

void test_managed() {
  ManagedVector<float> v(N, 1);
  {
    trace::Range outer{"managed"};
    {
      trace::Range range{"launch"};
      inc(v);
      inc(v);  // there already
    }
    {
      trace::Range range{"one page"};
      v[0] += 1;
      v[1] += 1;
    }
    {
      trace::Range range{"read all"};  // but for the page above
      MKN_KUL_TEST_CHECK(std::accumulate(v.begin(), v.end(), 0.f) == 3 * N + 2);
    }
  }
  MKN_KUL_TEST_CHECK(is("managed / launch", 0, PAGES));
  MKN_KUL_TEST_CHECK(is("managed / one page", 1, 0));
  MKN_KUL_TEST_CHECK(is("managed / read all", PAGES - 1, 0));
  MKN_KUL_TEST_CHECK(is("managed", 0, 0));
}

void test_prefetch() {
  ManagedVector<float> v(N, 1);
  {
    trace::Range range{"prefetch"};
    prefetch(v.data(), v.size());
    inc(v);
    prefetch_host(v.data(), v.size());
    MKN_KUL_TEST_CHECK(std::ranges::all_of(v, [](auto const e) { return e == 2; }));
  }
  MKN_KUL_TEST_CHECK(is("prefetch", 0, 0));
}

void test_device_mem() {
  std::vector<float> const host(N, 1);
  {
    trace::Range range{"device"};
    DeviceMem<float> mem{host};
    DLauncher{N}([] __device__(float* d) { d[idx()] += 1; }, mem).sync();
    MKN_KUL_TEST_CHECK(mem()[N - 1] == 2);
    MKN_KUL_TEST_CHECK(is("device", 0, 0));

    MKN_KUL_TEST_CHECK(mem.p[0] == 2);  // a crash on a GPU
    MKN_KUL_TEST_CHECK(is("device", 0, 0, 1));
  }
}

void test_copy() {
  ManagedVector<float> a(N, 1), b(N, 2);
  {
    trace::Range range{"copy"};
    copy(b, a);
    MKN_KUL_TEST_CHECK(is("copy", 0, 0));
    MKN_KUL_TEST_CHECK(b.back() == 1);  // the copy was on the device
  }
  MKN_KUL_TEST_CHECK(is("copy", 1, 0));
}

// host steps of some items while others are in launches
void test_threaded() {
  std::size_t constexpr items = 8;
  std::vector<ManagedVector<float>> datas(items, ManagedVector<float>(N, 1));
  std::vector<float*> ptrs;
  for (auto& d : datas) ptrs.push_back(d.data());
  auto** const p = ptrs.data();
  {
    ThreadedStreamLauncher launcher{datas, 4};
    launcher.dev([=] __device__(auto const i) { p[i][idx()] += 1; })
        .host([&](auto const i) {
          trace::Range range{"halve"};
          for (auto& e : datas[i]) e /= 2;
        })
        .dev([=] __device__(auto const i) { p[i][idx()] += 1; });
    launcher();
  }
  bool ok = true;
  for (auto const& d : datas) ok &= std::ranges::all_of(d, [](auto const e) { return e == 2; });
  MKN_KUL_TEST_CHECK(ok);
  std::string const join = "ThreadedStreamLauncher::join / ";
  auto const sum = [&](std::string const& range) {
    auto const a = fault::counts(range), b = fault::counts(join + range);
    return fault::Counts{a.host + b.host, a.device + b.device, a.invalid + b.invalid};
  };
  MKN_KUL_TEST_CHECK(sum("0:dev").device == items * PAGES);
  if (fault::detail::State::get().per_thread) {  // else some can be missed
    MKN_KUL_TEST_CHECK(sum("1:host / halve").host == items * PAGES);
    MKN_KUL_TEST_CHECK(sum("2:dev").device == items * PAGES);
  }
}

// one copied from by many threads, while also read in launches
void test_shared_source() {
  ManagedVector<float> src(N, 1);
  prefetch(src.data(), src.size());
  std::vector<std::thread> threads;
  for (int t = 0; t < 8; ++t)
    threads.emplace_back([&, t] {
      trace::Range range{"shared"};
      std::vector<float> dst(N);
      for (int i = 0; i < 100; ++i)
        if (t % 2)
          take(src.data(), dst.data(), N);
        else
          DLauncher{N}([s = src.data(), d = dst.data()] __device__() { d[idx()] = s[idx()]; });
    });
  for (auto& t : threads) t.join();
  MKN_KUL_TEST_CHECK(is("shared", 0, 0));
}

void test_report() {
  std::stringstream ss;
  fault::report(ss);
  MKN_KUL_TEST_CHECK(ss.str().find("managed / read all") != std::string::npos);
  fault::reset();
  MKN_KUL_TEST_CHECK(is("managed / read all", 0, 0));
}

int main(int, char** argv) {
  KOUT(NON) << __FILE__ << " protection keys: " << fault::detail::State::get().per_thread;
  test_managed();
  test_prefetch();
  test_device_mem();
  test_copy();
  test_threaded();
  test_shared_source();
  test_report();
  if (!std::getenv("MKN_GPU_CPU_FAULTS_PKEYS") and _mkn_kul_tester.failed() == 0) {
    _mkn_kul_tester.report();
    if (setenv("MKN_GPU_CPU_FAULTS_PKEYS", "0", 1) == 0) execv("/proc/self/exe", argv);
    MKN_KUL_TEST_CHECK(false, "no run without protection keys");
  }
}
