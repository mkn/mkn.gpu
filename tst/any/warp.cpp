#include "mkn/gpu.hpp"
#include "mkn/gpu/warp.hpp"
#include "mkn/kul/log.hpp"
#include "mkn/kul/test.hpp"

#include <cstddef>
#include <cstdint>
#include <set>
#include <string>
#include <vector>

MKN_KUL_TEST_DECLARE();

using namespace mkn::gpu;

static std::uint32_t constexpr THREADS = 256, BLOCKS = 8, N = THREADS * BLOCKS;

// thread i's key: keys shared by lanes in runs, strided, or alone
__host__ __device__ std::uint32_t key_of(std::uint32_t const i, std::uint32_t const pattern) {
  if (pattern == 0) return i / 3;  // runs of 3
  if (pattern == 1) return i % 5;  // every 5th lane
  if (pattern == 2) return 0;      // one key
  return i;                        // alone
}

// add_by_key over the threads taking part (all, or every other: diverged lanes), the leaders
//  adding their keys' sums into out: the host's sums, one leader a key a warp
void check(std::uint32_t const pattern, bool const diverged) {
  std::uint32_t const keys = N;
  DeviceMem<double> out(keys);
  DeviceMem<std::uint32_t> leaders(1);
  out.fill_n(0., keys), leaders.fill_n(0u, 1);
  auto* const o = out.p;
  auto* const l = leaders.p;
  DLauncher{dim3(BLOCKS), dim3(THREADS)}([=] __device__() {
    std::uint32_t const i = blockIdx.x * blockDim.x + threadIdx.x;
    if (diverged and (i & 1)) return;
    auto const mask = warp::active();
    auto const key = key_of(i, pattern);
    double x = i + 1.;  // integers: sums exact in any order
    if (warp::add_by_key(mask, key, x)) {
      atomicAdd(o + key, x);
      atomicAdd(l, 1u);
    }
  });
  std::vector<double> expect(keys, 0.);
  std::uint32_t const ws = warp_size();
  std::set<std::pair<std::uint32_t, std::uint32_t>> per_warp;  // (warp, key)
  for (std::uint32_t i = 0; i < N; ++i) {
    if (diverged and (i & 1)) continue;
    expect[key_of(i, pattern)] += i + 1.;
    per_warp.emplace(i / ws, key_of(i, pattern));
  }
  auto const got = out();
  auto const name = "pattern " + std::to_string(pattern) + (diverged ? " diverged" : "");
  MKN_KUL_TEST_CHECK(got == expect, name + ": the keys' sums");
  MKN_KUL_TEST_CHECK(leaders()[0] == per_warp.size(), name + ": a leader a key a warp");
}

void test_lanes() {
  DeviceMem<std::uint32_t> out(N);
  auto* const o = out.p;
  DLauncher{dim3(BLOCKS), dim3(THREADS)}([=] __device__() {
    std::uint32_t const i = blockIdx.x * blockDim.x + threadIdx.x;
    auto const mask = warp::active();
    // lane 0's index from every lane, whether any lane holds an even index, the lane
    o[i] = warp::shfl(mask, i, 0) * 1000 + std::uint32_t(warp::any(mask, i % 2 == 0)) +
           10 * warp::lane();
  });
  std::uint32_t const ws = warp_size();
  auto const got = out();
  bool ok = true;
  for (std::uint32_t i = 0; i < N; ++i)
    ok = ok and got[i] == (i / ws * ws) * 1000 + (ws > 1 or i % 2 == 0) + 10 * (i % ws);
  MKN_KUL_TEST_CHECK(ok, "lane, shfl, any");
}

int main() {
  KOUT(NON) << __FILE__;
  test_lanes();
  for (std::uint32_t pattern = 0; pattern < 4; ++pattern)
    for (bool const diverged : {false, true}) check(pattern, diverged);
}
