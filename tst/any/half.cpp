/**
Copyright (c) 2026, Philip Deegan.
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

#include "mkn/gpu.hpp"
#include "mkn/kul/log.hpp"
#include "mkn/kul/precision.hpp"
#include "mkn/kul/test.hpp"

#include <cstddef>
#include <string>
#include <vector>

MKN_KUL_TEST_DECLARE();

using namespace mkn::gpu;

static_assert(is_floating_point_v<float> and is_floating_point_v<double>);
static_assert(!is_floating_point_v<int>);
static_assert(is_floating_point_v<float const&> and is_floating_point_v<double&&>);
#if MKN_GPU_HAVE_FLOAT16
static_assert(is_floating_point_v<float16> and sizeof(float16) == 2);
static_assert(is_floating_point_v<float16 const&> and is_floating_point_v<float16 volatile>);
#endif
#if MKN_GPU_HAVE_BFLOAT16
static_assert(is_floating_point_v<bfloat16> and sizeof(bfloat16) == 2);
static_assert(is_floating_point_v<bfloat16 const&> and is_floating_point_v<bfloat16&&>);
#endif

static std::size_t constexpr N = 1000;

// Encoding of Real (a half type) on the device, its decode the same as on the host
template <typename Real, typename Encoding>
MKN_KUL_FN_SIG_ALL float encode_decode(float const x) {
  return static_cast<float>(static_cast<Real>(Encoding{static_cast<Real>(x)}));
}

template <typename Real, typename Encoding>
void round_trip(std::string const& name, float const tolerance) {
  std::vector<float> host(N);
  for (std::size_t i = 0; i < N; ++i) host[i] = static_cast<float>(i) / N;  // [0, 1)
  DeviceMem<float> dev{host};
  DLauncher{N}(
      [] __device__(float* d) {
        auto const i = idx();
        d[i] = encode_decode<Real, Encoding>(d[i]);
      },
      dev)
      .sync();
  auto const got = dev();
  bool same = true, near = true;
  for (std::size_t i = 0; i < N; ++i) {
    same = same and got[i] == encode_decode<Real, Encoding>(host[i]);
    near = near and got[i] - host[i] <= tolerance and host[i] - got[i] <= tolerance;
  }
  MKN_KUL_TEST_CHECK(same, name + ": device == host");
  MKN_KUL_TEST_CHECK(near, name + ": within its precision");
}

int main() {
  KOUT(NON) << __FILE__;
#if MKN_GPU_HAVE_FLOAT16
  round_trip<float16, mkn::kul::FixedPoint<1, float16>>("FixedPoint<1, float16>", 1.f / 256);
#endif
#if MKN_GPU_HAVE_BFLOAT16
  round_trip<bfloat16, mkn::kul::FixedPoint<1, bfloat16>>("FixedPoint<1, bfloat16>", 1.f / 256);
  round_trip<bfloat16, mkn::kul::Truncated<bfloat16, 2>>("Truncated<bfloat16, 2>", 1.f / 256);
#endif
}
