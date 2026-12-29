// IWYU pragma: private, include "mkn/gpu.hpp"
// IWYU pragma: friend ".*mkn/gpu/(cpu|cuda|rocm|any)(/.*|\.hpp)"

#ifndef MKN_GPU_CPU_CLS_HPP
#define MKN_GPU_CPU_CLS_HPP

// device.ipp uses devmem_replace from itself, iwyu credits it to the public header
// IWYU pragma: no_include "mkn/gpu.hpp"

#include "mkn/gpu/any/cls.hpp"  // IWYU pragma: export

#include "mkn/gpu/cpu/def.hpp"  // IWYU pragma: export
#include "mkn/kul/span.hpp"     // IWYU pragma: keep
#include "mkn/kul/log.hpp"

#include <tuple>
#include <memory>
#include <utility>
#include <vector>
#include <chrono>
#include <functional>
#include <type_traits>

namespace MKN_GPU_NS {

struct Stream {
  Stream() {}
  ~Stream() {}

  auto& operator()() { return stream; };
  void sync() {}

  std::size_t stream = 0;
};

// a point in time to time between, as the device backends' Event: recorded with (), b - a the
//  milliseconds from a to b
struct Event {
  Event() = default;
  Event(Event const&) = delete;
  Event& operator=(Event const&) = delete;

  Event& operator()() {
    at = std::chrono::steady_clock::now();
    return *this;
  }
  Event& operator()(Stream& /*stream*/) { return (*this)(); }

  Event const& sync() const { return *this; }
  bool finished() const { return true; }

  float operator-(Event const& that) const {
    return std::chrono::duration<float, std::milli>(at - that.at).count();
  }

  std::chrono::steady_clock::time_point at{};
};

struct StreamEvent {
  StreamEvent(Stream&) {}
  ~StreamEvent() {}

  auto& operator()(std::function<void()> fn = {}) {
    fn();
    return *this;
  }

  bool finished() const { return fin; }

  Stream stream;
  bool fin = 1;
  std::function<void()> _fn;
};

template <typename T>
struct Pointer {
  Pointer(T* _t) : t{_t} {}

  bool is_unregistered_ptr() const { return t == nullptr; }
  // everything is host memory, but for MKN_GPU_CPU_FAULTS
  bool is_host_ptr() const { return !kind(); }
  bool is_device_ptr() const { return kind() == fault::Kind::DEVICE; }
  bool is_managed_ptr() const { return kind() == fault::Kind::MANAGED; }
  auto kind() const { return fault::kind_of(t); }

  T* t;
};

#include "mkn/gpu/any/inc/alloc.ipp"   // IWYU pragma: export
#include "mkn/gpu/any/inc/device.ipp"  // IWYU pragma: export

namespace detail {
static thread_local std::size_t idx = 0;
}

template <bool _sync = true, typename F, typename... Args>
void launch(F f, dim3 g, dim3 b, std::size_t /*ds*/, std::size_t /*stream*/, Args&&... args) {
  KLOG(TRC) << (g.x * g.y * g.z) * (b.x * b.y * b.z);
  gridDim = g;
  blockDim = b;
  std::apply(
      [&](auto&&... params) {
        fault::Launch const on_device;
        for (blockIdx.z = 0; blockIdx.z < g.z; ++blockIdx.z)
          for (blockIdx.y = 0; blockIdx.y < g.y; ++blockIdx.y)
            for (blockIdx.x = 0; blockIdx.x < g.x; ++blockIdx.x)
              for (threadIdx.z = 0; threadIdx.z < b.z; ++threadIdx.z)
                for (threadIdx.y = 0; threadIdx.y < b.y; ++threadIdx.y)
                  for (threadIdx.x = 0; threadIdx.x < b.x; ++threadIdx.x) {
                    f(params...);
                    ++detail::idx;
                  }
      },
      devmem_replace(std::forward_as_tuple(args...), std::make_index_sequence<sizeof...(Args)>()));

  detail::idx = 0;
  blockIdx = threadIdx = dim3{0, 0, 0};
}

// as the GPU Graph, but nothing is recorded: capture keeps fn and launch calls it again. Unlike
//  on a GPU, host code in fn runs on every launch and kernel arguments are read again
struct Graph {
  Graph() = default;
  Graph(Graph const&) = delete;
  Graph& operator=(Graph const&) = delete;

  template <typename Fn>
  Graph& capture(Stream&, Fn&& fn) {
    replay = std::forward<Fn>(fn);
    return *this;
  }

  template <typename Fn>
  Graph& capture(std::vector<Stream>&, Fn&& fn) {
    replay = std::forward<Fn>(fn);
    return *this;
  }

  Graph& launch(Stream&) {
    if (replay) replay();
    return *this;
  }

  std::size_t nodes() const { return 0; }  // not known without recording
  bool empty() const { return !replay; }
  void reset() { replay = {}; }

  std::function<void()> replay;
};

// as on a GPU stream, prior work has completed
void inline launch_host_fn(Stream&, void (*fn)(void*), void* data) { fn(data); }

// launch dimensions and native stream, see GlobalLauncher/DeviceLauncher
struct Launcher {
  Launcher(dim3 _g, dim3 _b) : g{_g}, b{_b} {}
  Launcher(std::size_t w, std::size_t h, std::size_t tpx, std::size_t tpy)
      : Launcher{dim3(mkn::gpu::grid_dim(w, tpx), mkn::gpu::grid_dim(h, tpy)), dim3(tpx, tpy)} {}
  Launcher(std::size_t x, std::size_t y, std::size_t z, std::size_t tpx, std::size_t tpy,
           std::size_t tpz)
      : Launcher{dim3(mkn::gpu::grid_dim(x, tpx), mkn::gpu::grid_dim(y, tpy),
                      mkn::gpu::grid_dim(z, tpz)),
                 dim3(tpx, tpy, tpz)} {}

  std::size_t ds = 0 /*dynamicShared*/;
  dim3 g /*gridDim*/, b /*blockDim*/;
  std::size_t s = 0;
};

}  // namespace MKN_GPU_NS

#endif /*MKN_GPU_CPU_CLS_HPP*/
