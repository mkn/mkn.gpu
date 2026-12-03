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
#ifndef MKN_GPU_SMI_HPP
#define MKN_GPU_SMI_HPP

// a device's live state (memory, clocks, temperature, power, utilisation), as DeviceProperties is
//  what a device is: read through the vendor's management library, NVML (CUDA builds) or AMD SMI
//  (ROCm builds), opened at first use (dlopen: no link dependency); their types from the vendor's
//  header when there (the toolkit's, the ROCm release's). Every value optional: empty without the
//  library, the header or the device. Memory without a library: the runtime's (cudaMemGetInfo /
//  hipMemGetInfo, which needs a context), on the CPU backend /proc/meminfo

#include "mkn/gpu.hpp"
#include "mkn/gpu/def.hpp"

#include <dlfcn.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <optional>
#include <string>
#include <vector>

#if !defined(MKN_GPU_SMI_NVML)
#if MKN_GPU_CUDA && __has_include(<nvml.h>)
#define MKN_GPU_SMI_NVML 1
#else
#define MKN_GPU_SMI_NVML 0
#endif
#endif

#if !defined(MKN_GPU_SMI_AMD)
#if MKN_GPU_ROCM && __has_include(<amd_smi/amdsmi.h>)
#define MKN_GPU_SMI_AMD 1
#else
#define MKN_GPU_SMI_AMD 0
#endif
#endif

#if MKN_GPU_SMI_NVML
#include <nvml.h>
#endif
#if MKN_GPU_SMI_AMD
#include <amd_smi/amdsmi.h>
#endif

namespace mkn::gpu {

// bytes
struct Memory {
  std::size_t free = 0, total = 0;
  std::size_t used() const { return total - free; }
};

// what each value is: none when the library or the device does not report it
struct DeviceState {
  std::optional<Memory> memory;
  std::optional<std::uint32_t> sm_clock, memory_clock;           // MHz
  std::optional<std::uint64_t> throttle_reasons;                 // the vendor's bitmask (NVML)
  std::optional<double> temperature;                             // Celsius
  std::optional<double> power;                                   // W
  std::optional<std::uint32_t> utilisation, memory_utilisation;  // %
};

}  // namespace mkn::gpu

namespace mkn::gpu::detail {

// a shared library opened for the process (closed with it), functions found by name
struct SharedLibrary {
  explicit SharedLibrary(char const* name) : handle{dlopen(name, RTLD_NOW | RTLD_LOCAL)} {}
  ~SharedLibrary() {
    if (handle) dlclose(handle);
  }
  SharedLibrary(SharedLibrary const&) = delete;
  SharedLibrary& operator=(SharedLibrary const&) = delete;

  template <typename Fn_t>
  Fn_t* function(char const* name) const {
    return handle ? reinterpret_cast<Fn_t*>(dlsym(handle, name)) : nullptr;
  }

  void* handle;
};

// an AMD SMI reading: 0xFFFF and 0xFFFFFFFF are its "unavailable", which a successful query can
//  return (fields copied from the 16 bit metrics table)
inline std::optional<std::uint32_t> amd_reading(std::uint32_t const v) {
  if (v == 0xFFFFu or v == 0xFFFFFFFFu) return std::nullopt;
  return v;
}

// a percentage reading: an AMD SMI reading no more than 100
inline std::optional<std::uint32_t> amd_percent(std::uint32_t const v) {
  auto const r = amd_reading(v);
  if (r and *r <= 100) return r;
  return std::nullopt;
}

// watts from AMD SMI's current then average socket power, 0 not a reading either: none when
//  neither is one
inline std::optional<double> power_w(std::uint32_t const current, std::uint32_t const average) {
  for (auto const w : {current, average})
    if (auto const r = amd_reading(w); r and *r != 0) return *r;
  return std::nullopt;
}

// MemAvailable / MemTotal (kB) from /proc/meminfo
inline std::optional<Memory> host_memory() {
  std::ifstream meminfo{"/proc/meminfo"};
  std::string key;
  std::size_t kb = 0, available = 0, total = 0;
  std::string unit;
  while (meminfo >> key >> kb) {
    std::getline(meminfo, unit);
    if (key == "MemTotal:") total = kb * 1024;
    if (key == "MemAvailable:") available = kb * 1024;
  }
  if (total == 0) return std::nullopt;
  return Memory{available, total};
}

#if MKN_GPU_CUDA
// device dev's free / total memory as the runtime sees it (its context made if none)
inline std::optional<Memory> runtime_memory(std::size_t const dev) {
  int current = 0;
  if (cudaGetDevice(&current) != cudaSuccess) return std::nullopt;
  if (cudaSetDevice(static_cast<int>(dev)) != cudaSuccess) return std::nullopt;
  std::size_t free = 0, total = 0;
  auto const result = cudaMemGetInfo(&free, &total);
  (void)cudaSetDevice(current);
  if (result != cudaSuccess) return std::nullopt;
  return Memory{free, total};
}
#elif MKN_GPU_ROCM
inline std::optional<Memory> runtime_memory(std::size_t const dev) {
  int current = 0;
  if (hipGetDevice(&current) != hipSuccess) return std::nullopt;
  if (hipSetDevice(static_cast<int>(dev)) != hipSuccess) return std::nullopt;
  std::size_t free = 0, total = 0;
  auto const result = hipMemGetInfo(&free, &total);
  (void)hipSetDevice(current);
  if (result != hipSuccess) return std::nullopt;
  return Memory{free, total};
}
#endif

#if MKN_GPU_SMI_NVML
// NVML, initialised at first use, shut down with the process. Functions declared here (stable
//  since NVML's first releases), types from nvml.h: headers that dropped a name (e.g.
//  nvmlDeviceGetTemperature) still build
struct Nvml {
  using Init_t = nvmlReturn_t();
  using ByPciBusId_t = nvmlReturn_t(char const*, nvmlDevice_t*);
  using MemoryInfo_t = nvmlReturn_t(nvmlDevice_t, nvmlMemory_t*);
  using ClockInfo_t = nvmlReturn_t(nvmlDevice_t, nvmlClockType_t, unsigned int*);
  using Reasons_t = nvmlReturn_t(nvmlDevice_t, unsigned long long*);
  using Temperature_t = nvmlReturn_t(nvmlDevice_t, unsigned int /*sensor*/, unsigned int*);
  using Power_t = nvmlReturn_t(nvmlDevice_t, unsigned int*);
  using Utilization_t = nvmlReturn_t(nvmlDevice_t, nvmlUtilization_t*);
  using MigMode_t = nvmlReturn_t(nvmlDevice_t, unsigned int* /*current*/,
                                 unsigned int* /*pending*/);

  Nvml() {
    auto* const init = lib.function<Init_t>("nvmlInit_v2");
    ok = init and init() == NVML_SUCCESS;
  }
  ~Nvml() {
    if (ok and shutdown) shutdown();
  }

  static Nvml& INSTANCE() {
    static Nvml nvml;
    return nvml;
  }

  // CUDA device dev's handle, by its PCI bus id (CUDA_VISIBLE_DEVICES reorders devices)
  std::optional<nvmlDevice_t> device(std::size_t const dev) const {
    if (not ok or not by_pci_bus_id) return std::nullopt;
    char bus_id[64] = {};
    if (cudaDeviceGetPCIBusId(bus_id, sizeof(bus_id), static_cast<int>(dev)) != cudaSuccess)
      return std::nullopt;
    nvmlDevice_t handle{};
    if (by_pci_bus_id(bus_id, &handle) != NVML_SUCCESS) return std::nullopt;
    return handle;
  }

  SharedLibrary lib{"libnvidia-ml.so.1"};
  bool ok = false;
  Init_t* shutdown = lib.function<Init_t>("nvmlShutdown");
  ByPciBusId_t* by_pci_bus_id = lib.function<ByPciBusId_t>("nvmlDeviceGetHandleByPciBusId_v2");
  MemoryInfo_t* memory_info = lib.function<MemoryInfo_t>("nvmlDeviceGetMemoryInfo");
  ClockInfo_t* clock_info = lib.function<ClockInfo_t>("nvmlDeviceGetClockInfo");
  // the name since NVML 12.2, else the older one
  Reasons_t* reasons = [this] {
    auto* const fn = lib.function<Reasons_t>("nvmlDeviceGetCurrentClocksEventReasons");
    return fn ? fn : lib.function<Reasons_t>("nvmlDeviceGetCurrentClocksThrottleReasons");
  }();
  Temperature_t* temperature = lib.function<Temperature_t>("nvmlDeviceGetTemperature");
  Power_t* power = lib.function<Power_t>("nvmlDeviceGetPowerUsage");
  Utilization_t* utilization = lib.function<Utilization_t>("nvmlDeviceGetUtilizationRates");
  MigMode_t* mig_mode = lib.function<MigMode_t>("nvmlDeviceGetMigMode");

  // a GPU in MIG mode: its CUDA devices are instances, the PCI match the parent GPU, whose memory
  // is
  //  not an instance's
  bool mig(nvmlDevice_t const handle) const {
    unsigned int current = 0, pending = 0;
    return mig_mode and mig_mode(handle, &current, &pending) == NVML_SUCCESS and current == 1;
  }
};
#endif  // MKN_GPU_SMI_NVML

#if MKN_GPU_SMI_AMD
// AMD SMI, initialised at first use for GPUs, shut down with the process; functions and types
//  from the ROCm release's amdsmi.h
struct AmdSmi {
  AmdSmi() {
    auto* const init = lib.function<decltype(amdsmi_init)>("amdsmi_init");
    ok = init and init(AMDSMI_INIT_AMD_GPUS) == AMDSMI_STATUS_SUCCESS;
  }
  ~AmdSmi() {
    if (ok and shut_down) shut_down();
  }

  static AmdSmi& INSTANCE() {
    static AmdSmi amd_smi;
    return amd_smi;
  }

  // HIP device dev's processor, matched by its PCI domain / bus / device / function
  std::optional<amdsmi_processor_handle> device(std::size_t const dev) const {
    if (not ok or not sockets or not processors or not bdf) return std::nullopt;
    char bus_id[64] = {};
    if (hipDeviceGetPCIBusId(bus_id, sizeof(bus_id), static_cast<int>(dev)) != hipSuccess)
      return std::nullopt;
    unsigned domain = 0, bus = 0, device = 0, function = 0;
    if (std::sscanf(bus_id, "%x:%x:%x.%x", &domain, &bus, &device, &function) != 4)
      return std::nullopt;
    std::uint32_t n_sockets = 0;
    if (sockets(&n_sockets, nullptr) != AMDSMI_STATUS_SUCCESS) return std::nullopt;
    std::vector<amdsmi_socket_handle> socket_handles(n_sockets);
    if (sockets(&n_sockets, socket_handles.data()) != AMDSMI_STATUS_SUCCESS) return std::nullopt;
    for (auto const socket : socket_handles) {
      std::uint32_t n = 0;
      if (processors(socket, &n, nullptr) != AMDSMI_STATUS_SUCCESS) continue;
      std::vector<amdsmi_processor_handle> handles(n);
      if (processors(socket, &n, handles.data()) != AMDSMI_STATUS_SUCCESS) continue;
      for (auto const handle : handles) {
        amdsmi_bdf_t b{};
        if (bdf(handle, &b) != AMDSMI_STATUS_SUCCESS) continue;
        if (b.domain_number == domain and b.bus_number == bus and b.device_number == device and
            b.function_number == function)
          return handle;
      }
    }
    return std::nullopt;
  }

  SharedLibrary lib{"libamd_smi.so"};
  bool ok = false;
  decltype(&amdsmi_shut_down) shut_down =
      lib.function<decltype(amdsmi_shut_down)>("amdsmi_shut_down");
  decltype(&amdsmi_get_socket_handles) sockets =
      lib.function<decltype(amdsmi_get_socket_handles)>("amdsmi_get_socket_handles");
  decltype(&amdsmi_get_processor_handles) processors =
      lib.function<decltype(amdsmi_get_processor_handles)>("amdsmi_get_processor_handles");
  decltype(&amdsmi_get_gpu_device_bdf) bdf =
      lib.function<decltype(amdsmi_get_gpu_device_bdf)>("amdsmi_get_gpu_device_bdf");
  decltype(&amdsmi_get_gpu_memory_total) memory_total =
      lib.function<decltype(amdsmi_get_gpu_memory_total)>("amdsmi_get_gpu_memory_total");
  decltype(&amdsmi_get_gpu_memory_usage) memory_usage =
      lib.function<decltype(amdsmi_get_gpu_memory_usage)>("amdsmi_get_gpu_memory_usage");
  decltype(&amdsmi_get_clock_info) clock_info =
      lib.function<decltype(amdsmi_get_clock_info)>("amdsmi_get_clock_info");
  decltype(&amdsmi_get_temp_metric) temperature =
      lib.function<decltype(amdsmi_get_temp_metric)>("amdsmi_get_temp_metric");
  decltype(&amdsmi_get_power_info) power_info =
      lib.function<decltype(amdsmi_get_power_info)>("amdsmi_get_power_info");
  decltype(&amdsmi_get_gpu_activity) activity =
      lib.function<decltype(amdsmi_get_gpu_activity)>("amdsmi_get_gpu_activity");
};
#endif  // MKN_GPU_SMI_AMD

}  // namespace mkn::gpu::detail

namespace mkn::gpu {

// device dev's free / total memory, live, of what it allocates from: the vendor library's (no
//  context needed, every process's use seen) else the runtime's; the CPU backend: the host's
inline std::optional<Memory> memory(std::size_t const dev = 0) {
#if MKN_GPU_SMI_NVML
  auto& nvml = detail::Nvml::INSTANCE();
  if (auto const handle = nvml.device(dev); handle and nvml.memory_info and not nvml.mig(*handle)) {
    nvmlMemory_t m{};
    if (nvml.memory_info(*handle, &m) == NVML_SUCCESS) return Memory{m.free, m.total};
  }
#elif MKN_GPU_SMI_AMD
  auto& smi = detail::AmdSmi::INSTANCE();
  if (auto const handle = smi.device(dev); handle and smi.memory_total and smi.memory_usage) {
    // what the device allocates from: VRAM, an integrated device's (APU) the GTT (system memory
    //  it maps; its VRAM a small carve out)
    int integrated = 0;
    (void)hipDeviceGetAttribute(&integrated, hipDeviceAttributeIntegrated, static_cast<int>(dev));
    auto const type = integrated ? AMDSMI_MEM_TYPE_GTT : AMDSMI_MEM_TYPE_VRAM;
    std::uint64_t total = 0, used = 0;
    if (smi.memory_total(*handle, type, &total) == AMDSMI_STATUS_SUCCESS and
        smi.memory_usage(*handle, type, &used) == AMDSMI_STATUS_SUCCESS and used <= total)
      return Memory{total - used, total};
  }
#endif
#if MKN_GPU_CUDA || MKN_GPU_ROCM
  return detail::runtime_memory(dev);
#else
  (void)dev;
  return detail::host_memory();
#endif
}

// device dev's live state: memory as memory(dev), the rest the vendor library's
inline DeviceState state(std::size_t const dev = 0) {
  DeviceState out;
  out.memory = memory(dev);
#if MKN_GPU_SMI_NVML
  auto& nvml = detail::Nvml::INSTANCE();
  auto const handle = nvml.device(dev);
  if (not handle) return out;
  unsigned int u = 0;
  if (nvml.clock_info and nvml.clock_info(*handle, NVML_CLOCK_SM, &u) == NVML_SUCCESS)
    out.sm_clock = u;
  if (nvml.clock_info and nvml.clock_info(*handle, NVML_CLOCK_MEM, &u) == NVML_SUCCESS)
    out.memory_clock = u;
  if (unsigned long long r = 0; nvml.reasons and nvml.reasons(*handle, &r) == NVML_SUCCESS)
    out.throttle_reasons = r;
  if (nvml.temperature and nvml.temperature(*handle, NVML_TEMPERATURE_GPU, &u) == NVML_SUCCESS)
    out.temperature = u;
  if (nvml.power and nvml.power(*handle, &u) == NVML_SUCCESS) out.power = u / 1000.;  // mW
  if (nvmlUtilization_t util{};
      nvml.utilization and nvml.utilization(*handle, &util) == NVML_SUCCESS)
    out.utilisation = util.gpu, out.memory_utilisation = util.memory;
#elif MKN_GPU_SMI_AMD
  auto& smi = detail::AmdSmi::INSTANCE();
  auto const handle = smi.device(dev);
  if (not handle) return out;
  if (amdsmi_clk_info_t clk{}; smi.clock_info and smi.clock_info(*handle, AMDSMI_CLK_TYPE_GFX,
                                                                 &clk) == AMDSMI_STATUS_SUCCESS)
    out.sm_clock = detail::amd_reading(clk.clk);
  if (amdsmi_clk_info_t clk{}; smi.clock_info and smi.clock_info(*handle, AMDSMI_CLK_TYPE_MEM,
                                                                 &clk) == AMDSMI_STATUS_SUCCESS)
    out.memory_clock = detail::amd_reading(clk.clk);
  if (std::int64_t t = 0;
      smi.temperature and smi.temperature(*handle, AMDSMI_TEMPERATURE_TYPE_EDGE,
                                          AMDSMI_TEMP_CURRENT, &t) == AMDSMI_STATUS_SUCCESS)
    out.temperature = static_cast<double>(t);
  if (amdsmi_power_info_t p{};
      smi.power_info and smi.power_info(*handle, &p) == AMDSMI_STATUS_SUCCESS) {
    // the current socket power where reported (MI300+), else the average (W)
    out.power = detail::power_w(p.current_socket_power, p.average_socket_power);
  }
  if (amdsmi_engine_usage_t a{};
      smi.activity and smi.activity(*handle, &a) == AMDSMI_STATUS_SUCCESS)
    out.utilisation = detail::amd_percent(a.gfx_activity),
    out.memory_utilisation = detail::amd_percent(a.umc_activity);
#else
  (void)dev;
#endif
  return out;
}

}  // namespace mkn::gpu

#endif /*MKN_GPU_SMI_HPP*/
