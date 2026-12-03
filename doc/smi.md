# Device state: `mkn/gpu/smi.hpp`

What a device is, `DeviceProperties`, is cached; what it is doing now is read live:

```cpp
#include "mkn/gpu/smi.hpp"

if (auto const m = mkn::gpu::memory(dev))     // std::optional<Memory>: bytes
  use(m->free, m->total, m->used());

auto const s = mkn::gpu::state(dev);          // DeviceState: each value std::optional
// s.memory, s.sm_clock / s.memory_clock (MHz), s.throttle_reasons (the vendor's bitmask),
// s.temperature (C), s.power (W), s.utilisation / s.memory_utilisation (%)
```

## Where the values come from

| Build | Library (opened at first use, `dlopen`) | Types from | Device matched by |
|---|---|---|---|
| CUDA | NVML, `libnvidia-ml.so.1` (ships with the driver) | `nvml.h` (the toolkit's), functions declared in smi.hpp | the CUDA device's PCI bus id (`CUDA_VISIBLE_DEVICES` reorders) |
| ROCm | AMD SMI, `libamd_smi.so` | `amd_smi/amdsmi.h` (the ROCm release's) | the HIP device's PCI domain / bus / device / function |
| CPU | `/proc/meminfo` (memory only) | | |

No link dependency: a build without the header, or a run without the library or the device
(simulated GPUs, containers without the driver's management library), gets empty values, and
`memory()` falls back to the runtime's `cudaMemGetInfo` / `hipMemGetInfo` (which needs a context on
the device: the vendor libraries do not, and see every process's use).

A CUDA device that is a MIG instance (its GPU in MIG mode) gets its memory from the runtime: the PCI
match is the parent GPU, whose memory is not the instance's; its other values are the GPU's.

`memory()` is what the device allocates from: VRAM, on an integrated AMD device (an APU) the GTT,
the system memory it maps (its VRAM a small carve out: 2 GiB on a gfx1036, beside 30 GiB of GTT
that HIP allocates from).

## Measured

| Device | memory | other values |
|---|---|---|
| RTX 5080 (NVML) | free / total, total 16303 MiB (`totalGlobalMem` 15893: the driver's reserve) | all |
| gfx1036 iGPU (AMD SMI, ROCm 7.1.1) | the GTT, as `totalGlobalMem` | temperature only (no clocks, power, activity for the APU) |
| CPU backend | the host's `MemAvailable` / `MemTotal` | none |
