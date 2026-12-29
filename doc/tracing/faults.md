# Page faults, without a GPU

`-DMKN_GPU_CPU_FAULTS=1` with the CPU backend counts the page faults managed memory would have on a
GPU, per `trace::Range`. The report is written to stderr at exit, most host faults first.
Off by default, and then costs nothing. Linux (glibc) only, every translation unit the same.

```cpp
std::vector<float, ManagedAllocator<float>> v(1'000'000, 1);
auto const step = [] __device__(float* d) { d[idx()] += 1; };
for (int i = 0; i < 10; ++i) {
  trace::Range range{"step"};
  DLauncher{v}(step, v).sync();
  trace::Range check{"check"};
  if (v[0] < 0 or v.back() < 0) return 1;  // two pages back to the host, every step
}
trace::Range range{"sum"};
float total = 0;
for (auto const& e : v) total += e;
std::cout << total << std::endl;
```

```
mkn.gpu faults, pages of 4096 bytes
        host      device     invalid  range
         975           0           0  sum
          20           0           0  step / check
           0         995           0  step
```

| column | the page was | touched by |
|---|---|---|
| host | managed, on the device | the host |
| device | managed, on the host | a launch |
| invalid | device memory (`DeviceMem`) | the host, on a GPU this is a crash |

- One count is one page, moved to the side that touched it. Later touches from that side are free.
- Ranges are the ones NVTX / roctx show on a GPU: the stream launchers' steps have theirs
  (`1:host`), add a `trace::Range` for more detail. Counts do not include the ranges inside.
- `prefetch` / `prefetch_host` move pages without a fault, so their effect can be checked.
- Runtime copies (`send`, `take`, `copy`, ...) are not faults.
- In code: `fault::counts("step / check")`, `fault::report(stream)`, `fault::reset()`.

## How

Each page is on one side, and protected from the other. The first touch from the other side is a
SIGSEGV, whose handler counts it, moves the page and lets the access run again. No wrapper type is
needed: kernels keep their `T*`, and raw pointers, struct members and `std::copy` are all seen.
See [inc/mkn/gpu/cpu/fault.hpp](../../inc/mkn/gpu/cpu/fault.hpp).

A thread is on the device while it runs a launch. With memory protection keys (`pku` in
`/proc/cpuinfo`) that is per thread. Without, protection is for the whole process: a host access
made while another thread runs a launch or a runtime copy can be missed, and the report says so.
`MKN_GPU_CPU_FAULTS_PKEYS=0` in the environment turns the keys off.

## Limits

- A model, not a measurement: a GPU driver moves more than a page at a time and may evict, so
  compare ranges with each other rather than with a profiler's fault counts.
- Every allocation has its own pages, a GPU may put small ones together.
- Launches finish before they return, so a missing `sync()` is not found.
- System calls do not fault: `write(fd, managed.data(), n)` of pages on the device fails with
  `EFAULT`. `prefetch_host` them first.
- Memory touched in a very scattered order can pass the kernel's `vm.max_map_count`, then whole
  allocations move at once and the report says so.
- Not for memory bugs: with AddressSanitizer use the `cpu` profile without this, where managed and
  device memory are `malloc`ed and overflows in kernels are found. The two work together, but
  overflows of managed and device memory are then missed.
- In gdb: `handle SIGSEGV nostop noprint pass`.
