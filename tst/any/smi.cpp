// smi.hpp: every call returns; what a device reports is sane (free <= total, temperatures,
//  utilisation in range), printed beside the runtime's view

#include "mkn/gpu.hpp"
#include "mkn/gpu/smi.hpp"
#include "mkn/kul/log.hpp"
#include "mkn/kul/test.hpp"

#include <cstddef>
#include <cstdio>

MKN_KUL_TEST_DECLARE();

using namespace mkn::gpu;

void check_memory() {
  auto const m = memory(0);
  MKN_KUL_TEST_CHECK(m.has_value(), "memory reported");
  if (!m) return;
  MKN_KUL_TEST_CHECK(m->total > 0, "total > 0");
  MKN_KUL_TEST_CHECK(m->free <= m->total, "free <= total");
  std::printf("memory: free %zu MiB, used %zu MiB, total %zu MiB\n", m->free >> 20, m->used() >> 20,
              m->total >> 20);
#if !MKN_GPU_CPU
  std::printf("  totalGlobalMem %zu MiB\n", getDeviceProperties().totalGlobalMem >> 20);
#endif
}

void check_state() {
  auto const s = state(0);
  MKN_KUL_TEST_CHECK(s.memory.has_value() == memory(0).has_value(), "state's memory as memory()");
  if (s.sm_clock) MKN_KUL_TEST_CHECK(*s.sm_clock < 0xFFFF, "sm clock");  // 0: an idle device
  if (s.memory_clock) MKN_KUL_TEST_CHECK(*s.memory_clock < 0xFFFF, "memory clock");
  if (s.temperature) MKN_KUL_TEST_CHECK(*s.temperature > 0 and *s.temperature < 150, "temperature");
  if (s.power) MKN_KUL_TEST_CHECK(*s.power >= 0, "power");
  if (s.utilisation) MKN_KUL_TEST_CHECK(*s.utilisation <= 100, "utilisation");
  if (s.memory_utilisation) MKN_KUL_TEST_CHECK(*s.memory_utilisation <= 100, "memory utilisation");
  auto const show = [](char const* name, auto const& v, char const* unit) {
    if (v)
      std::printf("  %s %g %s\n", name, static_cast<double>(*v), unit);
    else
      std::printf("  %s -\n", name);
  };
  std::printf("state:\n");
  show("sm clock", s.sm_clock, "MHz");
  show("memory clock", s.memory_clock, "MHz");
  show("throttle reasons", s.throttle_reasons, "");
  show("temperature", s.temperature, "C");
  show("power", s.power, "W");
  show("utilisation", s.utilisation, "%");
  show("memory utilisation", s.memory_utilisation, "%");
}

// AMD SMI's unavailable power values skipped: current first, else the average, else none
void check_power_selection() {
  using detail::power_w;
  MKN_KUL_TEST_CHECK(power_w(30, 20) == 30., "current first");
  MKN_KUL_TEST_CHECK(power_w(65535, 20) == 20., "0xFFFF current: the average");
  MKN_KUL_TEST_CHECK(power_w(0xFFFFFFFFu, 20) == 20., "0xFFFFFFFF current: the average");
  MKN_KUL_TEST_CHECK(power_w(0, 20) == 20., "no current: the average");
  MKN_KUL_TEST_CHECK(!power_w(0, 65535), "neither: none");
}

// AMD SMI's other readings: the unavailable markers none, each value on its own
void check_readings() {
  using detail::amd_percent;
  using detail::amd_reading;
  MKN_KUL_TEST_CHECK(amd_reading(2100) == 2100u, "a clock");
  MKN_KUL_TEST_CHECK(amd_reading(0) == 0u, "0 MHz: a reading (idle)");
  MKN_KUL_TEST_CHECK(!amd_reading(0xFFFF) and !amd_reading(0xFFFFFFFFu), "unavailable: none");
  MKN_KUL_TEST_CHECK(amd_percent(0) == 0u and amd_percent(100) == 100u, "0 and 100 %");
  MKN_KUL_TEST_CHECK(!amd_percent(101) and !amd_percent(0xFFFF), "past 100 or unavailable: none");
}

int main() {
  KOUT(NON) << __FILE__;
  check_power_selection();
  check_readings();
  check_memory();
  check_state();
}
