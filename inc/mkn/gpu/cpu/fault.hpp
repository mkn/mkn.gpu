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
// IWYU pragma: private, include "mkn/gpu.hpp"
// IWYU pragma: friend ".*mkn/gpu/.*"

#ifndef MKN_GPU_CPU_FAULT_HPP
#define MKN_GPU_CPU_FAULT_HPP

// Page faults a GPU would have, found on the CPU backend. Opt in: -DMKN_GPU_CPU_FAULTS=1
//  (every translation unit the same). Linux with glibc. See doc/tracing/faults.md
//
// Managed and device memory are whole pages, each resident on one side: the host or the (pseudo)
//  device. A thread is on the device while it runs a launch, else on the host. The pages of the
//  other side are protected from it, so the first touch of one is a SIGSEGV: the handler counts it
//  against the thread's current trace::Range, moves the page to the thread's side and returns, the
//  access then runs again. Nothing is asked of the code doing the access: raw pointers, struct
//  members and std::copy are all seen, kernels keep their T*.
//
// The protection is per thread with x86 memory protection keys (pku in /proc/cpuinfo). Without
//  them (or with MKN_GPU_CPU_FAULTS_PKEYS=0 in the environment) it is mprotect, for the whole
//  process: host accesses made while another thread runs a launch or a copy can then be missed.

#if !defined(MKN_GPU_CPU_FAULTS)
#define MKN_GPU_CPU_FAULTS 0
#endif

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <optional>

#if MKN_GPU_CPU_FAULTS

#if !defined(__linux__)
#error "MKN_GPU_CPU_FAULTS is for Linux"
#endif

#include <signal.h>
#include <sys/mman.h>
#include <ucontext.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <iomanip>
#include <iostream>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <utility>
#include <vector>
#endif

namespace mkn::gpu::fault {

bool constexpr static enabled = MKN_GPU_CPU_FAULTS;

enum class Side : std::uint8_t { HOST = 0, DEVICE };
enum class Kind : std::uint8_t { MANAGED = 0, DEVICE };

// pages, one per fault
struct Counts {
  std::size_t host = 0;     // managed memory, resident on the device, touched by the host
  std::size_t device = 0;   // managed memory, resident on the host, touched by a launch
  std::size_t invalid = 0;  // device memory touched by the host: a crash on a GPU
};

#if MKN_GPU_CPU_FAULTS

namespace detail {

// a trace::Range by its path of enclosing ranges. Never freed, the handler only adds to it
struct Scope {
  Scope* parent = nullptr;
  std::string path{};
  std::atomic<std::size_t> host = 0, device = 0, invalid = 0;
  std::map<std::string, std::unique_ptr<Scope>, std::less<>> children{};

  Counts counts() const { return {host, device, invalid}; }
};

struct Region {
  std::uintptr_t begin;
  Kind kind;
  std::vector<Side> side;  // per page
};

struct Thread {
  Scope* scope = nullptr;  // null: no range open
  Side side = Side::HOST;
  bool copying = false;   // in a runtime copy, its accesses are not faults
  bool chaining = false;  // in another SIGSEGV handler
  std::uintptr_t last = 0;
  int retries = 0;
};
inline thread_local constinit Thread self{};

void handler(int, siginfo_t*, void*);

// the handler takes the mutex too: an application's signal handler must not run, and fault, on the
//  thread holding it
struct Lock {
  explicit Lock(std::mutex& m) : mutex{m} {
    sigset_t all;
    sigfillset(&all);
    sigdelset(&all, SIGSEGV);
    pthread_sigmask(SIG_BLOCK, &all, &was);
    mutex.lock();
  }
  ~Lock() {
    mutex.unlock();
    pthread_sigmask(SIG_SETMASK, &was, nullptr);
  }
  Lock(Lock const&) = delete;
  Lock& operator=(Lock const&) = delete;

  std::mutex& mutex;
  sigset_t was;
};

// never destroyed: static containers can outlive any other static. No managed or device memory is
//  touched with a mutex held, so the handler can take them
struct State {
  static State& get() {
    static State* const state = new State;
    return *state;
  }

  State() : page{static_cast<std::size_t>(sysconf(_SC_PAGESIZE))} {
    char const* const env = std::getenv("MKN_GPU_CPU_FAULTS_PKEYS");
    if (!env or std::string{env} != "0") {
      keys[0] = pkey_alloc(0, 0);
      keys[1] = pkey_alloc(0, PKEY_DISABLE_ACCESS);  // this thread, and those it starts: the host
      per_thread = keys[0] > 0 and keys[1] > 0;
      if (!per_thread)
        for (auto const key : keys)
          if (key > 0) pkey_free(key);
    }
    std::atexit([] { get().report(std::cerr); });
  }

  // an application's own SIGSEGV handler may be set at any time, what isn't ours is passed to it
  void install() {
    struct sigaction now{};
    sigaction(SIGSEGV, nullptr, &now);
    if ((now.sa_flags & SA_SIGINFO) and now.sa_sigaction == &handler) return;
    previous = now;
    struct sigaction ours{};
    ours.sa_sigaction = &handler;
    ours.sa_flags = SA_SIGINFO | SA_ONSTACK;
    sigfillset(&ours.sa_mask);  // as Lock
    sigaction(SIGSEGV, &ours, nullptr);
  }

  Region* find(void const* const p) {
    auto const at = reinterpret_cast<std::uintptr_t>(p);
    auto it = regions.upper_bound(at);
    if (it == regions.begin()) return nullptr;
    auto& r = std::prev(it)->second;
    return at < r.begin + r.side.size() * page ? &r : nullptr;
  }

  // pages [i, i + n) accessible to both sides
  bool open(Region const& r, std::size_t const i, std::size_t const n) const {
    auto* const p = reinterpret_cast<void*>(r.begin + i * page);
    if (per_thread) return pkey_mprotect(p, n * page, PROT_READ | PROT_WRITE, 0) == 0;
    return mprotect(p, n * page, PROT_READ | PROT_WRITE) == 0;
  }

  // pages [i, i + n) accessible only to the side they are on, the same for all
  bool close(Region const& r, std::size_t const i, std::size_t const n) const {
    auto* const p = reinterpret_cast<void*>(r.begin + i * page);
    auto const side = r.side[i];
    if (per_thread)
      return pkey_mprotect(p, n * page, PROT_READ | PROT_WRITE,
                           keys[static_cast<std::size_t>(side)]) == 0;
    bool const usable = (side == Side::DEVICE) == (launches > 0);
    return mprotect(p, n * page, usable ? PROT_READ | PROT_WRITE : PROT_NONE) == 0;
  }

  void close_all(Region const& r, std::size_t const begin, std::size_t const end) const {
    for (std::size_t i = begin; i < end;) {
      auto n = i + 1;
      while (n < end and r.side[n] == r.side[i]) ++n;
      if (!close(r, i, n - i)) die("mkn.gpu fault: cannot protect memory (vm.max_map_count?)\n");
      i = n;
    }
  }

  // one page moved to side. The kernel limits how many differently protected ranges a process has,
  //  past it the whole region moves
  void move(Region& r, std::size_t const i, Side const side) {
    r.side[i] = side;
    // mprotect: the faulting thread needs it whatever the other threads are doing
    if (per_thread ? close(r, i, 1) : open(r, i, 1)) return;
    std::fill(r.side.begin(), r.side.end(), side);
    whole_regions = true;
    if (!(per_thread ? close(r, 0, r.side.size()) : open(r, 0, r.side.size())))
      die("mkn.gpu fault: cannot protect memory (vm.max_map_count?)\n");
  }

  // false: not our memory
  bool serve(void const* const p) {
    std::lock_guard const lock{mutex};
    auto* const r = find(p);
    if (!r) return false;
    auto const i = (reinterpret_cast<std::uintptr_t>(p) - r->begin) / page;

    if (self.copying) {
      if (!open(*r, i, 1)) die("mkn.gpu fault: cannot unprotect memory\n");
      return true;
    }
    if (r->side[i] != self.side) {
      auto& scope = self.scope ? *self.scope : root;
      if (self.side == Side::HOST)
        ++(r->kind == Kind::MANAGED ? scope.host : scope.invalid);
      else if (r->kind == Kind::MANAGED)
        ++scope.device;
      move(*r, i, self.side);
      return true;
    }
    // already on this side: another thread moved it first and the access only has to run again,
    //  unless it keeps failing (mprotect during another thread's launch, or a thread older than
    //  the keys)
    auto const at = r->begin + i * page;
    self.retries = self.last == at ? self.retries + 1 : 0;
    self.last = at;
    if (self.retries > 8) {
      self.retries = 0;
      if (!open(*r, i, 1)) die("mkn.gpu fault: cannot unprotect memory\n");
    }
    return true;
  }

  // the pages of [p, p + bytes) in the region of p
  template <typename Fn>
  void pages(void const* const p, std::size_t const bytes, Fn const& fn) {
    if (bytes == 0) return;
    if (auto* const r = find(p)) {
      auto const at = reinterpret_cast<std::uintptr_t>(p) - r->begin;
      fn(*r, at / page, std::min(r->side.size(), (at + bytes - 1) / page + 1));
    }
  }

  void settle(void const* const p, std::size_t const bytes, std::optional<Side> const side) {
    pages(p, bytes, [&](auto& r, auto const begin, auto const end) {
      auto const to = r.kind == Kind::DEVICE ? std::optional{Side::DEVICE} : side;
      if (to) std::fill(r.side.begin() + begin, r.side.begin() + end, *to);
      close_all(r, begin, end);
    });
  }

  // this thread, both sides
  void all_rights() const {
    for (auto const key : keys) pkey_set(key, 0);
  }

  void rights(Side const side) const {
    if (!per_thread) return;
    pkey_set(keys[0], side == Side::HOST ? 0 : PKEY_DISABLE_ACCESS);
    pkey_set(keys[1], side == Side::DEVICE ? 0 : PKEY_DISABLE_ACCESS);
  }

  void launching(int const change) {
    Lock const lock{mutex};
    install();
    auto const before = launches;
    launches += change;
    if (per_thread or (before > 0) == (launches > 0)) return;
    for (auto const& [_, r] : regions) close_all(r, 0, r.side.size());
  }

  template <typename Fn>
  static void visit(Scope const& scope, Fn const& fn) {
    fn(scope);
    for (auto const& [_, child] : scope.children) visit(*child, fn);
  }

  void report(std::ostream& os) {
    std::vector<std::pair<std::string, Counts>> rows;
    {
      std::lock_guard const lock{scopes};
      visit(root, [&](auto const& s) {
        auto const c = s.counts();
        if (c.host or c.device or c.invalid)
          rows.emplace_back(s.path.empty() ? "(no range)" : s.path, c);
      });
    }
    std::ranges::stable_sort(rows, [](auto const& a, auto const& b) {
      return std::pair{a.second.invalid, a.second.host} >
             std::pair{b.second.invalid, b.second.host};
    });
    os << "mkn.gpu faults, pages of " << page << " bytes"
       << (per_thread
               ? ""
               : ", no protection keys: host faults during launches and copies can be missed")
       << (whole_regions ? ", too fragmented: some faults moved a whole allocation" : "") << '\n'
       << std::setw(12) << "host" << std::setw(12) << "device" << std::setw(12) << "invalid"
       << "  range\n";
    for (auto const& [path, c] : rows)
      os << std::setw(12) << c.host << std::setw(12) << c.device << std::setw(12) << c.invalid
         << "  " << path << '\n';
    os.flush();
  }

  [[noreturn]] static void die(char const* const msg) {
    [[maybe_unused]] auto const n = write(STDERR_FILENO, msg, std::char_traits<char>::length(msg));
    std::_Exit(1);
  }

  std::size_t const page;
  bool per_thread = false;
  int keys[2] = {-1, -1};  // by Side

  std::mutex mutex;  // regions, their protection, launches
  std::map<std::uintptr_t, Region> regions;
  int launches = 0;
  bool whole_regions = false;
  struct sigaction previous{};

  std::mutex scopes;  // children of every Scope
  Scope root;
};

// before main, so threads inherit the rights to the keys
inline State& state_at_start = State::get();

// running code from our memory, never executable: not a fault to serve
bool inline executing([[maybe_unused]] void* const context) {
#if defined(__x86_64__)
  return static_cast<ucontext_t*>(context)->uc_mcontext.gregs[REG_ERR] & 0x10;
#else
  return false;
#endif
}

void inline handler(int const sig, siginfo_t* const info, void* const context) {
  auto const err = errno;
  auto& state = State::get();
  if (info->si_code > 0 and !executing(context) and state.serve(info->si_addr)) {
    errno = err;
    return;
  }
  auto const prev = state.previous;
  bool const ignored = !(prev.sa_flags & SA_SIGINFO) and prev.sa_handler == SIG_IGN;
  if (ignored and info->si_code <= 0) {  // sent, not a crash: those cannot be ignored
    errno = err;
    return;
  }
  bool const has_fn =
      (prev.sa_flags & SA_SIGINFO) or (prev.sa_handler != SIG_DFL and prev.sa_handler != SIG_IGN);
  if (has_fn and !self.chaining) {
    self.chaining = true;
    if (prev.sa_flags & SA_RESETHAND) state.previous = {};  // SIG_DFL
    // the signals it would have had blocked
    sigset_t mask = static_cast<ucontext_t*>(context)->uc_sigmask;
    sigorset(&mask, &mask, &prev.sa_mask);
    if (!(prev.sa_flags & SA_NODEFER)) sigaddset(&mask, sig);
    pthread_sigmask(SIG_SETMASK, &mask, nullptr);
    if (prev.sa_flags & SA_SIGINFO)
      prev.sa_sigaction(sig, info, context);
    else
      prev.sa_handler(sig);
    self.chaining = false;
    return;
  }
  signal(sig, SIG_DFL);  // a real one: it happens again, and ends the process
  if (info->si_code <= 0) raise(sig);
}

}  // namespace detail

inline void* allocate(std::size_t const bytes, Kind const kind) {
  auto& s = detail::State::get();
  auto const n = std::max<std::size_t>(1, bytes / s.page + (bytes % s.page > 0));
  auto* const p =
      mmap(nullptr, n * s.page, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (p == MAP_FAILED) return nullptr;
  auto const begin = reinterpret_cast<std::uintptr_t>(p);
  auto const side = kind == Kind::MANAGED ? Side::HOST : Side::DEVICE;
  detail::Lock const lock{s.mutex};
  s.install();
  try {
    auto const [it, _] =
        s.regions.insert_or_assign(begin, detail::Region{begin, kind, std::vector<Side>(n, side)});
    s.close_all(it->second, 0, n);
  } catch (...) {  // no memory to track it with
    munmap(p, n * s.page);
    throw;
  }
  return p;
}

inline void deallocate(void* const p) {
  auto& s = detail::State::get();
  {
    detail::Lock const lock{s.mutex};
    if (auto const it = s.regions.find(reinterpret_cast<std::uintptr_t>(p));
        it != s.regions.end()) {
      munmap(p, it->second.side.size() * s.page);
      s.regions.erase(it);
      return;
    }
  }
  std::free(p);
}

// none: host memory
inline std::optional<Kind> kind_of(void const* const p) {
  auto& s = detail::State::get();
  detail::Lock const lock{s.mutex};
  auto const* const r = s.find(p);
  return r ? std::optional{r->kind} : std::nullopt;
}

// managed memory moved ahead of its use: no fault
inline void prefetch(void const* const p, std::size_t const bytes, Side const side) {
  auto& s = detail::State::get();
  detail::Lock const lock{s.mutex};
  s.settle(p, bytes, side);
}

// this thread is on the device
struct Launch {
  Launch() : was{detail::self.side} {
    detail::State::get().launching(1);
    set(Side::DEVICE);
  }
  ~Launch() {
    set(was);
    detail::State::get().launching(-1);
  }
  Launch(Launch const&) = delete;
  Launch& operator=(Launch const&) = delete;

  static void set(Side const side) {
    detail::self.side = side;
    detail::State::get().rights(side);
  }

  Side const was;
};

// a copy by the runtime, not a fault for either side. Managed memory is left on the side given for
//  it, or where it was
struct Copy {
  using Where = std::optional<Side>;

  Copy(void const* const dst_, Where const dst_side_, void const* const src_, Where const src_side_,
       std::size_t const bytes_)
      : dst{dst_}, src{src_}, bytes{bytes_}, dst_side{dst_side_}, src_side{src_side_} {
    auto& s = detail::State::get();
    detail::self.copying = true;
    if (s.per_thread) {
      s.all_rights();
      return;
    }
    detail::Lock const lock{s.mutex};
    for (auto const* const p : {dst, src})
      s.pages(p, bytes, [&](auto const& r, auto const begin, auto const end) {
        if (!s.open(r, begin, end - begin)) s.die("mkn.gpu fault: cannot unprotect memory\n");
      });
  }
  ~Copy() {
    auto& s = detail::State::get();
    detail::Lock const lock{s.mutex};
    s.settle(src, bytes, src_side);
    s.settle(dst, bytes, dst_side);
    s.rights(detail::self.side);
    detail::self.copying = false;
  }
  Copy(Copy const&) = delete;
  Copy& operator=(Copy const&) = delete;

  void const *const dst, *const src;
  std::size_t const bytes;
  Where const dst_side, src_side;
};

// trace::Range
inline void push(char const* const name) {
  auto& s = detail::State::get();
  std::lock_guard const lock{s.scopes};
  auto& parent = detail::self.scope ? *detail::self.scope : s.root;
  auto it = parent.children.find(std::string_view{name});
  if (it == parent.children.end()) {
    auto scope = std::make_unique<detail::Scope>();
    scope->parent = &parent;
    scope->path = parent.path.empty() ? name : parent.path + " / " + name;
    it = parent.children.emplace(name, std::move(scope)).first;
  }
  detail::self.scope = it->second.get();
}
inline void pop() {
  if (detail::self.scope) detail::self.scope = detail::self.scope->parent;
}

// the faults so far of every range, most host faults first. Also written to stderr at exit
inline void report(std::ostream& os = std::cerr) { detail::State::get().report(os); }

// the faults so far of one range by its path ("outer / inner", "" for outside of any range), not
//  including the ranges in it
inline Counts counts(std::string const& path) {
  auto& s = detail::State::get();
  std::lock_guard const lock{s.scopes};
  Counts found;
  s.visit(s.root, [&](auto const& scope) {
    if (scope.path == path) found = scope.counts();
  });
  return found;
}

inline void reset() {
  auto& s = detail::State::get();
  std::lock_guard const lock{s.scopes};
  auto const zero = [](auto const& self_, detail::Scope& scope) -> void {
    scope.host = scope.device = scope.invalid = 0;
    for (auto& [_, child] : scope.children) self_(self_, *child);
  };
  zero(zero, s.root);
}

#else  // off: plain host memory

inline void* allocate(std::size_t const bytes, Kind const) { return std::malloc(bytes); }
inline void deallocate(void* const p) { std::free(p); }
inline std::optional<Kind> kind_of(void const* const) { return std::nullopt; }
inline void prefetch(void const* const, std::size_t const, Side const) {}

struct Launch {
  Launch() {}
};
struct Copy {
  using Where = std::optional<Side>;
  Copy(void const* const, Where const, void const* const, Where const, std::size_t const) {}
};

#endif  // MKN_GPU_CPU_FAULTS

}  // namespace mkn::gpu::fault

#endif /* MKN_GPU_CPU_FAULT_HPP */
