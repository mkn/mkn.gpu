// ccl.hpp: each call's result on every rank, data in device memory. The CPU backend: 4 ranks as
//  threads; GPU builds: one rank (a device a rank)

#include "mkn/gpu.hpp"
#include "mkn/gpu/ccl.hpp"
#include "mkn/kul/test.hpp"

#include <algorithm>
#include <barrier>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

MKN_KUL_TEST_DECLARE();

using namespace mkn::gpu;

namespace {

// ranks as threads of this process (GPU builds: one per device, ranks sharing one deadlock: one's
//  cudaFree waits on the others' collectives), or, GPU builds under mpirun, one per process
int RANKS = 0;

#if !MKN_GPU_CPU
// mpirun's rank, size and node local rank, -1 without
int env_int(std::initializer_list<char const*> const names) {
  for (auto const* const name : names)
    if (auto const* const v = std::getenv(name)) return std::atoi(v);
  return -1;
}
#endif

// rank 0's id to every rank, as MPI_Bcast would: through memory and a barrier (threads), or a file
//  (processes, its name on the command line)
struct Share {
  ccl::UniqueId* shared = nullptr;
  std::barrier<>* sync = nullptr;
  std::string file;
  int joins = 0;

  void operator()(int const r, void* const bytes, std::size_t const n) {
    if (sync) {
      if (r == 0) std::memcpy(shared->bytes.data(), bytes, n);
      sync->arrive_and_wait();
      if (r != 0) std::memcpy(bytes, shared->bytes.data(), n);
      return;
    }
    auto const path = file + "." + std::to_string(joins++);
    if (r == 0) {  // whole or absent: written aside, renamed
      std::ofstream{path + ".tmp", std::ios::binary}.write(static_cast<char const*>(bytes),
                                                           static_cast<std::streamsize>(n));
      std::filesystem::rename(path + ".tmp", path);
      return;
    }
    while (!std::filesystem::exists(path))
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    std::ifstream{path, std::ios::binary}.read(static_cast<char*>(bytes),
                                               static_cast<std::streamsize>(n));
  }
};

// a rank's failures, checked on the main thread
struct Checks {
  int rank;
  std::vector<std::string> failed;
  void operator()(bool const ok, std::string const& what) {
    if (!ok) failed.push_back("rank " + std::to_string(rank) + ": " + what);
  }
};

template <typename T>
std::vector<T> host(DeviceMem<T>& d) {
  std::vector<T> h(d.size());
  d.take(h.data());
  return h;
}

void allreduce(ccl::Communicator& comm, Checks& check) {
  std::size_t constexpr n = 5;
  int const r = comm.rank(), size = comm.size();
  std::vector<std::int64_t> h(n);
  for (std::size_t i = 0; i < n; ++i) h[i] = r + 1 + static_cast<std::int64_t>(i);
  DeviceMem<std::int64_t> send(h), recv(n);
  comm.allreduce(send.data(), recv.data(), n, ccl::Op::sum);
  auto const sum = host(recv);
  for (std::size_t i = 0; i < n; ++i)
    check(sum[i] == size * (size + 1) / 2 + size * static_cast<std::int64_t>(i), "sum");

  std::vector<double> hd(n);
  for (std::size_t i = 0; i < n; ++i) hd[i] = (r % 2 ? -1. : 1.) * (r + 0.5) * (i + 1.);
  DeviceMem<double> d(hd), out(n);
  comm.allreduce(d.data(), out.data(), n, ccl::Op::max);
  auto const max = host(out);
  comm.allreduce(d.data(), out.data(), n, ccl::Op::min);
  auto const min = host(out);
  int const top_even = (size - 1) / 2 * 2, top_odd = size > 1 ? (size - 2) / 2 * 2 + 1 : 0;
  for (std::size_t i = 0; i < n; ++i) {
    check(max[i] == (top_even + 0.5) * (i + 1.), "max");
    check(min[i] == (size > 1 ? -(top_odd + 0.5) : 0.5) * (i + 1.), "min");
  }

  std::vector<float> hf(n, 2.f);
  DeviceMem<float> f(hf);
  comm.allreduce(f.data(), f.data(), n, ccl::Op::prod);  // in place
  for (auto const v : host(f)) check(v == static_cast<float>(1 << size), "prod in place");
}

void bcast(ccl::Communicator& comm, Checks& check) {
  int const root = comm.size() - 1;
  std::vector<std::int32_t> h(7, comm.rank() == root ? 42 : -1);
  DeviceMem<std::int32_t> d(h);
  comm.bcast(d.data(), h.size(), root);
  for (auto const v : host(d)) check(v == 42, "bcast");
}

void allgather(ccl::Communicator& comm, Checks& check) {
  std::size_t constexpr n = 3;
  auto const size = static_cast<std::size_t>(comm.size());
  std::vector<std::uint8_t> h(n, static_cast<std::uint8_t>(10 + comm.rank()));
  DeviceMem<std::uint8_t> send(h), recv(n * size);
  comm.allgather(send.data(), recv.data(), n);
  auto const all = host(recv);
  for (std::size_t i = 0; i < all.size(); ++i) check(all[i] == 10 + i / n, "allgather");
}

// a ring: each rank sends to the next and receives from the one before, together in a group
void ring(ccl::Communicator& comm, Checks& check) {
  std::size_t constexpr n = 4;
  int const r = comm.rank(), size = comm.size();
  std::vector<double> h(n, r * 10.);
  DeviceMem<double> send(h), recv(n);
  {
    ccl::Group const group{comm};
    comm.recv(recv.data(), n, (r + size - 1) % size);
    comm.send(send.data(), n, (r + 1) % size);
  }
  for (auto const v : host(recv)) check(v == ((r + size - 1) % size) * 10., "ring");
}

// queued on a stream, done once it is
void on_stream(ccl::Communicator& comm, Checks& check) {
  std::vector<std::int32_t> h(9, 1);
  DeviceMem<std::int32_t> d(h);
  Stream stream;
  comm.allreduce(d.data(), d.data(), h.size(), ccl::Op::sum, stream);
  stream.sync();
  for (auto const v : host(d)) check(v == comm.size(), "on a stream");
}

ccl::Communicator join(int const r, Share& share) {
  return ccl::Communicator::from(
      r, RANKS, [&](void* const bytes, std::size_t const n) { share(r, bytes, n); });
}

// a blocking call in a Group nested in another communicator's is done when the outer one ends
void nested(ccl::Communicator& outer, ccl::Communicator& inner, Checks& check) {
  std::vector<std::int32_t> h(1 << 20, 1);
  DeviceMem<std::int32_t> a(h), b(h);
  {
    ccl::Group const go{outer};
    {
      ccl::Group const gi{inner};
      inner.allreduce(b.data(), b.data(), h.size(), ccl::Op::sum);
    }
    outer.allreduce(a.data(), a.data(), h.size(), ccl::Op::sum);
  }
  bool ok = true;
  for (auto const v : host(a)) ok = ok and v == outer.size();
  for (auto const v : host(b)) ok = ok and v == inner.size();
  check(ok, "nested groups");
}

// a receive in an inner Group, its send after that Group ends: both done at the outermost's end
void across_groups(ccl::Communicator& outer, ccl::Communicator& inner, Checks& check) {
  std::size_t constexpr n = 3;
  int const r = inner.rank(), size = inner.size();
  std::vector<double> h(n, r + 1.);
  DeviceMem<double> send(h), recv(n);
  {
    ccl::Group const go{outer};
    {
      ccl::Group const gi{inner};
      inner.recv(recv.data(), n, (r + size - 1) % size);
    }
    inner.send(send.data(), n, (r + 1) % size);
  }
  for (auto const v : host(recv)) check(v == (r + size - 1) % size + 1., "across groups");
}

#if MKN_GPU_CPU
// rank 0 sends and is gone before rank 1 joins: the message waits (CPU backend's registry; NCCL's
//  init is collective)
void late_join(int const r, ccl::UniqueId& shared, std::barrier<>& sync, Checks& check) {
  if (r == 0) shared = ccl::unique_id();
  sync.arrive_and_wait();
  auto const id = shared;
  std::int32_t const sent = 7;
  std::int32_t got = 0;
  if (r == 0) {
    ccl::Communicator comm{id, r, RANKS};
    comm.send(&sent, 1, 1);
  }
  sync.arrive_and_wait();
  if (r != 0) {
    ccl::Communicator comm{id, r, RANKS};
    if (r == 1) comm.recv(&got, 1, 0);
  }
  if (r == 1) check(got == sent, "late join");
}
#endif

void rank(int const r, std::size_t const device, Share& share, Checks& check) {
  setDevice(device);
  auto comm = join(r, share);
  check(comm.rank() == r and comm.size() == RANKS, "rank / size");
  allreduce(comm, check);
  bcast(comm, check);
  allgather(comm, check);
  ring(comm, check);
  on_stream(comm, check);
  auto other = join(r, share);
  nested(comm, other, check);
  across_groups(comm, other, check);
#if MKN_GPU_CPU
  late_join(r, *share.shared, *share.sync, check);
#endif
}

}  // namespace

int main(int const argc, char** const argv) {
  KOUT(NON) << __FILE__;

#if !MKN_GPU_CPU
  if (auto const r = env_int({"OMPI_COMM_WORLD_RANK", "PMI_RANK"}); r >= 0) {
    if (argc < 2) throw std::runtime_error("under mpirun: the id's file name, argv[1]");
    RANKS = env_int({"OMPI_COMM_WORLD_SIZE", "PMI_SIZE"});
    auto const local = env_int({"OMPI_COMM_WORLD_LOCAL_RANK", "MPI_LOCALRANKID"});
    Share share{.shared = nullptr, .sync = nullptr, .file = argv[1], .joins = 0};
    Checks check{r, {}};
    rank(r, static_cast<std::size_t>(local < 0 ? r : local) % deviceCount(), share, check);
    for (auto const& f : check.failed) std::printf("%s\n", f.c_str());
    MKN_KUL_TEST_CHECK(check.failed.empty(), "rank " + std::to_string(r));
    std::printf("rank %d of %d ranks (processes)\n", r, RANKS);
    return 0;
  }
  RANKS = static_cast<int>(std::min<std::size_t>(4, deviceCount()));
#else
  RANKS = 4;
#endif
  (void)argc, (void)argv;

  ccl::UniqueId shared;
  std::barrier<> sync{RANKS};
  Share share{.shared = &shared, .sync = &sync, .file = {}, .joins = 0};
  std::vector<Checks> checks;
  for (int r = 0; r < RANKS; ++r) checks.push_back({r, {}});
  std::vector<std::thread> threads;
  for (int r = 0; r < RANKS; ++r)
    threads.emplace_back([&, r] {
      rank(r, static_cast<std::size_t>(r), share, checks[static_cast<std::size_t>(r)]);
    });
  for (auto& t : threads) t.join();

  for (auto const& c : checks) {
    for (auto const& f : c.failed) std::printf("%s\n", f.c_str());
    MKN_KUL_TEST_CHECK(c.failed.empty(), "rank " + std::to_string(c.rank));
  }
  std::printf("%d ranks\n", RANKS);
}
