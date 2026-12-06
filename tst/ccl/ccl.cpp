// ccl.hpp: each call's result on every rank, data in device memory. The CPU backend: 4 ranks as
//  threads; GPU builds: one rank (a device a rank)

#include "mkn/gpu.hpp"
#include "mkn/gpu/ccl.hpp"
#include "mkn/kul/test.hpp"

#include <barrier>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

MKN_KUL_TEST_DECLARE();

using namespace mkn::gpu;

namespace {

#if MKN_GPU_CPU
int constexpr RANKS = 4;
#else
int constexpr RANKS = 1;
#endif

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

// rank 0's id to every rank through shared, as MPI_Bcast would
void rank(int const r, ccl::UniqueId& shared, std::barrier<>& sync, Checks& check) {
#if !MKN_GPU_CPU
  setDevice(r);
#endif
  auto comm = ccl::Communicator::from(r, RANKS, [&](void* const bytes, std::size_t const n) {
    if (r == 0) std::memcpy(shared.bytes.data(), bytes, n);
    sync.arrive_and_wait();
    if (r != 0) std::memcpy(bytes, shared.bytes.data(), n);
  });
  check(comm.rank() == r and comm.size() == RANKS, "rank / size");
  allreduce(comm, check);
  bcast(comm, check);
  allgather(comm, check);
  ring(comm, check);
  on_stream(comm, check);
}

}  // namespace

int main() {
  KOUT(NON) << __FILE__;

  ccl::UniqueId shared;
  std::barrier<> sync{RANKS};
  std::vector<Checks> checks;
  for (int r = 0; r < RANKS; ++r) checks.push_back({r, {}});
  std::vector<std::thread> threads;
  for (int r = 0; r < RANKS; ++r)
    threads.emplace_back([&, r] { rank(r, shared, sync, checks[static_cast<std::size_t>(r)]); });
  for (auto& t : threads) t.join();

  for (auto const& c : checks) {
    for (auto const& f : c.failed) std::printf("%s\n", f.c_str());
    MKN_KUL_TEST_CHECK(c.failed.empty(), "rank " + std::to_string(c.rank));
  }
  std::printf("%d ranks\n", RANKS);
}
