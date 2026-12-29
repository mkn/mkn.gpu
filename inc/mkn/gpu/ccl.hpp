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
#ifndef MKN_GPU_CCL_HPP
#define MKN_GPU_CCL_HPP

// collectives on device memory, MPI's in name and meaning (allreduce, bcast, allgather, send /
//  recv: blocking unless given a Stream) so MPI calls swap over where the data is on the device:
//  NCCL (CUDA builds) or RCCL (ROCm builds), linked by whoever includes this. The CPU backend:
//  ranks are threads of one process, so code using this runs anywhere. No MPI here: a
//  communicator's id is bytes the caller shares (Communicator::from, e.g. MPI_Bcast)

#include "mkn/gpu.hpp"
#include "mkn/gpu/def.hpp"

#include <array>
#include <cstddef>
#include <cstring>
#include <exception>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#if MKN_GPU_CPU
#include <algorithm>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#elif MKN_GPU_CUDA
#include <nccl.h>
#else
#include <rccl/rccl.h>
#endif

namespace mkn::gpu::ccl {

using Stream = MKN_GPU_NS::Stream;  // MKN_GPU_FN_PER_NS: the backend's

// NCCL's ncclRedOp_t values
enum class Op : int { sum = 0, prod = 1, max = 2, min = 3 };

// what NCCL / RCCL carry: integers of 1, 4 or 8 bytes, float, double
template <typename T>
concept Element = (std::is_integral_v<T> and !std::is_same_v<T, bool> and
                   (sizeof(T) == 1 or sizeof(T) == 4 or sizeof(T) == 8)) or
                  std::is_same_v<T, float> or std::is_same_v<T, double>;

// made on one rank, shared with every rank before they make their communicator (ncclUniqueId's
//  size)
struct UniqueId {
  std::array<char, 128> bytes{};
};

// a new id
UniqueId unique_id();

class Group;
#if MKN_GPU_CPU
struct World;
#endif

class Communicator {
 public:
  // this rank of size sharing id; GPU builds: on the current device
  Communicator(UniqueId const& id, int rank, int size);
  // rank 0's new id given to every rank by bcast(void* bytes, std::size_t n), as MPI_Bcast from 0
  static Communicator from(int const rank, int const size, auto&& bcast) {
    UniqueId id;
    if (rank == 0) id = unique_id();
    bcast(static_cast<void*>(id.bytes.data()), id.bytes.size());
    return Communicator{id, rank, size};
  }
  ~Communicator();
  Communicator(Communicator const&) = delete;
  Communicator(Communicator&&) = delete;
  Communicator& operator=(Communicator const&) = delete;
  Communicator& operator=(Communicator&&) = delete;

  int rank() const { return rank_; }
  int size() const { return size_; }

  // send may be recv (in place)
  template <Element T>
  void allreduce(T const* send, T* recv, std::size_t count, Op op);
  template <Element T>
  void allreduce(T const* send, T* recv, std::size_t count, Op op, Stream& stream);
  template <Element T>
  void bcast(T* buf, std::size_t count, int root);
  template <Element T>
  void bcast(T* buf, std::size_t count, int root, Stream& stream);
  // recv: count from each rank, in rank order
  template <Element T>
  void allgather(T const* send, T* recv, std::size_t count);
  template <Element T>
  void allgather(T const* send, T* recv, std::size_t count, Stream& stream);
  // pairs of these in a Group (an exchange): any order, no deadlock
  template <Element T>
  void send(T const* buf, std::size_t count, int dest);
  template <Element T>
  void send(T const* buf, std::size_t count, int dest, Stream& stream);
  template <Element T>
  void recv(T* buf, std::size_t count, int source);
  template <Element T>
  void recv(T* buf, std::size_t count, int source, Stream& stream);

 private:
  friend class Group;
  void done_();  // a blocking call's end: now, or at its group's

  int rank_, size_;
#if MKN_GPU_CPU
  void recv_(void* buf, std::size_t bytes, int source);

  std::shared_ptr<World> world_;
#else
  ncclComm_t comm_ = nullptr;
  Stream stream_;  // the blocking calls'
  bool waits_ = false;
#endif
};

// a scope whose calls go together (ncclGroupStart / ncclGroupEnd), its blocking calls done when
//  the outermost Group ends (nested Groups of other communicators included). A Group left by an
//  exception leaves its communicator unusable, as MPI's after an error: its peers' exchange is
//  half done
class Group {
 public:
  // comm's calls (NCCL's group is the thread's: any communicator's go together)
  explicit Group(Communicator& comm);
  ~Group() noexcept(false);
  Group(Group const&) = delete;
  Group& operator=(Group const&) = delete;

 private:
  int const exceptions_ = std::uncaught_exceptions();
};

}  // namespace mkn::gpu::ccl

#if MKN_GPU_CPU

namespace mkn::gpu::ccl {

// the ranks of an id: what they post, read between barriers; send / recv a FIFO per pair
struct World {
  explicit World(int const size_)
      : size{size_},
        slots(static_cast<std::size_t>(size_)),
        boxes(static_cast<std::size_t>(size_ * size_)) {}

  void barrier();
  void post(int rank, void const* p, std::size_t bytes);
  std::byte const* slot(int const rank) const {
    return slots[static_cast<std::size_t>(rank)].data();
  }
  std::deque<std::vector<std::byte>>& box(int const from, int const to) {
    return boxes[static_cast<std::size_t>(from * size + to)];
  }

  int const size;
  int joined = 0;  // the registry's: it holds the world until all have
  std::mutex m;
  std::condition_variable cv;
  int arrived = 0;
  std::size_t generation = 0;
  std::vector<std::vector<std::byte>> slots;
  std::vector<std::deque<std::vector<std::byte>>> boxes;
};

}  // namespace mkn::gpu::ccl

namespace mkn::gpu::ccl::detail {

template <typename T>
T combine(T const a, T const b, Op const op);
template <typename T>
T load(std::byte const* p, std::size_t i);

// ids name worlds (a process-wide count); a world is held here until each rank has joined (what
//  an early rank sends outlives it), then by its communicators
struct Worlds {
  std::mutex m;
  std::uint64_t made = 0;
  std::map<std::uint64_t, std::shared_ptr<World>> of;
};
inline Worlds& worlds() {
  static Worlds w;
  return w;
}

// the thread's groups, as NCCL's: receives wait until the outermost ends, after every send in it
struct Groups {
  struct Recv {
    Communicator* comm;
    void* buf;
    std::size_t bytes;
    int source;
  };
  int depth = 0;
  std::vector<Recv> deferred;
};
inline Groups& groups() {
  thread_local Groups g;
  return g;
}

}  // namespace mkn::gpu::ccl::detail

namespace mkn::gpu::ccl {

inline UniqueId unique_id() {
  auto& w = detail::worlds();
  std::lock_guard const l{w.m};
  UniqueId id;
  auto const key = ++w.made;
  std::memcpy(id.bytes.data(), &key, sizeof key);
  return id;
}

inline Communicator::Communicator(UniqueId const& id, int const rank, int const size)
    : rank_{rank}, size_{size} {
  if (size < 1 or rank < 0 or rank >= size)
    throw std::invalid_argument("mkn.gpu ccl: rank " + std::to_string(rank) + " of " +
                                std::to_string(size));
  std::uint64_t key;
  std::memcpy(&key, id.bytes.data(), sizeof key);
  auto& w = detail::worlds();
  std::lock_guard const l{w.m};
  auto const it = w.of.try_emplace(key, nullptr).first;
  if (!it->second) it->second = std::make_shared<World>(size);
  if (it->second->size != size)
    throw std::invalid_argument("mkn.gpu ccl: an id's ranks disagree on its size");
  world_ = it->second;
  if (++world_->joined == size) w.of.erase(it);
}

inline Communicator::~Communicator() = default;

inline void Communicator::done_() {}

template <Element T>
void Communicator::allreduce(T const* send, T* recv, std::size_t const count, Op const op) {
  auto& w = *world_;
  w.post(rank_, send, count * sizeof(T));
  w.barrier();
  {
    fault::Launch const on_device;
    for (std::size_t i = 0; i < count; ++i) {  // rank order: the same bits on every rank
      auto acc = detail::load<T>(w.slot(0), i);
      for (int r = 1; r < size_; ++r) acc = detail::combine(acc, detail::load<T>(w.slot(r), i), op);
      recv[i] = acc;
    }
  }
  w.barrier();  // slots read before the next call posts
}
template <Element T>
void Communicator::allreduce(T const* send, T* recv, std::size_t const count, Op const op,
                             Stream&) {
  allreduce(send, recv, count, op);
}

template <Element T>
void Communicator::bcast(T* buf, std::size_t const count, int const root) {
  auto& w = *world_;
  if (rank_ == root) w.post(rank_, buf, count * sizeof(T));
  w.barrier();
  if (rank_ != root and count) {
    fault::Launch const on_device;
    std::memcpy(buf, w.slot(root), count * sizeof(T));
  }
  w.barrier();
}
template <Element T>
void Communicator::bcast(T* buf, std::size_t const count, int const root, Stream&) {
  bcast(buf, count, root);
}

template <Element T>
void Communicator::allgather(T const* send, T* recv, std::size_t const count) {
  auto& w = *world_;
  auto const bytes = count * sizeof(T);
  w.post(rank_, send, bytes);
  w.barrier();
  if (bytes) {
    fault::Launch const on_device;
    for (int r = 0; r < size_; ++r)
      std::memcpy(recv + static_cast<std::size_t>(r) * count, w.slot(r), bytes);
  }
  w.barrier();
}
template <Element T>
void Communicator::allgather(T const* send, T* recv, std::size_t const count, Stream&) {
  allgather(send, recv, count);
}

template <Element T>
void Communicator::send(T const* buf, std::size_t const count, int const dest) {
  auto& w = *world_;
  auto const* const b = reinterpret_cast<std::byte const*>(buf);
  {
    std::lock_guard const l{w.m};
    fault::Launch const on_device;
    w.box(rank_, dest).emplace_back(b, b + count * sizeof(T));
  }
  w.cv.notify_all();
}
template <Element T>
void Communicator::send(T const* buf, std::size_t const count, int const dest, Stream&) {
  send(buf, count, dest);
}

template <Element T>
void Communicator::recv(T* buf, std::size_t const count, int const source) {
  if (auto& g = detail::groups(); g.depth)  // its sends first: theirs may wait on ours
    g.deferred.push_back({this, buf, count * sizeof(T), source});
  else
    recv_(buf, count * sizeof(T), source);
}
template <Element T>
void Communicator::recv(T* buf, std::size_t const count, int const source, Stream&) {
  recv(buf, count, source);
}

inline void Communicator::recv_(void* const buf, std::size_t const bytes, int const source) {
  auto& w = *world_;
  std::unique_lock l{w.m};
  auto& box = w.box(source, rank_);
  w.cv.wait(l, [&] { return !box.empty(); });
  auto const msg = std::move(box.front());
  box.pop_front();
  l.unlock();
  if (msg.size() != bytes)
    throw std::runtime_error("mkn.gpu ccl: recv of " + std::to_string(bytes) + " bytes, sent " +
                             std::to_string(msg.size()));
  if (bytes) {
    fault::Launch const on_device;
    std::memcpy(buf, msg.data(), bytes);
  }
}

inline Group::Group(Communicator&) { ++detail::groups().depth; }

inline Group::~Group() noexcept(false) {
  auto& g = detail::groups();
  if (--g.depth) return;
  auto const deferred = std::move(g.deferred);
  g.deferred.clear();
  if (std::uncaught_exceptions() > exceptions_) return;  // unwinding: its peers may be gone
  for (auto const& r : deferred) r.comm->recv_(r.buf, r.bytes, r.source);
}

inline void World::barrier() {
  std::unique_lock l{m};
  auto const g = generation;
  if (++arrived == size) {
    arrived = 0;
    ++generation;
    cv.notify_all();
  } else
    cv.wait(l, [&] { return generation != g; });
}

inline void World::post(int const rank, void const* const p, std::size_t const bytes) {
  auto& s = slots[static_cast<std::size_t>(rank)];
  s.resize(bytes);
  if (bytes) {
    fault::Launch const on_device;
    std::memcpy(s.data(), p, bytes);
  }
}

}  // namespace mkn::gpu::ccl

namespace mkn::gpu::ccl::detail {

template <typename T>
T combine(T const a, T const b, Op const op) {
  switch (op) {
    case Op::sum:
      return static_cast<T>(a + b);
    case Op::prod:
      return static_cast<T>(a * b);
    case Op::max:
      return std::max(a, b);
    case Op::min:
      return std::min(a, b);
  }
  return a;
}

template <typename T>
T load(std::byte const* const p, std::size_t const i) {
  T t;
  std::memcpy(&t, p + i * sizeof(T), sizeof(T));
  return t;
}

}  // namespace mkn::gpu::ccl::detail

#else  // NCCL / RCCL

namespace mkn::gpu::ccl::detail {

static_assert(sizeof(ncclUniqueId) == sizeof(UniqueId::bytes));

template <Element T>
constexpr ncclDataType_t data_type() {
  if constexpr (std::is_same_v<T, float>)
    return ncclFloat32;
  else if constexpr (std::is_same_v<T, double>)
    return ncclFloat64;
  else if constexpr (sizeof(T) == 1)
    return std::is_signed_v<T> ? ncclInt8 : ncclUint8;
  else if constexpr (sizeof(T) == 4)
    return std::is_signed_v<T> ? ncclInt32 : ncclUint32;
  else
    return std::is_signed_v<T> ? ncclInt64 : ncclUint64;
}

inline ncclRedOp_t red_op(Op const op) { return static_cast<ncclRedOp_t>(op); }

// NCCL's groups are the thread's, launched at the outermost ncclGroupEnd: blocking calls in them
//  wait there, whatever communicator's Group that is
struct Groups {
  int depth = 0;
  std::vector<Communicator*> waits;
};
inline Groups& groups() {
  thread_local Groups g;
  return g;
}

inline void check(ncclResult_t const result, char const* const what) {
  if (result != ncclSuccess)
    throw std::runtime_error(std::string{"mkn.gpu ccl: "} + what + ": " +
                             ncclGetErrorString(result));
}

}  // namespace mkn::gpu::ccl::detail

namespace mkn::gpu::ccl {

static_assert(static_cast<int>(Op::sum) == ncclSum and static_cast<int>(Op::prod) == ncclProd and
              static_cast<int>(Op::max) == ncclMax and static_cast<int>(Op::min) == ncclMin);

inline UniqueId unique_id() {
  ncclUniqueId nccl;
  detail::check(ncclGetUniqueId(&nccl), "ncclGetUniqueId");
  UniqueId id;
  std::memcpy(id.bytes.data(), &nccl, sizeof nccl);
  return id;
}

inline Communicator::Communicator(UniqueId const& id, int const rank, int const size)
    : rank_{rank}, size_{size} {
  ncclUniqueId nccl;
  std::memcpy(&nccl, id.bytes.data(), sizeof nccl);
  detail::check(ncclCommInitRank(&comm_, size, nccl, rank), "ncclCommInitRank");
}

inline Communicator::~Communicator() {
  if (comm_) ncclCommDestroy(comm_);
}

inline void Communicator::done_() {
  auto& g = detail::groups();
  if (!g.depth)
    stream_.sync();
  else if (!waits_) {
    waits_ = true;
    g.waits.push_back(this);
  }
}

template <Element T>
void Communicator::allreduce(T const* send, T* recv, std::size_t const count, Op const op,
                             Stream& stream) {
  detail::check(
      ncclAllReduce(send, recv, count, detail::data_type<T>(), detail::red_op(op), comm_, stream()),
      "ncclAllReduce");
}
template <Element T>
void Communicator::allreduce(T const* send, T* recv, std::size_t const count, Op const op) {
  allreduce(send, recv, count, op, stream_);
  done_();
}

template <Element T>
void Communicator::bcast(T* buf, std::size_t const count, int const root, Stream& stream) {
  detail::check(ncclBroadcast(buf, buf, count, detail::data_type<T>(), root, comm_, stream()),
                "ncclBroadcast");
}
template <Element T>
void Communicator::bcast(T* buf, std::size_t const count, int const root) {
  bcast(buf, count, root, stream_);
  done_();
}

template <Element T>
void Communicator::allgather(T const* send, T* recv, std::size_t const count, Stream& stream) {
  detail::check(ncclAllGather(send, recv, count, detail::data_type<T>(), comm_, stream()),
                "ncclAllGather");
}
template <Element T>
void Communicator::allgather(T const* send, T* recv, std::size_t const count) {
  allgather(send, recv, count, stream_);
  done_();
}

template <Element T>
void Communicator::send(T const* buf, std::size_t const count, int const dest, Stream& stream) {
  detail::check(ncclSend(buf, count, detail::data_type<T>(), dest, comm_, stream()), "ncclSend");
}
template <Element T>
void Communicator::send(T const* buf, std::size_t const count, int const dest) {
  send(buf, count, dest, stream_);
  done_();
}

template <Element T>
void Communicator::recv(T* buf, std::size_t const count, int const source, Stream& stream) {
  detail::check(ncclRecv(buf, count, detail::data_type<T>(), source, comm_, stream()), "ncclRecv");
}
template <Element T>
void Communicator::recv(T* buf, std::size_t const count, int const source) {
  recv(buf, count, source, stream_);
  done_();
}

inline Group::Group(Communicator&) {
  detail::check(ncclGroupStart(), "ncclGroupStart");
  ++detail::groups().depth;
}

inline Group::~Group() noexcept(false) {
  auto& g = detail::groups();
  auto const result = ncclGroupEnd();
  std::vector<Communicator*> waits;
  if (--g.depth == 0) {
    waits = std::move(g.waits);
    g.waits.clear();
    for (auto* const c : waits) c->waits_ = false;
  }
  if (std::uncaught_exceptions() > exceptions_) return;  // unwinding: its peers may be gone
  detail::check(result, "ncclGroupEnd");
  for (auto* const c : waits) c->stream_.sync();
}

}  // namespace mkn::gpu::ccl

#endif

#endif /* MKN_GPU_CCL_HPP */
