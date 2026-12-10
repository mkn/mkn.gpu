/**
Copyright (c) 2024, Philip Deegan.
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
#ifndef _MKN_GPU_SPAN_FLOATING_HPP_
#define _MKN_GPU_SPAN_FLOATING_HPP_

// mkn.kul's FloatingSpanLayout over mkn::gpu's memory: its arrays (starts, sizes, head and tail
//  room) and the moves it gives in that memory. Kernels read the layout's view and claim slots (a
//  span a thread); the host's steps run after them only once they are synchronised

#include "mkn/gpu.hpp"
#include "mkn/kul/span/floating.hpp"

#include <cstdint>

namespace mkn::gpu {

// managed memory (ManagedAllocator): unified and faulting, it lives on the device and migrates
//  to the host as the host touches it, the host's steps work on it
struct ManagedMemory {
  template <typename T>
  using allocator = ManagedAllocator<T>;
  static constexpr bool local = false;
  static constexpr bool accessible = true;
};
static_assert(kul::FloatingSpanMemory<ManagedMemory>);

template <typename SIZE = std::uint32_t>
using ManagedFloatingSpanLayout = kul::FloatingSpanLayout<SIZE, ManagedMemory>;

}  // namespace mkn::gpu

#endif /* _MKN_GPU_SPAN_FLOATING_HPP_ */
