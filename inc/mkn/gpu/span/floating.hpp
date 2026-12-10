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

// mkn.kul's FloatingSpanLayout over managed memory: its arrays (starts, sizes, head and tail room)
//  and the moves it gives in mkn::gpu::ManagedAllocator's memory, its steps the host's (the host
//  touches managed memory). Kernels read its view and claim slots (a span a thread); the host's
//  steps run after them only once they are synchronised. Device memory has no layout until
//  there are device steps: Memory::device does not compile

#include "mkn/gpu.hpp"
#include "mkn/kul/span/floating.hpp"

#include <cstdint>

template <typename SIZE, mkn::kul::FloatingSpanSpec spec>
  requires(spec.memory == mkn::kul::Memory::managed)
struct mkn::kul::floating_span_of<SIZE, spec> {
  template <typename T>
  using allocator = mkn::gpu::ManagedAllocator<T>;
  using ops = mkn::kul::FloatingSpanHostOps<SIZE>;
};

namespace mkn::gpu {

inline constexpr kul::FloatingSpanSpec managed_spans{.memory = kul::Memory::managed};

template <typename SIZE = std::uint32_t>
using ManagedFloatingSpanLayout = kul::FloatingSpanLayout<SIZE, managed_spans>;

}  // namespace mkn::gpu

#endif /* _MKN_GPU_SPAN_FLOATING_HPP_ */
