#pragma once
// Host JVM diagnostic build only. Track C++ allocations from this library.
#if defined(__ANDROID__) || !defined(ORACLARVA_ALLOCATION_TEST)
#error This profiler is restricted to the host allocation build
#endif
#include <array>
#include <cstdint>
namespace oraclarva {
struct AllocProfile {
  std::int64_t calls=0, bytes=0, last_calls=0, last_bytes=0;
  std::array<std::int64_t,5> stage_calls{},stage_bytes{};
  std::uint64_t events=0;
  void Start() { last_calls=calls; last_bytes=bytes; }
  void Mark(int i) {
    stage_calls[i]+=calls-last_calls;
    stage_bytes[i]+=bytes-last_bytes;
    Start();
  }
  void Spike(std::uint64_t x) { events=(events^x)*1099511628211ULL; }
};
inline thread_local AllocProfile allocations;
}
