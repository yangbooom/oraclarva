#pragma once
#include <cstdint>
#include <stdexcept>

namespace oraclarva {
// Host diagnostic only. 30 seed bits, one stream bit, 21 tick bits, 12 neuron bits.
inline double ProbeDraw(std::uint32_t seed, std::int64_t tick, std::uint32_t neuron) {
  if (tick<0 || tick >= (1<<21) || neuron>=4096 || (seed & 0x40000000u))
    throw std::out_of_range("probe counter overflow");
  // Use bit 62 for the high tick bit to preserve earlier 20 s pilot draws.
  const auto tag = seed | (static_cast<std::uint32_t>(tick >> 20) << 30);
  std::uint64_t x = (std::uint64_t(tag)<<32) | (std::uint64_t(tick & 0xfffff)<<12) | neuron;
  x += 0x9e3779b97f4a7c15ULL;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  return static_cast<double>((x ^ (x >> 31)) >> 11)*0x1p-53;
}
}
