#pragma once
#include "matched_retention.hpp"
#include <cstring>

namespace oraclarva {
// Each record carries its own ASCII name. Neither endpoint relies on map ordering.
inline std::vector<unsigned char> PackMatchedResults(const MatchedRetention::States& states) {
  constexpr std::size_t width = 222*48, name_size = 16, stride = name_size + width*8;
  static_assert(sizeof(double) == 8);
  const std::uint16_t one = 1;
  if (*reinterpret_cast<const unsigned char*>(&one) != 1 || states.size() != 12)
    throw std::invalid_argument("expected 12 little-endian matrices");
  std::vector<unsigned char> result(states.size()*stride);
  auto dst = result.data();
  for (const auto& [name, weights] : states) {
    if (name.empty() || name.size() >= name_size || weights.size() != width)
      throw std::invalid_argument("invalid retention record");
    std::memcpy(dst, name.data(), name.size());
    std::memcpy(dst+name_size, weights.data(), width*8);
    dst += stride;
  }
  return result;
}
}  // namespace oraclarva
