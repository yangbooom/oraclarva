#pragma once
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace square98 {
constexpr int duration=11000, onset=1000, offset=3000, cells=3066, columns=46;
constexpr bool active(int ms) { return ms>=onset && ms<offset; }
using Targets=std::vector<std::uint32_t>;
inline Targets channels(int odor) {
  // Original square_body input order from the pinned square98-v1 manifest.
  switch(odor) {
    case 0: return {105,228,288,206,294,199};
    case 1: return {786,298,330,200,2,301};
    case 2: return {};
    default: throw std::invalid_argument("unknown square odor");
  }
}
}
