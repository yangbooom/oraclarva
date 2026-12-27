#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>

namespace oraclarva {
struct MeanOrnProbe {
  double rate_hz;
  double retention;
};

inline MeanOrnProbe MeanOrnInputs(const std::array<std::array<double,3>,2>& state,
                                 double gain) {
  if (!(gain>0 && std::isfinite(gain))) throw std::invalid_argument("invalid gain");
  double probability=0, retention=0;
  for (const auto& side:state) {
    if (!std::isfinite(side[1]) || !(side[2]>=0 && side[2]<=1))
      throw std::invalid_argument("invalid transducer state");
    probability+=0.5*std::clamp(gain*side[1]*0.1/1000.,0.,1.);
    retention+=0.5*side[2];
  }
  return {probability*10000.,retention};
}
}
