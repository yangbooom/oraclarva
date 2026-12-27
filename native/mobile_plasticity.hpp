#pragma once
#include <algorithm>
#include <cstdint>
#include <vector>
#include <string>

namespace oraclarva {
using Neurons = std::vector<std::uint32_t>;
struct PlasticityConfig {
  Neurons kc, mbon, dan;
  std::vector<double> modulation;  // DAN-major, measured contacts normalized by row
  double eta = .002, threshold = 8.;
};
enum class Condition { Paired, LearningOff, FictivePunishment, Unpaired };

struct ConditioningInput {
  PlasticityConfig config;
  Neurons odor_a, odor_b, sugar, punish;
  std::uint32_t seed;
  bool reward_a;
  Condition condition;
};
ConditioningInput ReadConditioning(const std::string& path, std::size_t neurons);

class MobilePlasticity {
 public:
  bool learn = false;
  const auto& weights() const { return km_; }
  const auto& kc_trace() const { return kc_; }
  const auto& dan_trace() const { return dan_; }

 private:
  friend class MobileBrain;
#if defined(ORACLARVA_RETENTION_HOST) || defined(ORACLARVA_MATCHED_DEBUG)
  friend class MatchedRetention;
#endif
  friend class ContinuousExperience;
  PlasticityConfig cfg_;
  std::vector<int> ik_, id_, im_;
  std::vector<double> km_, kc_, dan_, da_;
  double kc_decay_, dan_decay_;
  void Spike(std::uint32_t neuron, double* slot) {
    const int k = ik_[neuron], d = id_[neuron];
    if (k >= 0) {
      for (std::size_t m=0; m<da_.size(); ++m)
        slot[cfg_.mbon[m]] += km_[k*da_.size()+m];
      kc_[k] += 1.;
    }
    if (d >= 0) dan_[d] += 1.;
  }
  void Tick() {
    if (learn && *std::max_element(dan_.begin(),dan_.end()) > cfg_.threshold) {
      std::fill(da_.begin(), da_.end(), 0.);
      for (std::size_t d=0; d<dan_.size(); ++d) {
        const double excess = dan_[d] - cfg_.threshold;
        if (excess > 0)
          for (std::size_t m=0; m<da_.size(); ++m)
            da_[m] += excess * cfg_.modulation[d*da_.size()+m];
      }
      for (std::size_t k=0; k<kc_.size(); ++k)
        if (kc_[k] > 1e-12)
          for (std::size_t m=0; m<da_.size(); ++m)
            km_[k*da_.size()+m] *= std::max(0., 1. - cfg_.eta*.1*kc_[k]*da_[m]);
    }
    for (auto& value : kc_) value *= kc_decay_;
    for (auto& value : dan_) value *= dan_decay_;
  }
};
}  // namespace oraclarva
