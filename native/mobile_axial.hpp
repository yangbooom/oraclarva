#pragma once
#include "lif_core.hpp"
#include "mobile_feedback.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <stdexcept>

namespace oraclarva {

// Receives the previous millisecond's MDN, dVNC and PDM counts.
// The odor loop owns the delay. Body sensory currents are supplied separately.
class MobileAxial {
 public:
  MobileAxial(const ParityFixture& graph, const std::string& bridge_path)
      : network_(graph.neuron_count, graph.synapses, graph.config), config_(graph.config) {
    std::ifstream in(bridge_path);
    for (auto& target : inputs_) {
      if (!(in >> target.index >> target.current) || target.index >= graph.neuron_count ||
          !std::isfinite(target.current) || target.current <= 0)
        throw std::runtime_error("invalid axial target");
    }
    if (!(in >> tau_ >> fraction_) || !(tau_ > 0) || !std::isfinite(tau_) ||
        fraction_ < 0 || !std::isfinite(fraction_))
      throw std::runtime_error("invalid tonic subtraction");
    if (!(in >> pair_index_ >> pair_tau_ >> inhibition_) || pair_index_ >= graph.neuron_count ||
        !(pair_tau_ > 0) || !std::isfinite(pair_tau_) || !std::isfinite(inhibition_) || inhibition_ < 0)
      throw std::runtime_error("invalid Pair1 configuration");
    for (auto& target : forward_)
      if (!(in >> target) || target >= graph.neuron_count)
        throw std::runtime_error("invalid Pair1 target");
  }

  std::vector<std::size_t> StepWithFeedback(
      const std::array<std::int64_t, 3>& counts, MobileFeedback& feedback,
      const MobileFeedback::Pose& pose, const MobileFeedback::Segments& tension,
      std::map<std::size_t, double> external = {}) {
    feedback.Sample(pose, tension, config_.dt_s, pair_gate_ * std::exp(-config_.dt_s / pair_tau_), external);
    auto spikes = Step(counts, std::move(external));
    feedback.Adapt(spikes);
    return spikes;
  }

  std::vector<std::size_t> Step(const std::array<std::int64_t, 3>& counts,
                                std::map<std::size_t, double> external = {}) {
    for (auto count : counts)
      if (count < 0) throw std::invalid_argument("negative spike count");
    for (std::size_t i = 0; i < inputs_.size(); ++i)
      network_.AddExcitatoryImpulse(inputs_[i].index, counts[i] * inputs_[i].current);
    tonic_ = tonic_ * std::exp(-config_.dt_s / tau_) + counts[2];
    external[inputs_[2].index] -= fraction_ * inputs_[2].current * config_.tau_exc_s * tonic_ / tau_;
    pair_gate_ *= std::exp(-config_.dt_s / pair_tau_);
    if (pair_gate_ > 0)
      for (auto target : forward_) external[target] -= inhibition_ * pair_gate_;
    auto spikes = network_.Step(external);
    if (std::find(spikes.begin(), spikes.end(), pair_index_) != spikes.end()) pair_gate_ = 1.;
    return spikes;
  }
#ifdef ORACLARVA_TEST_PAIR_BOUNDARY
  void ReceivePair(std::int64_t count) {
    for (int i : {4,5}) network_.AddInhibitoryImpulse(forward_[i], count * inhibition_);
  }
#endif
  std::size_t mdn_id() const { return inputs_[0].index; }
  const auto& forward_ids() const { return forward_; }
#ifdef ORACLARVA_TEST_FORWARD_LAYOUT
  const auto& forward_input_for_test() const { return inputs_[1]; }
#endif
  const SparseLIFNetwork& network() const { return network_; }

 private:
  struct Input { std::size_t index; double current; };
  SparseLIFNetwork network_;
  LIFConfig config_;
  std::array<Input, 3> inputs_{};
  std::array<std::size_t, 6> forward_{};
  std::size_t pair_index_;
  double pair_tau_, inhibition_, pair_gate_ = 0;
  double tau_, fraction_, tonic_ = 0;
};

}  // namespace oraclarva
