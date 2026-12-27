#pragma once
#include "lif_core.hpp"

#include <array>
#include <cstdint>
#include <string>

namespace oraclarva {

// Step 98 motor-to-muscle transduction. Axial inputs are spike IDs, not poses.
class MobileMuscles {
 public:
  using Sides = std::array<std::array<double, 2>, 6>;  // A1 L/R ... A6 L/R
  using Currents = std::map<std::size_t, double>;
  explicit MobileMuscles(const std::string& directory);
  void Step(const std::vector<std::size_t>& axial_spikes, const Sides& side_impulses = {},
            const Currents& a1_currents = {}, const Currents& thoracic_extra = {});
  const auto& controls() const { return controls_; }
  const auto& abdominal() const { return abdominal_; }
  const auto& spike_ms() const { return stamps_; }
  const auto& motor_ids() const { return motors_; }  // thoracic IDs start at 344
#ifdef ORACLARVA_TEST_THORACIC_LAYOUT
  const auto& event_excitation_for_test() const { return event_; }
  const auto& event_target_for_test() const { return target_; }
  const auto& thoracic_edges_for_test() const { return thorax_.outgoing_for_test(); }
#endif
  const auto& thoracic_spikes() const { return thoracic_spikes_; }
  Sides bilateral_activation() const {
    Sides out{};
    for (std::size_t i=0; i<feedback_.size(); ++i) {
      double sum = 0;
      for (auto j : feedback_[i]) sum += abdominal_[j];
      out[i/2][i%2] = sum / feedback_[i].size();
    }
    return out;
  }
  std::array<double, 6> tension() const;
  const auto& last_premotor_segments() const { return premotor_; }

 private:
  struct Fiber {
    int motor, segment, side, actuator, a7;
    double rise, decay, excitation_decay;
    double excitation = 0, activation = 0;
    std::int64_t last = -1;
    bool pending = false;
  };
  struct Release { int neuron; double impulse; };
  struct Sample { double value = 0; std::int64_t time = -1; };
  std::array<std::array<Release, 3>, 6> release_{};
  std::map<std::size_t, std::array<std::size_t, 2>> copies_;
  std::array<std::vector<std::size_t>, 12> feedback_;
  std::vector<Fiber> fibers_;
  std::array<double, 2> event_{}, target_{};
  std::array<double, 6> relaxation_{};
  Sides crossed_{};
  std::array<bool,3> premotor_{};
  std::array<double, 460> controls_{};
  std::array<int, 460> motors_{};
  std::array<std::int64_t, 460> stamps_{};
  std::array<double, 348> abdominal_{};
  std::vector<Sample> history_;
  std::int64_t tick_ = 0;
  double dt_, gain_, relax_decay_, side_decay_, relax_gain_;
  int a1_, relay_, delay_;
  std::vector<std::size_t> thoracic_spikes_;
  SparseLIFNetwork thorax_;
};

}  // namespace oraclarva
