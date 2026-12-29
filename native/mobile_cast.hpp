#pragma once
#include "lif_core.hpp"
#include <array>
#include <cstdint>

namespace oraclarva {

// Step 98 only. Begin consumes the already delayed brain outputs. End accepts
// this millisecond's axial and thoracic spikes for the next hold update.
class MobileCast {
 public:
  using Counts = std::array<std::int64_t, 3>;  // left, right, PDM
  using Waves = std::array<bool, 9>;           // T1,T2,T3,A1,...,A6
  using Currents = std::map<std::size_t, double>;
  using Sides = std::array<std::array<double, 2>, 6>;  // A1..A6, left/right
  struct Frame {
    Currents axial;        // direct + previous hold, axial index
    Currents a1_currents;  // direct only, axial index for thoracic copy
    Currents thoracic;     // previous hold only, thoracic index
    Sides impulse{}, relaxation{};  // s^-1
    std::array<bool, 2> cast{};
  };

  explicit MobileCast(const std::string& path);
  Frame Begin(const Counts& counts);
  void End(const Waves& waves);
  const auto& steering() const { return steering_; }
  const auto& hold() const { return hold_; }
#ifdef ORACLARVA_TEST_CAST_EXTERNAL
  const auto& cast_external_for_test() const { return steering_external_; }
#endif
#ifdef ORACLARVA_TEST_MOTOR_LAYOUT
  const auto& hold_targets_for_test() const { return hold_targets_; }
#endif
  const auto& trace() const { return trace_; }
  const auto& last_cast() const { return cast_; }
  const auto& adaptation() const { return adaptation_; }
  double gate() const { return gate_; }
  double tonic() const { return tonic_; }
  std::size_t axial_size() const { return axial_size_; }
  std::size_t thoracic_size() const { return thoracic_size_; }

 private:
  MobileCast(const std::string& path, const ParityFixture& steer, const ParityFixture& hold);
  int Poisson();
  SparseLIFNetwork steering_, hold_;
  // Both entries are overwritten on every Begin. Retain the two tree nodes.
  Currents steering_external_{{8,0.},{9,0.}};
  LIFConfig config_;
  std::size_t axial_size_, thoracic_size_;
  unsigned __int128 state_, increment_;
  double direct_, crossed_, relax_, relax_decay_, gate_tau_, gate_decay_, gate_current_;
  double adapt_decay_, adapt_current_, steering_input_, poisson_limit_, background_;
  double tonic_tau_ = 0., tonic_decay_ = 0., tonic_fraction_ = 0.;
  double relay_, hold_weight_, hold_decay_;
  std::array<double, 6> drive_{};
  std::array<std::vector<std::size_t>, 6> direct_targets_;
  std::array<std::vector<std::size_t>, 18> hold_targets_;
  std::array<bool, 18> window_{};
  // Origin state mirrors cast receipt, followed by a hold spike and copying.
  enum Origin { absent, cast_only, premotor };
  std::array<Origin, 18> origin_{};
  std::array<double, 18> trace_{};
  std::array<double, 2> adaptation_{};
  std::array<bool, 2> cast_{}, sensor_seen_{};
  std::array<bool, 6> due_{};
  Sides relaxation_{};
  double gate_ = 0.;
  double tonic_ = 0.;
  bool awaiting_waves_ = false;
};

}  // namespace oraclarva
