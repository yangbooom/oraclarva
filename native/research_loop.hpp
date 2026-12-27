#pragma once
#ifdef ORACLARVA_ALLOCATION_TEST
#include "mobile_alloc_profile.hpp"
#endif

#if defined(ORACLARVA_PROFILE_MUJOCO) || defined(ORACLARVA_ALLOCATION_TEST)
#include <chrono>
#endif
#include "mobile_axial.hpp"
#include "mobile_brain.hpp"
#include "mobile_cast.hpp"
#include "mobile_mujoco.hpp"
#include "mobile_muscles.hpp"

namespace oraclarva {

// Single body clock. Sensory samples always precede this tick's neural and
// mechanical updates. No poses or event times are read from reference traces.
class ResearchLoop {
 public:
  explicit ResearchLoop(const std::string& dir, bool odor_b = false)
      : odor_b_(odor_b), brain_(dir + "/brain.olb", dir + (odor_b ? "/brain_b.orn" : "/brain.orn")),
        cast_(dir + "/cast"),
        axial_(LoadParityFixture(dir + "/axial"), dir + "/axial.bridge"),
        feedback_(dir + "/axial.feedback"), muscles_(dir), body_(dir) {}

#ifdef ORACLARVA_PROBE_ACCEL
  ResearchLoop(const std::string& dir, const std::string& cast_path, const M4BrainSpec& spec)
      : odor_b_(false), brain_(spec), cast_(cast_path),
        axial_(LoadParityFixture(dir + "/axial"), dir + "/axial.bridge"),
        feedback_(dir + "/axial.feedback"), muscles_(dir), body_(dir) {}
  const MobileOdorLoop& odor_loop() const { return brain_; }
#endif

#if defined(ORACLARVA_PROFILE_MUJOCO) || defined(ORACLARVA_ALLOCATION_TEST)
  std::array<double, 5> stage_seconds{};
#endif
  void ConditionBeforeProbe(const std::string& path) { brain_.ConditionBeforeProbe(path, odor_b_); }
  std::int64_t emitted_mdn() const { return brain_.emitted_mdn(); }
  std::int64_t last_mdn() const { return last_mdn_; }
#ifdef ORACLARVA_SQUARE_BODY
  const auto& square_counts() const { return brain_.brain().counts(); }
#endif
  const auto& last_cast() const { return cast_.last_cast(); }
  auto bilateral_activation() const { return muscles_.bilateral_activation(); }
  const MobileMujoco& body() const { return body_; }
#ifdef ORACLARVA_TEST_TWO_SITE
  MobileMujoco& body() { return body_; }
  const MobileOdorLoop& diagnostic_odor() const { return brain_; }
#endif

#ifdef ORACLARVA_TOUCH_SPIKES
  std::array<unsigned char,344> touch_spikes{};
#endif
#ifdef ORACLARVA_TEST_TOUCH_GATE
  bool cut_cast_pdm = false;
  bool cut_sez_pdm = false;
#endif
#ifdef ORACLARVA_TEST_PAIR_BOUNDARY
  std::int64_t pair_pending = 0;
  const MobileBrain& boundary_brain() const { return brain_.brain(); }
#endif
  struct SensoryInput {
    std::vector<MobileBrain::Stimulus> brain;
    std::map<std::size_t, double> cord;
  };
  using Timing = std::array<double, 7>;
  std::array<double, 46> Step(double baseline = .5, double gx = 0, double gy = 0,
                              const SensoryInput& input = {}, bool* axial_mdn = nullptr,
                              Timing* timing = nullptr) {
    if (!std::isfinite(baseline) || baseline < 0 || baseline > 1 ||
        !std::isfinite(gx) || !std::isfinite(gy))
      throw std::invalid_argument("invalid linear field");
#if defined(ORACLARVA_PROFILE_MUJOCO) || defined(ORACLARVA_ALLOCATION_TEST)
#ifdef ORACLARVA_ALLOCATION_TEST
    allocations.Start();
#endif
    auto last = std::chrono::steady_clock::now();
    auto mark = [&](int index) {
      const auto now = std::chrono::steady_clock::now();
#ifdef ORACLARVA_ALLOCATION_TEST
      allocations.Mark(index);
#endif
      stage_seconds[index] += std::chrono::duration<double>(now - last).count();
      last = now;
    };
#else
    auto mark = [](int) {};
#endif
    auto sample = [&](bool left) {
      const auto x = body_.HeadSurfaceMeters(left);
      return std::clamp(baseline + gx*x[0] + gy*x[1], 0., 1.);
    };
    auto counts = brain_.Advance(sample(true), sample(false), input.brain);
#ifdef ORACLARVA_TEST_SWAP_STEERING
    std::swap(counts[0], counts[1]);
#endif
    last_mdn_ = counts[2];
    mark(0);
#ifdef ORACLARVA_TEST_TOUCH_GATE
    auto frame = cast_.Begin({counts[0], counts[1], cut_cast_pdm ? 0 : counts[4]});
#else
    auto frame = cast_.Begin({counts[0], counts[1], counts[4]});
#endif
    if (timing) {
      std::copy(counts.begin(), counts.end(), timing->begin());
      (*timing)[5] = frame.cast[0];
      (*timing)[6] = frame.cast[1];
    }
    mark(1);
    for (auto [id, current] : input.cord) frame.axial[id] += current;
#ifdef ORACLARVA_TEST_PAIR_BOUNDARY
    const auto& events = brain_.brain().counts();
    if (events.size()!=3072) throw std::runtime_error("missing boundary probes");
    axial_.ReceivePair(pair_pending);
    pair_pending = events[3068]+events[3069];
    const auto sez_input = 0;
#elif defined(ORACLARVA_TEST_TOUCH_GATE)
    const auto sez_input = cut_sez_pdm ? 0 : counts[4];
#else
    const auto sez_input = counts[4];
#endif
    const auto spikes = axial_.StepWithFeedback({counts[2], counts[3], sez_input},
        feedback_, body_.PositionsMeters(), tension_, std::move(frame.axial));
#ifdef ORACLARVA_TOUCH_SPIKES
    touch_spikes.fill(0);
    for (auto id : spikes) touch_spikes.at(id)=1;
#endif
    if (axial_mdn) *axial_mdn = std::find(spikes.begin(), spikes.end(), axial_.mdn_id()) != spikes.end();
#ifdef ORACLARVA_ALLOCATION_TEST
    for (auto id : spikes) allocations.Spike(100000+id);
#endif
    mark(2);
    muscles_.Step(spikes, frame.impulse, frame.a1_currents, frame.thoracic);
    tension_ = muscles_.tension();
    MobileCast::Waves waves{};
    const auto& thorax = muscles_.last_premotor_segments();
    std::copy(thorax.begin(), thorax.end(), waves.begin());
    std::array<double, 46> row{};
    for (int i = 0; i < 6; ++i) {
      waves[i+3] = std::find(spikes.begin(), spikes.end(), axial_.forward_ids()[i]) != spikes.end();
      row[39+i] = waves[i+3];
    }
    cast_.End(waves);
    row[45] = frame.cast[0] || frame.cast[1];
#ifdef ORACLARVA_ALLOCATION_TEST
    for (auto id : muscles_.thoracic_spikes()) allocations.Spike(200000+id);
#endif
    mark(3);
    body_.SetControls(muscles_.controls());
    body_.AdvanceMillisecond();
    const auto xyz = body_.PositionsMeters();
    std::copy(xyz.begin(), xyz.end(), row.begin());
    mark(4);
    return row;
  }

 private:
  friend class ContinuousExperience;
  friend class MobileContinuous;
  std::int64_t last_mdn_ = 0;
  bool odor_b_;
  MobileOdorLoop brain_;
  MobileCast cast_;
  MobileAxial axial_;
  MobileFeedback feedback_;
  MobileMuscles muscles_;
  MobileMujoco body_;
  MobileFeedback::Segments tension_{};
};
}  // namespace oraclarva
