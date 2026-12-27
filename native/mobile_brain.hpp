#pragma once
#if defined(ORACLARVA_MATCHED_DEBUG) && (defined(NDEBUG) || !defined(ORACLARVA_MUJOCO_PROBE) || defined(ORACLARVA_PROBE_COUNTER) || defined(ORACLARVA_PROBE_THIN) || defined(ORACLARVA_PROBE_SEPARATE_STIMULUS))
#error Matched training requires sequential research Debug
#endif

#include "mobile_plasticity.hpp"
#ifdef ORACLARVA_PROBE_ACCEL
#include "m4_probe_accel.hpp"
#endif
#include <optional>
#include <array>
#include <cstdint>
#include <random>
#include <string>
#include <vector>

namespace oraclarva {

struct TrainingPhase;

// By default, nonplastic BrainStepper defaults (0.1 ms). All state belongs to the instance.
class MobileBrain {
 public:
  struct Stimulus {
    std::uint32_t neuron;
    double rate_hz;
  };
  explicit MobileBrain(const std::string& path);
#ifdef ORACLARVA_PROBE_ACCEL
  explicit MobileBrain(const M4BrainSpec& spec);
#endif
  void Advance(std::uint32_t ticks, const std::vector<Stimulus>& stimuli);
  void Attach(const PlasticityConfig& config);
  MobilePlasticity& plasticity() { return plastic_.value(); }
  // Three fresh trials, then bake into the original sparse graph and reset for probing.
  std::vector<double> ConditionBrain(const PlasticityConfig&, const Neurons& rewarded, const Neurons& other,
                      const Neurons& sugar, const Neurons& punish, Condition condition,
                      std::uint32_t seed);
#if !defined(__ANDROID__) || defined(ORACLARVA_MATCHED_DEBUG)
  std::vector<double> ConditionMatched(const ConditioningInput&, bool second, bool omit);
#endif
  const auto& counts() const { return counts_; }
#ifdef ORACLARVA_F1_OBSERVER
  std::array<std::array<double,5>,2> f1_log{};
#endif
  const auto& voltage() const { return v_; }
  const auto& conductance() const { return g_; }
  const auto& refractory() const { return refractory_; }
  const auto& ring() const { return ring_; }
  const auto& background_next() const { return next_; }

 private:
  friend class MobileOdorLoop;
#ifdef ORACLARVA_PULSE_CLOCK
#if defined(__ANDROID__) || !defined(ORACLARVA_PROBE_COUNTER)
#error "pulse timing is a host-only indexed control"
#endif
  std::int64_t pulse_offset_=0;
  std::optional<std::uint32_t> pulse_seed_;
  std::vector<std::uint32_t> pulse_events_;
#endif
#if defined(ORACLARVA_RETENTION_HOST) || defined(ORACLARVA_MATCHED_DEBUG)
  friend class MatchedRetention;
#endif
  friend class ContinuousExperience;
  friend class MobileContinuous;
  std::optional<MobilePlasticity> plastic_;
  void InitState(std::uint32_t n, std::uint32_t edges, std::uint32_t seed);
  void AdvanceOrdered(std::uint32_t ticks, const std::vector<Stimulus>& stimuli);
  std::vector<double> TrainPhases(const PlasticityConfig&, const std::vector<TrainingPhase>&,
                                  Condition, std::uint32_t seed);
  void ResetTrial(std::uint32_t seed);
  std::uint32_t seed_;
  double Uniform();
  std::int64_t Gap(double probability);

#ifdef ORACLARVA_PROBE_THIN
  std::vector<double> retention_;
#endif
  std::mt19937 rng_;
#ifdef ORACLARVA_F1_BACKGROUND
  std::mt19937 extension_rng_;
  std::int64_t CellGap(std::size_t i);
#endif
#ifdef ORACLARVA_PROBE_SEPARATE_STIMULUS
  std::mt19937 stimulus_rng_;
#endif
  std::int64_t tick_ = 0;
  double bg_weight_, decay_;
  std::vector<std::uint32_t> offsets_, fired_;
  std::vector<std::uint16_t> targets_;
  std::vector<double> weights_, bg_, v_, g_, ring_;
#ifdef ORACLARVA_TEST_BRAIN_OPT
  std::vector<double> log_q_;
  std::vector<std::uint8_t> refractory_;
#else
  std::vector<std::int32_t> refractory_;
#endif
  std::vector<std::int64_t> next_, counts_;
};

struct TrainingPhase {
  std::uint32_t ticks;
  std::vector<MobileBrain::Stimulus> inputs;
};
std::vector<TrainingPhase> ConditioningPlan(Neurons rewarded, Neurons other, Neurons sugar,
                                            Neurons punish, Condition condition);

// One 1 ms sensory/body-clock interval. No direct movement commands.
class MobileOdorLoop {
 public:
  MobileOdorLoop(const std::string& graph, const std::string& channels);
  using Counts = std::array<std::int64_t, 5>;  // left, right, MDN, forward, PDM
#ifdef ORACLARVA_PROBE_ACCEL
  explicit MobileOdorLoop(const M4BrainSpec& spec);
  const Counts& pending_counts() const { return pending_; }
#endif
  Counts Advance(double left, double right, const std::vector<MobileBrain::Stimulus>& extra = {});
  void ConditionBeforeProbe(const std::string& config, bool odor_b = false);
#ifdef ORACLARVA_PULSE_CLOCK
  void SetPulseSeed(std::uint32_t seed) {
    brain_.pulse_seed_=seed;
    brain_.pulse_events_.clear();
  }
  void SetPulseClock(int delta_ms) {
    brain_.pulse_offset_=10LL*delta_ms;
    brain_.pulse_events_.clear();
  }
  const auto& pulse_events() const { return brain_.pulse_events_; }
#endif
  std::int64_t emitted_mdn() const { return pending_[2]; }
  const MobileBrain& brain() const { return brain_; }
  const auto& sensory() const { return sensory_; }
#ifdef ORACLARVA_FACTOR_PROBE
  int factor_mask=0;
#endif
#ifdef ORACLARVA_ONSET_PROBE
  int onset_arm=0;
  const auto& current_counts() const { return pending_; }
#endif
#ifdef ORACLARVA_TEST_FORWARD_LAYOUT
  const auto& forward_group_for_test() const { return groups_[5]; }
#endif

 private:
  friend class ContinuousExperience;
  friend class MobileContinuous;
  struct Pcg {
    unsigned __int128 state, increment;
    std::uint64_t Draw();
    double Uniform();
  };
  double Exponential(Pcg& rng);
  void Transduce(std::size_t side, double intensity);
  void InitChannels();
  MobileBrain brain_;
  std::array<std::vector<std::uint32_t>, 7> groups_;
  std::array<Pcg, 2> rng_;
  std::array<std::uint64_t, 256> cutoff_;
  std::array<double, 256> width_, density_;
  double tail_, gain_, beta_, tau_, inhibition_;
  std::array<std::array<double, 3>, 2> sensory_{};  // adapted, drive, background factor
  std::vector<double> baseline_;
  std::vector<MobileBrain::Stimulus> rates_;
  Counts pending_{};
  bool trained_ = false;
};

}  // namespace oraclarva
