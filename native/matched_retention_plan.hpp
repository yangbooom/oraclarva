#pragma once

#include "matched_training_plan.hpp"
#include <utility>

namespace oraclarva {

// Schedule only. Restore the named KC->MBON copy once before each stage,
// reset fast state and traces with first_seed+i before each cycle, and save
// a new copy after the final cycle. Plasticity remains enabled throughout.
struct RetentionStage {
  std::string restore, save;
  std::uint32_t first_seed, cycles;
  std::vector<TrainingPhase> phases;  // ordered 0.1 ms ticks, including zero-rate draws
};

// Starts at the archived matched reward weights, not a fresh conditioning run.
inline std::vector<RetentionStage> MatchedRetentionPlan(
    const ConditioningInput& input, const std::string& order) {
  if (input.seed > 5 || input.condition != Condition::Paired ||
      (order != "AB" && order != "BA"))
    throw std::invalid_argument("expected matched reward seed 0..5 and order AB or BA");

  auto exposure = [&](const std::string& sequence, bool reward) {
    const bool ab = sequence == "AB";
    return MatchedTrainingPlan(ab ? input.odor_a : input.odor_b,
                               ab ? input.odor_b : input.odor_a, input.sugar,
                               input.reward_a != ab, !reward);
  };
  const auto base = 100u * input.seed;
  // Only the initial 20 s retention interval has no external draw slots.
  std::vector<RetentionStage> plan{{"trained", "retained", base+30, 1, {{200000,{}}}}};
  for (const std::string arm : {"AB", "BA", "rest"}) {
    auto phases = exposure(arm == "rest" ? order : arm, false);
    if (arm == "rest")
      for (auto& phase : phases)
        for (auto& item : phase.inputs) item.rate_hz = 0.;
    plan.push_back({"retained", arm, base+31, 3, std::move(phases)});
    // Both siblings use the original order, matched seeds and the SAME parent.
    plan.push_back({arm, arm+"_retrained", base+34, 3, exposure(order, true)});
    plan.push_back({arm, arm+"_no_sugar", base+34, 3, exposure(order, false)});
  }
  return plan;
}

}  // namespace oraclarva
