#pragma once
#include "mobile_brain.hpp"
#include <algorithm>
#include <stdexcept>

namespace oraclarva {
// Host and optional Android research Debug schedule for track_d_controls.train_memory(match_draws=True).
// These phases are in AdvanceOrdered order. Never globally sort the combined
// stimuli or drop the zero-rate slots. Only explicit matched requests select this plan.
inline std::vector<TrainingPhase> MatchedTrainingPlan(
    Neurons first, Neurons last, Neurons sugar, bool second, bool omit) {
  auto ordered = [](Neurons& group) {
    std::sort(group.begin(), group.end());
    if (group.empty() || std::adjacent_find(group.begin(), group.end()) != group.end())
      throw std::invalid_argument("expected unique matched stimulus IDs");
  };
  ordered(first);
  ordered(last);
  ordered(sugar);
  TrainingPhase early{20000, {}}, late{20000, {}};
  for (auto id : first) early.inputs.push_back({id, 150.});
  // The Python extras are first sugar, second sugar, then the last odor.
  for (auto id : sugar) {
    early.inputs.push_back({id, !omit && !second ? 150. : 0.});
    late.inputs.push_back({id, !omit && second ? 150. : 0.});
  }
  for (auto id : last) late.inputs.push_back({id, 150.});
  return {early, {50000, {}}, late, {10000, {}}};
}
}  // namespace oraclarva
