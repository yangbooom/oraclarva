#pragma once
#if (!defined(ORACLARVA_RETENTION_HOST) && !defined(ORACLARVA_MATCHED_DEBUG)) || \
    (defined(__ANDROID__) && !defined(ORACLARVA_MATCHED_DEBUG)) || \
    defined(ORACLARVA_PROBE_COUNTER) || defined(ORACLARVA_PROBE_THIN) || defined(ORACLARVA_PROBE_SEPARATE_STIMULUS)
#error Requires sequential retention host or matched research Debug
#endif
#include "matched_retention_plan.hpp"
#include <cmath>
#include <map>

namespace oraclarva {
class MatchedRetention {
 public:
  using States = std::map<std::string, std::vector<double>>;

  static States Run(MobileBrain& brain, MobileBrain& trained,
                    const ConditioningInput& input, const std::string& order, bool evolve) {
    if (brain.seed_ != input.seed || trained.seed_ != input.seed || brain.bg_ != trained.bg_ ||
        brain.bg_weight_ != trained.bg_weight_ || brain.decay_ != trained.decay_)
      throw std::invalid_argument("inconsistent matched graph settings");
    trained.Attach(input.config);
    return FromWeights(brain, trained.plasticity().weights(), input, order, evolve);
  }

#ifdef ORACLARVA_MATCHED_DEBUG
  // ConditionMatched bakes its graph. Keep the original projection for all branches.
  static States TrainAndRun(MobileBrain& original, const ConditioningInput& input,
                            const std::string& order) {
    if (input.seed > 5 || (order != "AB" && order != "BA"))
      throw std::invalid_argument("invalid matched retention request");
    std::vector<double> weights;
    {
      auto training = original;
      weights = training.ConditionMatched(input, input.reward_a != (order == "AB"), false);
    }
    return FromWeights(original, weights, input, order, true);
  }
#endif

  static States FromWeights(MobileBrain& brain, const std::vector<double>& weights,
                            const ConditioningInput& input, const std::string& order, bool evolve) {
    const auto plan = MatchedRetentionPlan(input, order);
    if (brain.seed_ != input.seed) throw std::invalid_argument("wrong retention seed");
    for (const auto* group : {&input.odor_a, &input.odor_b, &input.sugar})
      for (auto id : *group)
        if (id >= brain.counts().size()) throw std::invalid_argument("bad retention stimulus");
    brain.Attach(input.config);
    // A baked graph can lose fully depressed edges. Always evolve on the original
    // projection so a zero weight never changes its topology.
    auto& p = brain.plasticity();
    States states{{"naive", p.weights()}, {"trained", weights}};
    Check(states.at("naive"), states.at("trained"));
    if (!evolve) {
      p.km_ = weights;
      return states;
    }

    p.learn = true;
    for (const auto& stage : plan) {
      p.km_ = states.at(stage.restore);
      for (std::uint32_t cycle = 0; cycle < stage.cycles; ++cycle) {
        brain.ResetTrial(stage.first_seed + cycle);
        for (const auto& phase : stage.phases)
          brain.AdvanceOrdered(phase.ticks, phase.inputs);
      }
      Check(states.at(stage.restore), p.weights());
      if (!states.emplace(stage.save, p.weights()).second)
        throw std::logic_error("duplicate stage name");
    }
    return states;
  }

 private:
  static void Check(const std::vector<double>& parent, const std::vector<double>& child) {
    if (parent.size() != child.size()) throw std::invalid_argument("invalid matrix size");
    for (std::size_t i = 0; i < parent.size(); ++i)
      if (!std::isfinite(child[i]) || child[i] < 0 || child[i] > parent[i])
        throw std::runtime_error("expected finite depression-only weights");
  }
};
}  // namespace oraclarva
