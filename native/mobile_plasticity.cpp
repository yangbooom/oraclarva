#include "mobile_brain.hpp"
#if !defined(__ANDROID__) || defined(ORACLARVA_MATCHED_DEBUG)
#include "matched_training_plan.hpp"
#endif
#include <cmath>
#include <limits>
#include <fstream>
#include <stdexcept>

namespace oraclarva {
void MobileBrain::Attach(const PlasticityConfig& config) {
  if (plastic_ || tick_) throw std::logic_error("attach to a fresh brain");
  MobilePlasticity p;
  const auto n = v_.size(), width = config.mbon.size();
  auto lookup = [n](const Neurons& neurons) {
    if (neurons.empty()) throw std::invalid_argument("empty plastic population");
    std::vector<int> index(n,-1);
    for (std::size_t i=0; i<neurons.size(); ++i) {
      if (neurons[i]>=n || index[neurons[i]]!=-1) throw std::invalid_argument("bad plastic index");
      index[neurons[i]] = static_cast<int>(i);
    }
    return index;
  };
  p.ik_ = lookup(config.kc);
  p.id_ = lookup(config.dan);
  p.im_ = lookup(config.mbon);
  auto valid = [](double x) { return x>=0 && std::isfinite(x); };
  if (!valid(config.eta) || !valid(config.threshold) ||
      config.modulation.size()!=config.dan.size()*width ||
      !std::all_of(config.modulation.begin(), config.modulation.end(), valid))
    throw std::invalid_argument("invalid depression parameters");
  p.cfg_ = config;
  p.kc_.resize(config.kc.size());
  p.dan_.resize(config.dan.size());
  p.da_.resize(width);
  p.km_.resize(config.kc.size()*width);
  p.kc_decay_ = std::exp(-.1/500.);
  p.dan_decay_ = std::exp(-.1/300.);
  std::vector<bool> seen(p.km_.size());
  for (auto i : config.kc)
    for (auto j=offsets_[i]; j<offsets_[i+1]; ++j) {
      const int m = p.im_[targets_[j]];
      if (m < 0) continue;
      const auto index = p.ik_[i]*width+m;
      if (seen[index] || !valid(weights_[j])) throw std::invalid_argument("invalid KC-MBON edge");
      seen[index] = true;
      p.km_[index] = weights_[j];
    }
  plastic_ = std::move(p);
  // Retain CSR positions for baking. Only the dense matrix now delivers these edges.
  for (auto i : config.kc)
    for (auto j=offsets_[i]; j<offsets_[i+1]; ++j)
      if (plastic_->im_[targets_[j]]>=0) weights_[j] = 0.;
}

std::vector<TrainingPhase> ConditioningPlan(Neurons rewarded, Neurons other, Neurons sugar,
                                            Neurons punish, Condition condition) {
  auto drive = [](Neurons ids) {
    std::sort(ids.begin(), ids.end());
    ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
    std::vector<MobileBrain::Stimulus> stimuli;
    for (auto neuron : ids) stimuli.push_back({neuron,150.});
    return stimuli;
  };
  auto x = drive(rewarded), y = drive(other);
  auto reinforcer = drive(condition == Condition::FictivePunishment ? punish : sugar);
  if (condition == Condition::Unpaired)
    return {{20000,x},{15000,{}},{20000,reinforcer},{15000,{}},{20000,y},{10000,{}}};
  // NumPy concatenates sorted inputs by stimulus group, never globally.
  x.insert(x.end(), reinforcer.begin(), reinforcer.end());
  return {{20000,x},{10000,{}},{20000,y},{10000,{}}};
}

void MobileBrain::ResetTrial(std::uint32_t seed) {
  rng_.seed(seed);
  tick_ = 0;
  std::fill(v_.begin(), v_.end(), -52.);
  std::fill(g_.begin(), g_.end(), 0.);
  std::fill(ring_.begin(), ring_.end(), 0.);
  std::fill(refractory_.begin(), refractory_.end(), 0);
  std::fill(counts_.begin(), counts_.end(), 0);
  for (std::size_t i=0; i<bg_.size(); ++i)
    next_[i] = bg_[i]>0 ? Gap(bg_[i])-1 : std::numeric_limits<std::int64_t>::max();
  if (plastic_) {
    std::fill(plastic_->kc_.begin(), plastic_->kc_.end(), 0.);
    std::fill(plastic_->dan_.begin(), plastic_->dan_.end(), 0.);
  }
}

std::vector<double> MobileBrain::ConditionBrain(const PlasticityConfig& config, const Neurons& rewarded,
                                 const Neurons& other, const Neurons& sugar, const Neurons& punish,
                                 Condition condition, std::uint32_t seed) {
  return TrainPhases(config, ConditioningPlan(rewarded,other,sugar,punish,condition), condition, seed);
}

#if !defined(__ANDROID__) || defined(ORACLARVA_MATCHED_DEBUG)
std::vector<double> MobileBrain::ConditionMatched(const ConditioningInput& input, bool second, bool omit) {
#if defined(ORACLARVA_PROBE_COUNTER) || defined(ORACLARVA_PROBE_SEPARATE_STIMULUS) || defined(ORACLARVA_PROBE_THIN)
  throw std::invalid_argument("matched training requires sequential draws");
#endif
  if (input.condition!=Condition::Paired || input.seed!=seed_)
    throw std::invalid_argument("matched training requires paired inputs and matching seed");
  const bool a_first = input.reward_a != second;
  const auto phases = MatchedTrainingPlan(a_first ? input.odor_a : input.odor_b,
                                          a_first ? input.odor_b : input.odor_a,
                                          input.sugar, second, omit);
  return TrainPhases(input.config, phases, input.condition, input.seed);
}
#endif

std::vector<double> MobileBrain::TrainPhases(const PlasticityConfig& config,
    const std::vector<TrainingPhase>& phases, Condition condition, std::uint32_t seed) {
  for (const auto& phase : phases)
    for (auto input : phase.inputs)
      if (input.neuron >= v_.size()) throw std::invalid_argument("bad training stimulus");
  Attach(config);
  auto& p = *plastic_;
  p.learn = condition != Condition::LearningOff;
  for (unsigned cycle=0; cycle<3; ++cycle) {
    ResetTrial(seed*100+cycle);
    for (const auto& phase : phases) AdvanceOrdered(phase.ticks,phase.inputs);
  }
  for (auto i : config.kc)
    for (auto j=offsets_[i]; j<offsets_[i+1]; ++j) {
      const int m = p.im_[targets_[j]];
      if (m>=0) weights_[j] = p.km_[p.ik_[i]*config.mbon.size()+m];
    }
  auto trained = std::move(p.km_);
  plastic_.reset();
  ResetTrial(seed);
  return trained;
}
}  // namespace oraclarva

namespace oraclarva {
ConditioningInput ReadConditioning(const std::string& path, std::size_t neurons) {
  std::ifstream in(path);
  std::string magic, group, condition;
  std::size_t n;
  ConditioningInput data{};
  auto& cfg = data.config;
  if (!(in >> magic >> n >> data.seed >> group >> condition >> cfg.eta >> cfg.threshold) ||
      magic!="OLTRAIN1" || n!=neurons || !n || n>65536 || data.seed>5 ||
      (group!="A+" && group!="B+") ||
      !std::isfinite(cfg.eta) || cfg.eta < 0. ||
      !std::isfinite(cfg.threshold) || cfg.threshold < 0.)
    throw std::runtime_error("invalid conditioning header");
  data.reward_a = group=="A+";
  if (condition=="paired") data.condition=Condition::Paired;
  else if (condition=="learning_off") data.condition=Condition::LearningOff;
  else if (condition=="fictive_punishment") data.condition=Condition::FictivePunishment;
  else if (condition=="unpaired") data.condition=Condition::Unpaired;
  else throw std::runtime_error("unknown conditioning protocol");
  for (auto* group_ids : {&cfg.kc,&cfg.mbon,&cfg.dan,&data.odor_a,&data.odor_b,&data.sugar,&data.punish}) {
    std::size_t length;
    if (!(in >> length) || !length || length>n) throw std::runtime_error("invalid group length");
    group_ids->resize(length);
    std::vector<bool> seen(n);
    for (auto& id : *group_ids) {
      if (!(in >> id) || id>=n || seen[id]) throw std::runtime_error("invalid group index");
      seen[id] = true;
    }
  }
  if (cfg.mbon.size()*std::max(cfg.kc.size(),cfg.dan.size()) > 16000000)
    throw std::runtime_error("oversized training matrix");
  cfg.modulation.resize(cfg.dan.size()*cfg.mbon.size());
  for (auto& value : cfg.modulation)
    if (!(in >> value) || !(value>=0 && value<=1)) throw std::runtime_error("bad DAN modulation");
  if (in >> magic) throw std::runtime_error("trailing training data");
  return data;
}
}  // namespace oraclarva

namespace oraclarva {
void MobileOdorLoop::ConditionBeforeProbe(const std::string& path, bool odor_b) {
  if (trained_ || brain_.tick_ != 0)
    throw std::logic_error("conditioning requires a fresh probe");
  const auto input = ReadConditioning(path, brain_.counts().size());
  if (input.seed != brain_.seed_) throw std::invalid_argument("training seed mismatch");
  auto ids = groups_[0];
  ids.insert(ids.end(), groups_[1].begin(), groups_[1].end());
  auto odor = odor_b ? input.odor_b : input.odor_a;
  std::sort(ids.begin(), ids.end());
  std::sort(odor.begin(), odor.end());
  if (groups_[0].size()!=3 || groups_[1].size()!=3 || ids != odor)
    throw std::invalid_argument("probe does not match requested bilateral odor");
  brain_.ConditionBrain(input.config, input.reward_a ? input.odor_a : input.odor_b,
                        input.reward_a ? input.odor_b : input.odor_a,
                        input.sugar, input.punish, input.condition, input.seed);
  trained_ = true;
}
}  // namespace oraclarva
