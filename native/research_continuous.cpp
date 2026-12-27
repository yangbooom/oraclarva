// Host-only counterpart of continuous_experience.trial. Never reset or bake at 18 s.
#include "research_loop.hpp"
#include <iostream>
#include <stdexcept>

namespace oraclarva {
class ContinuousExperience {
  template<class T> static void Emit(const T& x) {
    std::cout.write(reinterpret_cast<const char*>(x.data()),x.size()*sizeof(x[0]));
  }

  static ResearchLoop::SensoryInput Drive(const Neurons& odor, const Neurons& sugar, bool reward) {
    ResearchLoop::SensoryInput out;
    Neurons ids = odor;
    if (reward) ids.insert(ids.end(),sugar.begin(),sugar.end());
    std::sort(ids.begin(),ids.end());
    ids.erase(std::unique(ids.begin(),ids.end()),ids.end());
    for (auto id : ids) out.brain.push_back({id,150.});
    return out;
  }

 public:
  static void Run(const std::string& dir, int sign, bool restore) {
    ResearchLoop loop(dir);
    auto& odor = loop.brain_;
    auto& brain = odor.brain_;
    auto spec = ReadConditioning(dir+"/training.cfg",brain.counts().size());
    if (spec.seed!=brain.seed_ ||
        (spec.condition!=Condition::Paired && spec.condition!=Condition::LearningOff))
      throw std::invalid_argument("wrong continuous conditioning case");
    auto ids = odor.groups_[0];
    ids.insert(ids.end(),odor.groups_[1].begin(),odor.groups_[1].end());
    std::sort(ids.begin(),ids.end());
    std::sort(spec.odor_a.begin(),spec.odor_a.end());
    if (ids!=spec.odor_a || odor.groups_[0].size()!=3 || odor.groups_[1].size()!=3)
      throw std::invalid_argument("expected odor A probe");
    brain.Attach(spec.config);
    auto& plastic = brain.plasticity();
    plastic.learn = spec.condition==Condition::Paired;
    const auto initial = plastic.weights();
    Emit(initial);
    const auto a = Drive(spec.odor_a,spec.sugar,spec.reward_a);
    const auto b = Drive(spec.odor_b,spec.sugar,!spec.reward_a);
    const ResearchLoop::SensoryInput quiet{};
    std::vector<std::int64_t> counts(brain.counts().size());
    for (int ms=0; ms<18000; ++ms) {
      const int t = ms%6000;
      const auto& input = t<2000 ? a : (t>=3000 && t<5000 ? b : quiet);
      loop.Step(.5,0.,0.,input);
      for (std::size_t i=0; i<counts.size(); ++i) counts[i]+=brain.counts()[i];
    }
    if (brain.tick_!=180000) throw std::runtime_error("wrong training clock");
    plastic.learn = false;
    const auto frozen = plastic.weights();
    if (restore) {
      if (spec.condition != Condition::Paired) throw std::invalid_argument("restore requires learning");
      // Host control only. Keep the full delay buffer and sensorimotor state.
      plastic.km_ = initial;
    }
    const auto pose = loop.body().PositionsMeters();
    std::int64_t pdm = 0;
    for (int ms=18000; ms<38000; ++ms) {
      loop.Step(.5,0.,5000.*sign);
      pdm+=odor.pending_[4];  // Python pdm_per_ms counts emission, not delayed delivery.
    }
    if (brain.tick_!=380000 || (restore ? initial : frozen)!=plastic.weights())
      throw std::runtime_error("clock or frozen weights drifted");
    Emit(frozen);
    Emit(plastic.weights());
    Emit(counts);
    Emit(pose);
    Emit(loop.body().PositionsMeters());
    Emit(std::array<std::int64_t,2>{pdm,brain.tick_});
  }
};
}  // namespace oraclarva

int main(int argc, char** argv) {
  if ((argc!=3 && !(argc==4 && std::string(argv[3])=="--restore")) || (std::string(argv[2])!="1" && std::string(argv[2])!="-1")) return 2;
  try {
    oraclarva::ContinuousExperience::Run(argv[1],std::stoi(argv[2]),argc==4);
    return std::cout.good() ? 0 : 1;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
