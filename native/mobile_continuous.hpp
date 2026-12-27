#pragma once
#include "research_loop.hpp"
#include <algorithm>
#include <stdexcept>

namespace oraclarva {

// One unbroken sensorimotor trajectory. The viewer only selects the field sign.
class MobileContinuous {
 public:
  MobileContinuous(ResearchLoop& loop, const std::string& path, int sign)
      : loop_(loop), brain_(loop.brain_.brain_), sign_(sign) {
    const auto spec = ReadConditioning(path,brain_.counts().size());
    if ((sign!=1 && sign!=-1) || brain_.tick_ || spec.seed!=0 || brain_.seed_!=spec.seed ||
        (spec.condition!=Condition::Paired && spec.condition!=Condition::LearningOff))
      throw std::invalid_argument("invalid live conditioning trial");
    const auto& groups=loop.brain_.groups_;
    auto ids=groups[0];
    ids.insert(ids.end(),groups[1].begin(),groups[1].end());
    if (groups[0].size()!=3 || groups[1].size()!=3 ||
        !std::is_permutation(ids.begin(),ids.end(),spec.odor_a.begin(),spec.odor_a.end()))
      throw std::invalid_argument("expected bilateral odor A");
    brain_.Attach(spec.config);
    auto& p=brain_.plasticity();
    p.learn=spec.condition==Condition::Paired;
    initial_=p.weights();
    for (int i=0; i<2; ++i) {
      auto neurons=i ? spec.odor_b : spec.odor_a;
      if (spec.reward_a==(i==0)) neurons.insert(neurons.end(),spec.sugar.begin(),spec.sugar.end());
      std::sort(neurons.begin(),neurons.end());
      neurons.erase(std::unique(neurons.begin(),neurons.end()),neurons.end());
      for (auto id : neurons) drives_[i].brain.push_back({id,150.});
    }
#if !defined(__ANDROID__) || defined(ORACLARVA_DEVICE_IMPLICIT_DEBUG)
    counts_.resize(brain_.counts().size());
#endif
  }

  std::array<double,46> Step(int ms, std::array<double,69>& state) {
    if (ms<0 || ms>=38000 || brain_.tick_!=10*ms) throw std::runtime_error("continuous clock mismatch");
    const int t=ms%6000;
    const int phase=ms>=18000 ? 2 : (t<2000 ? 0 : (t>=3000 && t<5000 ? 1 : 2));
    const auto& input=drives_[phase];
    auto row=loop_.Step(.5,0.,ms<18000 ? 0. : sign_*5000.,input);
    state[20]=phase;
    state[21]=input.brain.size();
    state[22]=loop_.brain_.pending_[4];
    if (ms>=18000) state[23]+=state[22];
#if !defined(__ANDROID__) || defined(ORACLARVA_DEVICE_IMPLICIT_DEBUG)
    if (ms<18000)
      for (std::size_t i=0; i<counts_.size(); ++i) counts_[i]+=brain_.counts()[i];
#endif
    if (ms==17999) {
      auto& p=brain_.plasticity();
      p.learn=false;
      frozen_=p.weights();
      pose_=loop_.body().PositionsMeters();
      for (int i=0; i<13; ++i) state[25]+=pose_[3*i+1]*1e6/13.;
      for (std::size_t i=0; i<frozen_.size(); ++i) {
        if (frozen_[i]>initial_[i] || frozen_[i]<0.) throw std::runtime_error("invalid trained weight");
        state[24]+=frozen_[i]!=initial_[i];
      }
    }
    if (ms==37999 && (brain_.tick_!=380000 || frozen_!=brain_.plasticity().weights()))
      throw std::runtime_error("probe state changed");
    return row;
  }

#if !defined(__ANDROID__) || defined(ORACLARVA_DEVICE_IMPLICIT_DEBUG)
  std::vector<char> Snapshot(std::int64_t pdm) const {
    if (brain_.tick_!=380000) throw std::runtime_error("incomplete continuous probe");
    std::vector<char> bytes;
    auto emit=[&](const auto& data) {
      const auto* ptr=reinterpret_cast<const char*>(data.data());
      bytes.insert(bytes.end(),ptr,ptr+data.size()*sizeof(data[0]));
    };
    emit(initial_); emit(frozen_); emit(brain_.plasticity().weights()); emit(counts_);
    emit(pose_); emit(loop_.body().PositionsMeters());
    emit(std::array<std::int64_t,2>{pdm,brain_.tick_});
    return bytes;
  }
#endif

 private:
  ResearchLoop& loop_;
  MobileBrain& brain_;
  int sign_;
  std::array<ResearchLoop::SensoryInput,3> drives_;
  std::vector<double> initial_,frozen_;
  std::array<double,39> pose_{};
#if !defined(__ANDROID__) || defined(ORACLARVA_DEVICE_IMPLICIT_DEBUG)
  std::vector<std::int64_t> counts_;
#endif
};
}  // namespace oraclarva
