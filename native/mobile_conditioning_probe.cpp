#include "mobile_brain.hpp"
#include <iostream>
#include <stdexcept>

template<class T> void Emit(const T& values) {
  std::cout.write(reinterpret_cast<const char*>(values.data()), values.size()*sizeof(values[0]));
}

int main(int argc, char** argv) {
  using namespace oraclarva;
  if (argc<2 || argc>3) return 2;
  const std::string mode = argc==3 ? argv[2] : "";
  const bool matched = mode=="--matched-first" || mode=="--matched-second" ||
                       mode=="--omit-first" || mode=="--omit-second";
  if (argc==3 && !matched && mode!="--inspect") return 2;
  try {
    const std::string dir = argv[1];
    MobileBrain brain(dir+"/brain.olb");
    auto input = ReadConditioning(dir+"/training.cfg", brain.counts().size());
    if (mode=="--inspect") {
      brain.Attach(input.config);
      Emit(brain.plasticity().weights());
      return std::cout ? 0 : 1;
    }
    if (matched) Emit(brain.ConditionMatched(input, mode.find("second")!=std::string::npos,
                                              mode.find("--omit")==0));
    else Emit(brain.ConditionBrain(input.config, input.reward_a ? input.odor_a : input.odor_b,
                              input.reward_a ? input.odor_b : input.odor_a, input.sugar,
                              input.punish, input.condition, input.seed));
    for (auto& odor : {input.odor_a, Neurons{}, input.odor_b, Neurons{}}) {
      auto sorted = odor;
      std::sort(sorted.begin(),sorted.end());
      std::vector<MobileBrain::Stimulus> rates;
      for (auto i : sorted) rates.push_back({i,150.});
      brain.Advance(1000,rates);
      Emit(brain.counts()); Emit(brain.voltage()); Emit(brain.conductance());
      Emit(brain.refractory()); Emit(brain.ring()); Emit(brain.background_next());
    }
    return std::cout ? 0 : 1;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
