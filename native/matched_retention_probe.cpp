// Host-only continuation from archived paired training. No body, JNI or indexed RNG.
#if !defined(ORACLARVA_RETENTION_HOST) || defined(__ANDROID__) || defined(ORACLARVA_PROBE_COUNTER) || defined(ORACLARVA_PROBE_THIN) || defined(ORACLARVA_PROBE_SEPARATE_STIMULUS)
#error Requires a dedicated sequential host build
#endif
#include "matched_retention.hpp"
#include <iostream>

int main(int argc, char** argv) try {
  if (argc != 5) return 2;
  const std::string dir(argv[1]), mode(argv[4]);
  if (mode != "--inspect" && mode != "--evolve") return 2;
  oraclarva::MobileBrain brain(dir+"/brain.olb"), trained(argv[2]);
  const auto input = oraclarva::ReadConditioning(dir+"/training.cfg", brain.counts().size());
  auto states = oraclarva::MatchedRetention::Run(brain, trained, input, argv[3], mode == "--evolve");
  for (const auto& [name, matrix] : states) {
    std::cout << name << '\n';
    std::cout.write(reinterpret_cast<const char*>(matrix.data()), matrix.size()*sizeof(double));
  }
  return std::cout ? 0 : 1;
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
