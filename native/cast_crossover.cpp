// Uniform sensory field permits one brain to drive six independent cast noise streams.
#include "mobile_brain.hpp"
#include "mobile_cast.hpp"
#include <iostream>
#include <memory>

int main(int argc, char** argv) {
  if (argc != 7) return 2;
  for (int b = 1; b <= 6; ++b) {
    const std::string dir(argv[b]);
    oraclarva::MobileOdorLoop brain(dir + "/brain.olb", dir + "/brain.orn");
    std::vector<std::unique_ptr<oraclarva::MobileCast>> casts;
    for (int k = 1; k <= 6; ++k)
      casts.emplace_back(std::make_unique<oraclarva::MobileCast>(std::string(argv[k]) + "/cast"));
    for (int t = 0; t < 120000; ++t) {
      const auto n = brain.Advance(.5, .5);
      if (n[4]) std::cout << b-1 << " -1 " << t << " " << n[4] << '\n';
      for (int k = 0; k < 6; ++k) {
        const auto frame = casts[k]->Begin({n[0], n[1], n[4]});
        if (frame.cast[0] || frame.cast[1])
          std::cout << b-1 << " " << k << " " << t << " 1\n";
        casts[k]->End({});
      }
    }
  }
}
