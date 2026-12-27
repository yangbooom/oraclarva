#include "mobile_touch.hpp"
#include <iostream>

// Preserve all stimulus draws in the ordinary (shared RNG) brain path.
int main(int argc, char** argv) {
  if (argc != 2 && argc != 3) return 2;
  const std::string mode = argc == 3 ? argv[2] : "early";
  if (mode != "early" && mode != "late" && mode != "late-cord") return 2;
  const int delay = mode == "early" ? 0 : 2500;
  oraclarva::ResearchLoop loop(argv[1]);
  const oraclarva::MobileTouch touch(std::cin);
  for (int i = 0; i < 40000; ++i) {
    auto input = touch.At(i<delay ? 0 : i-delay);
    if (mode=="late-cord") input.brain.clear();
    for (auto& stimulus : input.brain) stimulus.rate_hz = 0.;
    const auto row = loop.Step(0., 0., 0., input);
    std::cout.write(reinterpret_cast<const char*>(row.data()), sizeof(double)*row.size());
  }
  return std::cout.good() ? 0 : 1;
}
