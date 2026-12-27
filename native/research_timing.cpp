#include "research_loop.hpp"
#include <iostream>

int main(int argc, char** argv) {
  if (argc != 3) return 2;
  oraclarva::ResearchLoop loop(argv[1]);
  const double gradient = std::stod(argv[2]);
  for (int t = 0; t < 20000; ++t) {
    oraclarva::ResearchLoop::Timing timing{};
    const auto row = loop.Step(.5, 0., gradient, {}, nullptr, &timing);
    std::cout.write(reinterpret_cast<const char*>(row.data()), row.size()*sizeof(double));
    std::cout.write(reinterpret_cast<const char*>(timing.data()), timing.size()*sizeof(double));
  }
  return std::cout ? 0 : 1;
}
