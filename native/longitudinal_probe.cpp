// Host diagnostic. Change only the direction of a stationary linear field.
#include "research_loop.hpp"
#include <iostream>

int main(int argc, char** argv) {
  if (argc != 3) return 2;
  const double gx = std::stod(argv[2]);
  if (std::abs(gx) != 5000.) return 2;
  oraclarva::ResearchLoop loop(argv[1]);
  for (int t = 0; t < 20000; ++t) {
    oraclarva::ResearchLoop::Timing timing{};
    const auto row = loop.Step(.5, gx, 0., {}, nullptr, &timing);
    std::cout.write(reinterpret_cast<const char*>(row.data()), sizeof(row));
    std::cout.write(reinterpret_cast<const char*>(timing.data()), sizeof(timing));
  }
  return std::cout.good() ? 0 : 3;
}
