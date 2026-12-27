// Host-only crossed projection control with continuous odor feedback.
#define ORACLARVA_TEST_SWAP_STEERING
#include "research_loop.hpp"
#include <iostream>

int main(int argc, char** argv) {
  if (argc != 3) return 2;
  const auto gy = std::stod(argv[2]);
  if (std::abs(gy) != 5000.) return 3;
  oraclarva::ResearchLoop loop(argv[1]);
  for (int t = 0; t < 20000; ++t) {
    const auto row = loop.Step(.5, 0., gy);
    std::cout.write(reinterpret_cast<const char*>(row.data()), sizeof(row));
    if (std::abs(std::atan2(row[1]-row[4], row[3]-row[0])) >= std::acos(-1.)/36.) break;
  }
  return std::cout.good() ? 0 : 4;
}
