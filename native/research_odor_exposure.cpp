// Host-only observer. The ordinary research loop still owns every neural and body update.
#include "research_loop.hpp"
#include <iostream>

int main(int argc, char** argv) {
  if (argc != 3) return 2;
  try {
    const double gy = std::stod(argv[2]);
    if (std::abs(gy) != 5000.) return 2;
    oraclarva::ResearchLoop loop(argv[1]);
    std::array<double, 2> adapted{};
    for (int i = 0; i < 20000; ++i) {
      std::array<double, 6> input{};
      for (int side = 0; side < 2; ++side) {
        const auto head = loop.body().HeadSurfaceMeters(side == 0);
        input[side] = head[1];
        const auto c = std::clamp(.5 + gy*head[1], 0., 1.);
        input[side+2] = c;
        if (i == 0) adapted[side] = c;
        adapted[side] += .001 * (c - adapted[side]);
        input[side+4] = c - adapted[side];
      }
      const auto row = loop.Step(.5, 0., gy);
      std::cout.write(reinterpret_cast<const char*>(input.data()), sizeof(double)*input.size());
      if (i == 19999)
        std::cout.write(reinterpret_cast<const char*>(row.data()), sizeof(double)*row.size());
    }
    return std::cout.good() ? 0 : 1;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
