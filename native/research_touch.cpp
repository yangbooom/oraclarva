#include "mobile_touch.hpp"
#include <iostream>

int main(int argc, char** argv) {
  if (argc != 2) return 2;
  try {
    oraclarva::ResearchLoop loop(argv[1]);
    const oraclarva::MobileTouch touch(std::cin);
    for (int i = 0; i < 40000; ++i) {
      const auto row = loop.Step(0., 0., 0., touch.At(i));
      std::cout.write(reinterpret_cast<const char*>(row.data()), sizeof(double)*row.size());
    }
    return std::cout.good() ? 0 : 1;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
