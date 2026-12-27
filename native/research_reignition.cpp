#define ORACLARVA_TOUCH_SPIKES
#include "mobile_touch.hpp"
#include <iostream>

int main(int argc, char** argv) {
  if (argc!=2 && !(argc==3 && std::string(argv[2])=="late")) return 2;
  const int delay = argc==3 ? 2500 : 0;
  oraclarva::ResearchLoop loop(argv[1]);
  const oraclarva::MobileTouch touch(std::cin);
  for (int i=0;i<40000;++i) {
    const auto row = loop.Step(0.,0.,0.,touch.At(i<delay ? 0 : i-delay));
    std::cout.write(reinterpret_cast<const char*>(row.data()),sizeof(double)*row.size());
    std::cout.write(reinterpret_cast<const char*>(loop.touch_spikes.data()),loop.touch_spikes.size());
  }
  return std::cout.good()?0:1;
}
