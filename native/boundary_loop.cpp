#define ORACLARVA_TEST_PAIR_BOUNDARY
#define ORACLARVA_TOUCH_SPIKES
#include "mobile_touch.hpp"
#include <iostream>
int main(int argc, char** argv) {
  if (argc!=2) return 2;
  oraclarva::ResearchLoop loop(argv[1]);
  const oraclarva::MobileTouch touch(std::cin);
  for (int t=0;t<40000;++t) {
    const auto row=loop.Step(0.,0.,0.,touch.At(t));
    std::cout.write(reinterpret_cast<const char*>(row.data()),sizeof(row));
    std::cout.write(reinterpret_cast<const char*>(loop.touch_spikes.data()),loop.touch_spikes.size());
    const auto& brain=loop.boundary_brain();
    for(int i=3066;i<3072;++i) {
      double out[]={static_cast<double>(brain.counts()[i]),brain.voltage()[i]};
      std::cout.write(reinterpret_cast<const char*>(out),sizeof(out));
    }
  }
  return std::cout.good()?0:3;
}
