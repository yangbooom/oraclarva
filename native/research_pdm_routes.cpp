#define ORACLARVA_TEST_TOUCH_GATE
#define ORACLARVA_TOUCH_SPIKES
#include "research_loop.hpp"
#include <iostream>

int main(int argc,char** argv) {
  if (argc!=4) return 2;
  oraclarva::ResearchLoop loop(argv[1]);
  loop.cut_cast_pdm = std::string(argv[2])=="0";
  loop.cut_sez_pdm = std::string(argv[3])=="0";
  for (int i=0; i<40000; ++i) {
    oraclarva::ResearchLoop::Timing timing{};
    const auto row=loop.Step(.5,0.,0.,{},nullptr,&timing);
    const double sez=loop.touch_spikes[43];
    std::cout.write(reinterpret_cast<const char*>(row.data()),sizeof(double)*row.size());
    std::cout.write(reinterpret_cast<const char*>(timing.data()),sizeof(double)*timing.size());
    std::cout.write(reinterpret_cast<const char*>(&sez),sizeof(double));
  }
  return std::cout.good()?0:1;
}
