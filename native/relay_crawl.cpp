#define ORACLARVA_TOUCH_SPIKES
#include "research_loop.hpp"
#include <iostream>

int main(int argc,char** argv) {
  if (argc!=2 && argc!=3) return 2;
  const int duration=argc==3 ? std::stoi(argv[2]) : 120000;
  if (duration<1 || duration>120000) return 3;
  oraclarva::ResearchLoop loop(argv[1]);
  for(int t=0;t<duration;++t) {
    const auto row=loop.Step(.5,0.,0.);
    std::cout.write(reinterpret_cast<const char*>(row.data()),sizeof(row));
    std::cout.write(reinterpret_cast<const char*>(loop.touch_spikes.data()),44);
  }
  return std::cout.good()?0:1;
}
