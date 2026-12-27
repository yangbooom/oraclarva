// Isolated host lesion. The axial PDM projection is unmodified.
#define ORACLARVA_TEST_TOUCH_GATE
#include "research_loop.hpp"
#include <iostream>
int main(int argc,char** argv) {
  if(argc!=3) return 2;
  oraclarva::ResearchLoop loop(argv[1]);
  const double slope=std::stod(argv[2]);
  for(int t=0;t<20000;++t) {
    oraclarva::ResearchLoop::Timing timing{};
    auto row=loop.Step(.5,0.,slope,{},nullptr,&timing);
    if(row[45]) loop.cut_cast_pdm=true;
    std::cout.write(reinterpret_cast<const char*>(row.data()),sizeof(row));
    std::cout.write(reinterpret_cast<const char*>(timing.data()),sizeof(timing));
  }
  return std::cout.good()?0:6;
}
