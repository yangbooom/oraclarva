// Host diagnostic. Same dynamics throughout, only field onset changes.
#include "research_loop.hpp"
#include <iostream>
int main(int argc,char** argv) {
  if (argc!=4 && argc!=5) return 2;
  const int steps=argc==5 ? std::stoi(argv[4]) : 20000;
  if (steps<1 || steps>20000) return 2;
  const int onset=std::stoi(argv[3]);
  const double gy=std::stod(argv[2]);
  if (onset<0 || onset>=steps) return 3;
  oraclarva::ResearchLoop loop(argv[1]);
  for(int t=0;t<steps;++t) {
    oraclarva::ResearchLoop::Timing timing{};
    const auto row=loop.Step(.5,0.,t<onset ? 0. : gy,{},nullptr,&timing);
    std::cout.write(reinterpret_cast<const char*>(row.data()),sizeof(row));
    std::cout.write(reinterpret_cast<const char*>(timing.data()),sizeof(timing));
  }
  return std::cout.good()?0:4;
}
