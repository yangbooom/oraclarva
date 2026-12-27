// Host diagnostic compiled with an instrumented copy of research_loop.hpp.
#include <iostream>
double odor[2]{};
bool replay=false;
#include "t1_instrumented.hpp"
int main(int argc,char** argv) {
  if(argc!=3) return 2;
  oraclarva::ResearchLoop loop(argv[1]);
  replay=std::string(argv[2])=="replay";
  for(int t=0;t<20000;++t) {
    if(replay && !std::cin.read(reinterpret_cast<char*>(odor),sizeof(odor))) return 3;
    oraclarva::ResearchLoop::Timing timing{};
    auto row=loop.Step(.5,0,5000,{},nullptr,&timing);
    std::cout.write(reinterpret_cast<char*>(row.data()),sizeof(row));
    std::cout.write(reinterpret_cast<char*>(timing.data()),sizeof(timing));
    std::cout.write(reinterpret_cast<char*>(odor),sizeof(odor));
  }
  return std::cout.good()?0:4;
}
