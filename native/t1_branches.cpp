// Diagnostic only. Read recorded descending events, retaining body feedback.
#include <iostream>
#include <cstdint>
#include <array>
std::array<std::int64_t,5> delivered{};
std::int64_t axial_pdm{};
#include "branches.hpp"
int main(int argc,char** argv) {
  if(argc!=2) return 2;
  oraclarva::ResearchLoop loop(argv[1]);
  for(int t=0;t<20000;++t) {
    if(!std::cin.read(reinterpret_cast<char*>(delivered.data()),sizeof(delivered)) ||
       !std::cin.read(reinterpret_cast<char*>(&axial_pdm),sizeof(axial_pdm))) return 3;
    oraclarva::ResearchLoop::Timing timing{};
    auto row=loop.Step(.5,0.,0.,{},nullptr,&timing);
    std::cout.write(reinterpret_cast<char*>(row.data()),sizeof(row));
    std::cout.write(reinterpret_cast<char*>(timing.data()),sizeof(timing));
  }
  return std::cout.good()?0:4;
}
