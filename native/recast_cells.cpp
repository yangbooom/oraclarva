// Individual dVNC contributions with the same one-ms delivery delay.
#include "mobile_brain.hpp"
#include <iostream>
int main(int argc,char** argv) {
  if(argc!=4) return 2;
  const int stop=std::stoi(argv[3]);
  if(stop<1 || stop>20000) return 3;
  oraclarva::MobileOdorLoop brain(argv[1],argv[2]);
  std::array<std::uint32_t,29> ids{};
  if(!std::cin.read(reinterpret_cast<char*>(ids.data()),sizeof(ids))) return 4;
  std::array<std::int64_t,29> pending{};
  for(int i=0;i<stop;++i) {
    double c[2];
    if(!std::cin.read(reinterpret_cast<char*>(c),sizeof(c))) return 5;
    auto counts=brain.Advance(c[0],c[1]);
    std::cout.write(reinterpret_cast<char*>(counts.data()),sizeof(counts));
    std::cout.write(reinterpret_cast<char*>(pending.data()),sizeof(pending));
    for(std::size_t j=0;j<ids.size();++j) pending[j]=brain.brain().counts().at(ids[j]);
  }
}
