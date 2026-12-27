// Fork the exact pre-recast sensory state. Only used in instrumented host builds.
#include "mobile_brain.hpp"
#include <iostream>
int afferent_mask=3;
int main(int argc,char** argv) {
  if(argc!=4) return 2;
  const int start=std::stoi(argv[3]);
  if(start<1 || start>19000) return 3;
  oraclarva::MobileOdorLoop prefix(argv[1],argv[2]);
  std::vector<std::array<double,2>> c(start+1000);
  if(!std::cin.read(reinterpret_cast<char*>(c.data()),c.size()*sizeof(c[0]))) return 4;
  for(int i=0;i<start;++i) prefix.Advance(c[i][0],c[i][1]);
  for(afferent_mask=0;afferent_mask<4;++afferent_mask) {
    auto loop=prefix;
    for(int i=start;i<start+1000;++i) {
      auto counts=loop.Advance(c[i][0],c[i][1]);
      std::cout.write(reinterpret_cast<const char*>(counts.data()),sizeof(counts));
    }
  }
  return std::cout.good()?0:5;
}
