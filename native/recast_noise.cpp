// Built against a private instrumentation copy with a PRNG-only transfer.
#include "mobile_cast.hpp"
#include <iostream>
#include <vector>
using oraclarva::MobileCast;
int main(int argc,char** argv) {
  if(argc!=8) return 2;
  const int seed=std::stoi(argv[1]);
  std::vector<MobileCast> detectors;
  for(int i=0;i<6;++i) detectors.emplace_back(argv[i+2]);
  bool seen=false;
  int times[6]={-1,-1,-1,-1,-1,-1},sides[6]={};
  for(int t=0;t<20000;++t) {
    std::int64_t c[7];
    if(!std::cin.read(reinterpret_cast<char*>(c),sizeof(c))) return 3;
    for(int i=0;i<6;++i) {
      auto f=detectors[i].Begin({c[0],c[1],c[4]});
      if(i==seed && (f.cast[0]!=c[5] || f.cast[1]!=c[6])) return 4;
      if(seen && times[i]<0 && (f.cast[0]||f.cast[1])) {
        times[i]=t;
        sides[i]=f.cast[0]+2*f.cast[1];
      }
      detectors[i].End({});
    }
    if(!seen && (c[5]||c[6])) {
      for(int i=0;i<6;++i) if(i!=seed) detectors[i].CopyStateKeepNoise(detectors[seed]);
      seen=true;
    }
  }
  for(int i=0;i<6;++i) std::cout<<times[i]<<' '<<sides[i]<<' ';
}
