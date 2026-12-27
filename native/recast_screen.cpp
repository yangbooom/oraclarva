// Diagnostic: replay measured descending input with one outgoing branch cut.
#include "mobile_cast.hpp"
#include <iostream>
int main(int argc,char** argv) {
  if(argc!=2) return 2;
  oraclarva::MobileCast intact(argv[1]),lesion(argv[1]);
  bool seen=false;
  for(int t=0;t<20000;++t) {
    std::int64_t c[7];
    if(!std::cin.read(reinterpret_cast<char*>(c),sizeof(c))) return 3;
    auto a=intact.Begin({c[0],c[1],c[4]});
    auto b=lesion.Begin({c[0],c[1],seen?0:c[4]});
    for(int i=0;i<2;++i) if(a.cast[i]!=c[i+5]) return 4;
    if(a.cast!=b.cast) { std::cout<<t; return 0; }
    if(a.axial!=b.axial || a.a1_currents!=b.a1_currents || a.impulse!=b.impulse ||
       a.thoracic!=b.thoracic || a.relaxation!=b.relaxation) return 5;
    seen=seen || a.cast[0] || a.cast[1];
    intact.End({});
    lesion.End({});
  }
  std::cout<<-1;
}
