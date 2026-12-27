// Host-only detector readout on recorded sensory input, without the JNI frame path.
#include "mobile_brain.hpp"
#include "mobile_cast.hpp"
#include <iostream>
#include <cmath>
int main(int argc,char** argv) {
  if(argc!=3) return 2;
  const std::string dir=argv[1];
  oraclarva::MobileOdorLoop brain(argv[2],dir+"/brain.orn");
  oraclarva::MobileCast cast(dir+"/cast");
  for(int t=0;t<20000;++t){
    double c[2];
    if(!std::cin.read(reinterpret_cast<char*>(c),sizeof(c))) return 3;
    for(double v:c) if(!(v>=0 && v<=1)) return 4;
    const auto counts=brain.Advance(c[0],c[1]);
    const auto frame=cast.Begin({counts[0],counts[1],counts[4]});
    for(bool side:frame.cast) std::cout.put(static_cast<char>(side));
    cast.End({});
  }
  return std::cin.peek()==EOF && std::cout.good()?0:5;
}
