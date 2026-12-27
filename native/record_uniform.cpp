#include "mobile_brain.hpp"
#include <iostream>
int main(int argc,char** argv) {
  if (argc!=2) return 2;
  oraclarva::MobileBrain brain(argv[1]);
  if (brain.counts().size()!=3066) return 3;
  for (int t=0;t<400000;++t) {
    brain.Advance(1,{});
    for (int j=0;j<3066;++j) if (brain.counts()[j]) {
      const std::uint32_t event=3066u*t+j;
      std::cout.write(reinterpret_cast<const char*>(&event),sizeof(event));
    }
  }
  return std::cout.good()?0:1;
}
