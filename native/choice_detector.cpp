// Host-only replay of delayed steering counts. Hold output is never read.
#include "mobile_cast.hpp"
#include <iostream>
int main(int argc, char** argv) {
  if (argc!=2) return 2;
  while (std::cin.peek()!=EOF) {
    oraclarva::MobileCast cast(argv[1]);
    for (int t=0;t<20000;++t) {
      unsigned char x[3];
      if (!std::cin.read(reinterpret_cast<char*>(x),3)) return 3;
      auto frame=cast.Begin({x[0],x[1],x[2]});
      const auto& currents=frame.a1_currents;
      if (currents.size()!=25*(currents.count(294)+currents.count(295))) return 4;
      std::cout.put(frame.cast[0]+2*frame.cast[1]);
      std::cout.put(currents.count(295)+2*currents.count(294));
      cast.End({});
    }
  }
  return std::cout ? 0 : 5;
}
