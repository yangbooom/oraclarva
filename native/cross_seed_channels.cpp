// Replay one local detector, holding the noise state fixed across input pairs.
#include "mobile_cast.hpp"
#include <iostream>
int main(int argc, char** argv) {
  if (argc != 2) return 2;
  std::int64_t counts[3];
  for (int sample=0; sample<192; ++sample) {
    oraclarva::MobileCast cast(argv[1]);
    int first=-1, side=0, motor=-1, direction=0;
    for (int t=0; t<20000; ++t) {
      if (!std::cin.read(reinterpret_cast<char*>(counts),sizeof(counts))) return 3;
      auto f=cast.Begin({counts[0],counts[1],counts[2]});
      cast.End({});
      if (first<0 && (f.cast[0] || f.cast[1])) {
        first=t;
        side=f.cast[0]+2*f.cast[1];
      }
      if (first>=0 && t>first && !f.a1_currents.empty()) {
        motor=t;
        direction=f.a1_currents.count(295)+2*f.a1_currents.count(294);
        if (!direction) return 6;
      }
      if (first>=0 && (motor>=0 || t-first==1000)) {
        std::cin.ignore((19999-t)*sizeof(counts));
        if (!std::cin) return 4;
        break;
      }
    }
    std::cout << first << ' ' << side << ' ' << motor << ' ' << direction << '\n';
  }
  return std::cin.peek()==EOF ? 0 : 5;
}
