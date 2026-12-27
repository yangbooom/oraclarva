// Isolated upstream steering circuit. No physical actuation or wave feedback.
#include "mobile_cast.hpp"
#include <iostream>

int main(int argc, char** argv) {
  if (argc!=2) return 2;
  std::vector<unsigned char> counts(20000*3), out(20000*4);
  while (std::cin.read(reinterpret_cast<char*>(counts.data()),counts.size())) {
    oraclarva::MobileCast intact(argv[1]), cut(argv[1]);
    for (int t=0;t<20000;++t) {
      const auto* x = counts.data()+3*t;
      const auto a = intact.Begin({x[0],x[1],x[2]});
      const auto b = cut.Begin({0,0,x[2]});
      if (a.cast!=b.cast) throw std::runtime_error("cast changed under steering cut");
      out[4*t] = a.cast[0];
      out[4*t+1] = a.cast[1];
      out[4*t+2] = !a.a1_currents.empty();
      out[4*t+3] = a.a1_currents!=b.a1_currents;
      intact.End({});
      cut.End({});
    }
    std::cout.write(reinterpret_cast<const char*>(out.data()),out.size());
  }
  return std::cin.gcount()==0 && std::cout.good() ? 0 : 1;
}
