#include "mobile_cast.hpp"
#include <iostream>

// Each input is one trial of already delayed L/R/PDM counts.
int main(int argc, char** argv) {
  if (argc!=2) return 2;
  std::vector<unsigned char> x(40000*3), out(40000*2);
  while (std::cin.read(reinterpret_cast<char*>(x.data()), x.size())) {
    oraclarva::MobileCast cast(argv[1]);
    for (int t=0; t<40000; ++t) {
      auto a=cast.Begin({x[3*t],x[3*t+1],x[3*t+2]});
      out[2*t]=a.cast[0];
      out[2*t+1]=a.cast[1];
      cast.End({});
    }
    std::cout.write(reinterpret_cast<const char*>(out.data()),out.size());
  }
  return std::cin.gcount()==0 && std::cout.good() ? 0 : 1;
}
