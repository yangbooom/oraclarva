// Test all six local detector noise streams on a single recorded uniform-field input.
#include "mobile_cast.hpp"
#include <iostream>

int main(int argc, char** argv) {
  if (argc != 8) return 2;
  const auto seed = std::stoi(argv[1]);
  if (seed < 0 || seed >= 6) return 2;
  std::vector<oraclarva::MobileCast> casts;
  for (int i=0; i<6; ++i) casts.emplace_back(argv[i+2]);
  int times[6]={-1,-1,-1,-1,-1,-1}, sides[6]={};
  for (int t=0; t<20000; ++t) {
    std::int64_t x[7];
    if (!std::cin.read(reinterpret_cast<char*>(x), sizeof(x))) return 3;
    for (int i=0; i<6; ++i) {
      auto f=casts[i].Begin({x[0],x[1],x[4]});
      if (i==seed && (f.cast[0]!=x[5] || f.cast[1]!=x[6])) return 4;
      if (times[i]<0 && (f.cast[0] || f.cast[1])) {
        times[i]=t;
        sides[i]=f.cast[0]+2*f.cast[1];
      }
      casts[i].End({});
    }
  }
  for (int i=0; i<6; ++i) std::cout << times[i] << ' ' << sides[i] << '\n';
}
