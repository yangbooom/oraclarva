// Host-only, with zero-rate draws as a negative control.
#include "mobile_brain.hpp"
#include <iostream>
#include <cmath>

int main(int argc, char** argv) {
  if (argc != 3) return 2;
  const std::string d = argv[1];
  oraclarva::MobileOdorLoop base(d+"/brain.olb",d+"/brain.orn");
  auto tiny = base, zero = base;
  std::vector<oraclarva::MobileBrain::Stimulus> blank;
  for (int i=0;i<std::stoi(argv[2]);++i) blank.push_back({static_cast<unsigned>(i),0.});
  int first = -1, diff = 0, brain = 0;
  for (int t=0;t<1000;++t) {
    const auto a = base.Advance(.5,.5);
    const auto b = tiny.Advance(t==1 ? std::nextafter(.5,1.) : .5,.5);
    const auto c = t==1 ? zero.Advance(.5,.5,blank) : zero.Advance(.5,.5);
    if (b!=c || tiny.brain().counts()!=zero.brain().counts()) return 3;
    if (a!=b) {
      if (first<0) first=t;
      ++diff;
    }
    brain += base.brain().counts()!=tiny.brain().counts();
  }
  std::cout << first << ' ' << diff << ' ' << brain << '\n';
}
