#include "mobile_touch.hpp"
#include <iostream>

// Touch runs use a zero field. No body signal reaches the odor loop here.
int main(int argc, char** argv) {
  if (argc != 2) return 2;
  const std::string dir(argv[1]);
  const oraclarva::MobileTouch touch(std::cin);
  oraclarva::MobileOdorLoop full(dir+"/brain.olb", dir+"/brain.orn");
  auto sham = full, deleted = full;
  int changed = -1, first_output = -1;
  for (int t=0; t<40000; ++t) {
    auto input = touch.At(t).brain;
    const auto a = full.Advance(0.,0.,input);
    for (auto& item : input) item.rate_hz=0.;
    const auto b = sham.Advance(0.,0.,input);
    if (full.brain().background_next()!=sham.brain().background_next()) return 3;
    if (first_output<0 && a!=b) first_output=t;
    if (changed<0) {
      deleted.Advance(0.,0.);
      if (deleted.brain().background_next()!=full.brain().background_next()) changed=t;
    }
  }
  if (changed<12000 || first_output<12000) return 4;
  std::cout << changed << ' ' << first_output << '\n';
}
