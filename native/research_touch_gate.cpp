#define ORACLARVA_TEST_TOUCH_GATE
#include "mobile_touch.hpp"
#include <iostream>

int main(int argc, char** argv) {
  if (argc!=3) return 2;
  const std::string mode(argv[2]);
  if (mode!="full" && mode!="sham") return 2;
  oraclarva::ResearchLoop loop(argv[1]);
  const oraclarva::MobileTouch touch(std::cin);
  for (int i=0;i<40000;++i) {
    auto input=touch.At(i);
    if (mode=="sham") for (auto& s:input.brain) s.rate_hz=0.;
    loop.cut_cast_pdm=i>=12000;
    oraclarva::ResearchLoop::Timing timing{};
    const auto row=loop.Step(0.,0.,0.,input,nullptr,&timing);
    std::cout.write(reinterpret_cast<const char*>(row.data()),sizeof(double)*row.size());
    std::cout.write(reinterpret_cast<const char*>(timing.data()),sizeof(double)*timing.size());
  }
  return std::cout.good()?0:1;
}
