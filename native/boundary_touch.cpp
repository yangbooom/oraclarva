// Read-only appended cells. The original and expanded brains must stay matched.
#include "mobile_touch.hpp"
#include <iostream>
int main(int argc, char** argv) {
  if (argc!=3) return 2;
  const std::string dir(argv[1]);
  const oraclarva::MobileTouch touch(std::cin);
  oraclarva::MobileOdorLoop original(dir+"/brain.olb",dir+"/brain.orn");
  oraclarva::MobileOdorLoop full(argv[2],dir+"/brain.orn");
  if (full.brain().counts().size()!=3072) return 3;
  auto sham=full;
  for(int t=0;t<27000;++t) {
    auto in=touch.At(t).brain;
    auto a=full.Advance(0.,0.,in);
    if (a!=original.Advance(0.,0.,in)) return 4;
    if (t==11999) sham=full;
    if(t<12000) continue;
    for(auto& v:in) v.rate_hz=0.;
    sham.Advance(0.,0.,in);
    if (full.brain().background_next()!=sham.brain().background_next()) return 5;
    for(const auto* b:{&full.brain(),&sham.brain()}) {
      for(int i=3066;i<3072;++i) {
        double row[]={static_cast<double>(b->counts()[i]), b->voltage()[i]};
        std::cout.write(reinterpret_cast<const char*>(row),sizeof(row));
      }
    }
  }
  return std::cout.good()?0:6;
}
