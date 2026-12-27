#include "mobile_brain.hpp"
#include <iostream>
int main(int argc,char** argv) {
  if(argc!=9 && argc!=3) return 2;
  oraclarva::MobileOdorLoop prefix(argv[1],argv[2]);
  std::vector<oraclarva::MobileBrain::Stimulus> odor;
  for(int i=3;i<argc;++i)
    odor.push_back({static_cast<std::uint32_t>(std::stoul(argv[i])),150.});
  for(int t=0;t<1000;++t) prefix.Advance(.5,.5);
  if(!prefix.pulse_events().empty()) return 3;
  for(int key=0;key<(odor.empty()?1:6);++key) {
    auto loop=prefix;
    loop.SetPulseSeed(key);
    std::vector<std::int64_t> totals(loop.brain().counts().size());
    for(int t=0;t<2000;++t) {
      loop.Advance(.5,.5,odor);
      const auto& c=loop.brain().counts();
      for(size_t j=0;j<c.size();++j) totals[j]+=c[j];
    }
#ifdef ORACLARVA_F1_OBSERVER
    for(const auto& row:loop.brain().f1_log)
      std::cout.write(reinterpret_cast<const char*>(row.data()),sizeof(row));
#endif
    const auto& e=loop.pulse_events();
    std::uint32_t size=e.size();
    std::cout.write(reinterpret_cast<const char*>(totals.data()),totals.size()*sizeof(totals[0]));
    std::cout.write(reinterpret_cast<const char*>(&size),sizeof(size));
    std::cout.write(reinterpret_cast<const char*>(e.data()),size*sizeof(e[0]));
  }
  return std::cout.good()?0:1;
}
