#include "mobile_brain.hpp"
#include <iostream>
int main(int argc,char** argv) {
  if(argc!=3 && argc!=9) return 2;
  oraclarva::MobileOdorLoop loop(argv[1],argv[2]);
  std::vector<oraclarva::MobileBrain::Stimulus> odor,blank;
  for(int i=3;i<argc;++i)
    odor.push_back({static_cast<std::uint32_t>(std::stoul(argv[i])),150.});
  std::vector<std::int64_t> totals(loop.brain().counts().size());
  for(int t=0;t<3000;++t) {
    loop.Advance(.5,.5,t<1000?blank:odor);
    const auto& c=loop.brain().counts();
    if(t>=1000) for(size_t j=0;j<c.size();++j) totals[j]+=c[j];
  }
  std::cout.write(reinterpret_cast<const char*>(totals.data()),totals.size()*sizeof(totals[0]));
  return std::cout.good()?0:1;
}
