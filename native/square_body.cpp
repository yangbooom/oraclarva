#define ORACLARVA_SQUARE_BODY
#include "research_loop.hpp"
#include <iostream>

int main(int argc, char** argv) {
  if (argc!=2 && argc!=8) return 2;
  oraclarva::ResearchLoop loop(argv[1]);
  oraclarva::ResearchLoop::SensoryInput odor, blank;
  for(int i=2;i<argc;++i)
    odor.brain.push_back({static_cast<std::uint32_t>(std::stoul(argv[i])),150.});
  std::vector<double> sums(loop.square_counts().size());
  for(int t=0;t<11000;++t) {
    const bool on=t>=1000 && t<3000;
    const auto row=loop.Step(.5,0.,0.,on ? odor : blank);
    std::cout.write(reinterpret_cast<const char*>(row.data()),sizeof(row));
    if(t<3000) {
      const auto& c=loop.square_counts();
      if(c.size()!=sums.size()) return 3;
      if(on) {
        for(size_t k=0;k<c.size();++k) sums[k]+=c[k];
      } else {
        std::cout.write(reinterpret_cast<const char*>(c.data()),c.size()*sizeof(c[0]));
      }
    }
  }
  std::cout.write(reinterpret_cast<const char*>(sums.data()),sums.size()*sizeof(double));
  return std::cout.good()?0:1;
}
