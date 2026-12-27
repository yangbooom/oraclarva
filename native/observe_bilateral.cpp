#include "research_loop.hpp"
#include <iostream>
int main(int argc, char** argv) {
  if (argc!=3) return 2;
  oraclarva::ResearchLoop loop(argv[1]);
  const double gy=std::stod(argv[2]);
  for (int t=0;t<120000;++t) {
    const auto row=loop.Step(.5,0.,gy);
    std::cout.write(reinterpret_cast<const char*>(row.data()),row.size()*sizeof(double));
    for (const auto& side : loop.bilateral_activation())
      std::cout.write(reinterpret_cast<const char*>(side.data()),side.size()*sizeof(double));
  }
  return std::cout ? 0 : 1;
}
