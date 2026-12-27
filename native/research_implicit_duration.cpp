// One uninterrupted Step 98 trial. Time integration and trajectory writes together.
#include "research_loop.hpp"
#include "research_two_site.hpp"
#include "research_implicit.hpp"
#include <chrono>
#include <iomanip>
#include <iostream>

int main(int argc, char** argv) {
  if(argc!=2 || mjcb_control || mjcb_time) return 2;
  oraclarva::ResearchLoop loop(argv[1]);
  loop.body().EnableImplicit();
  using Clock=std::chrono::steady_clock;
  std::array<double,120> durations{};
  auto previous=Clock::now();
  for(double& duration:durations) {
    for(int ms=0;ms<1000;++ms) {
      const auto row=loop.Step();
      std::cout.write(reinterpret_cast<const char*>(row.data()),sizeof(double)*row.size());
    }
    std::cout.flush();
    const auto now=Clock::now();
    duration=std::chrono::duration<double>(now-previous).count();
    previous=now;
  }
  if(!std::cout.good() || std::abs(loop.body().data().time-120.)>1e-7) return 1;
  std::cerr << std::setprecision(17);
  for(double duration:durations) std::cerr<<duration<<'\n';
  return 0;
}
