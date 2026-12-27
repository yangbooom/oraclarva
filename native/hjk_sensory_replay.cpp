// Host-only frozen paired replay. The input consists of reconstructed pre-step concentrations.
#include "mobile_brain.hpp"
#include "mobile_cast.hpp"
#include <iostream>
#include <fstream>
#include <array>
#include <cmath>

int main(int argc, char** argv) {
  if (argc != 4) return 2;
  const std::string dir = argv[1];
  oraclarva::MobileOdorLoop original(argv[2],dir+"/brain.orn"), restored(argv[3],dir+"/brain.orn");
  oraclarva::MobileCast a(dir+"/cast"), b(dir+"/cast");
  std::array<std::vector<std::size_t>,2> ids;
  std::ifstream file(dir+"/mbon.txt");
  for (auto& group : ids) {
    std::size_t n;
    if (!(file>>n) || !n || n>100) return 3;
    group.resize(n);
    for (auto& i : group) if (!(file>>i)) return 4;
  }
  for (int t=0;t<20000;++t) {
    double c[2];
    if (!std::cin.read(reinterpret_cast<char*>(c),sizeof(c))) return 5;
    for (auto v:c) if (!std::isfinite(v)||v<0||v>1) return 6;
    auto step=[&](auto& loop,auto& cast) {
      auto counts=loop.Advance(c[0],c[1]);
      const auto frame=cast.Begin({counts[0],counts[1],counts[4]});
      std::int64_t row[9]={counts[0],counts[1],counts[2],counts[3],counts[4],frame.cast[0],frame.cast[1],0,0};
      for (int j=0;j<2;++j) for (auto i:ids[j]) row[7+j]+=loop.brain().counts().at(i);
      std::cout.write(reinterpret_cast<char*>(row),sizeof(row));
#ifdef ORACLARVA_READ_PAIR_PROBES
      const auto& events=loop.brain().counts();
      if (events.size()!=3072) throw std::runtime_error("expected six appended probes");
      for (int i=3066;i<3072;++i) {
        std::int64_t count=events.at(i);
        std::cout.write(reinterpret_cast<const char*>(&count),sizeof(count));
      }
#endif
      cast.End({});
    };
    step(original,a);
    step(restored,b);
    if (original.sensory()!=restored.sensory()) return 7;
  }
  return std::cout.good()?0:8;
}
