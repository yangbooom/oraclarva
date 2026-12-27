// Frozen recall on one archived trajectory. Brain outputs retain their natural delay.
#include "mobile_brain.hpp"
#include "mobile_cast.hpp"
#include <array>
#include <iostream>
#include <fstream>
#include <cmath>
using namespace oraclarva;
int main(int argc,char** argv) {
#ifdef ORACLARVA_PREFIX_REPLAY
  if(argc!=4) return 2;
#else
  if(argc!=3) return 2;
#endif
  const std::string dir=argv[1];
  MobileOdorLoop brain(argv[2],dir+"/brain.orn");
  MobileCast cast(dir+"/cast");
#ifdef ORACLARVA_RECEPTOR_PANEL
  std::array<std::size_t,228> sensory_ids;
  std::array<std::int64_t,228> sensory_counts{};
  std::ifstream sensory_file(dir+"/sensory.txt");
  for(auto& i:sensory_ids) if(!(sensory_file>>i)) return 9;
#ifdef ORACLARVA_CAP_RECALL
  brain.onset_arm=1;
#endif
#endif
  std::array<std::size_t,48> ids;
  std::ifstream file(dir+"/mbon.txt");
  for(auto& i:ids) if(!(file>>i)) return 3;
#ifdef ORACLARVA_TEST_FORWARD_LAYOUT
  const auto& group=brain.forward_group_for_test();
  if(group.size()!=29) return 7;
  std::array<std::int64_t,29> pending{};
  for(auto id:group) std::cerr<<id<<' ';
#endif
#ifdef ORACLARVA_PDM_AFFERENTS
  std::array<std::size_t,84> inputs;
  std::array<std::int64_t,84> totals{};
  std::ifstream source(dir+"/pdm.txt");
  for(auto& i:inputs) if(!(source>>i)) return 8;
#endif
#ifdef ORACLARVA_PREFIX_REPLAY
  const int duration=std::stoi(argv[3]);
  if(duration<1 || duration>20000) return 10;
#else
  constexpr int duration=20000;
#endif
  for(int t=0;t<duration;++t){
#ifdef ORACLARVA_PDM_AFFERENTS
    if(t>0) for(std::size_t j=0;j<inputs.size();++j)
      totals[j]+=brain.brain().counts().at(inputs[j]);
#endif
    double c[2];
    if(!std::cin.read(reinterpret_cast<char*>(c),sizeof(c))) return 4;
    for(double v:c) if(!std::isfinite(v)||v<0||v>1) return 5;
    auto counts=brain.Advance(c[0],c[1]);
#ifdef ORACLARVA_RECEPTOR_PANEL
    for(std::size_t j=0;j<sensory_ids.size();++j)
      sensory_counts[j]+=brain.brain().counts().at(sensory_ids[j]);
#endif
    auto f=cast.Begin({counts[0],counts[1],counts[4]});
    std::array<std::int64_t,55> row{counts[0],counts[1],counts[2],counts[3],counts[4],f.cast[0],f.cast[1]};
    for(std::size_t i=0;i<ids.size();++i) row[7+i]=brain.brain().counts().at(ids[i]);
    std::cout.write(reinterpret_cast<char*>(row.data()),sizeof(row));
#ifdef ORACLARVA_TEST_FORWARD_LAYOUT
    std::cout.write(reinterpret_cast<char*>(pending.data()),sizeof(pending));
    for(std::size_t i=0;i<group.size();++i) pending[i]=brain.brain().counts().at(group[i]);
#endif
    cast.End({});
  }
#ifdef ORACLARVA_PDM_AFFERENTS
  std::cout.write(reinterpret_cast<char*>(totals.data()),sizeof(totals));
#endif
#ifdef ORACLARVA_RECEPTOR_PANEL
  std::cout.write(reinterpret_cast<char*>(sensory_counts.data()),sizeof(sensory_counts));
#endif
  return std::cout.good()?0:6;
}
