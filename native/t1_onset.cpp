// Host-only probe, compiled against a temporary instrumented MobileBrain.
#include "mobile_brain.hpp"
#include <algorithm>
#include <iostream>
#include <fstream>
#include <vector>
#include <array>
#include <utility>
using Events = std::vector<std::pair<long long,int>>;
Events events[3];
void observe(int kind,long long tick,int neuron) { events[kind].emplace_back(tick,neuron); }
int main(int argc,char** argv) {
  if (argc!=4) return 2;
  oraclarva::MobileOdorLoop a(argv[1],argv[2]),b(argv[1],argv[2]);
  std::ifstream ids(argv[3]);
  std::vector<int> receptor;
  int id;
  while(ids>>id) receptor.push_back(id);
  if(receptor.empty()) return 3;
  std::array<long long,8> onset;
  onset.fill(-1);
  for(int i=0;i<20000;++i) {
    double c[4];
    if(!std::cin.read(reinterpret_cast<char*>(c),sizeof(c))) return 4;
    for(auto& v:events) v.clear();
    auto x=a.Advance(c[0],c[1]);
    // Explicit swaps keep event buffers independent for each sensory path.
    Events left[3];
    for(int j=0;j<3;++j) left[j].swap(events[j]);
    auto y=b.Advance(c[2],c[3]);
    for(int j=0;j<3;++j) {
      if(onset[j]>=0) continue;
      auto& m=left[j]; auto& n=events[j];
      auto diff=std::mismatch(m.begin(),m.end(),n.begin(),n.end());
      if(diff.first==m.end() && diff.second==n.end()) continue;
      onset[j]=std::min(diff.first==m.end()?200000LL:diff.first->first,
                        diff.second==n.end()?200000LL:diff.second->first);
    }
    if(onset[3]<0) {
      Events diff;
      std::set_symmetric_difference(left[2].begin(),left[2].end(),events[2].begin(),events[2].end(),std::back_inserter(diff));
      for(auto [tick,cell]:diff)
        if(std::find(receptor.begin(),receptor.end(),cell)!=receptor.end()) {onset[3]=tick;break;}
    }
    if(x!=y && onset[4]<0) onset[4]=i;
    if(x[3]!=y[3] && onset[5]<0) onset[5]=i;
    if(x[4]!=y[4] && onset[6]<0) onset[6]=i;
    if(a.sensory()!=b.sensory() && onset[7]<0) onset[7]=i;
    for (const auto& row : {x,y}) for (auto count : row) {
      std::int64_t value=count;
      std::cout.write(reinterpret_cast<const char*>(&value),sizeof(value));
    }
  }
  for(auto t:onset) std::cout.write(reinterpret_cast<const char*>(&t),sizeof(t));
}
