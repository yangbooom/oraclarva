// Diagnostic copy of mobile_brain.hpp exposes the transducer and gap scheduler.
#include "mobile_brain.hpp"
#include "probe_draw.hpp"
#include <queue>
#include <iostream>
#include <algorithm>
#include <cmath>
using namespace oraclarva;
int main(int argc,char** argv) {
  if(argc!=3) return 2;
  MobileOdorLoop a(argv[1],argv[2]),b(argv[1],argv[2]);
  auto& brain=a.brain_;
  using Event=std::pair<std::int64_t,int>;
  std::priority_queue<Event,std::vector<Event>,std::greater<Event>> queue;
  for(int i=0;i<int(brain.next_.size());i++) if(brain.next_[i]<200000) queue.emplace(brain.next_[i],i);
  int pending=129;
  int time[129],kind[129]{};
  std::fill_n(time,129,-1);
  for(int ms=0;ms<20000 && pending;ms++) {
    double c[4];
    if(!std::cin.read(reinterpret_cast<char*>(c),sizeof(c))) return 3;
    a.brain_.tick_=b.brain_.tick_=ms*10;
    a.rates_.clear(); b.rates_.clear();
    for(int j=0;j<2;j++){a.Transduce(j,c[j]);b.Transduce(j,c[j+2]);}
    auto compare=[&](int t,int cell,double p,double q,bool bg) {
      if(p==q || (p>=1 && q>=1)) return;
      for(int r=0;r<129;r++) if(time[r]<0) {
        auto u=ProbeDraw((brain.seed_+r*16)^(bg?0x80000000u:0u),t,cell);
        if((u<p)!=(u<q)){time[r]=t;kind[r]=bg?2:1;--pending;}
      }
    };
    for(int t=ms*10;t<ms*10+10;t++) {
      for(int j=0;j<2;j++) {
        double p=a.gain_*std::max(0.,a.sensory_[j][1])*.1/1000.;
        double q=b.gain_*std::max(0.,b.sensory_[j][1])*.1/1000.;
        if(p!=q) for(auto cell:a.groups_[j]) compare(t,cell,p,q,false);
      }
      while(!queue.empty() && queue.top().first<=t) {
        int i=queue.top().second; queue.pop();
        compare(t,i,brain.retention_[i],b.brain_.retention_[i],true);
        queue.emplace(t+std::max<std::int64_t>(1,brain.Gap(brain.bg_[i])),i);
      }
    }
  }
  for(int i=0;i<129;i++) std::cout<<time[i]<<" "<<kind[i]<<"\n";
}
