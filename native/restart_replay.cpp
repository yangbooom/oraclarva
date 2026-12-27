// Conditional replay of a measured A6 afferent train with Pair1 silent.
#include "lif_core.hpp"
#include <array>
#include <cmath>
#include <iostream>
#include <fstream>
#include <algorithm>
using namespace oraclarva;
int main(int argc,char** argv){
  if(argc!=2) return 2;
  std::string root=argv[1];
  auto graph=LoadParityFixture(root+"/axial");
  std::ifstream bridge(root+"/axial.bridge");
  int target=0;
  double current=0,tau=0,fraction=0;
  int forward_id;
  double forward_current;
  bridge>>target>>current>>forward_id>>forward_current>>target>>current;
  if(!bridge || forward_id!=18) return 8;
  if(!(bridge>>tau>>fraction)||target!=43||tau<=0) return 3;
  std::vector<Synapse> sub;
  Synapse aff{},recovery{};
  for(auto s:graph.synapses){
    if(s.post==43) return 4;
    if(s.post==18 || s.post==24){
      if(s.pre==3 || s.pre==0) continue;
      if(s.pre==10 && s.post==18 && !s.inhibitory) recovery=s;
      else if(s.pre==18||s.pre==24||s.pre==43) sub.push_back(s);
      else return 9;
      continue;
    }
    if(s.post!=17 && s.post!=23) continue;
    if(s.pre==3) continue;
    if(s.pre==9 && s.post==17 && !s.inhibitory) aff=s;
    else if(s.pre==17||s.pre==23||s.pre==43) sub.push_back(s);
    else return 5;
  }
  if(aff.delay_steps!=570||recovery.delay_steps!=600||sub.size()!=6) return 6;
  SparseLIFNetwork net(44,sub,graph.config);
  double tonic=0;
  std::array<int,20000> sensor{},stretch{};
  for(int t=0;t<20000;++t){
    int pdm,forward;
    if(!(std::cin>>pdm>>sensor[t]>>forward>>stretch[t]) || forward<0 || (stretch[t]!=0 && stretch[t]!=1) || pdm<0 || (sensor[t]!=0 && sensor[t]!=1)) return 7;
    if(t>=aff.delay_steps && sensor[t-aff.delay_steps])
      net.AddExcitatoryImpulse(17,aff.current_a);
    if(t>=recovery.delay_steps && stretch[t-recovery.delay_steps])
      net.AddExcitatoryImpulse(18,recovery.current_a);
    net.AddExcitatoryImpulse(18,forward*forward_current);
    net.AddExcitatoryImpulse(43,pdm*current);
    tonic=tonic*std::exp(-graph.config.dt_s/tau)+pdm;
    auto spikes=net.Step({{43,-fraction*current*graph.config.tau_exc_s*tonic/tau}});
    for(auto id:spikes) std::cout<<t<<" "<<id<<"\n";
  }
}
