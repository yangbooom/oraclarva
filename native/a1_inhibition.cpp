// Shadow A1 only. The upstream network and body replay are not modified.
#include "research_loop.hpp"
#include <iostream>
using namespace oraclarva;
int main(int argc,char** argv) {
  if(argc!=2) return 2;
  const std::string d=argv[1];
  auto graph=LoadParityFixture(d+"/axial");
  MobileCast cast(d+"/cast");
  MobileAxial axial(graph,d+"/axial.bridge");
  MobileFeedback feedback(d+"/axial.feedback");
  MobileMuscles muscles(d);
  MobileFeedback::Segments tension{};
  auto pose=MobileMujoco(d).PositionsMeters();
  std::vector<SparseLIFNetwork> cells;
  for(int m=0;m<16;++m) cells.emplace_back(1,std::vector<Synapse>{},graph.config);
  bool sensor[20000]{},pair=false,other=false;
  double slow=0;
  for(int t=0;t<20000;++t) {
    double x[53];
    if(!std::cin.read(reinterpret_cast<char*>(x),sizeof(x))) return 3;
    auto c=[&](int i){return static_cast<int64_t>(x[46+i]);};
    auto f=cast.Begin({c(0),c(1),c(4)});
    const double ext=f.axial.count(13)?f.axial.at(13):0.;
    auto spikes=axial.StepWithFeedback({c(2),c(3),c(4)},feedback,pose,tension,std::move(f.axial));
    auto fired=[&](int i){return std::find(spikes.begin(),spikes.end(),i)!=spikes.end();};
    slow*=std::exp(-graph.config.dt_s/2.);
    unsigned char flags[16]{};
    for(int m=0;m<16;++m){
      auto& cell=cells[m];
      if(t>=570 && sensor[t-570]) cell.AddExcitatoryImpulse(0,1.8e-9);
      if(pair && !(m&1)) cell.AddInhibitoryImpulse(0,4e-9);
      if(other && !(m&2)) cell.AddInhibitoryImpulse(0,4e-9);
      flags[m]=!cell.Step({{0,((m&8)?0.:ext)-((m&4)?0.:4e-9*slow)}}).empty();
    }
    if(flags[0]!=fired(13) || cells[0].voltage_v()[0]!=axial.network().voltage_v()[13]) return 4;
    sensor[t]=fired(5); pair=fired(3); other=fired(19);
    if(pair) slow=1.;
    muscles.Step(spikes,f.impulse,f.a1_currents,f.thoracic);
    tension=muscles.tension();
    MobileCast::Waves waves{};
    const auto& thorax=muscles.last_premotor_segments();
    std::copy(thorax.begin(),thorax.end(),waves.begin());
    for(int i=0;i<6;++i) {
      waves[3+i]=fired(axial.forward_ids()[i]);
      if(waves[3+i]!=x[39+i]) return 5;
    }
    cast.End(waves);
    std::copy_n(x,39,pose.begin());
    std::cout.write(reinterpret_cast<const char*>(flags),sizeof(flags));
  }
}
