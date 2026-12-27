// Axial factorial on measured poses with endogenous tension in each copy.
#include "research_loop.hpp"
#include <iostream>
using namespace oraclarva;
struct State {
  MobileCast cast;
  MobileAxial axial;
  MobileFeedback feedback;
  MobileMuscles muscles;
  MobileFeedback::Segments tension{};
  explicit State(const std::string& d):cast(d+"/cast"),
    axial(LoadParityFixture(d+"/axial"),d+"/axial.bridge"),
    feedback(d+"/axial.feedback"),muscles(d){}
  void step(const double* x,const MobileFeedback::Pose& pose,int mask) {
    auto c=[&](int i){return static_cast<std::int64_t>(x[i]);};
    auto f=cast.Begin({c(46),c(47),c(50)});
    auto spikes=axial.StepWithFeedback({c(48),c(mask&1?49:53),c(mask&2?50:54)},
      feedback,pose,tension,std::move(f.axial));
    muscles.Step(spikes,f.impulse,f.a1_currents,f.thoracic);
    tension=muscles.tension();
    MobileCast::Waves waves{};
    auto& thorax=muscles.last_premotor_segments();
    std::copy(thorax.begin(),thorax.end(),waves.begin());
    auto fired=[&](std::size_t i){return std::find(spikes.begin(),spikes.end(),i)!=spikes.end();};
    for(int j=0;j<6;++j) {
      waves[3+j]=fired(axial.forward_ids()[j]);
      if(mask==3 && waves[3+j]!=x[39+j]) throw std::runtime_error("wave");
    }
    cast.End(waves);
    unsigned char row[]={fired(43),fired(17),fired(18)};
    std::cout.write(reinterpret_cast<char*>(row),sizeof(row));
  }
};
int main(int argc,char** argv) {
  if(argc!=4) return 2;
  int start=std::stoi(argv[2]),stop=std::stoi(argv[3]);
  if(start<0 || stop<=start || stop>20000) return 3;
  auto pose=MobileMujoco(argv[1]).PositionsMeters();
  std::vector<State> v;
  v.reserve(4);
  v.emplace_back(argv[1]);
  for(int t=0;t<stop;++t) {
    double x[55];
    if(!std::cin.read(reinterpret_cast<char*>(x),sizeof(x))) return 4;
    if(t==start) for(int j=1;j<4;++j) v.push_back(v[0]);
    if(t<start) v[0].step(x,pose,3);
    else for(int j=0;j<4;++j) v[j].step(x,pose,j);
    std::copy_n(x,39,pose.begin());
  }
}
