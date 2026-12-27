// Compare muscle controls only while both loops have a common physical history.
#include "research_loop.hpp"
#include <iostream>

namespace {
using namespace oraclarva;
struct Replay {
  MobileCast cast;
  MobileAxial axial;
  MobileFeedback feedback;
  MobileMuscles muscles;
  MobileFeedback::Segments tension{};
  explicit Replay(const std::string& p)
    : cast(p+"/cast"), axial(LoadParityFixture(p+"/axial"),p+"/axial.bridge"),
      feedback(p+"/axial.feedback"), muscles(p) {}

  void advance(const double* x, const MobileFeedback::Pose& pose, bool original, bool swap=false) {
    auto count=[&](int j){return static_cast<std::int64_t>(x[j+46]);};
    auto frame=cast.Begin({count(swap ? 1 : 0),count(swap ? 0 : 1),count(4)});
    auto spikes=axial.StepWithFeedback({count(2),count(3),count(4)},feedback,pose,tension,std::move(frame.axial));
    muscles.Step(spikes,frame.impulse,frame.a1_currents,frame.thoracic);
    tension=muscles.tension();
    MobileCast::Waves waves{};
    const auto& thorax=muscles.last_premotor_segments();
    std::copy(thorax.begin(),thorax.end(),waves.begin());
    for (int i=0;i<6;++i) {
      waves[i+3]=std::find(spikes.begin(),spikes.end(),axial.forward_ids()[i])!=spikes.end();
      if (original && !swap && waves[i+3]!=x[39+i]) throw std::runtime_error("wave mismatch");
    }
    for (int i=0;i<2;++i)
      if (original && frame.cast[i]!=x[51+i]) throw std::runtime_error("cast mismatch");
    cast.End(waves);
  }
};
}

int main(int argc,char** argv) {
  const bool swap=argc==4 && std::string(argv[3])=="--swap-steering";
  if (argc!=3 && !swap) return 2;
  Replay original(argv[1]), shared(argv[2]);
  auto pose=oraclarva::MobileMujoco(argv[1]).PositionsMeters();
  int diff=-1;
  for (int t=0;t<20000;++t) {
    double x[53];
    if (!std::cin.read(reinterpret_cast<char*>(x),sizeof(x))) return 3;
    original.advance(x,pose,true);
    if (diff<0) {
      shared.advance(x,pose,swap,swap);
      if (original.muscles.controls()!=shared.muscles.controls()) diff=t;
    }
    std::copy_n(x,39,pose.begin());
  }
  std::cout << diff << '\n';
}
