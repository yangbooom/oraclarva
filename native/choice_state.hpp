#pragma once
// Axial factorial on measured poses with endogenous tension in each copy.
#include "research_loop.hpp"
#include <iostream>
using namespace oraclarva;
struct ChoiceState {
  MobileCast cast;
  MobileAxial axial;
  MobileFeedback feedback;
  MobileMuscles muscles;
  MobileFeedback::Segments tension{};
  explicit ChoiceState(const std::string& d):cast(d+"/cast"),
    axial(LoadParityFixture(d+"/axial"),d+"/axial.bridge"),
    feedback(d+"/axial.feedback"),muscles(d){}
  void step(const double* x,const MobileFeedback::Pose& pose,int mask) {
    auto c=[&](int i,int bit){return static_cast<std::int64_t>(x[46+i+((mask&bit)?5:0)]);};
    auto f=cast.Begin({c(0,8),c(1,8),c(4,8)});
    auto spikes=axial.StepWithFeedback({c(2,1),c(3,2),c(4,4)},
      feedback,pose,tension,std::move(f.axial));
    muscles.Step(spikes,f.impulse,f.a1_currents,f.thoracic);
    tension=muscles.tension();
    MobileCast::Waves waves{};
    auto& thorax=muscles.last_premotor_segments();
    std::copy(thorax.begin(),thorax.end(),waves.begin());
    auto fired=[&](std::size_t i){return std::find(spikes.begin(),spikes.end(),i)!=spikes.end();};
    for(int j=0;j<6;++j) {
      waves[3+j]=fired(axial.forward_ids()[j]);
      if(mask==0 && waves[3+j]!=x[39+j]) throw std::runtime_error("wave");
    }
    cast.End(waves);


  }
};
