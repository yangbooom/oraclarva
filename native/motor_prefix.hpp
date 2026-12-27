#pragma once
// Offline diagnostic. The common measured pose is valid only before divergence.
#include "research_loop.hpp"
#include <iostream>

namespace {
using namespace oraclarva;
using Row = std::array<double, 53>;
struct Motor {
  MobileCast cast;
  MobileAxial axial;
  MobileFeedback feedback;
  MobileMuscles muscles;
  MobileFeedback::Segments tension{};
  explicit Motor(const std::string& d)
      : cast(d+"/cast"), axial(LoadParityFixture(d+"/axial"),d+"/axial.bridge"),
        feedback(d+"/axial.feedback"), muscles(d) {}

  bool Step(const Row& row, const MobileFeedback::Pose& pose, bool check, std::int64_t sez, std::vector<std::size_t>* observed = nullptr) {
    auto count = [&](int i) { return static_cast<std::int64_t>(row[46+i]); };
    auto frame = cast.Begin({count(0),count(1),count(4)});
    const auto spikes = axial.StepWithFeedback({count(2),count(3),sez}, feedback,
                                                pose,tension,std::move(frame.axial));
    if (observed) *observed = spikes;
    muscles.Step(spikes,frame.impulse,frame.a1_currents,frame.thoracic);
    tension = muscles.tension();
    MobileCast::Waves waves{};
    const auto& thorax = muscles.last_premotor_segments();
    std::copy(thorax.begin(),thorax.end(),waves.begin());
    for (int i=0;i<6;++i) {
      waves[i+3] = std::find(spikes.begin(),spikes.end(),axial.forward_ids()[i]) != spikes.end();
      if (check && waves[i+3]!=row[39+i]) throw std::runtime_error("wave mismatch");
    }
    for (int i=0;i<2;++i)
      if (check && frame.cast[i]!=row[51+i]) throw std::runtime_error("cast mismatch");
    cast.End(waves);
    return waves[8];
  }
};
}

