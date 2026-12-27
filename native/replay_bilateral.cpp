// Replay each archived trial against its own pre-step poses.
#include "research_loop.hpp"
#include <iostream>
using namespace oraclarva;

int main(int argc,char** argv) {
  if (argc!=4) return 2;
  const std::string d=argv[1];
  const bool g=std::string(argv[2])=="1", s=std::string(argv[3])=="1";
  MobileCast cast(d+"/cast");
  MobileAxial axial(LoadParityFixture(d+"/axial"),d+"/axial.bridge");
  MobileFeedback feedback(d+"/axial.feedback");
  MobileMuscles muscles(d);
  MobileFeedback::Segments tension{};
  auto pose=MobileMujoco(d).PositionsMeters();
  for (int t=0;t<40000;++t) {
    std::array<double,54> x{};
    if (!std::cin.read(reinterpret_cast<char*>(x.data()),sizeof(x))) return 3;
    auto count=[&](int i){return static_cast<std::int64_t>(x[46+i]);};
    auto frame=cast.Begin({count(0),count(1),g?count(4):0});
    std::array<double,24> out{};
    out[0]=count(0)!=count(1);
    out[1]=!frame.a1_currents.empty();
    out[2]=!frame.thoracic.empty();
    out[3]=!frame.axial.empty();
    auto spikes=axial.StepWithFeedback({count(2),count(3),s?count(4):0},
                                        feedback,pose,tension,std::move(frame.axial));
    muscles.Step(spikes,frame.impulse,frame.a1_currents,frame.thoracic);
    tension=muscles.tension();
    std::array<bool,498> fired{};
    for (auto id:spikes) fired.at(id)=true;
    for (auto id:muscles.thoracic_spikes()) fired.at(344+id)=true;
    if (fired[43]!=x[53] || frame.cast[0]!=x[51] || frame.cast[1]!=x[52]) return 4;
    MobileCast::Waves waves{};
    const auto& thorax=muscles.last_premotor_segments();
    std::copy(thorax.begin(),thorax.end(),waves.begin());
    for (int i=0;i<6;++i) {
      waves[i+3]=fired.at(axial.forward_ids()[i]);
      if (waves[i+3]!=x[39+i]) return 5;
    }
    cast.End(waves);
    const auto& ids=muscles.motor_ids();
    const auto& u=muscles.controls();
    for (int j=0;j<10;++j) for (int k=46*j;k<46*j+23;++k) {
      out[4+j]+=fired.at(ids[k])!=fired.at(ids[k+23]);
      out[14+j]=std::max(out[14+j],std::abs(u[k]-u[k+23]));
    }
    std::copy_n(x.begin(),39,pose.begin());
    std::cout.write(reinterpret_cast<const char*>(out.data()),sizeof(out));
  }
  return std::cout.good()?0:1;
}
