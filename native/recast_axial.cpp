// Offline validation of axial spike timing on archived poses and brain counts.
#include "research_loop.hpp"
#include <iostream>
int main(int argc,char** argv) {
  using namespace oraclarva;
  if(argc!=2) return 2;
  const std::string dir=argv[1];
  MobileCast cast(dir+"/cast");
  MobileAxial axial(LoadParityFixture(dir+"/axial"),dir+"/axial.bridge");
  MobileFeedback feedback(dir+"/axial.feedback");
  MobileMuscles muscles(dir);
  MobileFeedback::Segments tension{};
  auto pose=MobileMujoco(dir).PositionsMeters();
#ifdef ORACLARVA_SQUARE_AXIAL
  for(int t=0;t<11000;++t) {
#else
  for(int t=0;t<20000;++t) {
#endif
    double x[53];
    if(!std::cin.read(reinterpret_cast<char*>(x),sizeof(x))) return 3;
    auto c=[&](int i){return static_cast<std::int64_t>(x[i+46]);};
    auto f=cast.Begin({c(0),c(1),c(4)});
    auto spikes=axial.StepWithFeedback({c(2),c(3),c(4)},feedback,pose,tension,std::move(f.axial));
    muscles.Step(spikes,f.impulse,f.a1_currents,f.thoracic);
    tension=muscles.tension();
    MobileCast::Waves waves{};
    auto& thorax=muscles.last_premotor_segments();
    std::copy(thorax.begin(),thorax.end(),waves.begin());
    auto fired=[&](std::size_t id){return std::find(spikes.begin(),spikes.end(),id)!=spikes.end();};
    for(int i=0;i<6;++i) {
      waves[3+i]=fired(axial.forward_ids()[i]);
      if(waves[3+i]!=x[39+i]) return 4;
    }
#ifdef ORACLARVA_SQUARE_AXIAL
    if((f.cast[0] || f.cast[1])!=x[45]) return 5;
#else
    if(f.cast[0]!=x[51] || f.cast[1]!=x[52]) return 5;
#endif
    cast.End(waves);
    std::copy_n(x,39,pose.begin());
#ifdef ORACLARVA_WALL_OBSERVER
    auto row=feedback.wall_log;
    const double spike=fired(9);
    std::cout.write(reinterpret_cast<const char*>(&spike),sizeof(spike));
#elif defined(ORACLARVA_SQUARE_AXIAL)
    std::array<unsigned char,44> row{};
    for(auto j:spikes) if(j<row.size()) row[j]=1;
#elif defined(ORACLARVA_A1_OBSERVER)
    const double row[]={double(fired(5)),double(fired(13)),double(fired(14)),
                        axial.network().voltage_v()[5]};
#elif defined(ORACLARVA_RESTART_OBSERVER)
    const unsigned char row[]={fired(18),fired(9),fired(17),fired(43),fired(3),fired(23),fired(10)};
#else
    const unsigned char row[]={fired(43),fired(2),fired(3),fired(17),fired(18)};
#endif
    std::cout.write(reinterpret_cast<const char*>(&row),sizeof(row));
  }
}
