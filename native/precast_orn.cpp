#include "research_loop.hpp"
#include <cstdio>
#include <cstring>
#include <fstream>
using namespace oraclarva;
int arm, receptor[65536]{};
unsigned char events[3][10][6][3]{};
int main(int, char** argv) {
  std::string dir(argv[1]);
  ResearchLoop loop(dir);
  MobileOdorLoop negative(dir+"/brain.olb",dir+"/brain.orn"), positive(dir+"/brain.olb",dir+"/brain.orn");
  std::ifstream f(dir+"/brain.orn",std::ios::binary);
  f.seekg(44);
  for(int side=0;side<2;++side){
    unsigned n,id;
    f.read(reinterpret_cast<char*>(&n),4);
    if(n!=3) return 2;
    for(int j=0;j<3;++j){
      f.read(reinterpret_cast<char*>(&id),4);
      if(!f || id>=65536 || receptor[id]) return 3;
      receptor[id]=1+side*3+j;
      std::fwrite(&id,4,1,stdout);
    }
  }
  for(int t=0;t<std::stoi(argv[2]);++t){
    std::memset(events,0,sizeof(events));
    const auto l=loop.body().HeadSurfaceMeters(true)[1],r=loop.body().HeadSurfaceMeters(false)[1];
    ResearchLoop::Timing timing{};
    arm=0;
    auto trace=loop.Step(.5,0,0,{},nullptr,&timing);
    std::fwrite(trace.data(),8,46,stdout);
    std::fwrite(timing.data(),8,7,stdout);
    for(auto* odor : {&negative,&positive}){
      const double k=++arm==1?-5000.:5000.;
      double c[]={std::clamp(.5+k*l,0.,1.),std::clamp(.5+k*r,0.,1.)};
      auto counts=odor->Advance(c[0],c[1]);
      if(!std::equal(counts.begin(),counts.end(),timing.begin())) return 4;
      if(std::memcmp(events[0],events[arm],sizeof(events[0]))) return 5;
      std::fwrite(c,8,2,stdout);
      for(auto side:odor->sensory()) std::fwrite(side.data(),8,3,stdout);
    }
    std::fwrite(events[0],1,sizeof(events[0]),stdout);
  }
}
