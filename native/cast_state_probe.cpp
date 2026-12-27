// Temporary host diagnostic. Recombine states just before the common suffix.
#include "probe_draw.hpp"
#include "mobile_brain.hpp"
#include "mobile_cast.hpp"
#include <iostream>
#include <array>
using namespace oraclarva;
int main(int,char** argv){
  const std::string root=argv[1];
  MobileOdorLoop a(argv[2],root+"/brain.orn"),b(argv[2],root+"/brain.orn");
  MobileCast ca(root+"/cast"),cb(root+"/cast");
  double data[20000][4];
  if(!std::cin.read((char*)data,sizeof(data))) return 2;
  for(int t=0;t<6456;++t){
    auto c=data[t];
    auto step=[&](auto& brain,auto& cast,int i){
      auto v=brain.Advance(c[i],c[i+1]);
      auto f=cast.Begin({v[0],v[1],v[4]});
      cast.End({});
      return f.cast==std::array<bool,2>{t==1172,false};
    };
    if(!step(a,ca,0)||!step(b,cb,2)) return 3;
  }
  double prior[20000][2];
  for(int m=0;m<4;++m){
    auto brain=(m&2)?b:a;
    brain.TakeSensory((m&1)?b:a);
    auto x=ca,y=cb;
    for(int t=6456;t<20000;++t){
      auto c=data[t]+2*(m&1);
      auto v=brain.Advance(c[0],c[1]);
      if(!(m&1)) for(int j=0;j<2;++j) prior[t][j]=brain.sensory()[j][1];
      const auto diff=t<16473 ? brain.Compare(prior[t],t) : -1;
      auto step=[&](auto& cast){
        auto f=cast.Begin({v[0],v[1],v[4]});
        cast.End({});
        return f.cast[0]+2*f.cast[1];
      };
      double row[]={double(v[0]),double(v[1]),double(v[4]),double(step(x)),double(step(y)),
                    brain.sensory()[0][1],brain.sensory()[1][1],x.gate(),y.gate(),double(diff)};
      std::cout.write((char*)row,sizeof(row));
    }
  }
}
