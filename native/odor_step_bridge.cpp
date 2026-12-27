// Cross measured descending streams, leaving the body disconnected.
#include "mobile_cast.hpp"
#include <iostream>
int main(int argc,char** argv) {
  if(argc!=4) return 2;
  for(int arm=0;arm<4;++arm) {
    oraclarva::MobileCast cast(argv[1]);
    for(int t=0;t<3000;++t) {
      std::int64_t c[3];
      if(!std::cin.read(reinterpret_cast<char*>(c),sizeof(c))) return 3;
      auto f=cast.Begin({c[0],c[1],c[2]});
      const auto& v=cast.steering().voltage_v();
      double row[]={v[0],v[1],v[8],v[9],double(f.cast[0]),double(f.cast[1]),0.,0.};
      for(int side=0;side<2;++side) {
        auto it=f.a1_currents.find(std::stoul(argv[2+side]));
        if(it!=f.a1_currents.end()) row[6+side]=it->second;
      }
      std::cout.write(reinterpret_cast<char*>(row),sizeof(row));
      cast.End({});
    }
  }
}
