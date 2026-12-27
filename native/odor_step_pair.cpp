// Fixed sensory histories. No physical trajectory and no movement commands.
#include "mobile_brain.hpp"
#include "mobile_cast.hpp"
#include <iostream>
int main(int argc,char** argv) {
  if(argc!=3) return 2;
  const std::string dir=argv[1];
  for(double delta : {150./48000.,.4225}) for(int sign : {-1,1}) {
    oraclarva::MobileOdorLoop brain(argv[2],dir+"/brain.orn");
    oraclarva::MobileCast cast(dir+"/cast");
    for(int t=0;t<3000;++t) {
      const double d=t<1000 ? 0. : sign*delta;
      const auto c=brain.Advance(.5-d,.5+d);
      const auto f=cast.Begin({c[0],c[1],c[4]});
      const std::int64_t row[]={c[0],c[1],c[2],c[3],c[4],f.cast[0],f.cast[1]};
      std::cout.write(reinterpret_cast<const char*>(row),sizeof(row));
      cast.End({});
    }
  }
  return std::cout.good()?0:3;
}
