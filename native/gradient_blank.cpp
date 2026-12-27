#include "motor_prefix.hpp"
int main(int argc,char** argv) {
  if(argc!=2) return 2;
  Motor orig(argv[1]),blank(argv[1]);
  auto pose=oraclarva::MobileMujoco(argv[1]).PositionsMeters();
  for(int t=0;t<20000;++t) {
    Row x;
    if(!std::cin.read(reinterpret_cast<char*>(x.data()),sizeof(x))) return 3;
    Row y=x;
    if(!std::cin.read(reinterpret_cast<char*>(y.data()+46),7*sizeof(double))) return 4;
    orig.Step(x,pose,true,static_cast<std::int64_t>(x[50]));
    blank.Step(y,pose,false,static_cast<std::int64_t>(y[50]));
    if(orig.muscles.controls()!=blank.muscles.controls()) {
      std::cout<<t<<'\n';
      return 0;
    }
    std::copy_n(x.begin(),39,pose.begin());
  }
  std::cout<<20000<<'\n';
}
