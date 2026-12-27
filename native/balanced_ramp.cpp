#include "mobile_brain.hpp"
#include <fstream>
#include <iostream>
using namespace oraclarva;
int main(int argc,char** argv) {
  const bool record=argc==6 && std::string(argv[5])=="kc";
  if(argc!=5 && !record) return 2;
  int start=std::stoi(argv[3]),lag=std::stoi(argv[4]);
  if(start<0 || start>18000 || lag<0 || lag>(record?2000:1999)) return 3;
  std::string dir=argv[1];
  MobileOdorLoop prefix(argv[2],dir+"/brain.orn");
  std::array<std::size_t,48> mb;
  std::ifstream file(dir+"/mbon.txt");
  for(auto& i:mb) if(!(file>>i)) return 4;
  std::vector<std::array<double,2>> c(start+2000);
  for(auto& pair:c) if(!std::cin.read(reinterpret_cast<char*>(pair.data()),sizeof(pair))) return 5;
  for(int t=0;t<start;++t) prefix.Advance(c[t][0],c[t][1]);
  std::array<std::size_t,222> kc;
  if(record) {
    std::ifstream cells(dir+"/kc.txt");
    for(auto& id:kc) if(!(cells>>id)) return 8;
  }
  for(int arm=0;arm<(record?6:5);++arm) {
    auto b=prefix;
    b.factor_mask=arm==5?0:5;
    std::array<std::array<std::int32_t,222>,40> bins{};
    std::array<std::int64_t,48> totals{};
    for(int t=start;t<start+2000;++t) {
      bool early=t<start+lag;
      b.onset_arm=(arm==4 || (arm==1 && early))?3:(arm==5 || arm==3 || (arm==2 && early))?0:2;
      b.Advance(c[t][0],c[t][1]);
      bool high=std::min(b.sensory()[0][1],b.sensory()[1][1])*48000.>=150.;
      if((early && high) || (t==start+lag && !high)) return 6;
      if(record) for(int j=0;j<222;++j)
        bins[(t-start)/50][j]+=b.brain().counts().at(kc[j]);
      for(int j=0;j<48;++j) totals[j]+=b.brain().counts().at(mb[j]);
    }
    if(record) std::cout.write(reinterpret_cast<char*>(bins.data()),sizeof(bins));
    std::cout.write(reinterpret_cast<char*>(totals.data()),sizeof(totals));
  }
  return std::cout.good()?0:7;
}
