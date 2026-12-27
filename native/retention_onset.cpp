#include "mobile_brain.hpp"
#include <iostream>
#include <fstream>
#include <cmath>
using namespace oraclarva;
int main(int argc,char** argv){
  bool clock_mode=argc==5 && std::string(argv[4])=="clock";
  if(argc!=4 && !clock_mode) return 2;
  int t0=std::stoi(argv[3]);
  if(t0<0 || t0>18000) return 3;
  std::string dir=argv[1];
  MobileOdorLoop prefix(argv[2],dir+"/brain.orn");
  std::array<std::size_t,48> mb;
  std::ifstream file(dir+"/mbon.txt");
  for(auto& i:mb) if(!(file>>i)) return 4;
  std::vector<std::array<double,2>> in(t0+2000);
  for(auto& c:in){
    if(clock_mode){ c={.5,.5}; continue; }
    if(!std::cin.read(reinterpret_cast<char*>(c.data()),sizeof(c))) return 5;
    for(double v:c) if(!(v>=0 && v<=1)) return 6;
  }
  for(int t=0;t<t0;++t){
    prefix.Advance(in[t][0],in[t][1]);
    const auto& s=prefix.sensory();
    if(std::min(s[0][1],s[1][1])*48000.>=150.) return 7;
  }
  for(int arm=clock_mode?2:0;arm<4;++arm){
    auto b=prefix;
    b.onset_arm=arm;
    std::array<int64_t,53> totals{};
    for(int t=t0;t<t0+2000;++t){
      b.Advance(in[t][0],in[t][1]);
      const auto& s=b.sensory();
      if(!clock_mode && t==t0 && std::min(s[0][1],s[1][1])*48000.<150.) return 8;
      for(int j=0;j<5;++j) totals[j]+=b.current_counts()[j];
      for(int j=0;j<48;++j) totals[5+j]+=b.brain().counts().at(mb[j]);
    }
    std::cout.write(reinterpret_cast<char*>(totals.data()),sizeof(totals));
  }
  return std::cout.good()?0:9;
}
