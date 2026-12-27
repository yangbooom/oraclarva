// Read matched pulse and blank intervals from identical pre-stimulus states.
#include "mobile_brain.hpp"
#include <fstream>
#include <iostream>
using namespace oraclarva;
int main(int argc,char** argv) {
  if(argc!=5) return 2;
  int start=std::stoi(argv[3]),lag=std::stoi(argv[4]);
  if(start<0 || start>18000 || lag<0 || lag>=2000) return 3;
  std::string dir=argv[1];
  MobileOdorLoop prefix(argv[2],dir+"/brain.orn");
  std::array<std::size_t,48> mb;
  std::ifstream file(dir+"/mbon.txt");
  for(auto& i:mb) if(!(file>>i)) return 4;
  for(int t=0;t<start;++t) prefix.Advance(.5,.5);
  std::vector<std::uint32_t> reference[2];
  for(int offset:{0,lag}) {
    if(offset) for(int t=0;t<lag;++t) prefix.Advance(.5,.5);
    for(int arm:{0,1,2}) {
      auto b=prefix;
      b.onset_arm=arm==2?3:2;
      b.SetPulseClock((arm==1?lag:0)-offset);
      std::array<std::int64_t,48> totals{};
      for(int t=1;t<=2000;++t) {
        b.Advance(.5,.5);
        for(int j=0;j<48;++j) totals[j]+=b.brain().counts().at(mb[j]);

      }
      if(arm==2) {
        if(!b.pulse_events().empty()) return 6;
      } else if(!offset) {
        if(b.pulse_events().empty()) return 7;
        reference[arm]=b.pulse_events();
      } else if(reference[arm]!=b.pulse_events()) return 8;
      std::cout.write(reinterpret_cast<char*>(totals.data()),sizeof(totals));
    }
  }
  return std::cout.good()?0:7;
}
