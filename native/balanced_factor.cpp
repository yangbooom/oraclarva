// Branch once at the observed onset. Preserve adapted state and indexed draws.
#include "mobile_brain.hpp"
#include <iostream>
#include <fstream>
#include <cmath>
using namespace oraclarva;
int main(int argc,char** argv) {
  if(argc!=4) return 2;
  const int start=std::stoi(argv[3]);
  if(start<0 || start>18000) return 3;
  std::string dir=argv[1];
  MobileOdorLoop prefix(argv[2],dir+"/brain.orn");
  std::array<std::size_t,48> mb;
  std::ifstream file(dir+"/mbon.txt");
  for(auto& i:mb) if(!(file>>i)) return 4;
  std::vector<std::array<double,2>> input(start+2000);
  for(auto& c:input){
    if(!std::cin.read(reinterpret_cast<char*>(c.data()),sizeof(c))) return 5;
    for(double v:c) if(!(v>=0 && v<=1)) return 6;
  }
  for(int t=0;t<start;++t) prefix.Advance(input[t][0],input[t][1]);
  for(int mask=0;mask<8;++mask) {
    auto b=prefix;
    b.factor_mask=mask;
    std::array<std::int64_t,53> totals{};
    for(int t=start;t<start+2000;++t) {
      auto counts=b.Advance(input[t][0],input[t][1]);
      for(int j=0;j<5;++j) totals[j]+=counts[j];
      for(int j=0;j<48;++j) totals[5+j]+=b.brain().counts().at(mb[j]);
    }
    std::cout.write(reinterpret_cast<char*>(totals.data()),sizeof(totals));
  }
  return std::cout.good()?0:7;
}
