// Only the positive odor event key varies. Background draws retain the host key.
#include "mobile_brain.hpp"
#include <fstream>
#include <iostream>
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
  std::vector<std::array<double,2>> c(start+2000);
  for(auto& pair:c) if(!std::cin.read(reinterpret_cast<char*>(pair.data()),sizeof(pair))) return 5;
  for(int t=0;t<start;++t) prefix.Advance(c[t][0],c[t][1]);
  if(!prefix.pulse_events().empty()) return 6;
#ifdef ORACLARVA_NATIVE_KEY_ONLY
  for(int key:{0,6}) {
#else
  for(int key=0;key<7;++key) {
#endif
    auto b=prefix;
#ifndef ORACLARVA_NATIVE_KEY_ONLY
    b.SetPulseSeed(key%6);
#endif
    std::array<std::int64_t,53> totals{};
    for(int t=start;t<start+2000;++t) {
      auto counts=key==6?b.Advance(c[0][0],c[0][1]):b.Advance(c[t][0],c[t][1]);
      for(int j=0;j<5;++j) totals[j]+=counts[j];
      for(int j=0;j<48;++j) totals[j+5]+=b.brain().counts().at(mb[j]);
    }
    const auto& events=b.pulse_events();
    if(key==6 && !events.empty()) return 7;

    std::cout.write(reinterpret_cast<char*>(totals.data()),sizeof(totals));
#ifndef ORACLARVA_NATIVE_KEY_ONLY
    std::int64_t n=events.size();
    std::cout.write(reinterpret_cast<char*>(&n),sizeof(n));
    if(n) std::cout.write(reinterpret_cast<const char*>(events.data()),n*sizeof(events[0]));
#endif
  }
  return std::cout.good()?0:8;
}
