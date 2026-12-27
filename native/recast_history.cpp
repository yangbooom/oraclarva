// Host-only assay. Fork before the final sensory-history window.
#include "mobile_brain.hpp"
#include "mobile_cast.hpp"
#include <iostream>
bool neutral=false;
int added=0, suppressed=0;
int main(int argc,char** argv) {
  if(argc!=5) return 2;
  const int start=std::stoi(argv[3]), stop=std::stoi(argv[4]);
  if(start<1 || stop>20000 || stop<=start) return 3;
  std::vector<std::array<double,2>> c(stop);
  if(!std::cin.read(reinterpret_cast<char*>(c.data()),stop*sizeof(c[0]))) return 4;
  const std::string dir=argv[1];
  oraclarva::MobileOdorLoop brain(argv[2],dir+"/brain.orn");
  oraclarva::MobileCast cast(dir+"/cast");
  auto step=[&](auto& b,auto& detector,int t){
    added=suppressed=0;
    auto n=b.Advance(c[t][0],c[t][1]);
    auto f=detector.Begin({n[0],n[1],n[4]});
    std::int64_t row[]={n[0],n[1],n[2],n[3],n[4],f.cast[0],f.cast[1],added,suppressed};
    std::cout.write(reinterpret_cast<char*>(row),sizeof(row));
    detector.End({});
  };
  for(int t=0;t<start;++t) step(brain,cast,t);
  for(int i=0;i<3;++i) {
    auto b=brain;
    auto d=cast;
    neutral=i==2;
    for(int t=start;t<stop;++t) step(b,d,i==1 ? start-1 : t);
  }
  return std::cout.good()?0:5;
}
