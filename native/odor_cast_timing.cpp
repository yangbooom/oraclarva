// Paired detector replay. Inputs are already delayed by the brain.
#include "mobile_cast.hpp"
#include <iostream>
using oraclarva::MobileCast;
int main(int argc,char** argv) {
  if(argc!=3) return 2;
  const int cut=std::stoi(argv[2]);
  std::vector<MobileCast> arms;
  for(int i=0;i<6;++i) arms.emplace_back(argv[1]);
  for(int t=0;t<20000;++t){
    MobileCast::Counts in[2];
    for(auto& x:in) if(!std::cin.read(reinterpret_cast<char*>(x.data()),3*sizeof(int64_t))) return 3;
    double row[8]{};
    for(int i=0;i<6;++i){
      auto x=in[i%2];
      if(i/2==1 || (i/2==2 && t>=cut)) x[2]=in[1-i%2][2];
      auto f=arms[i].Begin(x);
      row[i]=f.cast[0]+2*f.cast[1];
      if(i<2) row[6+i]=arms[i].gate();
      arms[i].End({});
    }
    std::cout.write(reinterpret_cast<char*>(row),sizeof(row));
  }
  return std::cout ? 0 : 4;
}
