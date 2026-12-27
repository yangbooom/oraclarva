#include "mobile_cast.hpp"
#include <iostream>
using oraclarva::MobileCast;
int main(int argc,char** argv){
  if(argc!=3) return 2;
  int start=std::stoi(argv[2]);
  if(start<1 || start>19000) return 3;
  std::vector<MobileCast::Counts> data(20000);
  for(auto& x:data) if(!std::cin.read(reinterpret_cast<char*>(x.data()),24)) return 4;
  for(int offset=0;offset<20000;offset+=1000){
    MobileCast model(argv[1]);
    int wait=1000, prior=0, hit=0;
    for(int t=0;t<start+1000;++t){
      auto x=data[t];
      x[2]=data[(t+offset)%20000][2];
      auto f=model.Begin(x);
      model.End({});
      if(f.cast[0] || f.cast[1]){
        if(t<start) ++prior;
        else { hit=1; wait=t-start+1; break; }
      }
    }
    std::cout<<hit<<" "<<wait<<" "<<(hit && prior==1)<<"\n";
  }
}
