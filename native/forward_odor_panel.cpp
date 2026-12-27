#include "motor_prefix.hpp"

// Shared feedback replay. Compare two training arms to omission within each odor.
int main(int argc,char** argv) {
  if(argc!=3) return 2;
  const int ref=std::stoi(argv[2]);
  if(ref!=0 && ref!=3) return 3;
  auto pose=MobileMujoco(argv[1]).PositionsMeters();
  std::vector<Motor> arms;
  for(int i=0;i<6;++i) arms.emplace_back(argv[1]);
  int first[4]={20000,20000,20000,20000};
  for(int t=0;t<20000;++t){
    Row row;
    double inputs[6];
    if(!std::cin.read(reinterpret_cast<char*>(row.data()),sizeof(row)) ||
       !std::cin.read(reinterpret_cast<char*>(inputs),sizeof(inputs))) return 4;
    if(inputs[ref]!=row[49]) return 5;
    for(int i=0;i<6;++i){
      row[49]=inputs[i];
      arms[i].Step(row,pose,i==ref,static_cast<int64_t>(row[50]));
      if(i%3 && arms[i].muscles.controls()!=arms[i-i%3].muscles.controls()){
        auto& v=first[(i/3)*2+(i%3)-1];
        if(v==20000) v=t;
      }
    }
    std::copy_n(row.begin(),39,pose.begin());
  }
  for(int v:first) std::cout<<v<<' ';
}
