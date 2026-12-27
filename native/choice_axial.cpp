#include "choice_state.hpp"
int main(int argc,char** argv) {
  if(argc!=4) return 2;
  int start=std::stoi(argv[2]),stop=std::stoi(argv[3]);
  if(start<0 || stop<=start || stop>20000) return 3;
  auto pose=MobileMujoco(argv[1]).PositionsMeters();
  std::vector<ChoiceState> v;
  bool differs[8]{};
  v.reserve(9);
  v.emplace_back(argv[1]);
  for(int t=0;t<stop;++t) {
    double x[56];
    if(!std::cin.read(reinterpret_cast<char*>(x),sizeof(x))) return 4;
    if(t==start) for(int j=1;j<9;++j) v.push_back(v[0]);
    for(int j=0;j<int(v.size());++j) v[j].step(x,pose,j==8?15:j);
    if(t>=start) for(int j=1;j<=7;++j)
      differs[j] |= v[j].muscles.controls()!=v[8].muscles.controls();
    if(t>=start && v[0].muscles.controls()!=v[8].muscles.controls()) {
      std::cout<<t;
      for(int j=1;j<=7;++j)
        std::cout<<" "<<(!differs[j]);
      std::cout<<"\n";
      return 0;
    }
    std::copy_n(x,39,pose.begin());
  }
  return 6;
}
