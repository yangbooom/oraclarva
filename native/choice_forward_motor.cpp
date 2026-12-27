#include "choice_state.hpp"
#include <iomanip>
int main(int argc,char** argv) {
  if(argc!=5) return 2;
  const int start=std::stoi(argv[2]), stop=std::stoi(argv[3]), ref=std::stoi(argv[4]);
  if(start<0 || start>=stop || stop>20000 || ref<0 || ref>6 || ref%2) return 3;
  auto pose=MobileMujoco(argv[1]).PositionsMeters();
  ChoiceState original(argv[1]);
  std::vector<ChoiceState> v;
  double common=0, specific=0;
  int first=-1;
  for(int t=0;t<stop;++t) {
    double row[59];
    if(!std::cin.read(reinterpret_cast<char*>(row),sizeof(row))) return 4;
    if(t==start) v.assign(8,original);
    original.step(row,pose,0);
    if(t>=start) {
      for(int j=0;j<8;++j) {
        double x[56]{};
        std::copy_n(row,51,x);
        x[54]=row[51+j];
        v[j].step(x,pose,2);
      }
      if(v[ref].muscles.controls()!=original.muscles.controls()) return 5;
      if(first<0 && v[ref+1].muscles.controls()!=original.muscles.controls()) first=t;
      for(size_t k=0;k<original.muscles.controls().size();++k) {
        auto delta=[&](int j){return v[j].muscles.controls()[k]-v[j+1].muscles.controls()[k];};
        const double a=delta(0)-delta(4), b=delta(2)-delta(6);
        common+=std::abs(a+b)*.5;
        specific+=std::abs(a-b)*.5;
      }
    }
    std::copy_n(row,39,pose.begin());
  }
  std::cout<<std::setprecision(17)<<common<<" "<<specific<<" "<<first<<"\n";
}
