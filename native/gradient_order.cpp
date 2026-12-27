#include "motor_prefix.hpp"

// Rows are paired (-,+), then gap (-,+). Each follows its own measured pose.
int main(int argc,char** argv) {
  if (argc!=2) return 2;
  std::vector<Motor> motors;
  motors.reserve(4);
  for (int i=0;i<4;++i) motors.emplace_back(argv[1]);
  const auto initial=oraclarva::MobileMujoco(argv[1]).PositionsMeters();
  auto pose=std::array{initial,initial,initial,initial};
  const int edges[][2]={{0,1},{2,3},{0,2},{1,3}};
  int first[]={20000,20000,20000,20000};
  for(int t=0;t<20000;++t) {
    Row rows[4];
    if(!std::cin.read(reinterpret_cast<char*>(rows),sizeof(rows))) return 3;
    for(int i=0;i<4;++i) {
      motors[i].Step(rows[i],pose[i],true,static_cast<std::int64_t>(rows[i][50]));
      std::copy_n(rows[i].begin(),39,pose[i].begin());
    }
    for(int e=0;e<4;++e) {
      const auto [a,b]=edges[e];
      if(first[e]==20000 && motors[a].muscles.controls()!=motors[b].muscles.controls())
        first[e]=t;
      if(first[e]==20000 && pose[a]!=pose[b]) return 4;
    }
  }
  for(int t:first) std::cout<<t<<' ';
}
