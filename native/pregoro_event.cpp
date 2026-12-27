// Replay to the observed first missing A6 spike on a common input pose.
#include "motor_prefix.hpp"

int main(int argc, char** argv) {
  if (argc!=2) return 2;
  std::vector<Motor> arms;
  for (int i=0;i<4;++i) arms.emplace_back(argv[1]);
  auto pose=MobileMujoco(argv[1]).PositionsMeters();
  for (int t=0;t<=9812;++t) {
    Row rows[2];
    if (!std::cin.read(reinterpret_cast<char*>(rows),sizeof(rows))) return 3;
    for(int i=0;i<4;++i){
      auto row=rows[i%2];
      if (i>=2 && t==9807) row[49]=rows[1-i%2][49];
      const bool fired=arms[i].Step(row,pose,i<2,static_cast<std::int64_t>(row[50]));
      if(t<9812 && arms[i].muscles.controls()!=arms[0].muscles.controls()) return 4;
      if(t==9812){
        auto& ax=arms[i].axial;
        auto id=ax.forward_ids()[5];
        std::cout<<fired<<' '<<ax.network().voltage_v()[id]<<' ';
      }
    }
    std::copy_n(rows[0].begin(),39,pose.begin());
  }
}
