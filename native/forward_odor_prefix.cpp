#include "motor_prefix.hpp"

// Hold the measured input pose and all non-forward signals at omission.
int main(int argc, char** argv) {
  if (argc != 3) return 2;
  const int stop = std::stoi(argv[2]);
  if (stop < 0 || stop >= 20000) return 3;
  auto pose = MobileMujoco(argv[1]).PositionsMeters();
  std::vector<Motor> arms;
  for (int i=0; i<5; ++i) arms.emplace_back(argv[1]);
  int first[5] = {-1,-1,-1,-1,-1};
  for (int t=0; t<=stop; ++t) {
    Row rows[2];
    double alternate[2];
    if (!std::cin.read(reinterpret_cast<char*>(rows),sizeof(rows)) ||
        !std::cin.read(reinterpret_cast<char*>(alternate),sizeof(alternate))) return 4;
    for (int i=0; i<5; ++i) {
      auto row = rows[i==4];
      if (i==1) row[49]=rows[1][49];
      if (i==2 || i==3) row[49]=alternate[i-2];
      arms[i].Step(row,pose,i==0 || i==4,static_cast<int64_t>(row[50]));
    }
    auto changed = [&](int i,int j,int k) {
      if (first[k]<0 && arms[i].muscles.controls()!=arms[j].muscles.controls()) first[k]=t;
    };
    changed(0,1,0);
    changed(2,3,1);
    changed(0,2,2);
    changed(1,3,3);
    changed(1,4,4);
    std::copy_n(rows[0].begin(),39,pose.begin());
  }
  for (int t : first) std::cout << t << ' ';
}
