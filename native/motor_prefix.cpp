#include "motor_prefix.hpp"

int main(int argc, char** argv) {
  const bool blank=argc==4 && std::string(argv[3])=="blank";
  if (argc!=2 && argc!=3 && !blank) return 2;
  // Optional bit set of varying inputs. Split PDM cast and SEZ in this mode.
  const bool split = argc>=3;
  const int last = split ? 31 : 15;
  const int varying = split ? std::stoi(argv[2]) : last;
  if (varying<0 || varying>last) return 2;
  std::vector<Motor> motors;
  for (int i=0;i<=last;++i) motors.emplace_back(argv[1]);
  auto pose = oraclarva::MobileMujoco(argv[1]).PositionsMeters();
  int first[5] = {-1,-1,-1,-1,-1};
  int mismatch[32] = {};
  for (int t=0;t<20000;++t) {
    Row rows[2];
    if (!std::cin.read(reinterpret_cast<char*>(rows),sizeof(rows))) return 3;
    for (int j=0;j<5;++j) {
      const int bits = (split && j==4) ? 24 : 1<<std::max(0,j-1);
      if (rows[0][46+j]!=rows[1][46+j] && (varying & bits)!=bits) return 4;
    }
    for (int mask=0;mask<=last;++mask) {
      if (first[0]>=0 && mask!=0 && mask!=last) continue;
      if (mask!=last && (mask & ~varying)) continue;
      Row mixed = rows[mask==last];
      for (int j=0;j<5;++j)
        mixed[46+j] = rows[(mask >> std::max(0,j-1)) & 1][46+j];
      const auto sez = rows[(mask >> (split ? 4 : 3)) & 1][50];
      motors[mask].Step(mixed,pose,mask==0 || (mask==last && !blank),static_cast<std::int64_t>(sez));
    }
    const auto& a = motors[0].muscles;
    const auto& b = motors[last].muscles;
    if (first[0]<0) {
      for (int j=0;j<=last;++j) {
        if (motors[j & varying].muscles.controls()!=a.controls()) mismatch[j]|=1;
        if (motors[j & varying].muscles.controls()!=b.controls()) mismatch[j]|=2;
      }
      if (a.controls()!=b.controls()) first[0]=t;
    }
    if (first[1]<0 && a.thoracic_spikes()!=b.thoracic_spikes()) first[1]=t;
    if (first[2]<0 && a.abdominal()!=b.abdominal()) first[2]=t;
    if (first[3]<0 && a.spike_ms()!=b.spike_ms()) first[3]=t;
    if (blank && first[0]>=0) break;
    if (!std::equal(rows[0].begin(),rows[0].begin()+39,rows[1].begin())) {
      first[4]=t;
      break;
    }
    std::copy_n(rows[0].begin(),39,pose.begin());
  }
  for (int x:first) std::cout << x << ' ';
  for (int j=0;j<=last;++j) std::cout << mismatch[j] << ' ';
  std::cout << '\n';
}
