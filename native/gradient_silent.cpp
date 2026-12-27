#include "motor_prefix.hpp"
#include <iomanip>

int main(int argc,char** argv) {
  if(argc!=2) return 2;
  std::string dir=argv[1];
  const double threshold=LoadParityFixture(dir+"/cast.steer").config.v_threshold_v;
  Motor a(dir),b(dir);
  auto pose=MobileMujoco(dir).PositionsMeters();
  std::vector<std::size_t> u,v;
  std::map<std::size_t,int> counts;
  double margin=1.,peak=0.;
  int steering=0,axial=0,cast=0,gate=0,thorax=0;
  std::vector<int> events,arrivals;
  for(int t=0;t<20000;++t) {
    Row x[2];
    if(!std::cin.read(reinterpret_cast<char*>(x),sizeof(x))) return 3;
    a.Step(x[0],pose,true,x[0][50],&u);
    b.Step(x[1],pose,true,x[1][50],&v);
    if(a.muscles.controls()!=b.muscles.controls() ||
       !std::equal(x[0].begin(),x[0].begin()+39,x[1].begin())) return 4;
    std::copy_n(x[0].begin(),39,pose.begin());
    gate+=a.cast.gate()!=b.cast.gate();
    for(int i=0;i<2;++i) {
      if(a.cast.last_cast()[i]!=b.cast.last_cast()[i]) return 5;
      if(a.cast.last_cast()[i]) {++cast; continue;}
      double p=a.cast.steering().voltage_v()[8+i],q=b.cast.steering().voltage_v()[8+i];
      if(p==q) continue;
      ++steering;
      margin=std::min(margin,threshold-std::max(p,q));
      peak=std::max(peak,std::abs(p-q));
    }
    axial+=a.axial.network().voltage_v()!=b.axial.network().voltage_v();
    thorax+=a.muscles.thoracic_spikes()!=b.muscles.thoracic_spikes();
    auto hit=[](const auto& spikes,int id) {
      return std::find(spikes.begin(),spikes.end(),id)!=spikes.end();
    };
    if(hit(u,43)!=hit(v,43)) events.push_back(t);
    for(auto [id,delay]:{std::pair{0,0},std::pair{9,570},std::pair{10,600}}) {
      if(hit(u,id)!=hit(v,id)) return 6;
      if(hit(u,id) && t+delay<20000) arrivals.push_back(t+delay);
    }
    for(auto i:u) if(std::find(v.begin(),v.end(),i)==v.end()) ++counts[i];
    for(auto i:v) if(std::find(u.begin(),u.end(),i)==u.end()) ++counts[i];
  }
  std::cout<<std::setprecision(15)<<gate<<' '<<steering<<' '<<cast<<' '<<peak*1000<<' '<<margin*1000<<' '<<axial<<' '<<thorax;
  for(auto [i,n]:counts) std::cout<<' '<<i<<' '<<n;
  std::sort(arrivals.begin(),arrivals.end());
  std::cout<<" |";
  for(int t:events) {
    auto next=std::lower_bound(arrivals.begin(),arrivals.end(),t);
    std::cout<<' '<<t<<' '<<(next==arrivals.end() ? -1 : *next-t);
  }
}
