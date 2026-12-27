// Single seed, baseline and candidate advanced serially. No timing claims.
#include "mobile_touch.hpp"
#include "research_two_site.hpp"
#include "research_state_compare.hpp"
#include <iostream>

namespace {
template<class T> bool Equal(const T& x,const T& y) {
  return x.size()==y.size() && !std::memcmp(x.data(),y.data(),x.size()*sizeof(typename T::value_type));
}
bool SameBrain(const oraclarva::ResearchLoop& a,const oraclarva::ResearchLoop& b) {
  const auto& x=a.diagnostic_odor().brain();
  const auto& y=b.diagnostic_odor().brain();
  return Equal(x.counts(),y.counts()) && Equal(x.voltage(),y.voltage()) &&
         Equal(x.conductance(),y.conductance()) && Equal(x.refractory(),y.refractory()) &&
         Equal(x.ring(),y.ring()) && Equal(x.background_next(),y.background_next()) &&
         Equal(a.diagnostic_odor().sensory(),b.diagnostic_odor().sensory()) &&
         a.emitted_mdn()==b.emitted_mdn() && a.last_mdn()==b.last_mdn();
}
}  // namespace
int main(int argc,char** argv) {
  if (argc!=2 || mjcb_control) return 2;
  oraclarva::ResearchLoop base(argv[1]), candidate(argv[1]);
  candidate.body().EnableTwoSite();
  const oraclarva::MobileTouch touch(std::cin);
  for(int ms=0;ms<40000;++ms) {
    bool ax=false, bx=false;
    const auto& input=touch.At(ms);
    auto x=base.Step(0.,0.,0.,input,&ax);
    auto y=candidate.Step(0.,0.,0.,input,&bx);
    if(!Equal(x,y) || ax!=bx || !SameBrain(base,candidate) ||
       !oraclarva::SameBodyState(base,candidate)) {
      std::cerr<<"Divergence after ms "<<ms+1<<'\n';
      return 1;
    }
    std::cout.write(reinterpret_cast<const char*>(y.data()),y.size()*sizeof(double));
  }
  return std::cout.good()?0:1;
}
