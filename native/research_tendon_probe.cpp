// Host-only. The live loop always consumes MuJoCo's own tendon outputs.
#include "research_loop.hpp"
#include "research_two_site.hpp"
#include <chrono>
#include <cstring>
#include <iostream>
#include <iomanip>

namespace {
using namespace oraclarva::two_site;
Workspace workspace;  // This standalone sampler observes exactly one loop.
const auto& out=workspace.out;
constexpr int reps=12;
mjData* copy=nullptr;
int ticks=0, samples=0;
double timings[1000][4]{};
bool invalid=false;

bool Same(const mjData* d) {
  return !std::memcmp(d->ten_length,out.length,sizeof out.length) &&
         !std::memcmp(d->ten_J,out.jac,sizeof out.jac) &&
         !std::memcmp(d->ten_wrapadr,out.adr,sizeof out.adr) &&
         !std::memcmp(d->ten_wrapnum,out.count,sizeof out.count) &&
         !std::memcmp(d->wrap_obj,out.obj,sizeof out.obj) &&
         !std::memcmp(d->wrap_xpos,out.pos,sizeof out.pos);
}

void Observe(const mjModel* m,mjData* d) {
  if(invalid) return;
  if (!ticks && !workspace.Prepare(m)) {invalid=true; return;}
  workspace.Geometry(d);
  workspace.Jacobian(m,d);
  if(!Same(d)) {
    std::cerr<<"Mismatch at substep "<<ticks<<" length "<<std::memcmp(d->ten_length,out.length,sizeof out.length)
             <<" Jacobian "<<std::memcmp(d->ten_J,out.jac,sizeof out.jac)<<'\n';
    invalid=true; return;
  }
  if(ticks++%100!=0) return;
  if(!copy) copy=mj_makeData(m);
  if(!copy || !mj_copyData(copy,m,d)) {invalid=true;return;}
  for(int j=0;j<4;++j) {
    const int op=(j+samples)%4;
    auto start=std::chrono::steady_clock::now();
    for(int r=0;r<reps;++r) {
      if(op==0) mj_tendon(m,copy);
      if(op==1 || op==3) workspace.Geometry(copy);
      if(op==2 || op==3) workspace.Jacobian(m,copy);
      asm volatile("" ::: "memory");
    }
    const std::chrono::duration<double,std::micro> time=std::chrono::steady_clock::now()-start;
    timings[samples][op]=time.count()/reps;
    if(!Same(copy)) {invalid=true;return;}
  }
  ++samples;
}
}  // namespace

int main(int argc,char** argv) {
  if(argc!=2 || mjcb_control) return 2;
  oraclarva::ResearchLoop loop(argv[1]);
  mjcb_control=Observe;
  for(int i=0;i<10000 && !invalid;++i) {
    auto row=loop.Step();
    std::cout.write(reinterpret_cast<const char*>(row.data()),row.size()*sizeof(double));
  }
  mjcb_control=nullptr;
  if(copy) mj_deleteData(copy);
  if(invalid || ticks!=100000 || samples!=1000) return 1;
  std::cerr<<std::setprecision(12);
  for(auto& t:timings) std::cerr<<t[0]<<' '<<t[1]<<' '<<t[2]<<' '<<t[3]<<'\n';
  return std::cout.good()?0:1;
}
