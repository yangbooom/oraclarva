// Load model metadata and allocate scratch only. Never call forward or integration.
#include "research_implicit.hpp"
#include "research_two_site.hpp"
#include <iostream>

namespace {
void check(const mjModel* m) {
  oraclarva::two_site::Workspace tendon;
  oraclarva::implicit_test::Workspace implicit;
  if (!tendon.Prepare(m)) throw std::runtime_error("two-site mismatch");
  implicit.Prepare(m);
}
template<class T>
void reject(mjModel* m,T& field,T value) {
  const auto prior=field;
  field=value;
  try {
    check(m);
  } catch (const std::runtime_error&) {
    field=prior;
    return;
  }
  throw std::runtime_error("incompatible model accepted");
}
}  // namespace

int main(int argc,char** argv) {
  if(argc!=2) return 2;
  char error[1024]{};
  std::unique_ptr<mjModel,decltype(&mj_deleteModel)> model(
      mj_loadXML(argv[1],nullptr,error,sizeof error),mj_deleteModel);
  if(!model) { std::cerr << error; return 1; }
  auto* m=model.get();
  check(m);
  reject(m,m->tendon_damping[0],1.);
  reject(m,m->tendon_armature[0],1.);
  reject(m,m->tendon_dampingpoly[0],1.);
  reject(m,m->dof_dampingpoly[0],1.);
  reject(m,m->actuator_dynprm[0],.036);
  reject(m,m->actuator_outadr[0],1);
  reject(m,m->actuator_ctrlnum[0],2);
  reject(m,m->actuator_dyntype[460],static_cast<int>(mjDYN_FILTER));
  reject(m,m->ten_J_colind[0],0);
  reject(m,m->M_rownnz[0],2);
  reject(m,m->opt.timestep,.0002);
  reject(m,m->opt.integrator,static_cast<int>(mjINT_EULER));
  check(m);
  std::cout << "Step 98 accepted before and after 12 rejected metadata changes\n";
}
