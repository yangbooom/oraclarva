#pragma once
#include "research_loop.hpp"
#include <cstring>

namespace oraclarva {
inline bool SameBodyState(const ResearchLoop& a, const ResearchLoop& b) {
  const auto& x=a.body().data();
  const auto& y=b.body().data();
  auto equal=[](const double* u,const double* v,int n) { return !std::memcmp(u,v,n*sizeof(double)); };
  return x.time==y.time && x.ncon==y.ncon && x.nefc==y.nefc &&
#ifdef ORACLARVA_TEST_TWO_SITE
         equal(x.ten_length,y.ten_length,460) && equal(x.ten_J,y.ten_J,1380) &&
         equal(x.ten_velocity,y.ten_velocity,460) && equal(x.actuator_moment,y.actuator_moment,2481) &&
         equal(x.qfrc_actuator,y.qfrc_actuator,39) && equal(x.qfrc_passive,y.qfrc_passive,39) &&
         equal(x.qfrc_constraint,y.qfrc_constraint,39) &&
#endif
#ifdef ORACLARVA_TEST_IMPLICIT
         equal(x.qDeriv,y.qDeriv,1521) && equal(x.qH,y.qH,780) && equal(x.qHDiagInv,y.qHDiagInv,39) &&
#endif
         equal(x.qpos,y.qpos,39) && equal(x.qvel,y.qvel,39) && equal(x.qacc,y.qacc,39) &&
         equal(x.qacc_warmstart,y.qacc_warmstart,39) && equal(x.act,y.act,460) &&
         equal(x.ctrl,y.ctrl,499) && equal(x.actuator_force,y.actuator_force,499) &&
         (!x.nefc || equal(x.efc_force,y.efc_force,x.nefc)) &&
         equal(a.body().normal().data(),b.body().normal().data(),13) &&
         equal(a.body().maxwell().data(),b.body().maxwell().data(),13);
}
}  // namespace oraclarva
