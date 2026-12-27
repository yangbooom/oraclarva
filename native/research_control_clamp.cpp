// One CPU worker. Alternate execution order and compare complete matched blocks.
#include "research_loop.hpp"
#include "research_state_compare.hpp"
#ifdef ORACLARVA_TEST_TWO_SITE
#include "research_two_site.hpp"
#ifdef ORACLARVA_TEST_IMPLICIT
#include "research_implicit.hpp"
#endif
#endif
#include <chrono>
#include <cstdlib>
#ifdef ORACLARVA_TEST_VERTICAL_FORCE
namespace oraclarva { extern const mjData* vertical_force_candidate; extern bool audit_vertical_force; }
#endif
#include <cstring>
#include <iostream>
#include <iomanip>

#ifdef ORACLARVA_TEST_NULL_TORQUE
namespace oraclarva { extern const mjData* null_torque_candidate; }
#endif

namespace {
using Model = oraclarva::ResearchLoop;
constexpr int block = 250;
using Rows = std::array<std::array<double,46>,block>;
double Run(Model& loop, Rows& rows) {
  auto start=std::chrono::steady_clock::now();
  for (auto& row : rows) row=loop.Step();
  return std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
}
}  // namespace

int main(int argc, char** argv) {
  if (argc!=4 || mjcb_control) return 2;
  try {
    const int n=std::stoi(argv[3]);
    if (n<2 || n>400 || n%2) return 2;
    Model baseline(argv[1]), candidate(argv[2]);
#ifdef ORACLARVA_TEST_NULL_TORQUE
    oraclarva::null_torque_candidate=&candidate.body().data();
#endif
#ifdef ORACLARVA_TEST_VERTICAL_FORCE
    oraclarva::vertical_force_candidate=&candidate.body().data();
    oraclarva::audit_vertical_force=std::getenv("ORACLARVA_AUDIT_FORCE")!=nullptr;
#endif
#ifdef ORACLARVA_TEST_TWO_SITE
#ifdef ORACLARVA_TEST_ZERO_ROWS
    baseline.body().EnableDenseDerivative();
    candidate.body().EnableZeroRows();
#elif defined(ORACLARVA_TEST_DENSE_DERIVATIVE)
    baseline.body().EnableFixedActuation();
    candidate.body().EnableDenseDerivative();
#elif defined(ORACLARVA_TEST_ACTUATION)
    baseline.body().EnableImplicit();
    candidate.body().EnableFixedActuation();
#elif defined(ORACLARVA_TEST_IMPLICIT)
    baseline.body().EnableTwoSite();
    candidate.body().EnableImplicit();
#elif defined(ORACLARVA_TEST_FUSED_TENDON)
    baseline.body().EnableTwoSite();
    candidate.body().EnableFused();
#else
    candidate.body().EnableTwoSite();
#endif
#endif
    Rows a{},b{};
    std::cerr << std::setprecision(15) << '[';
    for (int i=0; i<n; ++i) {
      double t0,t1;
      if (i%2==0) {
        t0=Run(baseline,a);
        t1=Run(candidate,b);
      } else {
        t1=Run(candidate,b);
        t0=Run(baseline,a);
      }
      if (std::memcmp(a.data(),b.data(),sizeof a) || !oraclarva::SameBodyState(baseline,candidate))
        throw std::runtime_error("state divergence in block "+std::to_string(i));
      for (const auto& row : a)
        std::cout.write(reinterpret_cast<const char*>(row.data()),row.size()*sizeof(double));
      if (i) std::cerr << ',';
      std::cerr << '[' << t0 << ',' << t1 << ']';
    }
    std::cerr << "]\n";
    return std::cout.good() ? 0 : 1;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
