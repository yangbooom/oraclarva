#include "research_loop.hpp"
#ifdef ORACLARVA_TEST_TWO_SITE
#include "research_two_site.hpp"
#endif
#include <chrono>
#include <iostream>

int main(int argc, char** argv) {
  if (argc < 3 || argc > 6) return 2;
  const bool odor_b = argc == 6;
  if (odor_b && std::string(argv[5]) != "B") return 2;
  try {
#ifdef ORACLARVA_PROFILE_MUJOCO
    oraclarva::MobileMujoco::EnableTimers();
#endif
    oraclarva::ResearchLoop loop(argv[1], odor_b);
#ifdef ORACLARVA_TEST_TWO_SITE
    loop.body().EnableTwoSite();
#endif
    int n = std::stoi(argv[2]);
    if (n < 1 || n > 120000) return 2;
    if (argc >= 5) loop.ConditionBeforeProbe(argv[4]);
    const double gy = argc >= 4 ? std::stod(argv[3]) : 0.;
    const auto start = std::chrono::steady_clock::now();
    for (int i = 0; i < n; ++i) {
      const auto row = loop.Step(.5, 0., gy);
      std::cout.write(reinterpret_cast<const char*>(row.data()), row.size()*sizeof(double));
    }
    std::cout.flush();
    const auto elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now()-start);
    std::cerr << "host seconds " << elapsed.count() << " simulated/wall "
              << .001*n/elapsed.count() << '\n';
#ifdef ORACLARVA_PROFILE_MUJOCO
    std::cerr << "brain / cast / axial / muscles+hold / body (seconds)";
    for (double t : loop.stage_seconds) std::cerr << " " << t;
    std::cerr << '\n';
    loop.body().ReportTimers(std::cerr);
#ifdef ORACLARVA_TEST_TWO_SITE
    std::cerr << "two_site_us";
    for (double us : loop.body().TendonTimes()) std::cerr << " " << us;
    std::cerr << '\n';
#endif
#endif
    return std::cout.good() ? 0 : 1;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
