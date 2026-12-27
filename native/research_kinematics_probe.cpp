// Host-only, frozen-pose timing. This driver never advances the simulation.
#include <mujoco/mujoco.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>

namespace {
using Op = void (*)(const mjModel*, mjData*);
constexpr std::array<Op,7> ops{
    mj_fwdKinematics, mj_kinematics, mj_comPos, mj_camlight, mj_flex, mj_tendon, mj_transmission};
constexpr std::array<const char*,7> names{
    "fwdKinematics", "kinematics", "comPos", "camlight", "flex", "tendon", "transmission"};
constexpr int rounds = 7;
constexpr int calls = 2000;
}  // namespace

int main(int argc, char** argv) {
  if (argc!=2) return 2;
  char error[1024]{};
  std::unique_ptr<mjModel,decltype(&mj_deleteModel)> m(mj_loadXML(argv[1],nullptr,error,sizeof(error)),mj_deleteModel);
  if (!m) { std::cerr << error << '\n'; return 1; }
  if (m->nv!=39 || m->ntendon!=460 || m->nu!=499 || m->opt.timestep!=.0001 ||
      m->nJten!=1380 || mj_version()!=mjVERSION_HEADER) return 1;
  std::unique_ptr<mjData,decltype(&mj_deleteData)> d(mj_makeData(m.get()),mj_deleteData);
  if (!d) return 1;
  mj_forward(m.get(),d.get());
  for (int i=0; i<100; ++i) mj_fwdKinematics(m.get(),d.get());
  std::array<std::array<double,rounds>,ops.size()> times{};
  for (int round=0; round<rounds; ++round) {
    for (std::size_t j=0; j<ops.size(); ++j) {
      const auto i = (j+round)%ops.size();
      mj_forward(m.get(),d.get());
      const auto start=std::chrono::steady_clock::now();
      for (int rep=0; rep<calls; ++rep) ops[i](m.get(),d.get());
      const std::chrono::duration<double,std::micro> elapsed=std::chrono::steady_clock::now()-start;
      times[i][round]=elapsed.count()/calls;
    }
  }
  if (d->time!=0.) return 1;
  std::cout << "{\"version\":" << mj_version() << ",\"rounds\":" << rounds
            << ",\"calls_per_round\":" << calls << ",\"nJten\":" << m->nJten
            << ",\"nJmom\":" << m->nJmom << ",\"median_us\":{";
  for (std::size_t i=0; i<ops.size(); ++i) {
    auto& samples=times[i];
    std::sort(samples.begin(),samples.end());
    if (i) std::cout << ',';
    std::cout << '"' << names[i] << "\":" << samples[rounds/2];
  }
  std::cout << "}}\n";
}
