// Single-process CPU profiling only. No changes to model, solver or integrator.
#include "research_loop.hpp"
#include <array>
#include <ctime>
#include <iostream>
#include <iomanip>
#include <cstring>
#include <vector>
#ifdef __APPLE__
#include <csignal>
#include <dlfcn.h>
#include <thread>
#include <atomic>
#include <chrono>
#include <pthread.h>
#include <sys/ucontext.h>
#endif

namespace {
const mjData* observed = nullptr;
int calls = 0;
double total = 0;
struct Bucket {
  long long n=0, rows=0, iterations=0, evaluations=0, changes=0, updates=0;
  double us=0;
};
std::array<Bucket,mjNSOLVER+1> by_iteration{};
std::array<Bucket,14> by_contact{};
std::array<Bucket,2> by_update{};
bool invalid = false;
std::array<int,5> same{};
std::vector<double> last_j, last_mass, last_d;
int last_rows = -1;
#ifdef __APPLE__
// Sample only this driver's own process. No sampling in the app or the ordinary host.
volatile sig_atomic_t sample_count=0;
volatile sig_atomic_t sample_offsets[65536]{};
uintptr_t base=0;
void Sample(int, siginfo_t*, void* frame) {
  const auto* ctx=static_cast<ucontext_t*>(frame);
#if defined(__arm64__)
  const uintptr_t pc=__darwin_arm_thread_state64_get_pc(ctx->uc_mcontext->__ss);
#else
  const uintptr_t pc=ctx->uc_mcontext->__ss.__rip;
#endif
  const auto index=sample_count;
  if (index<65536) {
    sample_offsets[index]=(pc>=base && pc-base<0x1000000) ? static_cast<sig_atomic_t>(pc-base) : -1;
    sample_count=index+1;
  }
}
void StartSampler() {
  Dl_info info{};
  if (!dladdr(reinterpret_cast<const void*>(mj_fwdConstraint), &info)) throw std::runtime_error("no MuJoCo image");
  base=reinterpret_cast<uintptr_t>(info.dli_fbase);
  struct sigaction sa{};
  sa.sa_sigaction=Sample;
  sa.sa_flags=SA_SIGINFO|SA_RESTART;
  sigemptyset(&sa.sa_mask);
  if (sigaction(SIGPROF,&sa,nullptr))
    throw std::runtime_error("cannot start self sampler");
}
#endif

void CheckReuse(const mjData& d) {
  auto identical=[](auto& previous,const double* current,int count) {
    bool equal=static_cast<int>(previous.size())==count &&
               (!count || !std::memcmp(previous.data(),current,sizeof(double)*count));
    previous.resize(count);
    if (count) std::memcpy(previous.data(),current,sizeof(double)*count);
    return equal;
  };
  const bool j=identical(last_j,d.efc_J,d.nJ);
  const bool mass=identical(last_mass,d.M,static_cast<int>(last_mass.size()));
  const bool diag=identical(last_d,d.efc_D,d.nefc);
  if (last_rows>=0) {
    same[0]+=d.nefc==last_rows;
    same[1]+=j;
    same[2]+=mass;
    same[3]+=diag;
    same[4]+=j && mass && diag;
  }
  last_rows=d.nefc;
}

double CpuMicros() {
  timespec now{};
  clock_gettime(CLOCK_THREAD_CPUTIME_ID, &now);
  return 1e6*now.tv_sec+1e-3*now.tv_nsec;
}

void Collect() {
  const auto& d = *observed;
  const auto& t = d.timer[mjTIMER_CONSTRAINT];
  if (t.number==calls) return;
  const int it = d.solver_niter[0];
  if (t.number!=calls+1 || d.nisland>1 || it<0 || it>mjNSOLVER || d.ncon<0 || d.ncon>13) {
    invalid = true;
    return;
  }
  CheckReuse(d);
  int eval=0, changes=0, updates=0;
  for (int i=0; i<it; ++i) {
    eval+=d.solver[i].neval;
    changes+=d.solver[i].nchange;
    updates+=d.solver[i].nupdate;
  }
  for (auto* b : {&by_iteration[it], &by_contact[d.ncon], &by_update[updates>0]}) {
    b->n++;
    b->rows+=d.nefc;
    b->iterations+=it;
    b->evaluations+=eval;
    b->changes+=changes;
    b->updates+=updates;
    b->us+=t.duration-total;
  }
  total=t.duration;
  calls=t.number;
}

double Timer() {
  Collect();
  return CpuMicros();
}

template<class T> void Print(const T& buckets) {
  std::cerr << "{";
  bool first=true;
  for (std::size_t i=0; i<buckets.size(); ++i) {
    auto& b=buckets[i];
    if (!b.n) continue;
    if (!first) std::cerr << ',';
    first=false;
    std::cerr << '"' << i << "\":{\"calls\":" << b.n << ",\"cpu_us\":" << b.us
              << ",\"rows\":" << b.rows << ",\"iterations\":" << b.iterations
              << ",\"evaluations\":" << b.evaluations << ",\"changes\":" << b.changes
              << ",\"updates\":" << b.updates << '}';
  }
  std::cerr << '}';
}
}  // namespace

int main(int argc, char** argv) {
  if (argc!=3 || mjcb_time) return 2;
  const int steps=std::stoi(argv[2]);
  if (steps<1 || steps>10000) return 2;
  // Read the verified model dimensions independently without changing the closed-loop API.
  auto* model=mj_loadXML((std::string(argv[1])+"/body.xml").c_str(),nullptr,nullptr,0);
  if (!model || mj_isSparse(model) || model->nC<=0) return 2;
  last_mass.resize(model->nC);
  mj_deleteModel(model);
  oraclarva::ResearchLoop loop(argv[1]);
  observed=&loop.body().data();
  calls=observed->timer[mjTIMER_CONSTRAINT].number;
  const int initial=calls;
  total=observed->timer[mjTIMER_CONSTRAINT].duration;
  std::array<double,mjNTIMER> timers{};
  for (int i=0; i<mjNTIMER; ++i) timers[i]=observed->timer[i].duration;
#ifdef __APPLE__
  StartSampler();
  const auto main_thread=pthread_self();
  std::atomic<bool> running{true};
  // This observer sleeps between samples; it never runs a second simulation.
  std::thread observer([&] {
    while (running.load(std::memory_order_relaxed)) {
      std::this_thread::sleep_for(std::chrono::microseconds(1000));
      if (running.load(std::memory_order_relaxed)) pthread_kill(main_thread,SIGPROF);
    }
  });
#endif
  mjcb_time=Timer;
  auto start=CpuMicros();
  for (int i=0; i<steps; ++i) {
    auto row=loop.Step();
    std::cout.write(reinterpret_cast<const char*>(row.data()),row.size()*sizeof(double));
  }
  Collect();
  auto elapsed=CpuMicros()-start;
  mjcb_time=nullptr;
#ifdef __APPLE__
  running=false;
  observer.join();
#endif
  if (invalid || calls-initial!=steps*10) {
    std::cerr << "invalid solve accounting " << calls-initial << "/" << steps*10 << '\n';
    return 1;
  }
  std::cerr << std::setprecision(14) << "{\"cpu_us\":" << elapsed << ",\"timers_us\":{";
  for (int i=0; i<mjNTIMER; ++i) {
    if (i) std::cerr << ',';
    std::cerr << '"' << mjTIMERSTRING[i] << "\":" << observed->timer[i].duration-timers[i];
  }
  std::cerr << "},\"by_iterations\":";
  Print(by_iteration);
  std::cerr << ",\"by_contacts\":";
  Print(by_contact);
  std::cerr << ",\"by_cholesky_update\":";
  Print(by_update);
  std::cerr << ",\"consecutive_equal\":{\"rows\":" << same[0] << ",\"J\":" << same[1]
            << ",\"M\":" << same[2] << ",\"D\":" << same[3] << ",\"J_M_D\":" << same[4] << '}';
#ifdef __APPLE__
  std::cerr << ",\"pc_offsets\":[";
  for (int i=0; i<sample_count; ++i) {
    if (i) std::cerr << ',';
    std::cerr << sample_offsets[i];
  }
  std::cerr << ']';
#endif
  std::cerr << "}\n";
  return std::cout.good() ? 0 : 1;
}
