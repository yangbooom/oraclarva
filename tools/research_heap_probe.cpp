// macOS host only. Use the app's private ResearchState and exact JNI destructor.
// No JVM, training, control commands, or simulation ticks.
#include "../android/app/src/main/cpp/research_bridge.cpp"
#include <malloc/malloc.h>
#include <mach/mach.h>
#include <cstdio>

namespace {
struct Sample {
  unsigned blocks;
  size_t used, reserved;
  uint64_t resident;
};
Sample ReadHeap() {
  malloc_statistics_t s{};
  malloc_zone_statistics(nullptr, &s);
  mach_task_basic_info_data_t info{};
  mach_msg_type_number_t n=MACH_TASK_BASIC_INFO_COUNT;
  if (task_info(mach_task_self(), MACH_TASK_BASIC_INFO,
                reinterpret_cast<task_info_t>(&info), &n)!=KERN_SUCCESS)
    throw std::runtime_error("cannot read resident memory");
  return {s.blocks_in_use, s.size_in_use, s.size_allocated, info.resident_size};
}
}  // namespace

int main(int argc, char** argv) {
  if (argc!=2) return 2;
  // Allocate storage before sampling. No formatted output inside the loop.
  static Sample samples[201][3];
  const std::string path(argv[1]);
  for (auto& row : samples) {
    row[0]=ReadHeap();
    auto state=std::make_unique<ResearchState>(path);
    row[1]=ReadHeap();
    Java_org_oraclarva_mobile_NativeBridge_nativeResearchDestroy(
        nullptr, nullptr, reinterpret_cast<jlong>(state.release()));
    row[2]=ReadHeap();
  }
  for (const auto& row : samples)
    for (const auto& s : row)
      std::printf("%u %zu %zu %llu\n", s.blocks, s.used, s.reserved,
                  static_cast<unsigned long long>(s.resident));
}
