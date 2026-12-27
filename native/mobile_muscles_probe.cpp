#include "mobile_muscles.hpp"
#include <iostream>

int main(int argc, char** argv) {
  if (argc != 2) return 2;
  oraclarva::MobileMuscles muscle(argv[1]);
  std::size_t count;
  while (std::cin >> count) {
    if (count > 344) return 2;
    std::vector<std::size_t> spikes(count);
    for (auto& s : spikes) std::cin >> s;
    oraclarva::MobileMuscles::Sides impulses{};
    for (auto& segment : impulses)
      for (auto& x : segment) std::cin >> x;
    std::size_t a1;
    double current, extra;
    if (!(std::cin >> a1 >> current >> extra)) return 2;
    muscle.Step(spikes, impulses, {{a1,current}}, {{0,extra}});
    auto emit = [](const auto& a) {
      for (double x : a) std::cout.write(reinterpret_cast<const char*>(&x),sizeof(x));
    };
    emit(muscle.controls());
    emit(muscle.abdominal());
    emit(muscle.spike_ms());
    emit(muscle.tension());
    for (const auto& channels : muscle.bilateral_activation()) emit(channels);
    emit(muscle.last_premotor_segments());
  }
  return std::cin.eof() && std::cout ? 0 : 1;
}
