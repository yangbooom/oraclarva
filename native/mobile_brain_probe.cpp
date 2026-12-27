#include "mobile_brain.hpp"

#include <iostream>
#include <stdexcept>

template <typename Container>
void Emit(const Container& data) {
  std::cout.write(reinterpret_cast<const char*>(data.data()), data.size() * sizeof(typename Container::value_type));
}

int main(int argc, char** argv) {
  if (argc != 2 && argc != 3) return 2;
  try {
    if (argc == 3) {
      oraclarva::MobileOdorLoop loop(argv[1], argv[2]);
      double left, right;
      while (std::cin >> left >> right) {
        Emit(loop.Advance(left, right));
        for (auto& side : loop.sensory()) Emit(side);
        Emit(loop.brain().counts());
        Emit(loop.brain().background_next());
        Emit(loop.brain().voltage());
      }
      return std::cin.eof() && std::cout ? 0 : 2;
    }
    oraclarva::MobileBrain brain(argv[1]);
    std::uint32_t ticks, count;
    while (std::cin >> ticks >> count) {
      if (count > brain.counts().size()) return 2;
      std::vector<oraclarva::MobileBrain::Stimulus> stimuli(count);
      for (auto& item : stimuli)
        if (!(std::cin >> item.neuron >> item.rate_hz)) return 2;
      brain.Advance(ticks, stimuli);
      Emit(brain.counts());
      Emit(brain.voltage());
      Emit(brain.conductance());
      Emit(brain.refractory());
      Emit(brain.ring());
      Emit(brain.background_next());
    }
    return std::cin.eof() && std::cout ? 0 : 2;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
