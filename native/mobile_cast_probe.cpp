#include "mobile_cast.hpp"
#include <iostream>
#include <stdexcept>

namespace {
using Cast = oraclarva::MobileCast;
void Write(double x) {
  std::cout.write(reinterpret_cast<const char*>(&x), sizeof x);
}
void Network(const oraclarva::SparseLIFNetwork& net) {
  for (const auto* values : {&net.voltage_v(), &net.excitatory_current_a(), &net.inhibitory_current_a()})
    for (double x : *values) Write(x);
}
void Current(const Cast::Currents& values, std::size_t n) {
  for (std::size_t i = 0; i < n; ++i) Write(values.count(i) ? values.at(i) : 0.);
}
}  // namespace

int main(int argc, char** argv) try {
  if (argc != 2) return 2;
  Cast cast(argv[1]);
  Cast::Counts counts{};
  Cast::Waves waves{};
  while (!(std::cin >> std::ws).eof()) {
    for (auto& n : counts) if (!(std::cin >> n)) return 2;
    for (auto& flag : waves) if (!(std::cin >> flag)) return 2;
    const auto frame = cast.Begin(counts);
    cast.End(waves);
    Current(frame.axial, cast.axial_size());
    Current(frame.a1_currents, cast.axial_size());
    Current(frame.thoracic, cast.thoracic_size());
    for (const auto* table : {&frame.impulse, &frame.relaxation})
      for (const auto& pair : *table) for (auto v : pair) Write(v);
    for (auto flag : frame.cast) Write(flag);
    Network(cast.steering());
    Network(cast.hold());
    for (double x : cast.trace()) Write(x);
    Write(cast.gate());
    for (double x : cast.adaptation()) Write(x);
  }
  return std::cout ? 0 : 1;
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
