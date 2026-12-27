#include "mobile_axial.hpp"
#include <iostream>

int main(int argc, char** argv) {
  if (argc != 2 && argc != 3) return 2;
  const std::string path(argv[1]);
  oraclarva::MobileAxial axial(oraclarva::LoadParityFixture(path), path + ".bridge");
  std::array<std::int64_t, 3> row{};
  oraclarva::MobileFeedback feedback(path + ".feedback");
  while (std::cin >> row[0] >> row[1] >> row[2]) {
    if (argc == 3) {
      oraclarva::MobileFeedback::Pose pose;
      oraclarva::MobileFeedback::Segments tension;
      for (auto& v : pose) if (!(std::cin >> v)) return 1;
      for (auto& v : tension) if (!(std::cin >> v)) return 1;
      axial.StepWithFeedback(row, feedback, pose, tension);
    } else {
      axial.Step(row);
    }
    const auto& net = axial.network();
    for (auto data : {&net.voltage_v(), &net.excitatory_current_a(), &net.inhibitory_current_a()})
      std::cout.write(reinterpret_cast<const char*>(data->data()), data->size() * sizeof(double));
  }
  return std::cout.good() && std::cin.eof() ? 0 : 1;
}
