#include "mobile_mujoco.hpp"

#include <iostream>

int main(int argc, char** argv) {
  if (argc != 2) return 2;
  try {
#ifdef ORACLARVA_PROFILE_MUJOCO
    oraclarva::MobileMujoco::EnableTimers();
#endif
    oraclarva::MobileMujoco body(argv[1]);
    auto emit = [](const double* values, int count) {
      std::cout.write(reinterpret_cast<const char*>(values), count * sizeof(double));
    };
    int count;
    while (std::cin >> count) {
      if (count < 0 || count > 460) return 2;
      for (int i = 0; i < count; ++i) {
        std::string fiber;
        double value;
        if (!(std::cin >> fiber >> value)) return 2;
        body.SetFiber(fiber, value);
      }
      body.AdvanceMillisecond();
      const auto& d = body.data();
      emit(d.qpos, 39);
      emit(d.qvel, 39);
      emit(d.act, 460);
      emit(d.actuator_force, 499);
      emit(body.PositionsMeters().data(), 39);
      emit(body.maxwell().data(), 13);
      emit(body.normal().data(), 13);
      emit(body.HeadSurfaceMeters(true).data(), 3);
      emit(body.HeadSurfaceMeters(false).data(), 3);
    }
#ifdef ORACLARVA_PROFILE_MUJOCO
    body.ReportTimers(std::cerr);
#endif
    return std::cin.eof() && std::cout ? 0 : 2;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
