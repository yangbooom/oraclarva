#pragma once
#include <array>
#include <algorithm>
#include <jni.h>

namespace {
// Display-only recording. Readout must never affect event delivery or neural state.
struct ResearchRecord {
  std::array<double,69> state{};
  std::array<double,2> bilateral_cast{};

  template <class Body>
  void RecordOdor(const Body& body, double gradient, bool continuous) {
    if (continuous && state[1]<18000) {
      state[17]=state[18]=.5;
    } else if (gradient != 0.) {
      // Field at the displayed pose, ready for the next 1 ms sensory sample.
      state[17] = std::clamp(.5 + gradient*body.HeadSurfaceMeters(true)[1], 0., 1.);
      state[18] = std::clamp(.5 + gradient*body.HeadSurfaceMeters(false)[1], 0., 1.);
    }
  }

  void RecordEvents(const std::array<double,46>& row, const std::array<bool,2>& sides) {
    state[1] += 1;
    state[2] = state[1]*.001;
    for (int i=0;i<7;++i) state[10+i] += row[39+i];
    for (int i=0;i<2;++i) bilateral_cast[i] += sides[i];
  }

  static bool ValidOutput(JNIEnv* env, jdoubleArray output) {
    if (!output) return false;
    const auto width = env->GetArrayLength(output);
    return width==69 || width==71;
  }

  // Both JNI entry points check ValidOutput before advancing even one tick.
  void WriteRecord(JNIEnv* env, jdoubleArray output) const {
    env->SetDoubleArrayRegion(output,0,state.size(),state.data());
    if (!env->ExceptionCheck() && env->GetArrayLength(output)==71)
      env->SetDoubleArrayRegion(output,state.size(),bilateral_cast.size(),bilateral_cast.data());
  }
};
}  // namespace
