#if !defined(ORACLARVA_SQUARE_BODY) || !defined(ORACLARVA_PROBE_COUNTER) || !defined(ORACLARVA_PROBE_THIN) || defined(NDEBUG)
#error Square display requires isolated indexed Debug
#endif
#include "research_frame.hpp"
#include "square_schedule.hpp"

namespace {
struct SquareDisplay {
  ResearchState core;
  oraclarva::ResearchLoop::SensoryInput stimulus, blank;

  SquareDisplay(const char* path,int odor) : core(path) {
#ifdef ORACLARVA_INDEXED_DENSE_DEBUG
    core.loop.body().EnableDenseDerivative();
#ifdef ORACLARVA_TEST_ZERO_ROWS
    core.loop.body().SetZeroRows();
#endif
#ifdef ORACLARVA_TEST_FUSED_TENDON
    core.loop.body().SetFusedTendon();
#endif
#endif
#if defined(ORACLARVA_HOST_INDEXED_DENSE) && !defined(ORACLARVA_INDEXED_DENSE_DEBUG)
    core.loop.body().EnableDenseDerivative();
#ifdef ORACLARVA_TEST_ZERO_ROWS
    core.loop.body().SetZeroRows();
#endif
#ifdef ORACLARVA_TEST_FUSED_TENDON
    core.loop.body().SetFusedTendon();
#endif
#endif
    for (auto id:square98::channels(odor)) stimulus.brain.push_back({id,150.});
    core.state[17]=core.state[18]=.5;
    core.state[20]=odor;
  }

  void Advance(int ticks) {
    if (core.state[1]+ticks>square98::duration) throw std::invalid_argument("square trial complete");
    for(int i=0;i<ticks;++i) {
      const auto& input=square98::active(static_cast<int>(core.state[1])) ? stimulus : blank;
      const auto row=core.loop.Step(.5,0.,0.,input);
      core.RecordEvents(row,core.loop.last_cast());
      // Arrival on the last completed millisecond, not the next scheduled input.
      core.state[21]=input.brain.size();
    }
#ifdef ORACLARVA_INDEXED_DENSE_DEBUG
    if(ticks && !core.loop.body().DenseDerivativeActive())
      throw std::runtime_error("inactive square dense derivative");
#endif
    core.Read();
  }
};
}

extern "C" JNIEXPORT jlong JNICALL Java_org_oraclarva_mobile_SquareLive_create(
    JNIEnv* env,jclass,jstring directory,jint odor) {
  if(!directory || odor<0 || odor>2) return 0;
  const char* path=env->GetStringUTFChars(directory,nullptr);
  if(!path) return 0;
  try {
    auto display=std::make_unique<SquareDisplay>(path,odor);
    env->ReleaseStringUTFChars(directory,path);
    return reinterpret_cast<jlong>(display.release());
  } catch(const std::exception& failure) {
    env->ReleaseStringUTFChars(directory,path);
    env->ThrowNew(env->FindClass("java/lang/IllegalStateException"),failure.what());
    return 0;
  }
}

extern "C" JNIEXPORT void JNICALL Java_org_oraclarva_mobile_SquareLive_step(
    JNIEnv* env,jclass,jlong handle,jint ticks,jdoubleArray state,jfloatArray mesh) {
  try {
    if(!handle || !state || env->GetArrayLength(state)!=71 || !mesh ||
       env->GetArrayLength(mesh)!=kFloats || ticks<0 || ticks>50)
      throw std::invalid_argument("invalid square display output");
    auto& display=*reinterpret_cast<SquareDisplay*>(handle);
    display.Advance(ticks);
    display.core.WriteRecord(env,state);
    if(!env->ExceptionCheck()) env->SetFloatArrayRegion(mesh,0,kFloats,display.core.mesh.data());
  } catch(const std::exception& failure) {
    env->ThrowNew(env->FindClass("java/lang/IllegalStateException"),failure.what());
  }
}

extern "C" JNIEXPORT void JNICALL Java_org_oraclarva_mobile_SquareLive_destroy(
    JNIEnv*,jclass,jlong handle) {
  delete reinterpret_cast<SquareDisplay*>(handle);
}
