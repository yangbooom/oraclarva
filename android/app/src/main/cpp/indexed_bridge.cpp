#if !defined(ORACLARVA_PROBE_COUNTER) || !defined(ORACLARVA_PROBE_THIN) || defined(NDEBUG)
#error Indexed retrieval requires both streams and a debug build
#endif
#if defined(ORACLARVA_HOST_INDEXED_DENSE) && defined(__ANDROID__)
#error Indexed optimization is a host-only experiment
#endif
#include <jni.h>
#include "research_loop.hpp"

// A fresh nonplastic probe. Only the dedicated diagnostic DSO contains this symbol.
extern "C" JNIEXPORT void JNICALL Java_org_oraclarva_mobile_IndexedProbe_readout(
    JNIEnv* env, jclass, jstring directory, jint sign, jdoubleArray output) {
  if (!directory || !output || (sign!=1 && sign!=-1) || env->GetArrayLength(output)!=20000*46) {
    env->ThrowNew(env->FindClass("java/lang/IllegalArgumentException"), "bad indexed probe arguments");
    return;
  }
  const char* path=env->GetStringUTFChars(directory,nullptr);
  if (!path) return;
  try {
    oraclarva::ResearchLoop loop(path);
    std::array<double,100*46> block{};
    for(int ms=0;ms<20000;ms+=100) {
      for(int i=0;i<100;++i) {
        auto row=loop.Step(.5,0.,sign*5000.);
        std::copy(row.begin(),row.end(),block.begin()+46*i);
      }
      env->SetDoubleArrayRegion(output,ms*46,block.size(),block.data());
      if(env->ExceptionCheck()) break;
    }
  } catch(const std::exception& e) {
    env->ThrowNew(env->FindClass("java/lang/IllegalStateException"),e.what());
  }
  env->ReleaseStringUTFChars(directory,path);
}

#include "research_frame.hpp"

// Handles stay inside this DSO. Indexed and default MobileBrain layouts can differ.
extern "C" JNIEXPORT jlong JNICALL Java_org_oraclarva_mobile_IndexedProbe_liveOpen(
    JNIEnv* env, jclass, jstring directory, jint sign) {
  if (!directory || (sign!=1 && sign!=-1)) return 0;
  const char* path=env->GetStringUTFChars(directory,nullptr);
  if (!path) return 0;
  try {
    auto core=std::make_unique<ResearchState>(path);
#if defined(ORACLARVA_HOST_INDEXED_DENSE) || defined(ORACLARVA_INDEXED_DENSE_DEBUG)
    core->loop.body().EnableDenseDerivative();
#ifdef ORACLARVA_TEST_ZERO_ROWS
    core->loop.body().SetZeroRows();
#endif
#ifdef ORACLARVA_TEST_FUSED_TENDON
    core->loop.body().SetFusedTendon();
#endif
#endif
    core->gradient=sign*5000.;
    env->ReleaseStringUTFChars(directory,path);
    return reinterpret_cast<jlong>(core.release());
  } catch(const std::exception& e) {
    env->ReleaseStringUTFChars(directory,path);
    env->ThrowNew(env->FindClass("java/lang/IllegalStateException"),e.what());
    return 0;
  }
}

extern "C" JNIEXPORT void JNICALL Java_org_oraclarva_mobile_IndexedProbe_liveAdvance(
    JNIEnv* env, jclass, jlong handle, jint steps, jdoubleArray state, jfloatArray mesh) {
  try {
    if (!handle || !ResearchRecord::ValidOutput(env,state) || !mesh || steps<0 || steps>50 ||
        env->GetArrayLength(mesh)!=kFloats)
      throw std::invalid_argument("invalid indexed frame");
    auto& core=*reinterpret_cast<ResearchState*>(handle);
    if (core.state[1]+steps>20000) throw std::invalid_argument("indexed trial complete");
    for (int i=0;i<steps;i++) {
      const auto row=core.loop.Step(.5,0.,core.gradient);
      core.RecordEvents(row, core.loop.last_cast());
    }
#if defined(ORACLARVA_HOST_INDEXED_DENSE) || defined(ORACLARVA_INDEXED_DENSE_DEBUG)
    if (steps && !core.loop.body().DenseDerivativeActive())
      throw std::runtime_error("inactive indexed derivative");
#endif
    core.Read();
    core.WriteRecord(env,state);
    if (!env->ExceptionCheck()) env->SetFloatArrayRegion(mesh,0,kFloats,core.mesh.data());
  } catch (const std::exception& e) {
    env->ThrowNew(env->FindClass("java/lang/IllegalStateException"),e.what());
  }
}

extern "C" JNIEXPORT void JNICALL Java_org_oraclarva_mobile_IndexedProbe_liveClose(
    JNIEnv*, jclass, jlong handle) {
  delete reinterpret_cast<ResearchState*>(handle);
}
