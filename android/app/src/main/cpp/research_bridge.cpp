#include <jni.h>
#ifdef ORACLARVA_ALLOCATION_TEST
#include <sys/resource.h>
#ifdef __APPLE__
#include <mach/mach.h>
#else
#include <unistd.h>
#include <fstream>
#endif
#endif

#ifdef ORACLARVA_MUJOCO_PROBE
#include "mobile_touch.hpp"
#include "mobile_continuous.hpp"
#ifdef ORACLARVA_JNI_IMPLICIT_TEST
#if defined(__ANDROID__) || !defined(ORACLARVA_TEST_TWO_SITE) || !defined(ORACLARVA_TEST_IMPLICIT)
#error The implicit JNI probe requires both optimizations and a private host JVM
#endif
#include "research_two_site.hpp"
#include "research_implicit.hpp"
#endif
#include <sstream>
#include <memory>

#include "research_frame.hpp"

namespace {
void Fail(JNIEnv* env, const std::exception& e) {
  if (!env->ExceptionCheck()) env->ThrowNew(env->FindClass("java/lang/IllegalStateException"), e.what());
}
}  // namespace
#endif

extern "C" {
JNIEXPORT jboolean JNICALL Java_org_oraclarva_mobile_NativeBridge_nativeSpecializedAvailable(JNIEnv*, jclass) {
#ifdef ORACLARVA_DEVICE_IMPLICIT_DEBUG
  return JNI_TRUE;
#else
  return JNI_FALSE;
#endif
}

JNIEXPORT jboolean JNICALL Java_org_oraclarva_mobile_NativeBridge_nativeResearchAvailable(JNIEnv*, jclass) {
#ifdef ORACLARVA_MUJOCO_PROBE
  return JNI_TRUE;
#else
  return JNI_FALSE;
#endif
}

#ifdef ORACLARVA_MUJOCO_PROBE
JNIEXPORT jlong JNICALL Java_org_oraclarva_mobile_NativeBridge_nativeResearchCreate(
    JNIEnv* env, jclass, jstring directory) {
  if (!directory) return 0;
  const char* path = env->GetStringUTFChars(directory,nullptr);
  if (!path) return 0;
  try {
    auto state = std::make_unique<ResearchState>(path);
#ifdef ORACLARVA_DEVICE_IMPLICIT_DEBUG
    state->loop.body().EnableImplicit();
#endif
    env->ReleaseStringUTFChars(directory,path);
    return reinterpret_cast<jlong>(state.release());
  } catch (const std::exception& e) {
    env->ReleaseStringUTFChars(directory,path);
    Fail(env,e);
    return 0;
  }
}

JNIEXPORT jlong JNICALL Java_org_oraclarva_mobile_NativeBridge_nativeResearchCreateConditioned(
    JNIEnv* env, jclass, jstring directory, jint direction, jboolean odor_b) {
  if (!directory) return 0;
  const char* path = env->GetStringUTFChars(directory,nullptr);
  if (!path) return 0;
  try {
    if (direction != 1 && direction != -1)
      throw std::invalid_argument("expected positive or negative y gradient");
    auto state = std::make_unique<ResearchState>(path, odor_b == JNI_TRUE);
    state->loop.ConditionBeforeProbe(std::string(path)+"/training.cfg");
    state->gradient = direction * 5000.;
    env->ReleaseStringUTFChars(directory,path);
    return reinterpret_cast<jlong>(state.release());
  } catch (const std::exception& e) {
    env->ReleaseStringUTFChars(directory,path);
    Fail(env,e);
    return 0;
  }
}

JNIEXPORT jlong JNICALL Java_org_oraclarva_mobile_NativeBridge_nativeResearchCreateContinuous(
    JNIEnv* env, jclass, jstring directory, jint direction) {
  if (!directory) return 0;
  const char* path=env->GetStringUTFChars(directory,nullptr);
  if (!path) return 0;
  try {
    auto state=std::make_unique<ResearchState>(path);
    state->continuous=std::make_unique<oraclarva::MobileContinuous>(
        state->loop,std::string(path)+"/training.cfg",direction);
    state->gradient=direction*5000.;
#ifdef ORACLARVA_TEST_ACTUATION
#ifdef ORACLARVA_TEST_DENSE_DERIVATIVE
    state->loop.body().EnableDenseDerivative();
#else
    state->loop.body().EnableFixedActuation();
#endif
#elif defined(ORACLARVA_JNI_IMPLICIT_TEST) || defined(ORACLARVA_DEVICE_IMPLICIT_DEBUG)
    state->loop.body().EnableImplicit();
#endif
    env->ReleaseStringUTFChars(directory,path);
    return reinterpret_cast<jlong>(state.release());
  } catch (const std::exception& e) {
    env->ReleaseStringUTFChars(directory,path);
    Fail(env,e);
    return 0;
  }
}

#if !defined(__ANDROID__) || defined(ORACLARVA_DEVICE_IMPLICIT_DEBUG)
#ifdef ORACLARVA_DEVICE_IMPLICIT_DEBUG
JNIEXPORT jboolean JNICALL Java_org_oraclarva_mobile_ResearchLearningParity_actuationActive(
    JNIEnv* env, jclass, jlong handle) {
  try {
    auto* core = reinterpret_cast<ResearchState*>(handle);
    if (!core || !core->continuous || core->state[1]!=38000 || !core->loop.body().ImplicitActive())
      throw std::invalid_argument("expected completed specialized continuous trial");
#ifdef ORACLARVA_TEST_ACTUATION
    return core->loop.body().FixedActuationActive() ? JNI_TRUE : JNI_FALSE;
#else
    return JNI_FALSE;
#endif
  } catch (const std::exception& e) {
    Fail(env,e);
    return JNI_FALSE;
  }
}

JNIEXPORT jboolean JNICALL Java_org_oraclarva_mobile_ResearchLearningParity_denseDerivativeActive(
    JNIEnv* env, jclass, jlong handle) {
  auto* core = reinterpret_cast<ResearchState*>(handle);
  if (!core || !core->continuous || core->state[1]!=38000 || !core->loop.body().ImplicitActive()) {
    env->ThrowNew(env->FindClass("java/lang/IllegalStateException"),"expected completed specialized continuous trial");
    return JNI_FALSE;
  }
#ifdef ORACLARVA_TEST_DENSE_DERIVATIVE
  return core->loop.body().DenseDerivativeActive() ? JNI_TRUE : JNI_FALSE;
#else
  return JNI_FALSE;
#endif
}

JNIEXPORT jbyteArray JNICALL Java_org_oraclarva_mobile_ResearchLearningParity_snapshot(
#else
JNIEXPORT jbyteArray JNICALL Java_org_oraclarva_mobile_NativeBridge_nativeContinuousSnapshot(
#endif
    JNIEnv* env, jclass, jlong handle) {
  try {
    auto* core=reinterpret_cast<ResearchState*>(handle);
    if (!core || !core->continuous) throw std::invalid_argument("expected continuous trial");
#if defined(ORACLARVA_JNI_IMPLICIT_TEST) || defined(ORACLARVA_DEVICE_IMPLICIT_DEBUG)
    if (!core->loop.body().ImplicitActive())
      throw std::runtime_error("specialized integration not active");
#endif
#ifdef ORACLARVA_TEST_ACTUATION
    if (!core->loop.body().FixedActuationActive())
      throw std::runtime_error("specialized actuation not active");
#endif
#ifdef ORACLARVA_TEST_DENSE_DERIVATIVE
    if (!core->loop.body().DenseDerivativeActive())
      throw std::runtime_error("dense derivative not active");
#endif
    const auto bytes=core->continuous->Snapshot(static_cast<std::int64_t>(core->state[23]));
    auto result=env->NewByteArray(bytes.size());
    if (result) env->SetByteArrayRegion(result,0,bytes.size(),reinterpret_cast<const jbyte*>(bytes.data()));
    return result;
  } catch (const std::exception& e) {
    Fail(env,e);
    return nullptr;
  }
}
#endif

JNIEXPORT jlong JNICALL Java_org_oraclarva_mobile_NativeBridge_nativeResearchCreateTouch(
    JNIEnv* env, jclass, jstring directory, jbyteArray config) {
  if (!directory || !config) return 0;
  const char* path = env->GetStringUTFChars(directory,nullptr);
  if (!path) return 0;
  try {
    const auto length = env->GetArrayLength(config);
    if (length<=0 || length>1024) throw std::invalid_argument("invalid touch input size");
    std::string bytes(length,'\0');
    env->GetByteArrayRegion(config,0,length,reinterpret_cast<jbyte*>(bytes.data()));
    if (env->ExceptionCheck()) throw std::runtime_error("cannot read touch inputs");
    std::istringstream fields(bytes);
    auto touch = std::make_unique<oraclarva::MobileTouch>(fields);
    auto state = std::make_unique<ResearchState>(path);
    state->touch = std::move(touch);
    env->ReleaseStringUTFChars(directory,path);
    return reinterpret_cast<jlong>(state.release());
  } catch (const std::exception& e) {
    env->ReleaseStringUTFChars(directory,path);
    Fail(env,e);
    return 0;
  }
}

JNIEXPORT void JNICALL Java_org_oraclarva_mobile_NativeBridge_nativeResearchAdvance(
    JNIEnv* env, jclass, jlong handle, jint steps, jdoubleArray output, jfloatArray vertices) {
  try {
    if (!handle || !ResearchRecord::ValidOutput(env,output) || !vertices || steps < 0 || steps > 50 ||
        env->GetArrayLength(vertices)!=kFloats)
      throw std::invalid_argument("invalid research frame");
    auto& core = *reinterpret_cast<ResearchState*>(handle);
    if (core.continuous && core.state[1]+steps>38000)
      throw std::invalid_argument("continuous request exceeds trial");
    if (core.touch && core.state[1]+steps>40000)
      throw std::invalid_argument("touch request exceeds trial");
    for (int i=0; i<steps; ++i) {
      std::array<double,46> row;
      if (core.continuous) {
        row=core.continuous->Step(static_cast<int>(core.state[1]),core.state);
      } else if (core.touch) {
        const auto& input = core.touch->At(static_cast<int>(core.state[1]));
        bool axial_mdn = false;
        row = core.loop.Step(0., 0., 0., input, &axial_mdn);
        core.state[19] += core.loop.last_mdn();
        core.state[20] = input.brain.size();
        core.state[21] = input.brain.empty() ? 0. : input.brain.front().rate_hz;
        core.state[22] = input.cord.empty() ? 0. : input.cord.at(1);
        core.state[23] += core.loop.emitted_mdn();
        core.state[24] += axial_mdn;
      } else {
        row = core.loop.Step(.5, 0., core.gradient);
      }
      core.RecordEvents(row, core.loop.last_cast());
    }
    core.Read();
    core.WriteRecord(env,output);
    if (!env->ExceptionCheck()) env->SetFloatArrayRegion(vertices,0,kFloats,core.mesh.data());
  } catch (const std::exception& e) {
    Fail(env,e);
  }
}

#if defined(ORACLARVA_PROFILE_MUJOCO) && !defined(__ANDROID__)
JNIEXPORT jstring JNICALL Java_org_oraclarva_mobile_ResearchDisplayProbe_profile(
    JNIEnv* env, jclass, jlong handle) {
  try {
    if (!handle) {
      oraclarva::MobileMujoco::EnableTimers();
      return nullptr;
    }
    const auto& loop = reinterpret_cast<ResearchState*>(handle)->loop;
    std::ostringstream report;
    report.precision(17);
    report << R"({"stage_s":[)";
    for (int i=0; i<5; ++i) report << (i ? "," : "") << loop.stage_seconds[i];
    report << R"(],"body":)";
    loop.body().ReportTimers(report);
    auto text = report.str();
    if (!text.empty() && text.back() == '\n') text.pop_back();
    text += '}';
    return env->NewStringUTF(text.c_str());
  } catch (const std::exception& e) {
    Fail(env,e);
    return nullptr;
  }
}
#endif

#ifdef ORACLARVA_ALLOCATION_TEST
JNIEXPORT void JNICALL Java_org_oraclarva_mobile_NativeBridge_nativeResearchProfile(
    JNIEnv* env, jclass, jlong handle, jlongArray output) {
  std::array<jlong,20> stats{};
  if (!output || env->GetArrayLength(output)!=20) return;
  const auto& a=oraclarva::allocations;
  stats[0]=a.calls;
  stats[1]=a.bytes;
  stats[2]=static_cast<jlong>(a.events);
  struct rusage usage{};
  getrusage(RUSAGE_SELF,&usage);
#ifdef __APPLE__
  mach_task_basic_info_data_t basic{};
  mach_msg_type_number_t n=MACH_TASK_BASIC_INFO_COUNT;
  if (task_info(mach_task_self(),MACH_TASK_BASIC_INFO,reinterpret_cast<task_info_t>(&basic),&n)==KERN_SUCCESS)
    stats[3]=basic.resident_size;
  stats[4]=usage.ru_maxrss;
#else
  long total=0, rss=0;
  std::ifstream("/proc/self/statm")>>total>>rss;
  stats[3]=rss*sysconf(_SC_PAGESIZE);
  stats[4]=usage.ru_maxrss*1024;
#endif
  if (handle) {
    const auto& state=*reinterpret_cast<ResearchState*>(handle);
    for (int i=0; i<5; ++i) {
      stats[5+i]=a.stage_calls[i];
      stats[10+i]=a.stage_bytes[i];
      stats[15+i]=static_cast<jlong>(state.loop.stage_seconds[i]*1e9);
    }
  }
  env->SetLongArrayRegion(output,0,20,stats.data());
}
#endif

JNIEXPORT void JNICALL Java_org_oraclarva_mobile_NativeBridge_nativeResearchDestroy(
    JNIEnv*, jclass, jlong handle) {
  delete reinterpret_cast<ResearchState*>(handle);
}
#endif
}
