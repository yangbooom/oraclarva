#ifndef ORACLARVA_MATCHED_DEBUG
#error Debug training option required
#endif
#include "matched_results.hpp"
#include <jni.h>
#include <stdexcept>

namespace {
jbyteArray RunMatched(JNIEnv* env, jstring directory, jint seed, jboolean reward_a,
                      bool second, bool omit, const char* retention) {
  if (!directory) return nullptr;
  const char* path = env->GetStringUTFChars(directory, nullptr);
  if (!path) return nullptr;
  try {
    const std::string dir(path);
    oraclarva::MobileBrain brain(dir+"/brain.olb");
    auto input = oraclarva::ReadConditioning(dir+"/training.cfg", brain.counts().size());
    if (brain.counts().size()!=3066 || seed<0 || seed>5 || input.seed!=static_cast<unsigned>(seed) || !input.reward_a ||
        input.config.kc.size()!=222 || input.config.mbon.size()!=48 ||
        input.odor_a.size()!=6 || input.odor_b.size()!=6 || input.sugar.size()!=4)
      throw std::invalid_argument("wrong matched training template");
    input.reward_a = reward_a == JNI_TRUE;
    std::vector<unsigned char> payload;
    if (retention) {
      payload = oraclarva::PackMatchedResults(oraclarva::MatchedRetention::TrainAndRun(brain, input, retention));
    } else {
      const auto km = brain.ConditionMatched(input, second, omit);
      payload.resize(km.size()*sizeof(double));
      std::memcpy(payload.data(), km.data(), payload.size());
    }
    env->ReleaseStringUTFChars(directory, path);
    const auto size = static_cast<jsize>(payload.size());
    auto bytes = env->NewByteArray(size);
    if (bytes) env->SetByteArrayRegion(bytes, 0, size, reinterpret_cast<const jbyte*>(payload.data()));
    return bytes;
  } catch (const std::exception& e) {
    env->ReleaseStringUTFChars(directory, path);
    if (!env->ExceptionCheck()) env->ThrowNew(env->FindClass("java/lang/IllegalStateException"), e.what());
    return nullptr;
  }
}
}  // namespace

extern "C" JNIEXPORT jbyteArray JNICALL Java_org_oraclarva_mobile_MatchedTraining_train(
    JNIEnv* env, jclass, jstring directory, jint seed, jboolean reward_a, jboolean second, jboolean omit) {
  return RunMatched(env, directory, seed, reward_a, second == JNI_TRUE, omit == JNI_TRUE, nullptr);
}

extern "C" JNIEXPORT jbyteArray JNICALL Java_org_oraclarva_mobile_MatchedTraining_retain(
    JNIEnv* env, jclass, jstring directory, jint seed, jboolean reward_a, jboolean ab) {
  return RunMatched(env, directory, seed, reward_a, false, false, ab == JNI_TRUE ? "AB" : "BA");
}
