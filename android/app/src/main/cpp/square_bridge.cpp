#if !defined(ORACLARVA_SQUARE_BODY) || !defined(ORACLARVA_PROBE_COUNTER) || !defined(ORACLARVA_PROBE_THIN) || defined(NDEBUG)
#error Square retrieval requires isolated indexed Debug
#endif
#include <jni.h>
#include "research_loop.hpp"
#include "square_schedule.hpp"

// Fresh, untrained-in-place loop. Match native/square_body.cpp's little-endian
// double rows, int64 prefix spikes and double sums without retaining 29 MB in Java.
extern "C" JNIEXPORT void JNICALL Java_org_oraclarva_mobile_SquareProbe_readout(
    JNIEnv* env, jobject receiver, jstring directory, jint odor, jbyteArray totals) {
  using namespace square98;
  static_assert(sizeof(double)==8 && sizeof(std::int64_t)==8);
  if (!directory || !totals || env->GetArrayLength(totals)!=cells*8 || odor<0 || odor>2) {
    env->ThrowNew(env->FindClass("java/lang/IllegalArgumentException"),"invalid square trial");
    return;
  }
  jclass type=env->GetObjectClass(receiver);
  if (!type) return;
  jmethodID append=env->GetMethodID(type,"append","(I[B)V");
  if (!append) return;
  jbyteArray block=env->NewByteArray((columns+cells)*8);
  if (!block) return;
  const char* path=env->GetStringUTFChars(directory,nullptr);
  if (!path) return;
  try {
    auto loop=std::make_unique<oraclarva::ResearchLoop>(path);
    oraclarva::ResearchLoop::SensoryInput stimulus,blank;
    for(auto id:channels(odor)) stimulus.brain.push_back({id,150.});
    std::vector<double> sums(cells);
    for(int ms=0;ms<duration;++ms) {
      const auto row=loop->Step(.5,0.,0.,active(ms) ? stimulus : blank);
      static_assert(std::tuple_size<decltype(row)>::value==columns);
      env->SetByteArrayRegion(block,0,columns*8,reinterpret_cast<const jbyte*>(row.data()));
      if(env->ExceptionCheck()) break;
      if(ms<offset) {
        const auto& counts=loop->square_counts();
        if(counts.size()!=cells) throw std::runtime_error("invalid square brain size");
        if(ms<onset) {
          env->SetByteArrayRegion(block,columns*8,cells*8,reinterpret_cast<const jbyte*>(counts.data()));
          if(env->ExceptionCheck()) break;
        } else {
          for(int i=0;i<cells;++i) sums[i]+=counts[i];
        }
      }
      env->CallVoidMethod(receiver,append,ms,block);
      if(env->ExceptionCheck()) break;
    }
    if(!env->ExceptionCheck())
      env->SetByteArrayRegion(totals,0,cells*8,reinterpret_cast<const jbyte*>(sums.data()));
  } catch(const std::exception& failure) {
    if(!env->ExceptionCheck()) env->ThrowNew(env->FindClass("java/lang/IllegalStateException"),failure.what());
  }
  env->ReleaseStringUTFChars(directory,path);
}
