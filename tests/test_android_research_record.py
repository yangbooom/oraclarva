"""Exercise production JNI recording with synthetic, already-observed event rows."""
import subprocess
import sys

from tools.build_android_host_bridge import ROOT, jdk_home


def test_live_jni_legacy_and_bilateral_record(tmp_path):
    java = tmp_path/"RecordProbe.java"
    java.write_text(r"""
import java.util.Arrays;
class RecordProbe {
    static native boolean record(double[] output, int events);
    public static void main(String[] args) {
        System.load(args[0]);
        double[] a = new double[69], b = new double[71];
        if (!record(b, 0) || b[69]!=0 || b[70]!=0) throw new AssertionError("initial frame");
        if (!record(a, 5) || !record(b, 5)) throw new AssertionError("valid width");
        if (!Arrays.equals(a, Arrays.copyOf(b, 69))) throw new AssertionError("legacy prefix");
        for (int i=0; i<69; i++) {
            double expected = i==1 ? 5 : i==2 ? .005 : i==10 ? 2 : i==15 ? 1 : i==16 ? 4 : (i>10 && i<15) ? 0 : i+.25;
            if (a[i]!=expected) throw new AssertionError("column "+i);
        }
        if (b[69]!=3 || b[70]!=2) throw new AssertionError("lost sided event");
        if (record(null, 5)) throw new AssertionError("null output");
        for (int size : new int[]{0, 68, 70, 72}) {
            double[] wrong = new double[size];
            if (record(wrong, 5) || !Arrays.equals(wrong, new double[size]))
                throw new AssertionError("invalid width "+size);
        }
    }
}
""")
    cpp = tmp_path/"probe.cpp"
    cpp.write_text(r"""
#include "RecordProbe.h"
#include "research_record.hpp"
JNIEXPORT jboolean JNICALL Java_RecordProbe_record(JNIEnv* env, jclass, jdoubleArray out, jint events) {
  if (!ResearchRecord::ValidOutput(env,out)) return JNI_FALSE;
  ResearchRecord record;
  for (int i=0;i<69;++i)
    if (i!=1 && i!=2 && (i<10 || i>16)) record.state[i]=i+.25;
  const bool left[]={true,false,true,true,false}, right[]={false,true,true,false,false};
  if (events<0 || events>5) return JNI_FALSE;
  for (int i=0;i<events;++i) {
    std::array<double,46> row{};
    row[39]=i==1 || i==2;
    row[44]=i==4;
    row[45]=left[i] || right[i];
    record.RecordEvents(row, {left[i],right[i]});
  }
  record.WriteRecord(env,out);
  return JNI_TRUE;
}
""")
    jdk = jdk_home()
    folder = ROOT/"android/app/src/main/cpp"
    subprocess.run([jdk/"bin/javac", "-h", tmp_path, "-d", tmp_path, java], check=True)
    library = tmp_path/("probe.dylib" if sys.platform == "darwin" else "probe.so")
    subprocess.run(["c++", "-std=c++17", "-Wall", "-Wextra", "-Werror", "-shared", "-fPIC",
                    "-I", folder, "-I", jdk/"include", "-I", jdk/"include"/sys.platform,
                    cpp, "-o", library], check=True)
    subprocess.run([jdk/"bin/java", "-Xcheck:jni", "-cp", tmp_path, "RecordProbe", library], check=True)
