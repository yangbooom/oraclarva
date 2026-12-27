"""Compile Android matched JNI declarations and validate inputs without a research trial."""
from pathlib import Path
import subprocess
import sys

import pytest

from tools.build_android_host_bridge import ROOT, jdk_home


def test_matched_input_template_and_android_guard(tmp_path):
    pkg = Path("org/oraclarva/mobile")
    app = ROOT/"android/app/src"
    jdk = jdk_home()
    probe = tmp_path/"MatchedProbe.java"
    probe.write_text("""
package org.oraclarva.mobile;
import java.io.File;
import java.nio.file.*;
public class MatchedProbe {
  public static void main(String[] args) throws Exception {
    File source = new File(args[0]);
    Path temp = Path.of(args[1]);
    for (int seed=0;seed<6;seed++) {
      File dir = new File(source, "seed"+seed);
      MatchedTraining.prepare(dir, temp, seed);
      try {
        MatchedTraining.prepare(dir, temp, (seed+1)%6);
        throw new AssertionError("accepted mixed graph");
      } catch (java.io.IOException expected) {
        if (!expected.getMessage().contains("brain.olb")) throw expected;
      }
    }
    for (int seed : new int[]{-1,6}) {
      try {
        MatchedTraining.prepare(source, temp, seed);
        throw new AssertionError("accepted bad seed");
      } catch (IllegalArgumentException expected) {}
    }
    Files.writeString(temp.resolve("training.cfg"), "changed");
    try {
      MatchedTraining.prepare(temp.toFile(), Files.createDirectory(temp.resolve("invalid")), 5);
      throw new AssertionError("accepted mismatched template");
    } catch (java.io.IOException expected) {
      if (!expected.getMessage().contains("training.cfg")) throw expected;
    }
    try {
      MatchedTraining.measure(temp.toFile(), "A+", "unpaired", 0);
      throw new AssertionError("accepted unknown mode");
    } catch (IllegalArgumentException expected) {}
  }
}
""")
    subprocess.run([jdk/"bin/javac", "-d", tmp_path, "-h", tmp_path,
                    app/"debug/java"/pkg/"MatchedTraining.java", probe], check=True)
    opts = ["c++", "-std=c++17", "-Wall", "-Wextra", "-Werror", "-fsyntax-only",
            "-D__ANDROID__", "-DORACLARVA_MATCHED_DEBUG", "-I", ROOT/"native",
            "-I", jdk/"include", "-I", jdk/"include/darwin", "-I", jdk/"include/linux",
            "-include", tmp_path/"org_oraclarva_mobile_MatchedTraining.h", app/"main/cpp/matched_bridge.cpp"]
    subprocess.run([*opts, "-DORACLARVA_MUJOCO_PROBE"], check=True)
    for extra in ([], ["-DORACLARVA_MUJOCO_PROBE", "-DNDEBUG"],
                  ["-DORACLARVA_MUJOCO_PROBE", "-DORACLARVA_PROBE_COUNTER"]):
        bad = subprocess.run([*opts, *extra], capture_output=True)
        assert bad.returncode and b"requires sequential research Debug" in bad.stderr
    source = ROOT/"data/local/conditioning98/android-dual/seed0"
    if not source.exists():
        pytest.skip("requires seed 0 template")
    sys.path.insert(0, str(ROOT/"tools"))
    from android_research_archive import bundle, matched_files
    from check_native_conditioning import build
    research = ROOT/"data/local/research98"
    if not all((research/f"seed{i}/brain.olb").exists() for i in range(6)):
        pytest.skip("requires six original research graphs")
    files = bundle(source, True)
    additional = matched_files(files, research)
    assert len(additional) == 10
    for name, raw in (files | additional).items():
        path = tmp_path/name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    folder = (tmp_path/"conditioning98").resolve()
    subprocess.run([jdk/"bin/java", "-cp", tmp_path, "org.oraclarva.mobile.MatchedProbe",
                    folder, tmp_path.resolve()], check=True)
    inspect = build(tmp_path)
    for seed in range(6):
        directory = folder/f"seed{seed}"
        assert (directory/"training.cfg").read_text().splitlines()[0] == f"OLTRAIN1 3066 {seed} A+ paired 0.002 8"
        assert len(subprocess.check_output([inspect, directory, "--inspect"])) == 222*48*8
    (folder/"seed1/brain.olb").write_bytes((folder/"seed0/brain.olb").read_bytes())
    with pytest.raises(ValueError, match="seed 1 graph"):
        matched_files(files, folder)


def test_retention_native_to_java_records(tmp_path):
    """Synthetic matrices, no calls to neural or physics kernels."""
    import hashlib
    import struct
    app = ROOT/"android/app/src"
    jdk = jdk_home()
    probe = tmp_path/"pack.cpp"
    probe.write_text(r'''
#include "matched_results.hpp"
#include <iostream>
int main() {
  oraclarva::MatchedRetention::States states;
  int n = 12;
  for (auto name : {"naive","trained","retained","AB","AB_retrained","AB_no_sugar",
                    "BA","BA_retrained","BA_no_sugar","rest","rest_retrained","rest_no_sugar"})
    states[name] = std::vector<double>(222*48, n--);
  auto data = oraclarva::PackMatchedResults(states);
  std::cout.write(reinterpret_cast<const char*>(data.data()), data.size());
  states.at("trained").pop_back();
  try { oraclarva::PackMatchedResults(states); } catch (const std::invalid_argument&) { return 0; }
  return 1;
}
''')
    exe = tmp_path/"pack"
    subprocess.run(["c++", "-std=c++17", "-Wall", "-Wextra", "-Werror", "-D__ANDROID__",
                    "-DORACLARVA_MATCHED_DEBUG", "-DORACLARVA_MUJOCO_PROBE", "-I", ROOT/"native",
                    "-I", app/"main/cpp", probe, "-o", exe], check=True)
    records = tmp_path/"records"
    records.write_bytes(subprocess.check_output([exe]))
    java = tmp_path/"Results.java"
    java.write_text(r'''
package org.oraclarva.mobile;
import java.nio.*;
import java.nio.file.*;
import java.util.Arrays;
class Results {
    static void reject(byte[] data) throws Exception {
        try { MatchedTraining.stageDigests(data); }
        catch (java.io.IOException expected) { return; }
        throw new AssertionError("accepted bad retention record");
    }
    public static void main(String[] args) throws Exception {
        byte[] data = Files.readAllBytes(Path.of(args[0]));
        MatchedTraining.stageDigests(data).forEach((name, hash) -> System.out.println(name+" "+hash));
        reject(null);
        reject(Arrays.copyOf(data, data.length-1));
        int stride = 16+222*48*8;
        byte[] bad = data.clone();
        System.arraycopy(data, 0, bad, stride, 16);
        reject(bad);
        bad = data.clone(); bad[0] = 'X'; reject(bad);
        for (double v : new double[]{Double.NaN, -1., 10.}) {
            bad = data.clone();
            // First record in std::map order is AB (parent retained = 10).
            // AB_no_sugar is the next record and has parent AB = 9.
            ByteBuffer.wrap(bad).order(ByteOrder.LITTLE_ENDIAN).putDouble(stride+16, v);
            reject(bad);
        }
    }
}
''')
    subprocess.run([jdk/"bin/javac", "-d", tmp_path, java,
                    app/"debug/java/org/oraclarva/mobile/MatchedTraining.java"], check=True)
    output = subprocess.check_output([jdk/"bin/java", "-cp", tmp_path,
                                      "org.oraclarva.mobile.Results", records], text=True)
    names = "naive trained retained AB AB_retrained AB_no_sugar BA BA_retrained BA_no_sugar rest rest_retrained rest_no_sugar"
    assert dict(line.split() for line in output.splitlines()) == {
        name: hashlib.sha256(struct.pack("<d", 12-i)*(222*48)).hexdigest()
        for i, name in enumerate(names.split())
    }
