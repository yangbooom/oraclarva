"""Compile all three app CMake configurations and resolve declared JNI names on the host."""
import argparse
import ctypes
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile

from build_android_host_bridge import ROOT, jdk_home


def check(tmp, research, specialized=False, smoke=False, parity=False, learning=False, decoupled=False, profile=False, batch=5, actuation=False, indexed=False, dense=False, indexed_dense=False, matched=False):
    if batch not in (5, 10):
        raise ValueError("Unsupported display period")
    decoupled = decoupled or profile
    app = ROOT / "android/app/src/main"
    source = (app / "kotlin/org/oraclarva/mobile/NativeBridge.kt").read_text()
    names = re.findall(r"@JvmStatic\s+external fun (\w+)\(", source)
    if not names or len(set(names)) != source.count("external fun"):
        raise ValueError("Unexpected or overloaded Kotlin native declaration")
    name = re.search(r'System.loadLibrary\("(\w+)"\)', source).group(1)
    build = tmp / ("specialized" if specialized else "research" if research else "default")
    jni = jdk_home() / "include"
    platform = "darwin" if sys.platform == "darwin" else "linux"
    flags = f'-I"{jni}" -I"{jni / platform}"'
    if profile and specialized:
        flags += " -DORACLARVA_PROFILE_MUJOCO"
    if dense and specialized:
        if not actuation:
            raise ValueError("dense derivative requires fixed actuation")

    config = "Debug" if specialized else "Release"
    args = ["cmake", "-S", app / "cpp", "-B", build, f"-DCMAKE_BUILD_TYPE={config}",
            f"-DCMAKE_CXX_FLAGS={flags}"]
    if research:
        import mujoco
        home = Path(mujoco.__file__).parent
        sdk = tmp / ("host-specialized" if specialized else "host-only")
        lib = sdk / "lib/host"
        lib.mkdir(parents=True)
        (sdk / "include").symlink_to(home / "include")
        pattern = "libmujoco.*.dylib" if platform == "darwin" else "libmujoco.so.*"
        library = next(home.glob(pattern))
        (lib / "libmujoco.so").symlink_to(library)
        if platform == "darwin":
            framework = sdk / "mujoco.framework/Versions/A"
            framework.mkdir(parents=True)
            (framework / library.name).symlink_to(library)
        args.extend(["-DANDROID_ABI=host", f"-DORACLARVA_MUJOCO_ROOT={sdk}",
                     f"-DCMAKE_BUILD_RPATH={home};{sdk}"])
    if matched and specialized:
        args.append("-DORACLARVA_MATCHED_DEBUG=ON")
        for label, override in (("release", "-DCMAKE_BUILD_TYPE=Release"), ("missing", "-DORACLARVA_MUJOCO_ROOT=")):
            rejected = subprocess.run([*args, "-B", tmp/("matched-"+label), override],
                                      text=True, capture_output=True)
            if not rejected.returncode or "Matched training requires" not in rejected.stderr:
                raise ValueError("Unprotected matched training build")
    if indexed_dense:
        if not indexed or not specialized or dense:
            raise ValueError("Use separate indexed dense host experiment")
        args.append("-DORACLARVA_HOST_INDEXED_DENSE=ON")
    if indexed and specialized:
        args.extend(["-DORACLARVA_INDEXED_DEBUG=ON", "-DCMAKE_EXPORT_COMPILE_COMMANDS=ON"])
        for label, flag in (("release", "-DCMAKE_BUILD_TYPE=Release"), ("missing", "-DORACLARVA_MUJOCO_ROOT=")):
            bad = subprocess.run([*args, "-B", tmp/("indexed-"+label), flag], capture_output=True, text=True)
            if not bad.returncode or "Indexed retrieval requires" not in bad.stderr:
                raise ValueError("Unprotected indexed build")
    if specialized:
        args.append("-DORACLARVA_SPECIALIZED_DEBUG=ON")
        if actuation:
            args.append("-DORACLARVA_ACTUATION_DEBUG=ON")
            invalid = subprocess.run([*args, "-B", tmp/"unspecialized", "-DORACLARVA_SPECIALIZED_DEBUG=OFF"],
                                     text=True, capture_output=True)
            if not invalid.returncode or "Actuation requires" not in invalid.stderr:
                raise ValueError("Actuation enabled without specialized Debug")
        if dense:
            args.extend(["-DORACLARVA_DENSE_DERIVATIVE_DEBUG=ON", "-DCMAKE_EXPORT_COMPILE_COMMANDS=ON"])
            rejected = subprocess.run([*args,"-B",tmp/"noactuation","-DORACLARVA_ACTUATION_DEBUG=OFF"],
                                      text=True,capture_output=True)
            if not rejected.returncode or "Dense derivative requires" not in rejected.stderr:
                raise ValueError("Dense derivative enabled without actuation")
        for label, overrides in (("release", ["-DCMAKE_BUILD_TYPE=Release"]),
                                 ("missing", ["-DORACLARVA_MUJOCO_ROOT="])):
            rejected = subprocess.run([*args, "-B", tmp/label, *overrides],
                                      text=True, capture_output=True)
            if not rejected.returncode or "Specialized physics requires" not in rejected.stderr:
                raise ValueError(f"Expected {label} rejection")
        subprocess.run(["c++", "-std=c++17", "-Wall", "-Wextra", "-Werror", "-ffp-contract=off",
                        "-fsyntax-only", "-D__ANDROID__", "-DORACLARVA_MUJOCO_PROBE",
                        "-DORACLARVA_DEVICE_IMPLICIT_DEBUG", "-DORACLARVA_TEST_TWO_SITE",
                        *(["-DORACLARVA_TEST_ACTUATION"] if actuation else []),
                        *(["-DORACLARVA_TEST_DENSE_DERIVATIVE"] if dense else []),
                        "-DORACLARVA_TEST_IMPLICIT", "-I", jni, "-I", jni/platform,
                        "-I", ROOT/"native", "-I", home/"include", app/"cpp/research_bridge.cpp",
                        ROOT/"native/mobile_mujoco.cpp"], check=True)
    subprocess.run(args, check=True, stdout=sys.stderr)
    subprocess.run(["cmake", "--build", build, "--parallel", "1"], check=True, stdout=sys.stderr)
    ext = "dylib" if platform == "darwin" else "so"
    bridge = ctypes.CDLL(str(build / f"lib{name}.{ext}"))
    if indexed and specialized:
        commands = json.loads((build/"compile_commands.json").read_text())
        for row in commands:
            dedicated = "oraclarva_indexed.dir/" in row["command"]
            for flag in ("ORACLARVA_PROBE_COUNTER", "ORACLARVA_PROBE_THIN"):
                if (flag in row["command"]) != dedicated:
                    raise ValueError("Indexed macro leakage")
        companion = ctypes.CDLL(str(build/f"liboraclarva_indexed.{ext}"))
        if hasattr(companion, "Java_org_oraclarva_mobile_MatchedTraining_train"):
            raise ValueError("Matched training leaked into indexed library")
        for method in ("readout","liveOpen","liveAdvance","liveClose"):
            symbol = "Java_org_oraclarva_mobile_IndexedProbe_"+method
            if not hasattr(companion, symbol) or hasattr(bridge, symbol):
                raise ValueError("Indexed JNI export not isolated: "+method)
    if (dense or indexed_dense) and specialized:
        for unit in json.loads((build/"compile_commands.json").read_text()):
            active = "ORACLARVA_TEST_DENSE_DERIVATIVE" in unit["command"]
            target = "oraclarva_indexed" if indexed_dense else "oraclarva_android"
            if active != (target+".dir/" in unit["command"]):
                raise ValueError("Wrong dense derivative target")
    if hasattr(bridge, "Java_org_oraclarva_mobile_ResearchLearningParity_denseDerivativeActive") != specialized:
        raise ValueError("Unexpected dense derivative indicator")
    if hasattr(bridge, "Java_org_oraclarva_mobile_MatchedTraining_train") != (matched and specialized):
        raise ValueError("Unexpected matched JNI export")
    optional = {"nativeResearchCreate", "nativeResearchCreateContinuous",
                "nativeResearchCreateConditioned", "nativeResearchCreateTouch",
                "nativeResearchAdvance", "nativeResearchDestroy"}
    expected = set(names) if research else set(names) - optional
    resolved = {m for m in names if hasattr(bridge, f"Java_org_oraclarva_mobile_NativeBridge_{m}")}
    if expected != resolved:
        raise RuntimeError(f"Unexpected JNI exports: {expected ^ resolved}")
    # This JNI method only returns a compile-time constant and never touches JNIEnv.
    available = bridge.Java_org_oraclarva_mobile_NativeBridge_nativeResearchAvailable
    available.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    available.restype = ctypes.c_ubyte
    if available(None, None) != int(research):
        raise RuntimeError("Unexpected research capability")
    special = bridge.Java_org_oraclarva_mobile_NativeBridge_nativeSpecializedAvailable
    special.argtypes = available.argtypes
    special.restype = ctypes.c_ubyte
    if special(None, None) != int(specialized):
        raise RuntimeError("Unexpected specialized capability")
    report = {"research": research, "specialized": specialized, "resolved_names": len(resolved)}
    if hasattr(bridge, "Java_org_oraclarva_mobile_ResearchLearningParity_snapshot") != specialized:
        raise ValueError("Unexpected debug learning snapshot visibility")
    if (smoke or parity or learning or decoupled) and research:
        import numpy as np
        from export_research_bundle import verify, digest
        folder = ROOT/"data/local/research98/seed0"
        if verify(folder)["seed"] != 0 or digest(folder/"manifest.json") != (
                "edd3db2dc2dffe42ed4b3cb6244d2a65c8987eb505223dfd6ad8e6e1d52dee1f"):
            raise ValueError("Expected the original seed-0 bundle")
        java = ROOT/"tools/android_host_bridge/org/oraclarva/mobile"
        subprocess.run([jdk_home()/"bin/javac", "-d", build, java/"NativeBridge.java",
                        java/"ResearchProbe.java"], check=True)
        raw = subprocess.check_output([jdk_home()/"bin/java", f"-Djava.library.path={build}",
                                      "-cp", build, "org.oraclarva.mobile.ResearchProbe", folder], text=True)
        xyz = np.fromstring(raw, sep=" ").reshape(13, 3)
        with np.load(ROOT/"data/local/l1em_public_connectome/runs/control/mujoco_v1/crawl_v98/seed0.npz") as ref:
            np.testing.assert_array_equal((xyz[:, :2]*1e6).astype(np.float32), ref["nodes_um"][0])
        report["uniform_ms"] = 1
        if parity:
            from benchmark_android_research import reference_hashes
            helper = app.parent/"debug/java/org/oraclarva/mobile/ResearchParity.java"
            subprocess.run([jdk_home()/"bin/javac", "-cp", build, "-d", build, helper,
                            java/"ResearchParityProbe.java"], check=True)
            hashes = subprocess.check_output([jdk_home()/"bin/java", f"-Djava.library.path={build}",
                                              "-cp", build, "org.oraclarva.mobile.ResearchParityProbe",
                                              folder], text=True).splitlines()
            reference = reference_hashes()
            if hashes != [reference["xy_sha256"], reference["events_sha256"]]:
                raise ValueError(f"Uniform JNI mismatch {hashes}")
            report["parity"] = reference
        if (learning or decoupled) and specialized:
            from benchmark_android_research import learning_reference
            from export_android_conditioning import verify_training
            training = ROOT/"data/local/conditioning98/android-dual/seed0"
            verify_training(training)
            if digest(training/"manifest.json") != "d9cf4eda04e115dedf46e5f01ab5bb7588f4f6b485e6e57a5d5eb242a9e1230b":
                raise ValueError("Wrong training bundle")
            probe = "ResearchDisplayProbe" if decoupled else "ResearchLearningProbe"
            helper = app.parent/"debug/java/org/oraclarva/mobile/ResearchLearningParity.java"
            subprocess.run([jdk_home()/"bin/javac", "-cp", build, "-d", build, helper,
                            java/f"{probe}.java"], check=True)
            output = subprocess.check_output([jdk_home()/"bin/java",
                                 f"-Djava.library.path={build}", "-cp", build,
                                 f"org.oraclarva.mobile.{probe}", training,
                                 *([str(batch)] if decoupled else []), *(["profile"] if profile else [])]).splitlines()
            if profile:
                snapshots = json.loads(output.pop(0))
                if [s["body"]["substeps"] for s in snapshots] != [180000, 380000]:
                    raise ValueError("Missing physics samples")
                report["cumulative_profile"] = snapshots
            timing, summary = output
            learned = json.loads(summary)
            report["decoupled_60hz_host" if decoupled else "adaptive_60hz_host"] = json.loads(timing)
            if decoupled:
                report["decoupled_60hz_host"]["batch_ms"] = batch
            if learned != learning_reference():
                raise ValueError(f"Learning mismatch: {learned}")
            report["learning"] = learned
            report["actuation"] = actuation
            if dense:
                report["dense_derivative"] = True
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--indexed-build", action="store_true", help="Build separate indexed diagnostic and check target isolation")
    parser.add_argument("--smoke", action="store_true", help="Also run one JNI tick in both research variants")
    parser.add_argument("--parity", action="store_true", help="Check 10 s of XY and neural events")
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument("--profile-display", action="store_true", help="Profile decoupled JNI at 18 and 38 s")
    mode_group.add_argument("--decoupled", action="store_true", help="38 s learning with a separate 60 Hz display sampler")
    mode_group.add_argument("--learning", action="store_true", help="Compare 38 s A+ minus-Y debug JNI to Python")
    parser.add_argument("--batch-ms", type=int, choices=(5, 10), default=5)
    parser.add_argument("--actuation", action="store_true", help="Use fixed actuation during continuous trials")
    parser.add_argument("--dense-derivative", action="store_true", help="Specialized Debug dense derivative assembly")
    parser.add_argument("--matched-build", action="store_true", help="Also build matched training JNI for Debug")
    parser.add_argument("--build-only", action="store_true", help="Check all builds without advancing any model")
    args = parser.parse_args()
    if args.dense_derivative and not args.actuation:
        parser.error("--dense-derivative requires --actuation")
    if args.build_only and (args.smoke or args.parity or args.decoupled or args.profile_display or args.learning):
        parser.error("--build-only cannot run a simulation")
    if args.actuation and not (args.decoupled or args.profile_display or args.learning or args.build_only):
        parser.error("--actuation requires a continuous trial")
    if args.batch_ms != 5 and not (args.decoupled or args.profile_display):
        parser.error("--batch-ms requires --decoupled or --profile-display")
    with tempfile.TemporaryDirectory() as tmp:
        print(json.dumps([check(Path(tmp), mode, special, args.smoke, args.parity, args.learning, args.decoupled, args.profile_display, args.batch_ms, args.actuation, args.indexed_build, args.dense_derivative, matched=args.matched_build) for mode, special in
                          [(False, False), (True, False), (True, True)]]))
