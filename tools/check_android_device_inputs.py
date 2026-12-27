"""Offline inventory for the Android benchmark. Never invokes Gradle, adb or JNI."""
import argparse
import hashlib
import json
from zipfile import BadZipFile
import os
from pathlib import Path
import re
import struct
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"tools"))
BENCHMARK = {
    "research98/seed0": "edd3db2dc2dffe42ed4b3cb6244d2a65c8987eb505223dfd6ad8e6e1d52dee1f",
    "conditioning98/android-dual/seed0": "d9cf4eda04e115dedf46e5f01ab5bb7588f4f6b485e6e57a5d5eb242a9e1230b",
}
MACHINES = {"arm64-v8a": 183, "x86_64": 62}
INDEXED = {
    "indexed98.bin": "36ebe8a5df23ab5f9e7034b4134a1900519297e4afb4e819e7fc01e471f0b15f",
    "indexed98/A.olb": "533d32c35aaac6c7ab41092f5471fa0ff03023b19125769f0362099892b234c3",
    "indexed98/B.olb": "8f4ec01c65971f03043d9b24db29b032d7576c7347d95dc2d15bd11331bea747",
}


def inspect_elf(data, abi):
    """Check ELF64 layout only. No assumption about Android loader compatibility."""
    if len(data) < 64 or data[:7] != b"\x7fELF\x02\x01\x01":
        raise ValueError("Expected little-endian ELF64")
    kind, machine, version, _, offset = struct.unpack_from("<HHIQQ", data, 16)
    size, stride, count = struct.unpack_from("<HHH", data, 52)
    if (kind != 3 or machine != MACHINES[abi] or version != 1 or size != 64 or stride != 56
            or offset < 64 or offset + stride*count > len(data)):
        raise ValueError("Wrong ABI or invalid ELF header")
    loads = []
    dynamic = False
    for i in range(count):
        tag, flags, start, addr, _, length, memory, align = struct.unpack_from(
            "<IIQQQQQQ", data, offset + stride*i)
        if tag not in (1, 2):
            continue
        if start + length > len(data) or length > memory:
            raise ValueError("Invalid segment size")
        if tag == 2:
            dynamic |= length >= 16
        else:
            loads.append((flags, start, addr, align))
    if not dynamic or not any(flags & 1 for flags, *_ in loads):
        raise ValueError("Missing dynamic or executable load segment")
    return dict(sha256=hashlib.sha256(data).hexdigest(), load_segments=len(loads),
                load_16k_aligned=all(a >= 16384 and a & (a-1) == 0 and (s-v) % 16384 == 0
                                     for _, s, v, a in loads))


def retention_coverage(files, java, runs):
    """Compare the actual export to the Debug loader pins and inspect every Python reference."""
    from check_android_retention import read_reference
    from itertools import product
    declaration = re.search(r"String\[\]\[\]\s+INPUTS\s*=\s*\{(.*?)\};", java.read_text(), re.S)
    pins = re.findall(r'"([0-9a-f]{64})"', declaration[1]) if declaration else []
    if len(pins) != 12:
        raise ValueError("expected six matched input pairs in Android Debug")
    for seed in range(6):
        for index, name in enumerate(("brain.olb", "training.cfg")):
            path = f"conditioning98/seed{seed}/{name}"
            if hashlib.sha256(files[path]).hexdigest() != pins[2*seed+index]:
                raise ValueError(f"Android Debug hash mismatch: {path}")
    errors = {}
    for seed, order, group in product(range(6), ("AB", "BA"), ("A+", "B+")):
        try:
            read_reference(seed, order, group, runs)
        except (OSError, ValueError, KeyError, BadZipFile, EOFError) as e:
            errors[f"{seed}-{order}-{group}"] = str(e)
    return dict(input_pairs=6, references=24-len(errors), errors=errors, complete=not errors)


def sdk_tools(sdk):
    """Offline POSIX SDK package checks for the two API 26 native targets."""
    host = sys.platform + "-x86_64"

    def executable(path):
        return path.is_file() and os.access(path, os.X_OK)

    ndk = []
    for marker in sorted((sdk/"ndk").glob("*/source.properties")):
        root = marker.parent
        llvm = root/"toolchains/llvm/prebuilt"/host
        if ((root/"build/cmake/android.toolchain.cmake").is_file()
                and all(executable(llvm/"bin"/tool) for tool in ("clang++", "ld.lld", "llvm-ar"))
                and all((llvm/"sysroot/usr/lib"/target/"26/libc.so").is_file()
                        for target in ("aarch64-linux-android", "x86_64-linux-android"))):
            ndk.append(root.name)
    cmake = sdk/"cmake/3.28.3/bin"
    return dict(sdk=str(sdk), platform=(sdk/"platforms/android-36/android.jar").is_file(),
                adb=executable(sdk/"platform-tools/adb"), cmake=executable(cmake/"cmake"),
                ninja=executable(cmake/"ninja"), ndk_host=host, ndk=ndk,
                build_tools=[root.name for root in sorted((sdk/"build-tools").glob("*"))
                             if all(executable(root/tool) for tool in ("aapt2", "zipalign", "apksigner"))])


def inventory(sdk, mujoco):
    from android_research_archive import bundle, matched_files, archive
    local = ROOT/"data/local"
    result = sdk_tools(sdk)
    result["bundles"] = {}
    exported = {}
    for name, training in [("research98/seed0", False), ("conditioning98/android-dual/seed0", True)]:
        try:
            files = bundle(local/name, training)
            exported.update(files)
            manifest = next(raw for key, raw in files.items() if key.endswith("/manifest.json"))
            digest = hashlib.sha256(manifest).hexdigest()
            result["bundles"][name] = dict(sha256=digest, benchmark_match=digest == BENCHMARK[name])
        except (OSError, ValueError, KeyError, BadZipFile, EOFError) as e:
            result["bundles"][name] = {"error": str(e)}
    try:
        if any("error" in row for row in result["bundles"].values()):
            raise ValueError("missing base or training bundle")
        exported.update(matched_files(exported, local/"research98"))
        java = ROOT/"android/app/src/debug/java/org/oraclarva/mobile/MatchedTraining.java"
        report = retention_coverage(exported, java, local/"l1em_public_connectome/runs/control/mujoco_v1")
        report["archive_sha256"] = hashlib.sha256(archive(exported)).hexdigest()
        result["optional_retention"] = report
    except (OSError, ValueError, KeyError, BadZipFile, EOFError) as e:
        result["optional_retention"] = dict(complete=False, error=str(e))
    assets = local/"indexed-playback-assets"
    result["optional_indexed"] = {
        name: (assets/name).is_file() and hashlib.sha256((assets/name).read_bytes()).hexdigest() == digest
        for name, digest in INDEXED.items()}
    result["mujoco"] = {}
    if mujoco is None:
        result["mujoco"]["error"] = "No --mujoco-root supplied"
    else:
        header = mujoco/"include/mujoco/mujoco.h"
        result["mujoco"]["step98_header"] = header.is_file() and bool(re.search(
            r"^\s*#define\s+mjVERSION_HEADER\s+4001000\b", header.read_text(), re.M))
        for abi in MACHINES:
            try:
                result["mujoco"][abi] = inspect_elf((mujoco/"lib"/abi/"libmujoco.so").read_bytes(), abi)
            except (OSError, ValueError) as e:
                result["mujoco"][abi] = {"error": str(e)}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sdk", type=Path, default=Path(os.getenv("ANDROID_HOME") or
                        os.getenv("ANDROID_SDK_ROOT") or Path.home()/"Library/Android/sdk"))
    parser.add_argument("--mujoco-root", type=Path, help="Same path as -PoraclarvaMujocoRoot")
    parser.add_argument("--require-indexed-device", action="store_true",
                        help="Exit 1 if local prerequisites for the indexed device check are missing")
    args = parser.parse_args()
    report = inventory(args.sdk, args.mujoco_root)
    missing = [key for key in ("platform", "adb", "cmake", "ninja", "ndk", "build_tools")
               if not report[key]]
    if not report["mujoco"].get("step98_header"):
        missing.append("MuJoCo 4.1.0 header")
    missing.extend(abi for abi in MACHINES if "sha256" not in report["mujoco"].get(abi, {}))
    missing.extend(name for name, valid in report["optional_indexed"].items() if not valid)
    missing.extend(name for name, row in report["bundles"].items() if not row.get("benchmark_match"))
    report["indexed_device_missing"] = missing
    print(json.dumps(report, indent=2))
    if args.require_indexed_device and missing:
        raise SystemExit(1)
