import struct
import pytest

from tools.check_android_device_inputs import inspect_elf


def image(machine=183, align=16384):
    ident = b"\x7fELF\x02\x01\x01" + bytes(9)
    header = struct.pack("<16sHHIQQQIHHHHHH", ident, 3, machine, 1, 0, 64, 0, 0, 64, 56, 2, 0, 0, 0)
    load = struct.pack("<IIQQQQQQ", 1, 5, 0, 0, 0, 192, 192, align)
    dynamic = struct.pack("<IIQQQQQQ", 2, 6, 176, 176, 0, 16, 16, 8)
    return header + load + dynamic + bytes(16)


def test_abi_and_page_alignment():
    assert inspect_elf(image(), "arm64-v8a")["load_16k_aligned"]
    assert not inspect_elf(image(62, 4096), "x86_64")["load_16k_aligned"]
    for bad in (image(62), image()[:-1], b"\xcf\xfa\xed\xfe"+bytes(188),
                image()[:120]+bytes(72), image()[:4]+b"\x01"+image()[5:]):
        with pytest.raises(ValueError):
            inspect_elf(bad, "arm64-v8a")


def test_inventory_distinguishes_missing_sdk_and_wrong_binary(tmp_path):
    from tools.check_android_device_inputs import inventory
    root = tmp_path / "mj"
    for abi in ("arm64-v8a", "x86_64"):
        path = root / "lib" / abi / "libmujoco.so"
        path.parent.mkdir(parents=True)
        path.write_bytes(image())
    report = inventory(tmp_path / "sdk", root)
    assert not report["ndk"] and not report["platform"]
    assert report["mujoco"]["arm64-v8a"]["load_16k_aligned"]
    assert "error" in report["mujoco"]["x86_64"]
    assert not report["mujoco"]["step98_header"]


def test_retention_coverage_checks_templates_and_all_conditions(tmp_path, monkeypatch):
    import hashlib
    import check_android_retention
    from tools.check_android_device_inputs import retention_coverage

    files = {f"conditioning98/seed{s}/{name}": f"{s}-{name}".encode()
             for s in range(6) for name in ("brain.olb", "training.cfg")}
    java = tmp_path/"MatchedTraining.java"
    java.write_text("private static final String[][] INPUTS = {\n" + "".join(
        '"'+hashlib.sha256(value).hexdigest()+'",\n' for value in files.values()) + "};")
    calls = []

    def check(seed, order, group, runs):
        calls.append((seed, order, group))
        if (seed, order, group) == (5, "BA", "A+"):
            raise ValueError("bad reference")

    monkeypatch.setattr(check_android_retention, "read_reference", check)
    report = retention_coverage(files, java, tmp_path)
    assert len(set(calls)) == 24 and report["references"] == 23
    assert report["errors"] == {"5-BA-A+": "bad reference"}
    assert not report["complete"]
    files["conditioning98/seed4/training.cfg"] = b"changed"
    with pytest.raises(ValueError, match="seed4/training.cfg"):
        retention_coverage(files, java, tmp_path)


def test_sdk_rejects_partial_packages_and_non_executable_tools(tmp_path):
    from tools.check_android_device_inputs import sdk_tools

    def add(name, executable=False):
        path = tmp_path/name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("stub")
        path.chmod(0o755 if executable else 0o644)

    add("platform-tools/adb")
    add("cmake/3.28.3/bin/cmake", True)
    add("ndk/27/source.properties")
    add("ndk/27/build/cmake/android.toolchain.cmake")
    add("build-tools/36/aapt2", True)
    add("build-tools/36/zipalign", True)
    report = sdk_tools(tmp_path)
    assert not report["adb"] and not report["ninja"]
    assert not report["ndk"] and not report["build_tools"]
    add("platform-tools/adb", True)
    add("cmake/3.28.3/bin/ninja", True)
    add("build-tools/36/apksigner", True)
    host = "ndk/27/toolchains/llvm/prebuilt/" + report["ndk_host"] + "/"
    for tool in ("clang++", "ld.lld", "llvm-ar"):
        add(host+"bin/"+tool, True)
    for target in ("aarch64-linux-android", "x86_64-linux-android"):
        assert not sdk_tools(tmp_path)["ndk"]
        add(host+"sysroot/usr/lib/"+target+"/26/libc.so")
    report = sdk_tools(tmp_path)
    assert report["adb"] and report["ninja"]
    assert report["ndk"] == ["27"] and report["build_tools"] == ["36"]
