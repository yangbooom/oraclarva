"""macOS-only native heap diagnostic for the seed 0 Android research handle."""
import argparse
import io
import json
from pathlib import Path
import os
import signal
import platform
import subprocess
import sys
import tempfile

import numpy as np

from android_research_archive import bundle
from build_android_host_bridge import jdk_home
from export_research_bundle import ROOT, digest


def summarize(rows):
    if rows.shape != (201, 3, 4) or np.any(rows <= 0):
        raise ValueError("Expected positive heap counters from 201 full cycles")
    released = rows[:, 2]
    increase = rows[:, 1, :2] - rows[:, 0, :2]
    if np.any(increase <= 0):
        raise ValueError("Positive control failed to observe the loaded handle")
    return dict(columns=["blocks_in_use", "size_in_use", "size_allocated", "rss"],
                first_before=rows[0, 0].tolist(),
                first_loaded=rows[0, 1].tolist(), first_released=released[0].tolist(),
                last_released=released[-1].tolist(),
                loaded_blocks_bytes_median=np.median(increase[1:], axis=0).tolist(),
                after_warmup_delta=(released[-1] - released[0]).tolist(),
                warm_release_span=np.ptp(released[1:], axis=0).tolist())


def run(folder, leaks=False):
    if sys.platform != "darwin":
        raise RuntimeError("Requires macOS malloc zone statistics")
    import mujoco
    files = bundle(folder)
    jni = jdk_home() / "include"
    home = Path(mujoco.__file__).parent
    lib = next(home.glob("libmujoco.*.dylib"))
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        framework = root / "mujoco.framework/Versions/A"
        framework.mkdir(parents=True)
        (framework / lib.name).symlink_to(lib)
        native = ["lif_core", "mobile_cast", "mobile_muscles", "mobile_mujoco",
                  "mobile_brain", "mobile_plasticity"]
        exe = root / "heap"
        subprocess.run(["c++", "-std=c++17", "-O3", "-ffp-contract=off", "-Wall", "-Wextra",
                        "-Werror", "-DORACLARVA_MUJOCO_PROBE", "-I", jni, "-I", jni / "darwin",
                        "-I", home / "include", "-I", "native", "tools/research_heap_probe.cpp",
                        *(f"native/{s}.cpp" for s in native), lib, f"-Wl,-rpath,{home}",
                        f"-Wl,-rpath,{root}", "-o", exe], cwd=ROOT, check=True)
        if leaks:
            with tempfile.TemporaryFile(mode="w+") as log:
                with subprocess.Popen(["leaks", "--atExit", "--", exe, folder.resolve()],
                                      stdout=log, stderr=log, start_new_session=True) as proc:
                    try:
                        code = proc.wait(timeout=90)
                    finally:
                        # A denied task port can leave the suspended child orphaned.
                        try:
                            os.killpg(proc.pid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                log.seek(0)
                report = [line for line in log if not (
                    len(line.split()) == 4 and all(x.isdigit() for x in line.split()))]
                print("".join(report), file=sys.stderr)
                if code:
                    raise RuntimeError(f"leaks failed or reported leaks ({code})")
                return {"leaks_exit": 0}
        raw = subprocess.check_output([exe, folder.resolve()])
    if bundle(folder) != files:
        raise ValueError("Changed input")
    rows = np.loadtxt(io.BytesIO(raw), dtype=np.int64).reshape(201, 3, 4)
    return dict(host=platform.platform(), manifest=digest(folder / "manifest.json"),
                summary=summarize(rows), samples=rows.tolist())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--leaks", action="store_true")
    args = parser.parse_args()
    print(json.dumps(run(args.folder, args.leaks)))
