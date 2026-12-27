"""Same-JVM two-worker parity with opposite odor gradients and per-thread CPU evidence."""
import json
from pathlib import Path
import subprocess
import tempfile

from check_android_touch_jni import build
from check_native_continuous import DEST, compare, decode
from export_android_conditioning import verify_training
from export_research_bundle import ROOT, digest


def main():
    folder = ROOT / "data/local/conditioning98/android-dual/seed0"
    spec = verify_training(folder)
    if digest(folder/"manifest.json") != "d9cf4eda04e115dedf46e5f01ab5bb7588f4f6b485e6e57a5d5eb242a9e1230b":
        raise ValueError("Expected original A+ paired seed 0")
    with tempfile.TemporaryDirectory() as tmp:
        command = build(Path(tmp), "ResearchConcurrentProbe", implicit=True)
        proc = subprocess.run([*command, folder], capture_output=True)
        if proc.returncode:
            raise RuntimeError(proc.stderr.decode()[-800:])
    report = json.loads(proc.stderr)
    report["cpu_to_wall"] = sum(report["cpu_ns"])/report["wall_ns"]
    if (verify_training(folder) != spec or
            report["positive"] != "5aa652424450d313484ed90878efa1721c63fce0329240a4013e9e842f7dc5e3"):
        raise ValueError("Bundle or positive gradient serial hash changed")
    half = len(proc.stdout)//2
    report["parity"] = []
    for sign, raw in ((1, proc.stdout[:half]), (-1, proc.stdout[half:])):
        ref = json.loads((DEST/f"0/1_A+_{sign}.json").read_text())
        result = compare(decode(raw, 3066, (222, 48), 0, "A+", True, sign), ref)
        if not result["exact"]:
            raise ValueError(result["mismatches"])
        report["parity"].append(result)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
