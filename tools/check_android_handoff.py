"""Exercise overlapping lifetimes and sequential cross-thread JNI ownership transfer."""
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
    if (spec["group"] != "A+" or spec["training"] != "paired" or
            digest(folder/"manifest.json") != "d9cf4eda04e115dedf46e5f01ab5bb7588f4f6b485e6e57a5d5eb242a9e1230b"):
        raise ValueError("Expected the original seed 0 A+ paired bundle")
    with tempfile.TemporaryDirectory() as tmp:
        cmd = build(Path(tmp), "ResearchHandoffProbe", implicit=True)
        proc = subprocess.run([*cmd, folder], capture_output=True)
        if proc.returncode:
            raise RuntimeError(proc.stderr.decode()[-600:])
    ref = json.loads((DEST/"0/1_A+_1.json").read_text())
    parity = compare(decode(proc.stdout, 3066, (222, 48), 0, "A+", True, 1), ref)
    frame_hash = proc.stderr.decode().strip()
    if (not parity["exact"] or verify_training(folder) != spec or
            frame_hash != "5aa652424450d313484ed90878efa1721c63fce0329240a4013e9e842f7dc5e3"):
        raise ValueError("Changed frame, snapshot or bundle")
    print(json.dumps(dict(frames=frame_hash, parity=parity, secondary_ms=257,
                          cancelled_before_tick=True), indent=2))


if __name__ == "__main__":
    main()
