"""Compare the live Step 98 Android research JNI on a host JVM to one Python trial."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile
from check_android_touch_jni import build
from check_native_continuous import DEST, decode, compare
from export_android_conditioning import verify_training


def check(bundle,sign):
    spec = verify_training(bundle)
    if spec["training"] not in ("paired","learning_off"):
        raise ValueError("continuous mode requires paired or learning_off")
    learn = spec["training"]=="paired"
    group = spec["group"]
    reference = json.loads((DEST/"0"/f"{int(learn)}_{group}_{sign}.json").read_text())
    with tempfile.TemporaryDirectory() as tmp:
        cmd = build(Path(tmp),"ResearchContinuousProbe")
        raw = subprocess.check_output([*cmd,bundle,str(sign)])
    result = compare(decode(raw,3066,(222,48),0,group,learn,sign),reference)
    return dict(platform="host JVM + Android research JNI",**result)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle",type=Path)
    parser.add_argument("--sign",type=int,choices=(-1,1),required=True)
    args = parser.parse_args()
    result = check(args.bundle,args.sign)
    print(json.dumps(result,indent=2,allow_nan=False))
    if not result["exact"]:
        raise SystemExit(1)
