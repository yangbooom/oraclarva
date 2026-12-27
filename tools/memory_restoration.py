"""Restore only initial KC→MBON weights in a diagnostic post-training branch."""
import argparse
import json
import os
from pathlib import Path
from statistics import mean
import tempfile

from check_native_continuous import DEST, ROOT, build, run, verify

OUT = DEST.parent/"restoration98"


def validate(row, ref):
    for key in ("seed", "group", "learn", "sign", "start_um", "changed", "training"):
        if row[key] != ref[key]:
            raise ValueError(f"Different training history at {key}")


def measure(seed, exe=None):
    folder = ROOT/"data/local/research98"/f"seed{seed}"
    spec = verify(folder)
    v = {}
    for g in ("A+","B+"):
        for k in (1,-1):
            key = f"1_{g}_{k}.json"
            ref = json.loads((DEST/str(seed)/key).read_text())
            path = OUT/str(seed)/key
            if exe and not path.exists():
                row = run(folder, spec, g, True, k, restore=True, executable=exe)
                validate(row, ref)
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open("x") as f:
                    json.dump(row, f, indent=2)
            row = json.loads(path.read_text())
            validate(row, ref)
            if (row["seed"],row["group"],row["sign"],row["learn"]) != (seed,g,k,True):
                raise ValueError("Wrong trial")
            v[g,k] = ref["delta_um"], row["delta_um"]
    def toward(g,i):
        return v[g,1][i]-v[g,-1][i]
    on, restored = (toward("A+",i)-toward("B+",i) for i in (0,1))
    return dict(seed=seed, trained=on, restored=restored, difference=on-restored)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, choices=range(6))
    args = parser.parse_args()
    if args.seeds:
        if os.environ.get("PYTHONHASHSEED") != "0":
            parser.error("Set PYTHONHASHSEED=0")
        with tempfile.TemporaryDirectory() as tmp:
            exe = build(Path(tmp), driver="research_continuous")
            for seed in args.seeds:
                print(measure(seed,exe),flush=True)
    else:
        rows = [measure(s) for s in range(6)]
        v = [r["difference"] for r in rows]
        print(json.dumps(rows))
        print(sum(x>0 for x in v), mean(v))
