"""Combine the verified seed-0 body and pre-training inputs for Android, without training."""
import argparse
import json
from pathlib import Path
import shutil
import struct

from export_research_bundle import ROOT, MANIFEST, baseline, digest, verify

BASE = {"axial", "axial.bridge", "axial.feedback", "body.params", "body.xml", "brain.olb",
        "brain.orn", "cast", "cast.hold", "cast.steer", "muscles.map", "thoracic.lif"}
TRAIN = {"brain.olb", "brain.orn", "training.cfg"}


def protocol(folder, group, training):
    if group not in ("A+","B+") or training not in ("paired","learning_off","fictive_punishment"):
        raise ValueError("unknown Track B condition")
    with (folder/"training.cfg").open(encoding="ascii") as src:
        if src.readline().split()!=["OLTRAIN1","3066","0",group,training,"0.002","8"]:
            raise ValueError("wrong conditioning header")


def check_channels(folder, seed=0):
    lines = (folder/"training.cfg").read_text(encoding="ascii").splitlines()
    if len(lines)<6:
        raise ValueError("missing odor groups")
    loaded = []
    for offset, name in enumerate(("brain.orn","brain_b.orn")):
        raw = (folder/name).read_bytes()
        if len(raw)<76 or raw[:12]!=struct.pack("<8sI",b"OLORN001",seed):
            raise ValueError("wrong channel header")
        groups = struct.unpack_from("<8I",raw,44)
        ids = set(groups[1:4]+groups[5:])
        expected = list(map(int,lines[4+offset].split()))
        if (groups[0]!=3 or groups[4]!=3 or len(ids)!=6 or len(expected)!=7
                or expected[0]!=6 or set(expected[1:])!=ids):
            raise ValueError(f"wrong bilateral channels in {name}")
        loaded.append((ids,raw[:44]+raw[76:]))
    if loaded[0][0]&loaded[1][0] or loaded[0][1]!=loaded[1][1]:
        raise ValueError("expected disjoint odors with identical transducer and descending channels")


def verify_training(folder):
    spec = json.loads((folder/"manifest.json").read_text())
    names = BASE | TRAIN | ({"brain_b.orn"} if spec.get("schema")==3 else set())
    if (spec.get("schema") not in (2,3) or spec.get("seed")!=0 or spec.get("status")!="experimental"
            or spec.get("reference")!=digest(MANIFEST) or spec.get("fit")!=baseline()["fit_sha256"]
            or set(spec.get("files",{}))!=names or folder.is_symlink()
            or {p.name for p in folder.iterdir()}!=names|{"manifest.json"}):
        raise ValueError("invalid Android training bundle")
    for p in folder.iterdir():
        if p.is_symlink() or not p.is_file() or (p.name!="manifest.json" and digest(p)!=spec["files"][p.name]):
            raise ValueError(f"wrong training file {p.name}")
    protocol(folder, spec["group"], spec["training"])
    if spec["schema"]==3:
        check_channels(folder)
    return spec


def pack(base, inputs, out):
    spec = verify(base)
    meta = json.loads((inputs/"training.json").read_text())
    if (spec["seed"]!=0 or set(spec["files"])!=BASE or meta["schema"]!="OLTRAIN1"
            or meta["seed"]!=0 or meta["neurons"]!=3066 or meta["fit_sha256"]!=spec["fit"]
            or meta["files"]["brain.olb"]!=spec["files"]["brain.olb"]):
        raise ValueError("different seed, fit or initial graph")
    dual = "brain_b.orn" in meta["files"]
    files = TRAIN | ({"brain_b.orn"} if dual else set())
    if dual:
        check_channels(inputs)
    for name in files:
        p = inputs/name
        if p.is_symlink() or not p.is_file() or digest(p)!=meta["files"][name]:
            raise ValueError(f"invalid training input {name}")
    protocol(inputs,meta["group"],meta["training"])
    out.mkdir(parents=True)
    for name in BASE|files:
        shutil.copyfile((inputs if name in files else base)/name, out/name)
    spec.update(schema=3 if dual else 2, group=meta["group"], training=meta["training"])
    spec["files"].update({k:meta["files"][k] for k in files})
    (out/"manifest.json").write_text(json.dumps(spec, indent=2, sort_keys=True)+"\n")
    return verify_training(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--base", type=Path, default=ROOT/"data/local/research98/seed0")
    parser.add_argument("--inputs", type=Path)
    args = parser.parse_args()
    if (ROOT/"data/local").resolve() not in args.output.resolve().parents:
        parser.error("select a local directory under data/local")
    result = pack(args.base,args.inputs,args.output) if args.inputs else verify_training(args.output)
    print(json.dumps(result,indent=2))
