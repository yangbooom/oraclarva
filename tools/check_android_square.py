"""Offline OLBRAIN1 reconstruction and indexed loader check. No model stepping."""
import argparse
import json
from android_square_archive import package, verify
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from balanced_valence import ARMS, DEST, ix, restore


def check(tmp, export=None, archive=None):
    root = ix.base.ROOT
    source = tmp/"load.cpp"
    source.write_text("""
#include "mobile_brain.hpp"
int main(int argc, char** argv) {
  if (argc<3 || argc%2!=1) return 2;
  for(int i=1;i<argc;i+=2) {
    oraclarva::MobileOdorLoop loop(argv[i],argv[i+1]);
    if(loop.brain().counts().size()!=3066) return 3;
  }
}
""")
    exe = tmp/"load"
    subprocess.run(["c++","-std=c++17","-ffp-contract=off","-DORACLARVA_PROBE_COUNTER",
                    "-DORACLARVA_PROBE_THIN","-Inative",source,"native/mobile_brain.cpp",
                    "native/mobile_plasticity.cpp","-o",exe],cwd=root,check=True)
    ref, ctx, _ = ix.base.d.load_reference()
    ix.setup(ref["fit"],ref["parameters"])
    st = ix.learned.cond._S
    pins = {ix.base.digest(root/f"data/local/indexed-playback-assets/indexed98/{g}.olb") for g in "AB"}
    files, hashes, lengths = [], set(), set()
    inputs = {}
    protocol = dict(duration_ms=11000, onset_ms=1000, offset_exclusive_ms=3000,
                    baseline=0.5, gradient=[0,0], rate_hz=150, indexed=True, thin=True,
                    stimuli=[list(map(int,st["odor_a"])), list(map(int,st["odor_b"])), []],
                    timing=["paired","gap"], orders=["AB","BA"], arms=list(ARMS[1:]),
                    key="timing-seed-order-arm", cases={})
    for seed in range(6):
        base = root/f"data/local/research98/seed{seed}"
        if ix.base.verify(base)["seed"] != seed:
            raise ValueError("wrong base")
        for path in base.iterdir():
            if path.name not in ("brain.olb", "manifest.json"):
                inputs[f"seed{seed}/{path.name}"] = path
        net = ctx.network(seed)
        p, stripped, _ = restore(seed,"AB","A+",net,ctx,st,tmp/"ref.olb")
        for gap in range(2):
            with np.load(DEST/f"{'gap-' if gap else ''}{seed}.npz") as z:
                weights = z["weights"]
                if not gap:
                    np.testing.assert_array_equal(z["arms"],ARMS)
                    np.testing.assert_array_equal(z["initial"],p.km_initial)
            if weights.shape!=(2,5,222,48) or not np.isfinite(weights).all():
                raise ValueError("bad square matrix")
            for order, arm in np.ndindex(2,4):
                key = f"{gap}-{seed}-{order}-{arm}"
                graph = tmp/f"{key}.olb"
                p.km[:] = weights[order,arm+1]
                ix.base.export_graph(graph,p.bake(stripped),ctx.background_hz,ctx.background_mv,seed)
                sha = ix.base.digest(graph)
                files.extend([graph,base/"brain.orn"])
                inputs[f"graphs/{key}.olb"] = graph
                hashes.add(sha)
                lengths.add(graph.stat().st_size)
                for h in range(3):
                    with np.load(DEST/"square_body"/f"{key}-{h}.npz") as z:
                        if str(z["graph"])!=sha or z["counts"].shape!=(3066,) or z["trace"].shape!=(11000,46):
                            raise ValueError(f"incompatible square record {key}-{h}")
                        if h==0:
                            prefix = str(z["prefix"])
                        elif str(z["prefix"])!=prefix:
                            raise ValueError(f"prefix mismatch {key}")
                protocol["cases"][key] = dict(seed=seed, prefix_sha256=prefix)
    subprocess.run([exe,*files],check=True)
    if len(hashes)!=96 or hashes & pins:
        raise ValueError("unexpected graph coverage")
    if export is not None:
        package(export,inputs,protocol)
        archive = export
    verified = {} if archive is None else dict(manifest_sha256=verify(archive,inputs,protocol),
                                               archive_sha256=ix.base.digest(archive), size=archive.stat().st_size)
    return dict(**verified,graphs=len(files)//2,unique=len(hashes),records=3*len(files)//2,
                size_range=[min(lengths),max(lengths)],indexed_pin_overlap=len(hashes & pins))


if __name__=="__main__":
    if os.environ.get("PYTHONHASHSEED")!="0":
        raise ValueError("require PYTHONHASHSEED=0")
    parser = argparse.ArgumentParser(description=__doc__)
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--export", type=Path)
    options.add_argument("--verify", type=Path)
    args = parser.parse_args()
    target = args.export or args.verify
    if target is not None and ((ix.base.ROOT/"data/local").resolve() not in target.resolve().parents
                               or target.is_symlink() or target.suffix!=".zip"):
        parser.error("use a local .zip file under data/local")
    with tempfile.TemporaryDirectory() as folder:
        print(json.dumps(check(Path(folder),args.export,args.verify)))
