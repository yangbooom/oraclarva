"""Build and check one local, immutable Step 98 host bundle."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from oraclarva.research_baseline import MANIFEST, baseline, verify_fit  # noqa: E402


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def seal(folder, seed, names):
    files = {name: digest(folder / name) for name in sorted(names)}
    spec = dict(schema=1, status="experimental", seed=seed, reference=digest(MANIFEST),
                fit=baseline()["fit_sha256"], files=files)
    with (folder / "manifest.json").open("x", encoding="utf-8") as out:
        json.dump(spec, out, indent=2)


def verify(folder):
    spec = json.loads((folder / "manifest.json").read_text())
    if (spec.get("schema") != 1 or spec.get("status") != "experimental"
            or spec.get("reference") != digest(MANIFEST)
            or spec.get("fit") != baseline()["fit_sha256"]
            or type(spec.get("seed")) is not int or spec["seed"] not in range(6)
            or not spec.get("files")):
        raise ValueError("Not a Step 98 experimental bundle")
    for name, checksum in spec["files"].items():
        path = folder / name
        if (Path(name).name != name or path.is_symlink() or not path.is_file()
                or digest(path) != checksum):
            raise ValueError(f"Missing or mismatched artifact: {name}")
    if set(spec["files"]) != {p.name for p in folder.iterdir()} - {"manifest.json"}:
        raise ValueError("Unexpected bundle contents")
    return spec


def export(folder, seed):
    from export_mobile_axial import export_axial
    from export_mobile_body import export_body
    from export_mobile_brain import export_channels, export_graph
    from export_mobile_cast import export_cast
    from export_mobile_muscles import export_muscles
    from run_brain_odor_navigation import BrainContext, steering_groups

    if (ROOT / "data/local").resolve() not in folder.resolve().parents or seed not in range(6):
        raise ValueError("Use a local training bundle under data/local")
    ref = baseline()
    p = ref["parameters"]
    fit = ROOT / ref["fit"]
    verify_fit(fit)
    ctx = BrainContext.load(fit, p["bg_hz"], p["bg_mv"], {"PDM-DN": p["pdm_input_gain"]})
    folder.mkdir(parents=True)
    export_graph(folder / "brain.olb", ctx.network(seed), ctx.background_hz, ctx.background_mv, seed)
    export_channels(folder / "brain.orn", ctx, steering_groups(ctx), p, seed)
    larva, _ = export_axial(folder / "axial")
    export_body(folder, larva.body.mujoco)
    export_muscles(folder)
    export_cast(folder / "cast", seed=seed)
    seal(folder, seed, [path.name for path in folder.iterdir()])
    return verify(folder)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--seed", type=int, choices=range(6), default=0)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    print(json.dumps(verify(args.folder) if args.verify else export(args.folder, args.seed), indent=2))
