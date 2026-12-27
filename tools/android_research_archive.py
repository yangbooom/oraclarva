"""Create a deterministic local Android filesDir payload. Never contact a device."""
import argparse
from hashlib import sha256
import io
import json
from pathlib import Path
import tarfile

from export_android_conditioning import BASE, verify_training
from export_research_bundle import ROOT, verify

# The generic host loader permits alternative graphs. The baseline Android
# viewer must retain the Step 98 parallel thoracic synapses even after resealing.
THORACIC = "d1d5861dabe29c93256aae83dfa9ffe989ab40a642688b2ef74eea691e84b048"
TOUCH = "429fae965583c14d752fee62c93cc360eb72d1922a63e0bdff68d4d04d5d5cb7"
UNIFORM = "edd3db2dc2dffe42ed4b3cb6244d2a65c8987eb505223dfd6ad8e6e1d52dee1f"


# Pin the seed-0 model independently of each local manifest. The three
# schemas use uniform odor, conditioning A, or conditioning A and B.
# training.cfg varies with the selected group and protocol.
MODEL_DIGESTS = {
    1: "f083d615848b5f27852424e78e6b9fd630da34f4376549c417d48066bc5145b5",
    2: "82257e3a087789d41ee732350f76d7991e4a7e29362f99284619d4d3e5d4cf32",
    3: "7b7473c44c32ba166797261bd02c26605b2466d299251a9be948072fc2cd03ab",
}


def read_file(path):
    limit = {"manifest.json": 65536, "touch.cfg": 1024}.get(path.name, 16777216)
    if path.is_symlink() or not path.is_file() or not 0 < path.stat().st_size <= limit:
        raise ValueError(f"Invalid Android file: {path}")
    return path.read_bytes()


def snapshot(folder, expected, mode):
    if folder.is_symlink() or {p.name for p in folder.iterdir()} != set(expected):
        raise ValueError(f"Unexpected directory contents: {folder}")
    result = {}
    for name, digest in expected.items():
        raw = read_file(folder / name)
        if sha256(raw).hexdigest() != digest:
            raise ValueError(f"Digest mismatch: {name}")
        result[f"{mode}/seed0/{name}"] = raw
    return result


def bundle(folder, training=False):
    manifest = read_file(folder / "manifest.json")
    spec = verify_training(folder) if training else verify(folder)
    if (spec != json.loads(manifest) or type(spec["seed"]) is not int or spec["seed"] != 0
            or type(spec["schema"]) is not int or (not training and set(spec["files"]) != BASE)):
        raise ValueError("Expected an Android seed 0 bundle")
    if spec["files"]["thoracic.lif"] != THORACIC:
        raise ValueError("Unexpected Step 98 thoracic.lif")
    model = "".join(f"{name} {digest}\n" for name, digest in sorted(spec["files"].items())
                    if name != "training.cfg")
    if sha256(model.encode("ascii")).hexdigest() != MODEL_DIGESTS[spec["schema"]]:
        raise ValueError("Unexpected Step 98 seed 0 model or odor channels")
    mode = "conditioning98" if training else "research98"
    result = snapshot(folder, {**spec["files"], "manifest.json": sha256(manifest).hexdigest()}, mode)
    if training:
        header = f"OLTRAIN1 3066 0 {spec['group']} {spec['training']} 0.002 8"
        if result["conditioning98/seed0/training.cfg"].splitlines()[0] != header.encode():
            raise ValueError("Unexpected Android training header")
    return result


def matched_files(training, research):
    """Add only graph and paired template for seeds 1..5. Seed 0 stays in the normal bundle."""
    original = training["conditioning98/seed0/training.cfg"]
    expected = b"OLTRAIN1 3066 0 A+ paired 0.002 8"
    if (original.splitlines()[0] != expected or
            sha256(original).hexdigest() != "2ca2b2b7faf1a3070dae3c2228011b32dde6ea52760d10d467de39f8d090b442"):
        raise ValueError("Matched training requires original A+ paired template")
    graphs = (
        "ad2272c679818667920bc7c1cc80246f57e39243b88839e49b614789395b534b",
        "3c6994b3b83c207a9b4a288a34ab18291f4b6bac24d27fcaca038a6662d74560",
        "8a403626ab138a41934d2e4cb1335083a56e52181375109286dbefb6aafc3be4",
        "3b48ff8080889e24d4a159cd174e3f40f9a4fc6441449a6a84abf33c52592402",
        "9ae0cdbb24c7830f6ab6a30afec275e0f787108c2f8b83d1cb37972fe10e1d69",
        "ee0950ce3f3f26db2e711253eda34a5ea6467f716f979214ca954d2601a3ef11",
    )
    if sha256(training["conditioning98/seed0/brain.olb"]).hexdigest() != graphs[0]:
        raise ValueError("Wrong matched seed 0 graph")
    result = {}
    for seed in range(1, 6):
        graph = read_file(research / f"seed{seed}" / "brain.olb")
        if sha256(graph).hexdigest() != graphs[seed]:
            raise ValueError(f"Wrong matched seed {seed} graph")
        name = f"conditioning98/seed{seed}/"
        result[name + "brain.olb"] = graph
        result[name + "training.cfg"] = original.replace(
            b"OLTRAIN1 3066 0 ", f"OLTRAIN1 3066 {seed} ".encode("ascii"), 1)
    return result


def archive(files):
    sums = "".join(f"{sha256(files[k]).hexdigest()}  {k}\n" for k in sorted(files))
    output = io.BytesIO()
    with tarfile.open(fileobj=output, mode="w", format=tarfile.USTAR_FORMAT) as tar:
        for name in [*sorted(files), "SHA256SUMS"]:
            data = sums.encode() if name == "SHA256SUMS" else files[name]
            info = tarfile.TarInfo(name)
            info.mode = 0o600
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return output.getvalue()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--base", type=Path, default=ROOT / "data/local/research98/seed0")
    parser.add_argument("--training", type=Path)
    parser.add_argument("--touch", type=Path)
    parser.add_argument("--matched-seeds", type=Path, metavar="RESEARCH98",
                        help="Add paired brain inputs from the six-seed research folder")
    args = parser.parse_args()
    files = bundle(args.base)
    if args.training:
        files.update(bundle(args.training, True))
    if args.matched_seeds:
        if not args.training:
            parser.error("--matched-seeds requires --training")
        files.update(matched_files(files, args.matched_seeds))
    if args.touch:
        if sha256(files["research98/seed0/manifest.json"]).hexdigest() != UNIFORM:
            parser.error("Touch requires the original seed 0 manifest")
        files.update(snapshot(args.touch, {"touch.cfg": TOUCH}, "touch98"))
    data = archive(files)
    with args.output.open("xb") as dst:
        dst.write(data)
    print(json.dumps({"files": len(files), "bytes": len(data), "sha256": sha256(data).hexdigest()}))
