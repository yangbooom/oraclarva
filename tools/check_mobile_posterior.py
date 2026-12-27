"""Verify the shared-clock topology only. Never rewrite or reseal a Step 98 bundle."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

from export_research_bundle import ROOT, digest, verify

BASE = ROOT/"data/local/research98"
PIN = {
    "axial": "f8f0948f20ffc76159d22602960c13c9f8d8a26905c936e507bed45432c68b44",
    "axial.bridge": "0a29c0497732ce573e1ba9a25bad99ed92d4c838d3eb8772d6a35594abafdb42",
}


def fixtures(original):
    from shared_pair_clock import clock, transform
    if set(original)!=set(PIN) or any(hashlib.sha256(original[n]).hexdigest()!=h for n,h in PIN.items()):
        raise ValueError("Unexpected source fixture")
    graph, bridge = [original[key].decode("ascii") for key in ("axial","axial.bridge")]
    actual = {"axial":transform(graph,True), "axial.bridge":clock(bridge,graph)}
    substitutions = {
        "axial": ("synapse 2 3 1.8e-09 excitatory 0", "synapse 2 43 1.8e-09 excitatory 0"),
        "axial.bridge": ("3 2.0 4e-09", "25 2.0 4e-09"),
    }
    for name, (before, after) in substitutions.items():
        expected = original[name].decode("ascii").splitlines(keepends=True)
        if expected.count(before+"\n")!=1:
            raise ValueError("Missing source edge")
        expected[expected.index(before+"\n")] = after+"\n"
        if "".join(expected)!=actual[name]:
            raise ValueError("Unexpected graph or bridge change")
    return {name:value.encode("ascii") for name,value in actual.items()}


def check_overlay(directory, expected):
    if directory.is_symlink() or {p.name for p in directory.iterdir()}!=set(expected):
        raise ValueError("Unexpected overlay contents")
    for name, value in expected.items():
        path = directory/name
        if path.is_symlink() or not path.is_file() or path.read_bytes()!=value:
            raise ValueError(f"Wrong posterior fixture {name}")


def check(output=None, existing=None):
    manifests = {}
    for seed in range(6):
        folder = BASE/f"seed{seed}"
        spec = verify(folder)
        if spec["seed"]!=seed or any(spec["files"][key]!=value for key,value in PIN.items()):
            raise ValueError("Noncanonical shared source")
        manifests[str(seed)] = digest(folder/"manifest.json")
    expected = fixtures({k:(BASE/"seed0"/k).read_bytes() for k in PIN})
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        folder = existing or work/"overlay"
        if not existing:
            folder.mkdir()
            for key, value in expected.items():
                (folder/key).write_bytes(value)
        check_overlay(folder,expected)
        native = ROOT/"native"
        exe = work/"reader"
        subprocess.run(["c++","-std=c++17","-Wall","-Wextra","-Werror","-ffp-contract=off",
                        native/"mobile_posterior_fixture_check.cpp", native/"lif_core.cpp","-o",exe],check=True)
        counts = [int(subprocess.check_output([exe,folder/"axial",folder/"axial.bridge",
                    BASE/f"seed{s}/axial.feedback"])) for s in range(6)]
        if len(set(counts))!=1 or any(digest(BASE/f"seed{s}/manifest.json")!=h for s,h in manifests.items()):
            raise ValueError("Unstable source or loader")
        if output:
            path = output.resolve()
            if ROOT/"data/local" not in path.parents or any(
                    (node/"manifest.json").is_file() for node in path.parents):
                raise ValueError("Use a fresh local directory outside existing bundles")
            path.mkdir()
            for name,value in expected.items():
                (path/name).write_bytes(value)
            check_overlay(path,expected)
        return dict(variant="shared_pair_clock98/shared", source_manifests=manifests,
                    overlay={k:digest(folder/k) for k in expected}, neurons=344,
                    synapses=counts[0], simulated_steps=0, full_conductance_model=False)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--export",type=Path)
    mode.add_argument("--verify",type=Path)
    args=parser.parse_args()
    print(json.dumps(check(args.export,args.verify),indent=2))
