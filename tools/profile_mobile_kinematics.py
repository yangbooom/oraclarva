"""Time MuJoCo's position-stage components separately at the verified initial pose."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile

from check_native_research import build
from export_research_bundle import verify


def profile(folder, compare_sparse=False):
    spec = verify(folder)
    with tempfile.TemporaryDirectory() as tmp:
        probe = build(Path(tmp), driver="research_kinematics_probe")
        source = folder/"body.xml"
        result = json.loads(subprocess.check_output([probe, source]))
        if compare_sparse:
            # Never edit the sealed bundle or change a running model's storage layout.
            text = source.read_text()
            if text.count("<option ")!=1 or "jacobian=" in text:
                raise ValueError("expected unmodified auto Jacobian selection")
            alternate = Path(tmp)/"sparse.xml"
            alternate.write_text(text.replace("<option ", '<option jacobian="sparse" '))
            result["sparse"] = json.loads(subprocess.check_output([probe,alternate]))
            result["sparse_repeat"] = json.loads(subprocess.check_output([probe,alternate]))
            result["auto_repeat"] = json.loads(subprocess.check_output([probe,source]))
    return dict(seed=spec["seed"], body_sha256=spec["files"]["body.xml"],
                pose="initial, no integration", **result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--compare-sparse", action="store_true")
    args = parser.parse_args()
    print(json.dumps(profile(args.bundle, args.compare_sparse), indent=2))
