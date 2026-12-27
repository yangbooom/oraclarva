"""Compare explicit experiment settings with the frozen Step 98 research reference.

A matching report cannot detect monkey patches, model code changes or implicit defaults.
"""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "data/validation/research_step98.json"


def baseline():
    return json.loads(MANIFEST.read_text(encoding="utf-8"))


def verify_fit(path):
    if hashlib.sha256(Path(path).read_bytes()).hexdigest() != baseline()["fit_sha256"]:
        raise ValueError("Step 98 fit SHA-256 mismatch")


def _differences(left, right, prefix=""):
    for key in sorted(left.keys() | right.keys()):
        name = prefix + key
        if key not in left or key not in right:
            yield name
        elif isinstance(left[key], dict) and isinstance(right[key], dict):
            yield from _differences(left[key], right[key], name + ".")
        elif json.dumps(left[key], sort_keys=True) != json.dumps(right[key], sort_keys=True):
            yield name


def compare(parameters, *, protocol_keys=()):
    """Return every unexplained setting difference, including extra keys."""
    allowed = set(protocol_keys)
    if allowed - {"duration_s", "baseline", "gradient", "touch_onset_s", "seed", "condition"}:
        raise ValueError("Only explicit stimulus and trial settings may be excluded")
    return [name for name in _differences(baseline()["parameters"], parameters)
            if name != "trace_dir" and name not in allowed]
