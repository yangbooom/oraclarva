"""Offline expected hashes or comparison of a saved SquareProbe instrumentation result."""
import argparse
import hashlib
import json
from pathlib import Path
import re
from zipfile import ZipFile

import numpy as np

from android_instrumentation import research_result

LOCAL = Path(__file__).resolve().parents[1]/"data/local"
RECORDS = LOCAL/"l1em_public_connectome/runs/control/mujoco_v1/matched_retention98/valence10/square_body"
ARCHIVE = LOCAL/"conditioning98/square98-v1.zip"
MANIFEST = "c7560e50e2e13192e5510b6e4c79fd204166e059c771188dfaabeb041705cee4"
ODORS = ("A","B","blank")


def expected(key, odor):
    if not re.fullmatch("[01]-[0-5]-[01]-[0-3]",key) or odor not in ODORS:
        raise ValueError("invalid square condition")
    with ZipFile(ARCHIVE) as z:
        if z.getinfo("manifest.json").file_size!=24485:
            raise ValueError("invalid manifest length")
        raw = z.read("manifest.json")
    if hashlib.sha256(raw).hexdigest()!=MANIFEST:
        raise ValueError("unknown square reference")
    manifest = json.loads(raw)
    with np.load(RECORDS/f"{key}-{ODORS.index(odor)}.npz") as z:
        if (str(z["graph"])!=manifest["files"][f"graphs/{key}.olb"]
                or str(z["prefix"])!=manifest["protocol"]["cases"][key]["prefix_sha256"]):
            raise ValueError("record graph or prefix differs from bundle")
        trace, counts = z["trace"], z["counts"]
        if (trace.shape!=(11000,46) or counts.shape!=(3066,) or not np.isfinite(trace).all()
                or not np.isfinite(counts).all() or np.any(counts<0) or np.any(counts!=np.floor(counts))):
            raise ValueError("invalid reference arrays")
        return dict(square=key,odor=odor,ticks=11000,prefix_sha256=str(z["prefix"]),
                    trace_sha256=hashlib.sha256(trace.astype("<f8").tobytes()).hexdigest(),
                    counts_sha256=hashlib.sha256(counts.astype("<f8").tobytes()).hexdigest())


def validate(text, reference):
    row = research_result(text)
    if type(row.get("ticks")) is not int or row!=reference:
        raise ValueError("incorrect square protocol, trajectory or neural counts")
    return row


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("key")
    parser.add_argument("odor",choices=ODORS)
    parser.add_argument("--capture",type=Path)
    args = parser.parse_args()
    reference = expected(args.key,args.odor)
    if args.capture is not None:
        validate(args.capture.read_text(),reference)
    print(json.dumps(dict(verified_capture=args.capture is not None,expected=reference)))
