"""Verify saved Android indexed display output. Only --device invokes an installed Debug APK."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import subprocess

from android_instrumentation import research_result, unique

ROOT = Path(__file__).resolve().parents[1]
PANEL = ROOT/"data/local/conditioning98/abi-check.eYKcwm/indexed_bilateral.json"
SHA256 = "37631f9a315f01aab71433f00574643a95270233308b76f057192a774a45719c"


def expected_panel(path):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SHA256:
        raise ValueError("expected verified 12-case JNI host reference")
    rows = json.loads(raw, object_pairs_hook=unique)
    result = {}
    for group, odor, sign in itertools.product(("off", "A+", "B+"), ("A", "B"), (-1, 1)):
        key = f"{group}/{odor}/{sign}"
        sides = bytearray(40000)
        for tick, side in rows[key]["events"]:
            if not 0 <= tick < 20000 or side not in (0, 1) or sides[2*tick+side]:
                raise ValueError("invalid zero-based bilateral event")
            sides[2*tick+side] = 1
        result[key] = dict(seed=0, group=group, odor=odor, sign=sign, ticks=20000,
                           indexed_bilateral=rows[key]["frame"]+"/"+hashlib.sha256(sides).hexdigest())
    return result


def verify(text, expected):
    row = research_result(text)
    if any(type(row.get(k)) is not int for k in ("seed", "sign", "ticks")):
        raise ValueError("invalid indexed metadata")
    for key in ("odor_left_max_abs", "odor_right_max_abs"):
        error = row.get(key)
        if type(error) not in (int, float) or not 0 <= error <= 1e-12:
            raise ValueError(f"missing or divergent displayed odor: {key}")
    if {k: v for k, v in row.items() if k not in ("odor_left_max_abs", "odor_right_max_abs")} != expected:
        raise ValueError(f"indexed frame, side or protocol mismatch: expected {expected}, received {row}")
    return row


def device_command(serial, row):
    command = ["adb", "-s", serial, "shell", "am", "instrument", "-w", "-r"]
    for key, value in (("indexed", 1), ("bilateral", 1), ("group", row["group"]),
                       ("odor", row["odor"]), ("sign", row["sign"])):
        command.extend(["-e", key, str(value)])
    return command + ["org.oraclarva.mobile/.ResearchBenchmark"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, default=PANEL)
    parser.add_argument("--case", help="For example A+/B/-1 or off/A/1")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--capture", type=Path)
    source.add_argument("--device", metavar="SERIAL")
    args = parser.parse_args()
    rows = expected_panel(args.reference)
    if args.case is not None:
        if args.case not in rows:
            parser.error("unknown indexed condition")
        rows = {args.case: rows[args.case]}
    if args.capture and not args.case:
        parser.error("--capture requires --case")
    for key, row in rows.items():
        measured = None
        if args.device is not None:
            measured = verify(subprocess.check_output(device_command(args.device, row), text=True), row)
        elif args.capture:
            measured = verify(args.capture.read_text(), row)
        print(json.dumps(dict(case=key, verified_device=args.device is not None,
                              verified_capture=bool(args.capture), expected=row, measured=measured)), flush=True)
