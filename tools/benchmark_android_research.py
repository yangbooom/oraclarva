"""Run the installed debug APK's verified seed-0 research loop via local adb."""
import argparse
import hashlib
import json
import re
from pathlib import Path
import subprocess

if __package__:
    from .android_instrumentation import research_result
else:
    from android_instrumentation import research_result

ROOT = Path(__file__).resolve().parents[1]


def learning_reference():
    path = ROOT / "data/local/l1em_public_connectome/runs/control/mujoco_v1/continuous98/0/1_A+_-1.json"
    result = json.loads(path.read_text())
    if (result["seed"],result["group"],result["learn"],result["sign"]) != (0,"A+",True,-1):
        raise ValueError("Unexpected training reference")
    return result


def reference_hashes():
    import numpy as np
    path = ROOT/"data/local/l1em_public_connectome/runs/control/mujoco_v1/crawl_v98/seed0.npz"
    with np.load(path) as ref:
        xy = ref["nodes_um"][:1000].astype(">f4")
        if xy.shape != (1000, 13, 2) or not np.isfinite(xy).all():
            raise ValueError("Invalid Python XY reference")
        events = np.zeros((10000, 7), dtype=np.uint8)
        for i, key in enumerate([f"spikes_A{k}" for k in range(1, 7)] + ["casts"]):
            ticks = ref[key]
            selected = ticks[ticks < 10000]
            if np.any(selected < 0) or np.any(selected != selected.astype(int)):
                raise ValueError("Invalid event timestamps")
            events[selected.astype(int), i] = 1
    return dict(ticks=10000, xy_sha256=hashlib.sha256(xy.tobytes()).hexdigest(),
                events_sha256=hashlib.sha256(events.tobytes()).hexdigest())


def validate(warmup, duration, batch):
    if not (1 <= batch <= 50 and 1 <= warmup <= 60000 and 1 <= duration <= 120000
            and warmup % batch == duration % batch == 0 and duration // batch <= 10000):
        raise ValueError("invalid warmup/duration/batch lengths")


def batch_latency(values, batch_ms):
    """Summarize measured work calls, not GL frame or display presentation times."""
    ordered = sorted(values)
    run = longest = over = 0
    for ns in values:
        if ns > batch_ms * 1_000_000:
            over += 1
            run += 1
            longest = max(longest, run)
        else:
            run = 0

    def percentile(p):
        return ordered[(len(ordered) * p - 1) // 100] / 1e6

    return dict(batches=len(values), batch_ms_p50=percentile(50), batch_ms_p95=percentile(95),
                batch_ms_p99=percentile(99), batch_ms_max=ordered[-1]/1e6,
                over_batch_budget=over, longest_over_budget_run=longest,
                over_50ms=sum(v > 50_000_000 for v in values))


def summarize(raw):
    warmup, duration, batch = (raw[k] for k in ("warmup_ms", "duration_ms", "batch_ms"))
    validate(warmup, duration, batch)
    values = raw["latency_ns"]
    wall = raw["wall_ns"]
    if (raw["schema"] != 1 or raw["ticks"] != warmup + duration
            or len(values) != duration // batch or type(wall) is not int
            or any(type(v) is not int or v <= 0 for v in values) or wall < sum(values)):
        raise ValueError("incomplete or inconsistent Android measurement")
    return dict(wall_s_per_sim_s=wall / (duration * 1e6),
                sim_s_per_wall_s=duration * 1e6 / wall,
                **batch_latency(values, batch))


def summarize_learning(timing, actuation=None, dense_derivative=None):
    if not isinstance(timing, dict) or type(timing.get("actuation_active")) is not bool:
        raise ValueError("Missing continuous actuator state")
    if actuation is not None and timing["actuation_active"] is not actuation:
        raise ValueError("Unexpected continuous actuator state")
    dense = timing.get("dense_derivative_active")
    if ("dense_derivative_active" in timing and type(dense) is not bool
            or dense_derivative is not None and dense is not dense_derivative
            or dense and not timing["actuation_active"]):
        raise ValueError("Inconsistent continuous derivative state")
    train, probe = timing.get("training_ns"), timing.get("probe_ns")
    values = timing.get("latency_ns")
    if (type(train) is not int or type(probe) is not int or timing.get("ticks") != 38000
            or timing.get("batch_ms") != 10 or not isinstance(values, list) or len(values) != 3800
            or any(type(v) is not int or v <= 0 for v in values)
            or train < sum(values[:1800]) or probe < sum(values[1800:])):
        raise ValueError("Incomplete continuous timing")
    return dict(wall_s=(train+probe)/1e9, training_s=train/1e9, probe_s=probe/1e9,
                sim_s_per_wall_s=38e9/(train+probe), actuation_active=timing["actuation_active"],
                dense_derivative_active=dense, training_latency=batch_latency(values[:1800], 10),
                probe_latency=batch_latency(values[1800:], 10), **batch_latency(values, 10))


def collect(adb, serial, warmup, duration, batch, expected_hash, *, specialized=None, parity=False, learning=False, actuation=None, dense_derivative=None,
            snapshot_sha256=None):
    if snapshot_sha256 is not None and (not learning or not re.fullmatch("[0-9a-f]{64}", snapshot_sha256)):
        raise ValueError("Expected a learning snapshot SHA-256 with --learning")
    if dense_derivative is not None and (not learning or dense_derivative and actuation is False):
        raise ValueError("Derivative verification requires learning and compatible actuation")
    if actuation is not None and not learning:
        raise ValueError("Actuation verification requires --learning")
    validate(warmup, duration, batch)
    settings = dict(warmup_ms=warmup, duration_ms=duration, batch_ms=batch)
    command = [adb] + (["-s", serial] if serial else []) + ["shell", "am", "instrument", "-w", "-r"]
    for key, value in settings.items():
        command.extend(["-e", key, str(value)])
    if parity:
        if expected_hash != "edd3db2dc2dffe42ed4b3cb6244d2a65c8987eb505223dfd6ad8e6e1d52dee1f":
            raise ValueError("Parity requires the original Step 98 seed 0 manifest")
        reference = reference_hashes()
        command.extend(["-e", "parity", "1"])
    if learning:
        if specialized is False:
            raise ValueError("Learning parity requires a specialized debug APK")
        expected_learning = learning_reference()
        command.extend(["-e", "learning", "1"])
    command.append("org.oraclarva.mobile/.ResearchBenchmark")
    output = subprocess.check_output(command, text=True)
    raw = research_result(output)
    if raw.get("manifest_sha256") != expected_hash or any(
            type(raw.get(k)) is not int or raw[k] != v for k, v in settings.items()):
        raise ValueError("different research bundle or measurement settings")
    if specialized is not None and raw.get("specialized_debug") is not specialized:
        raise ValueError("Unexpected or missing specialized physics indicator")
    if parity and raw.get("parity") != reference:
        raise ValueError(f"Missing or divergent Step 98 parity data: {raw.get('parity')!r}")
    if learning and (raw.get("specialized_debug") is not True or
                     raw.get("training_manifest_sha256") != "d9cf4eda04e115dedf46e5f01ab5bb7588f4f6b485e6e57a5d5eb242a9e1230b" or
                     raw.get("learning") != expected_learning):
        raise ValueError(f"Missing or divergent learning result: {raw.get('learning')!r}")
    if learning:
        summarize_learning(raw.get("learning_timing"), actuation, dense_derivative)
        digest = raw.get("learning_snapshot_sha256")
        if ("learning_snapshot_sha256" in raw and
                (not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest))):
            raise ValueError("Malformed learning snapshot digest")
        if snapshot_sha256 is not None and digest != snapshot_sha256:
            raise ValueError("Missing or divergent learning snapshot")
    return raw


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adb", default="adb")
    parser.add_argument("--serial")
    parser.add_argument("--warmup-ms", type=int, default=2000)
    parser.add_argument("--duration-ms", type=int, default=10000)
    parser.add_argument("--batch-ms", type=int, default=10)
    parser.add_argument("--bundle", type=Path, default=ROOT / "data/local/research98/seed0")
    parser.add_argument("--specialized", action=argparse.BooleanOptionalAction, default=None,
                        help="Require the specified debug physics configuration")
    parser.add_argument("--parity", action="store_true",
                        help="After timing, compare fresh 10 s device XY and event hashes to Python")
    parser.add_argument("--learning", action="store_true",
                        help="After timing, compare 38 s A+ paired minus-Y learning on specialized debug")
    parser.add_argument("--actuation", action=argparse.BooleanOptionalAction, default=None,
                        help="Require the observed continuous-trial actuator setting with --learning")
    parser.add_argument("--dense-derivative", action=argparse.BooleanOptionalAction, default=None,
                        help="Require the observed continuous-trial derivative setting with --learning")
    parser.add_argument("--snapshot-sha256", help="Require a previous full learning snapshot digest")
    args = parser.parse_args()
    if args.snapshot_sha256 is not None and not args.learning:
        parser.error("--snapshot-sha256 requires --learning")
    if args.dense_derivative is not None and not args.learning:
        parser.error("Derivative verification requires --learning")
    if args.dense_derivative and args.actuation is False:
        parser.error("--dense-derivative requires actuation")
    if args.actuation is not None and not args.learning:
        parser.error("--actuation/--no-actuation requires --learning")
    digest = hashlib.sha256((args.bundle / "manifest.json").read_bytes()).hexdigest()
    raw = collect(args.adb, args.serial, args.warmup_ms, args.duration_ms, args.batch_ms, digest, specialized=args.specialized, parity=args.parity, learning=args.learning, actuation=args.actuation, dense_derivative=args.dense_derivative, snapshot_sha256=args.snapshot_sha256)
    report = dict(summary=summarize(raw), raw=raw)
    if args.learning:
        report["learning_summary"] = summarize_learning(raw["learning_timing"], args.actuation, args.dense_derivative)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
