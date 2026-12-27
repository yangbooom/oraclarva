"""Host-only display-clock benchmark against a saved millisecond JNI reference."""
import subprocess
import numpy as np
from check_android_bilateral import ROOT, PANEL, expected_panel
import hashlib


def summarize(raw, reference, async_physics=False):
    times = np.frombuffer(raw, "<i8").reshape(-1, 75)[:, :4]
    frames = np.frombuffer(raw, "<f8").reshape(-1, 75)[:, 4:]
    slots, start, jni, verified = times.T
    ticks = frames[:, 1].astype(int)
    if (ticks[0] != 0 or ticks[-1] != 20000 or np.any(np.diff(ticks) < 0)
            or (not async_physics and np.any(np.diff(ticks)>50)) or slots[0] != 0 or np.any(np.diff(slots)<1)
            or np.any(np.diff(start)<=0) or np.any(verified<jni) or np.any(jni<=0)):
        raise ValueError("invalid pacing trace")
    if async_physics and np.any(ticks % 5):
        raise ValueError("partial publication")
    initial = ticks == 0
    np.testing.assert_array_equal(frames[initial], np.broadcast_to(frames[0], frames[initial].shape))
    np.testing.assert_array_equal(frames[~initial], reference[ticks[~initial]-1])
    duration = (start[-1]+verified[-1])*1e-9
    report = dict(frames=len(ticks)-1, wall_s=duration, realtime=20/duration,
                skipped_slots=int(slots[-1]+1-len(ticks)), over_10ms=int((jni[1:]>10_000_000).sum()),
                over_frame=int((verified[1:]*60>1_000_000_000).sum()),
                ticks_p50_p95=np.percentile(np.diff(ticks), [50,95]).tolist(),
                jni_ms_p50_p95_p99_max=np.percentile(jni[1:]*1e-6,[50,95,99,100]).tolist())

    # Difference between the wall clock and the displayed simulation clock.
    # This includes accumulated compute debt and is not the publication copy time.
    lag_ms = (start[1:]+verified[1:])*1e-6 - ticks[1:]
    report["clock_lag_ms_p50_p95_p99_max"] = np.percentile(lag_ms, [50,95,99,100]).tolist()
    report["clock_lag_over_50ms"] = int((lag_ms > 50).sum())
    if async_physics:
        report["read_ms_p50_p95_p99_max"] = report.pop("jni_ms_p50_p95_p99_max")
        report["repeated_frames"] = int((np.diff(ticks)==0).sum())
        if np.any(lag_ms < 0):
            raise ValueError("early publication")
        for name, mask in (("first_3s", start[1:] < 3_000_000_000),
                           ("after_3s", start[1:] >= 3_000_000_000)):
            if mask.any():
                report[name] = dict(samples=int(mask.sum()),
                                    lag_ms_p50_p95_max=np.percentile(lag_ms[mask], [50,95,100]).tolist(),
                                    over_50ms=int((lag_ms[mask]>50).sum()))
    return report


def measure(java, cp, tmp, build, reference, out, *, async_physics=False):
    if out.exists():
        raise ValueError("use a new timing output")
    with np.load(reference) as z:
        frames = z["frames"]
        if str(z["case"]) != "A+/B/1" or frames.shape != (20000,71):
            raise ValueError("expected A+/B/1 full display reference")
    sides = np.diff(frames[:,69:], axis=0, prepend=np.zeros((1,2)))
    if not np.isin(sides,[0,1]).all():
        raise ValueError("invalid sides")
    digest = hashlib.sha256(frames[:,:69].tobytes()).hexdigest()+"/"+hashlib.sha256(sides.astype("u1").tobytes()).hexdigest()
    if digest != expected_panel(PANEL)["A+/B/1"]["indexed_bilateral"]:
        raise ValueError("changed display reference")
    local = ROOT/"data/local"
    raw = subprocess.check_output([java, "-XX:ActiveProcessorCount=1", f"-Djava.library.path={build.resolve(strict=True)}",
             "-cp", cp, "org.oraclarva.mobile.IndexedPacingProbeKt", local/"conditioning98/android-dual/seed0",
             tmp, local/"indexed-playback-assets/indexed98/A.olb", "async" if async_physics else "sync"])
    report = summarize(raw, frames, async_physics)
    with out.open("xb") as stream:
        stream.write(raw)
    return report


def compare_schedule(advance_ns):
    """Replay identical millisecond costs. Excludes GL, preemption and Java validation."""
    costs = np.asarray(advance_ns)
    if costs.shape != (20000,) or costs.dtype.kind != "i" or np.any(costs <= 0):
        raise ValueError("expected 20000 positive integer nanosecond costs")
    batches = costs.reshape(-1, 5).sum(axis=1)
    deadlines = np.arange(1, len(batches)+1)*5_000_000
    old = np.empty_like(deadlines)
    new = np.empty_like(deadlines)
    finish_old = finish_new = 0
    for i, (dt, deadline) in enumerate(zip(batches, deadlines)):
        finish_old = old[i] = max(finish_old, deadline)+dt
        finish_new = new[i] = max(finish_new+dt, deadline)
    if np.any(new > old) or np.any(new < deadlines):
        raise AssertionError("invalid publication schedule")
    slots = np.arange(1,1201)*1_000_000_000//60
    def lag(times):
        return slots-np.searchsorted(times, slots, side="right")*5_000_000
    old_lag, new_lag = lag(old), lag(new)
    return dict(old_p50_p95_max_ms=np.percentile(old_lag/1e6,[50,95,100]).tolist(),
                new_p50_p95_max_ms=np.percentile(new_lag/1e6,[50,95,100]).tolist(),
                earlier_slots=int((new_lag<old_lag).sum()), later_slots=int((new_lag>old_lag).sum()),
                over_50ms_before=int((old_lag>50_000_000).sum()), over_50ms_after=int((new_lag>50_000_000).sum()))


if __name__ == "__main__":
    import argparse
    import json
    from pathlib import Path
    from profile_indexed_latency import summarize as validate_latency
    parser = argparse.ArgumentParser(description="Replay saved indexed JNI service times, without simulation.")
    parser.add_argument("records", type=Path, nargs="+")
    panel = expected_panel(PANEL)
    for path in parser.parse_args().records:
        data = json.loads(path.read_text())
        validate_latency(data["measurements"], panel[data["case"]])
        print(json.dumps(dict(case=data["case"], **compare_schedule(data["measurements"]["advance"]))))
