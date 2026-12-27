"""Host JVM repeated seed-0 research loading. No advancing or training."""
import argparse
import json
from pathlib import Path
import platform
import subprocess
import tempfile
import time

import numpy as np

from android_research_archive import bundle
from check_android_touch_jni import build
from export_research_bundle import digest


def summarize(rows):
    if rows.shape != (201, 62) or np.any(rows[:, :2] <= 0):
        raise ValueError("Expected 201 complete load and release samples")
    stats = rows[:, 2:].reshape(201, 3, 20)
    if (np.any(stats[:, :, 3:5] <= 0) or np.any(stats[:, 1, 5:])
            or np.any(stats[:, :, 2] != stats[0, 0, 2])):
        raise ValueError("Missing RSS or unexpected simulation activity")
    calls = stats[:, 1, :2] - stats[:, 0, :2]
    rss = stats[:, :, 3]
    if np.any(calls <= 0):
        raise ValueError("Missing allocation counters")
    return dict(first_load_ms=float(rows[0, 0] / 1e6),
                warm_load_p50_p95_ms=(np.percentile(rows[1:, 0], [50, 95]) / 1e6).tolist(),
                warm_close_p50_p95_ms=(np.percentile(rows[1:, 1], [50, 95]) / 1e6).tolist(),
                first_rss_bytes=rss[0].tolist(), final_rss_bytes=rss[-1].tolist(),
                peak_rss_bytes=int(stats[:, :, 4].max()),
                warm_requested_calls_bytes_median=np.median(calls[1:], axis=0).tolist(),
                release_rss_first_last_five_warm_medians_bytes=[
                    int(np.median(x)) for x in (rss[1:6, 2], rss[-5:, 2])])


def run(folder):
    start = time.perf_counter()
    files = bundle(folder)
    verify_ms = (time.perf_counter() - start) * 1000
    with tempfile.TemporaryDirectory() as tmp:
        command = build(Path(tmp), "ResearchLoadProbe", allocation_profile=True)
        raw = subprocess.check_output([*command, folder.resolve()])
    if bundle(folder) != files:
        raise ValueError("Changed bundle")
    rows = np.frombuffer(raw, dtype=">i8").reshape(201, 62)
    return dict(host=platform.platform(), manifest=digest(folder / "manifest.json"),
                python_preflight_ms=verify_ms, summary=summarize(rows), samples=rows.tolist())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    print(json.dumps(run(parser.parse_args().folder)))
