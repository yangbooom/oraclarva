from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from analyze_cast_transfer import measure


def test_wrap_mirror_and_exclusion():
    nodes = np.zeros((4000, 13, 2))
    for i, j, change in [(0, 3, -45), (9, 12, -12)]:
        angle = np.deg2rad(np.where(np.arange(4000) > 200, -170 + change, -170))
        nodes[:, i] = np.stack([np.cos(angle), np.sin(angle)], axis=1)
    rows = measure(nodes, [2000, 2100, 14000, 18000, 35000])
    assert [r["ms"] for r in rows] == [2000, 18000]
    np.testing.assert_allclose([rows[0][k] for k in ("peak", "rear5", "rear10")], [45, 12, 12])


def test_sixth_wave_must_follow_last_cast_before_next_cluster():
    nodes = np.zeros((4000, 13, 2))
    events = [2000, 2500, 30000]
    waves = [2100, 3000, 8000, 13000, 18000, 23000]
    assert "sixth_ms" not in measure(nodes, events, waves + [30000])[0]
    assert measure(nodes, events, waves + [28000])[0]["sixth_ms"] == 28000
