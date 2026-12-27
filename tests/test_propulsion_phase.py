import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from propulsion_phase import decompose, difference, progress, report


def test_previous_axis():
    xy = np.zeros((4, 13, 2))
    xy[:, 12] = np.array([[0, 0], [1, 2], [2, 1], [2, 1]]) * 1e-6
    xy[:, 6] = xy[:, 12] + [[1, 0], [0, 1], [1, 0], [1, 0]]
    np.testing.assert_allclose(progress(xy), [0, 1, -1, 0])
    with pytest.raises(ValueError):
        progress(np.zeros_like(xy))


def test_time_rate_split():
    def row(t, x):
        return dict(parts=[dict(period=t, net=x)])
    # sweep mean time 3, pooled rate 2 vs clear time 1, rate 4
    assert decompose([row(2, 2), row(4, 10)], [row(1, 4)], slice(None)) == (6, -4)
    assert difference([dict(overlap=True)]) is None
    assert not report([])['support']['advance']['passed']


def test_cycle_edges_and_projection():
    from propulsion_phase import measure
    x = np.zeros((51, 58))
    x[:, :39:3] = (-np.arange(13)[None, :] * 100 + np.arange(51)[:, None]) * 1e-6
    x[[5, 25, 45], 43:45] = 1
    for i in range(4):
        x[[9 + 4*i, 29 + 4*i], 42-i] = 1
    rows = measure(x)['rows']
    assert len(rows) == 2
    for r in rows:
        assert r['a6'] == 1
        assert r['net'] == pytest.approx(20)
        assert sum(p['trunk'] for p in r['parts']) == pytest.approx(20)


def test_scale_preserves_midpoint_and_changes_boundary():
    from audit_movement_exposure import concentrations
    x = np.zeros((20000, 46))
    x[:, 3] = 1e-4
    x[:, [1, 4]] = 2e-4
    for sign in (-1, 1):
        old = concentrations(x, sign, 1e-5)
        weak = concentrations(x, sign, 1e-5, slope=500)
        assert old[0].mean() == pytest.approx(0.5)
        assert weak[0].mean() == pytest.approx(0.5)
        assert old[1].mean() == pytest.approx((1+sign)/2)
        assert weak[1].mean() == pytest.approx(0.5+sign*0.1)


def test_local_motion_reversal_and_transverse_cancellation():
    from trunk_motion import components
    from transverse_motion import lateral, split
    xy = np.zeros((4, 13, 2))
    xy[:, :, 0] = -np.arange(13)[None,:]*1e-4
    xy += np.array([[0,0],[-2,0],[-2,3],[-2,2]])[:,None,:]*1e-6
    terms = components(xy, 6)
    np.testing.assert_allclose(terms.sum(axis=0), [6,-4,-4,0], atol=1e-12)
    np.testing.assert_allclose(terms.sum(axis=1), progress(xy,6), atol=1e-12)
    np.testing.assert_allclose(split(lateral(xy)), [2,2], atol=1e-12)
    np.testing.assert_allclose(split(lateral(xy * [1,-1])), [2,2], atol=1e-12)


def test_recall_uses_pre_step_tangent():
    from local_recall import project
    x = np.zeros((3,46))
    xy = x[:,:39].reshape(-1,13,3)
    xy[:,5,:2] = [[0,1],[1,0],[1,0]]
    xy[:,6,1] = np.array([1,3,6])*1e-6
    np.testing.assert_allclose(project(x), [[0,1],[2,1],[2,4]])
