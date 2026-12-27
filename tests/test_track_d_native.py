import sys
from pathlib import Path

import pytest
np = pytest.importorskip("numpy")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from track_d_native import extract, require_pair


def test_extract_captures_1ms_events_and_10ms_pose():
    trace = np.zeros((20, 46))
    trace[:, :39:3] = np.arange(13)*1e-6
    trace[3, 39] = trace[8, 44] = trace[17, 45] = 1
    sampled, lengths, center, heading = extract(trace)
    assert sampled["nodes_um"].shape == (2, 13, 2)
    np.testing.assert_allclose(lengths, 1.)
    np.testing.assert_allclose(center[:, 0], 6.)
    np.testing.assert_allclose(heading, 180.)
    assert sampled["spikes_A1"].tolist() == [3]
    assert sampled["spikes_A6"].tolist() == [8]
    assert sampled["casts"].tolist() == [17]
    trace[0, 40] = 2
    with pytest.raises(ValueError):
        extract(trace)


def test_require_both_full_replays():
    good = dict(steps=120000, exact=True)
    require_pair([good, good])
    for bad in ([good], [good, dict(good, exact=False)], [good, dict(good, steps=119999)]):
        with pytest.raises(ValueError):
            require_pair(bad)


def test_extension_cannot_repeat_old_controls():
    from track_d_native import ARMS, EXTENSION
    assert set(EXTENSION) == {"shuffle2", "shuffle3"}
    assert not set(ARMS).intersection(EXTENSION)
