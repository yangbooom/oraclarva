import sys
from pathlib import Path

import pytest
np = pytest.importorskip("numpy")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"tools"))
from audit_k1_gate import classification, replay


def test_crossed_gate_labels():
    assert classification([0, 1, 1, 0]) == "dan"
    assert classification([0, 1, 0, 1]) == "kc"
    assert classification([0, 1, 1, 1]) == "mixed"
    assert classification([0, 0, 0, 0]) == "no_asymmetry"


def test_replay_needs_contact_and_strict_dan_excess():
    kc = np.array([[1, 0], [1, 1]], dtype=np.int64)
    dan = np.array([[8], [10]], dtype=np.int64)
    w = np.array([[1., 0.], [1., 1.]])
    replay(kc, dan, np.array([[1., 0.]]), w, .5, .5, .1, 8.)
    np.testing.assert_array_equal(w, [[1., 0.], [1., 1.]])
    replay(kc, dan, np.array([[1., 0.]]), w, .5, .5, .1, 7.)
    np.testing.assert_allclose(w, [[.9, 0.], [1., 1.]])


def test_sugar_mask_preserves_order_and_other_rates():
    from audit_k1_gate import no_sugar_rates
    ids = np.arange(16)
    rates = np.full(16, .015)
    masked = no_sugar_rates(ids, rates, [6,7,8,9])
    assert np.flatnonzero(masked == 0.).tolist() == [6,7,8,9]
    assert np.all(rates == .015)
    assert np.all(masked[ids < 6] == .015)
    with pytest.raises(ValueError):
        no_sugar_rates(ids, rates, [7,8,9])


def test_sugar_alone_and_blank_preserve_slots():
    from audit_k1_gate import no_odor_rates
    ids = np.arange(16)
    rates = np.full(16, .015)
    alone = no_odor_rates(ids, rates, [6,7,8,9], False)
    blank = no_odor_rates(ids, rates, [6,7,8,9], True)
    assert np.flatnonzero(alone).tolist() == [6,7,8,9]
    assert len(blank) == 16 and not blank.any()
    assert np.all(rates == .015)
