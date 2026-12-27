"""Static path audit on small directed matrices."""
import sys
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
sp = pytest.importorskip("scipy.sparse")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import track_d_paths as d  # noqa: E402


def test_signed_paths_exclude_loop_walks_and_target_sign():
    # 0->3 direct, 0->1->3 negative, 0->2->3 positive.
    w = sp.csr_matrix([[9., 2., 1., 1.], [0., 0., 0., -4.],
                       [0., 0., 0., 5.], [0., 0., 0., 8.]])
    stats = d.short_paths(w, [0], [3], np.array(["data", "data", "sample", "sample"]))
    assert stats["direct"] == 1
    assert stats["paths"] == 2
    assert stats["absolute_product"] == 13.
    assert stats["signed_product"] == -3.
    assert stats["by_source"]["data"] == 8.
    assert stats["by_source"]["sample"] == 5.
    assert stats["top_relay"] == 1


def test_directed_reach_does_not_treat_explicit_zeros_as_edges():
    w = sp.csr_matrix([[0., -1., 0.], [0., 0., 2.], [0., 1., 0.]])
    assert d.reach(w, [0], [2])["pairs_by_hops"] == {"2": 1}
    assert d.reach(w, [2], [0])["disconnected_pairs"] == 1
    w.data[0] = 0.
    assert d.reach(w, [0], [2])["reachable_targets"] == 0


def test_plastic_targets_require_both_kc_and_modulatory_input():
    w = sp.csr_matrix([[0., 4., 5., 0.], [0.]*4, [0.]*4, [0.]*4])
    contacts = sp.csr_matrix([[0.]*4, [0.]*4, [0.]*4, [0., 3., 0., 0.]])
    assert d.plastic_targets(w, contacts, [0], [1, 2], [3]).tolist() == [1]


def test_readout_cut_removes_just_the_two_specified_outputs():
    from oraclarva.brain_sim import BrainNetwork
    contacts = sp.csr_matrix([[0., 3., 4., 5.], [1., 0., 0., 0.], [0.]*4, [0.]*4])
    net = BrainNetwork(["relay", "left", "right", "other"], np.ones(4), contacts, contacts)
    probe = d.cut_readout(net, "relay", ("left", "right"))
    assert probe.weights[0, 1] == probe.weights[0, 2] == 0
    assert probe.weights[0, 3] == 5 and probe.weights[1, 0] == 1
    assert net.weights.nnz == probe.contacts.nnz == 4
    with pytest.raises(ValueError):
        d.cut_readout(probe, "relay", ("left", "right"))
