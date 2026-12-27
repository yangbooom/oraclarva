"""Check the training interchange and exact comparison without running training."""
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pytest
from scipy import sparse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"tools"))
from check_native_conditioning import build, compare, write_config
from export_mobile_brain import export_graph
from oraclarva.brain_sim import BrainNetwork


def test_native_reads_graph_and_measured_order_without_training(tmp_path):
    if not shutil.which("c++"):
        pytest.skip("C++17 required")
    net = BrainNetwork(list("abcdef"), np.ones(6), sparse.csr_matrix(np.arange(36.).reshape(6,6)))
    spec = dict(kc=[1,0], mbon=[3,2], dan=[4,5], modulation=np.array([[.75,.25],[0.,1.]]),
                odor_a=[1], odor_b=[0], sugar=[2], punish=[4], eta=.002, da_threshold=8.)
    export_graph(tmp_path/"brain.olb", net, 0., 0., 1)
    write_config(tmp_path/"training.cfg", spec, 1, "B+", "learning_off", 6)
    exe = build(tmp_path)
    raw = subprocess.check_output([exe, tmp_path, "--inspect"])
    np.testing.assert_array_equal(np.frombuffer(raw, dtype="<f8"), [9.,8.,3.,2.])
    with (tmp_path/"training.cfg").open("a") as out:
        out.write("extra")
    assert subprocess.run([exe, tmp_path, "--inspect"]).returncode != 0


def test_exact_comparison():
    values = {"km": np.array([[1.,0.]]), "counts": np.array([1,2], dtype=np.int64)}
    raw = b"".join(x.tobytes() for x in values.values())
    assert compare(raw, values)["exact"]
    bad = np.array([np.nextafter(1.,0.),0.]).tobytes() + raw[16:]
    report = compare(bad, values)
    assert not report["exact"] and report["differences"]["km"]["index"] == [0,0]
    for invalid in (raw[:-1], raw+b"e"):
        with pytest.raises(ValueError):
            compare(invalid, values)


@pytest.mark.parametrize("android_debug_syntax", [False, True])
@pytest.mark.parametrize("odor_drives_dan", [False, True])
def test_matched_training_core_on_synthetic_network(tmp_path, android_debug_syntax, odor_drives_dan):
    from types import SimpleNamespace
    from check_native_conditioning import oracle

    exe = build(tmp_path, android_debug_syntax=android_debug_syntax)
    w = np.zeros((6, 6))
    w[0, 2:4] = [120., 90.]
    w[1, 2:4] = [50., 110.]
    # Odor can activate the DAN without external sugar. Omission must retain
    # both the zero-rate draws and the ordinary KC depression mechanism.
    if odor_drives_dan:
        w[0, 4], w[1, 4] = 180., 130.
    contacts = np.zeros((6, 6))
    contacts[4, 2:4] = [3, 1]
    net = BrainNetwork(list("abcdef"), np.ones(6), sparse.csr_matrix(w), sparse.csr_matrix(contacts))
    spec = dict(kc=np.array([0, 1]), mbon=np.array([2, 3]), dan=np.array([4]),
                modulation=np.array([[.75, .25]]), odor_a=[0], odor_b=[1], sugar=[4],
                punish=[5], eta=.002, da_threshold=8.)
    ctx = SimpleNamespace(background_hz=10., background_mv=6.)
    seed = 1
    export_graph(tmp_path/"brain.olb", net, ctx.background_hz, ctx.background_mv, seed)
    omitted = {}
    for order, first, last in (("AB", "A+", "B+"), ("BA", "B+", "A+")):
        runs = {}
        for group, slot in ((first, "first"), (last, "second")):
            write_config(tmp_path/"training.cfg", spec, seed, group, "paired", 6)
            for mode in ("matched", "omit"):
                flag = mode+"-"+slot
                raw = subprocess.check_output([exe, tmp_path, "--"+flag])
                expected = oracle(net, ctx, spec, None, seed, group, "paired", matched=flag)
                result = compare(raw, expected)
                assert result["exact"], result["differences"]
                runs[flag] = raw
        assert runs["omit-first"] == runs["omit-second"]
        assert len({runs["matched-first"][:32], runs["matched-second"][:32], runs["omit-first"][:32]}) == 3
        omitted[order] = runs["omit-first"][:32]
        assert (omitted[order] != w[:2, 2:4].tobytes()) == odor_drives_dan
    assert (omitted["AB"] != omitted["BA"]) == odor_drives_dan
    # A zero-rate stimulus must consume a draw. Deliberately deleting its
    # slots in the Python control must produce a different learned matrix.
    from unittest.mock import patch
    with patch("track_d_controls.paired_sugar_windows", return_value=()):
        dropped = oracle(net, ctx, spec, None, seed, "A+", "paired", matched="omit-first")
    assert (dropped["km"].tobytes() != omitted["AB"]) == odor_drives_dan
    write_config(tmp_path/"training.cfg", spec, seed, "A+", "learning_off", 6)
    assert subprocess.run([exe, tmp_path, "--matched-first"], capture_output=True).returncode == 1
