"""Compare independent trajectory and spike checks against saved Step 98 outputs."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from check_native_research import compare_trace  # noqa: E402


def test_first_divergences_identify_subsystem():
    trace = np.zeros((21, 46))
    trace[11, 39] = 1
    trace[20, 45] = 1
    trace[10, 0] = 1e-6
    ref = dict(nodes_um=np.zeros((3, 13, 2), np.float32), casts=[20],
               **{f"spikes_A{i}": [] for i in range(1,7)})
    ref["spikes_A1"] = [11, 50]
    result = compare_trace(trace, ref)
    assert result["first_pose_ms"] == 10
    assert result["first_event_ms"] is None
    trace[11, 39] = 0
    trace[10, 0] = 0
    result = compare_trace(trace, ref)
    assert result["first_pose_ms"] is None
    assert result["first_event_ms"] == 11
    with pytest.raises(ValueError):
        compare_trace(trace[:0], ref)


def test_mirror_displacement_uses_all_thirteen_nodes():
    from check_native_research import displacement_y_um
    trace = np.zeros((3, 46))
    trace[-1, 1] = 13e-6
    trace[-1, 39:] = 1
    assert displacement_y_um(trace) == pytest.approx(1.)


def test_native_training_is_explicit_and_requires_matching_initial_brain(tmp_path):
    from check_native_preference import validate_training
    from hashlib import sha256
    for f in ("brain.olb", "brain.orn", "training.cfg"):
        (tmp_path/f).write_bytes(f.encode())
    checksums = {f.name:sha256(f.read_bytes()).hexdigest() for f in tmp_path.iterdir()}
    spec = dict(seed=0, fit="fit", files={"brain.olb":checksums["brain.olb"]})
    metadata = dict(seed=0, fit_sha256="fit", group="A+", training="paired", files=checksums)
    validate_training(tmp_path, spec, metadata, "A+", "paired")
    with pytest.raises(ValueError):
        validate_training(tmp_path, spec, metadata, "B+", "paired")
    (tmp_path/"brain.olb").write_bytes(b"other")
    with pytest.raises(ValueError):
        validate_training(tmp_path, spec, metadata, "A+", "paired")
