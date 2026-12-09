"""Identity v2 (step 41): v1 plus type-Is RP5 -> M12/VL1."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

from oraclarva.muscles import (  # noqa: E402
    load_neural_muscle_identity_for,
    load_neural_muscle_identity_projection,
    neural_muscle_identity_v1_path,
    neural_muscle_identity_v2_path,
)

RP5 = {"left": "14044614", "right": "14199565"}


def test_v2_is_v1_plus_vl1_only():
    v1 = load_neural_muscle_identity_projection(neural_muscle_identity_v1_path())
    v2 = load_neural_muscle_identity_projection(neural_muscle_identity_v2_path())
    v1_pairs = {(m.source_node_id, m.fiber_id) for m in v1.mappings}
    v2_pairs = {(m.source_node_id, m.fiber_id) for m in v2.mappings}
    assert v1_pairs < v2_pairs
    added = [m for m in v2.mappings if (m.source_node_id, m.fiber_id) not in v1_pairs]
    assert len(added) == 12
    assert {m.muscle_number for m in added} == {"12"}
    assert {(m.segment_id, m.side) for m in added} == {
        (s, side) for s in ("A1", "A2", "A3", "A4", "A5", "A6") for side in ("left", "right")
    }


def test_v2_vl1_sources_are_rp5():
    v2 = load_neural_muscle_identity_for({"neural_muscle_identity": "v2"})
    for m in v2.mappings:
        if m.muscle_number != "12":
            continue
        if m.segment_id == "A1":
            assert m.source_node_id == f"motor_identity:{RP5[m.side]}:{m.side}"
            assert m.mapping_provenance == "MEASURED_PUBLISHED"
        else:
            assert m.source_node_id == f"derived_motor_identity:{m.segment_id}:{m.side}:MNISNb/d-Is"
            assert m.mapping_provenance == "ANATOMY_DERIVED"


def test_generated_identity_files_are_current():
    import compile_l1_neural_muscle_identity as compiler

    assert compiler.main(["--version", "v1", "--check"]) == 0
    assert compiler.main(["--version", "v2", "--check"]) == 0
