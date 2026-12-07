"""Derived thoracic motor pool (MuJoCo body)."""
import pytest

pytest.importorskip("mujoco")

from oraclarva.axial import load_axial_locomotion_config  # noqa: E402
from oraclarva.muscles import load_neural_muscle_identity_projection, neural_muscle_identity_v1_path  # noqa: E402
from oraclarva.thoracic import ThoracicMotorPool, thoracic_source_id  # noqa: E402


def test_pool_copies_a1_and_follows_a1_premotor_input():
    projection = load_neural_muscle_identity_projection(neural_muscle_identity_v1_path())
    params = load_axial_locomotion_config()["parameters"]
    pool = ThoracicMotorPool(projection, params, ("T2", "T3"))
    a1 = [m for m in projection.mappings if m.segment_id == "A1"]
    assert len(pool.projection.mappings) == 2 * len(a1)
    assert all(m.mapping_provenance == "DERIVED_THORACIC_HOMOLOGY" for m in pool.projection.mappings)
    left = sorted({m.source_node_id for m in a1 if m.side == "left"})
    current = {s: 1.8e-9 for s in left}
    acts = {}
    for i in range(400):
        acts = pool.step(i * 1e-3, current, {})
    t2_left = [v for k, v in acts.items() if k.startswith("T2:left:")]
    t2_right = [v for k, v in acts.items() if k.startswith("T2:right:")]
    assert min(t2_left) > 0.2 and max(t2_right) == 0.0
    # crossed relaxation of A1-left also relaxes the thoracic left side
    import copy

    control = copy.deepcopy(pool)
    for i in range(400, 700):
        acts = pool.step(i * 1e-3, {}, {"left": 10.0})
        rest = control.step(i * 1e-3, {}, {})
    relaxed = max(v for k, v in acts.items() if k.startswith("T2:left:"))
    unrelaxed = max(v for k, v in rest.items() if k.startswith("T2:left:"))
    assert relaxed < 0.5 * unrelaxed
    assert thoracic_source_id("T3", left[0]) in pool.labels


def test_thoracic_option_needs_the_mujoco_body():
    from oraclarva.steering import AxialSteeringLarva, cast_body_config

    config = cast_body_config()
    config["parameters"]["thoracic_homolog_segments"] = ["T2", "T3"]
    with pytest.raises(ValueError, match="mujoco"):
        AxialSteeringLarva(config)
    config["parameters"]["body_engine"] = "mujoco"
    larva = AxialSteeringLarva(config)
    assert larva.thoracic is not None
    assert any(f.fiber_id.startswith("T2:") and not f.inert for f in larva.body.mujoco.fibers)
