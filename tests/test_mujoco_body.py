"""MuJoCo body v1: structure, stability, muscle action and ground anisotropy.

The contraction wave below is a test signal for the body only; it is never part
of the model, which receives fiber activations from motor neurons.
"""
import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("mujoco")

from oraclarva.mujoco_body import MujocoBodyParameters, MujocoLarvaBody  # noqa: E402

SEGS = ("A6", "A5", "A4", "A3", "A2", "A1")


def _settled(params=None):
    body = MujocoLarvaBody(params=params)
    for _ in range(100):
        body.step(1e-3)
    return body


def _ids(body, prefix, groups=None):
    return [
        f.fiber_id
        for f in body.fibers
        if not f.inert and f.fiber_id.startswith(prefix) and (groups is None or f.spatial_group in groups)
    ]


def _bend_deg(p, i):
    a = p[i] - p[i - 1]
    c = p[i + 1] - p[i]
    return float(np.degrees(np.arctan2(a[0] * c[1] - a[1] * c[0], a[0] * c[0] + a[1] * c[1])))


def test_structure_has_all_atlas_fibers_and_no_roll_joint():
    body = MujocoLarvaBody()
    assert len(body.fibers) == 358
    # transverse fibers have both ends on one rigid node in a rigid-segment model
    assert {f.spatial_group for f in body.fibers if f.inert} == {"T"}
    names = [body.model.joint(i).name for i in range(body.model.njnt)]
    assert not any("roll" in n for n in names)
    assert body.n_nodes == 13


def test_rest_is_stable_and_stays_ventral_side_down():
    body = _settled()
    p0 = body.node_positions_m().copy()
    for _ in range(300):
        body.step(1e-3)
    p = body.node_positions_m()
    assert np.isfinite(p).all()
    assert np.abs(p[:, :2] - p0[:, :2]).max() < 1e-6
    assert np.abs(body.roll_angles_rad()).max() < 1e-9


def test_bilateral_contraction_shortens_segment_without_bending():
    body = _settled()
    rest = body.segment_lengths_m()[6]
    body.set_fiber_activations({i: 1.0 for i in _ids(body, "A3:")})
    for _ in range(400):
        body.step(1e-3)
    p = body.node_positions_m()
    assert body.segment_lengths_m()[6] < 0.9 * rest
    assert abs(_bend_deg(p, 6)) < 1.0 and abs(_bend_deg(p, 7)) < 1.0


@pytest.mark.parametrize("side,sign", [("left", -1.0), ("right", 1.0)])
def test_one_sided_contraction_bends_toward_that_side(side, sign):
    # node frame: x toward the tail, +y = anatomical right. Shortening the left
    # wall swings the posterior segment toward -y (left): a negative signed
    # angle at the segment's posterior junction (node 7 for A3).
    body = _settled()
    body.set_fiber_activations({i: 1.0 for i in _ids(body, f"A3:{side}")})
    for _ in range(400):
        body.step(1e-3)
    bend = _bend_deg(body.node_positions_m(), 7)
    assert sign * bend > 3.0
    # no roll joint; compounded pitch and yaw tilt the local axis by < 0.06 deg
    assert np.abs(body.roll_angles_rad()).max() < 1e-3


@pytest.mark.slow
def test_l1_kinetics_wave_matches_l1_stride_and_rates_and_needs_denticle_anisotropy():
    # Greaney-timed wave through the calibrated activation kinetics (step 7);
    # held-out bands: stride 129.8-159.7 um, shortening rate A4 47.9-58.1 um/s
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
    from calibrate_mujoco_muscle_kinetics import simulate

    from oraclarva.mujoco_body import MUSCLE_RISE_TAU_SCALE

    ratio = 0.05 / MujocoBodyParameters().drag_forward_n_s_per_m
    calibrated = simulate((MUSCLE_RISE_TAU_SCALE, ratio, 4))
    isotropic = simulate((MUSCLE_RISE_TAU_SCALE, 1.0, 4))
    assert 125.0 < calibrated["stride_um"] < 165.0
    assert 45.0 < calibrated["segments"]["A4"]["shortening_rate_um_s"] < 60.0
    assert isotropic["stride_um"] < 0.5 * calibrated["stride_um"]


def test_default_geometry_is_the_30h_l1_cohort():
    body = MujocoLarvaBody()
    assert body.spec.total_length.nominal == pytest.approx(1.29e-3)
    # width chosen so geometry mass equals Sun 2022 L3 mass scaled isometrically
    l3_scaled = 1.14e-6 * (1.29 / 3.53) ** 3
    assert body.spec.geometry_mass_kg == pytest.approx(l3_scaled, rel=0.01)
    assert body.spec.total_length.provenance == "observed"
    assert body.spec.maximum_width.provenance == "derived"


def test_steering_view_ignores_xpbd_shortcuts_and_moves_only_by_fibers():
    from oraclarva.mujoco_body import MujocoSteeringBody

    view = MujocoSteeringBody(_settled())
    before = [p.position for p in view.particles]
    # XPBD-only options (node accelerations, retention, curvature) have no effect
    view.set_bilateral_activations({"A3": (1.0, 0.0)})
    for _ in range(200):
        view.step(1e-3, external_accelerations_m_s2={0: (1.0, 0.0, 0.0)}, active_curvature_gain=0.05)
    after = [p.position for p in view.particles]
    assert max(abs(a.x - b.x) + abs(a.y - b.y) for a, b in zip(before, after)) < 1e-6
    view.set_fiber_activations({i: 1.0 for i in _ids(view.mujoco, "A3:left")})
    for _ in range(300):
        view.step(1e-3)
    assert view.segment_length_m(6) < 0.9 * view.geometry[6].rest_length_m
    left = view.bilateral_surface_position_m(0, "left")
    right = view.bilateral_surface_position_m(0, "right")
    assert left.y < right.y


def test_v1_motor_map_covers_every_ib_motor_neuron_once_per_fiber():
    import subprocess
    import sys
    from pathlib import Path

    from oraclarva.muscles import load_neural_muscle_identity_projection, neural_muscle_identity_v1_path

    root = Path(__file__).resolve().parents[1]
    check = subprocess.run(
        [sys.executable, str(root / "tools/compile_l1_neural_muscle_identity.py"), "--version", "v1", "--check"],
        capture_output=True, text=True,
    )
    assert check.returncode == 0, check.stdout
    projection = load_neural_muscle_identity_projection(neural_muscle_identity_v1_path())
    fibers = [m.fiber_id for m in projection.mappings]
    assert len(fibers) == len(set(fibers)) == 336
    numbers = {m.muscle_number for m in projection.mappings}
    assert numbers == {str(n) for n in range(1, 31)} - {"12", "25"}
    # every crawling group is reached, unlike v0
    groups = {f.split(":")[3][:2] for f in fibers}
    assert {"DA", "VL", "VO", "VA", "LT"} <= groups


def test_mujoco_engine_uses_v2_map_and_mujoco_proprioception():
    from oraclarva.mujoco_body import MujocoSteeringBody
    from oraclarva.steering import AxialSteeringLarva, cast_body_config

    config = cast_body_config()
    config["parameters"]["body_engine"] = "mujoco"
    larva = AxialSteeringLarva(config)
    assert isinstance(larva.body, MujocoSteeringBody)
    assert larva.transducer.body is larva.body
    assert len(larva.axial.projection.mappings) == 348  # v2 default since step 41
    # muscle activation rises at the rate calibrated on this body (step 7)
    from oraclarva.axial import load_axial_locomotion_config
    from oraclarva.mujoco_body import MUSCLE_RISE_TAU_SCALE

    base = load_axial_locomotion_config()["parameters"]["muscle_activation_rise_tau_s_by_segment"]
    used = larva.axial_config["parameters"]["muscle_activation_rise_tau_s_by_segment"]
    assert used == pytest.approx({k: v * MUSCLE_RISE_TAU_SCALE for k, v in base.items()})
    # the XPBD reference keeps the v0 map
    assert len(AxialSteeringLarva().axial.projection.mappings) == 146


def test_thoracic_homolog_option_adds_the_a1_pattern_only_when_asked():
    body = MujocoLarvaBody(params=MujocoBodyParameters(thoracic_homolog_segments=("T2", "T3")))
    thoracic = [f for f in body.fibers if f.fiber_id.startswith(("T2:", "T3:"))]
    a1 = [f for f in body.fibers if f.fiber_id.startswith("A1:")]
    assert len(body.fibers) == 358 + 2 * len(a1)
    assert len(thoracic) == 2 * len(a1)
    assert any(not f.inert for f in thoracic)
    # default body keeps the atlas scope (A1-A6)
    assert not any(f.fiber_id.startswith("T") for f in MujocoLarvaBody().fibers)


def test_compression_relaxation_off_stops_creep_under_held_contraction():
    """Step 43 diagnostic: with the Maxwell arm relaxing in compression, a
    segment held contracted keeps a shortened set after release; with
    compression_relaxation=False it returns towards rest."""
    out = {}
    for relax in (True, False):
        body = _settled(MujocoBodyParameters(compression_relaxation=relax, c_n_s_per_m=50.0))
        rest = body.segment_lengths_m()[6]
        body.set_fiber_activations({i: 1.0 for i in _ids(body, "A3:")})
        for _ in range(3000):
            body.step(1e-3)
        body.set_fiber_activations({i: 0.0 for i in _ids(body, "A3:")})
        for _ in range(200):
            body.step(1e-3)
        out[relax] = body.segment_lengths_m()[6] / rest
    assert out[False] > out[True] + 0.01
    assert out[False] > 0.97
