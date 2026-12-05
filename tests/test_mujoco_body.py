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


def _greaney_wave_stride_um(params, cycles=3, dt=1e-3):
    """Stride per cycle under a wave timed by the Greaney L1 calibration medians."""
    import json
    from pathlib import Path

    data = json.loads((Path(__file__).resolve().parents[1] / "data/validation/greaney_2026_l1_kinematics_v0.json").read_text())
    cal = data["calibration_targets"]
    period = cal["cycle_metrics"]["cycle_period_s"]["median"]
    timing = {
        seg: (cal["segments"][seg]["onset_phase_cycle_fraction"]["median"], cal["segments"][seg]["duty_cycle_percent"]["median"] / 100)
        for seg in SEGS
    }
    body = _settled(params)
    ids = {seg: _ids(body, seg + ":") for seg in SEGS}
    per = int(period / dt)
    xs = []
    for k in range(cycles * per):
        phase = (k * dt / period) % 1.0
        acts = {}
        for seg, (onset, duty) in timing.items():
            on = 1.0 if (phase - onset) % 1.0 < duty else 0.0
            for i in ids[seg]:
                acts[i] = on
        body.set_fiber_activations(acts)
        body.step(dt)
        if k % per == per - 1:
            xs.append(body.node_positions_m().mean(0)[0])
    return -(xs[-1] - xs[0]) / (len(xs) - 1) * 1e6


@pytest.mark.slow
def test_l1_timed_wave_stride_matches_l1_and_needs_denticle_anisotropy():
    # calibrated on the Greaney calibration animals (docs step 3b); the held-out
    # band is 129.8-159.7 um
    stride = _greaney_wave_stride_um(MujocoBodyParameters())
    isotropic = _greaney_wave_stride_um(MujocoBodyParameters(drag_forward_n_s_per_m=0.05))
    assert 125.0 < stride < 165.0
    assert isotropic < 0.5 * stride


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


def test_mujoco_engine_uses_v1_map_and_mujoco_proprioception():
    from oraclarva.mujoco_body import MujocoSteeringBody
    from oraclarva.steering import AxialSteeringLarva, cast_body_config

    config = cast_body_config()
    config["parameters"]["body_engine"] = "mujoco"
    larva = AxialSteeringLarva(config)
    assert isinstance(larva.body, MujocoSteeringBody)
    assert larva.transducer.body is larva.body
    assert len(larva.axial.projection.mappings) == 336
    # the XPBD reference keeps the v0 map
    assert len(AxialSteeringLarva().axial.projection.mappings) == 146
