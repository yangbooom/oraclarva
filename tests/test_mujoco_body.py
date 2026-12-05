"""MuJoCo body v1: structure, stability, muscle action and ground anisotropy.

The contraction wave below is a test signal for the body only; it is never part
of the model, which receives fiber activations from motor neurons.
"""
import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("mujoco")

from oraclarva.mujoco_body import MujocoBodyParameters, MujocoLarvaBody  # noqa: E402

SEGS = ("A6", "A5", "A4", "A3", "A2", "A1")
LONGITUDINAL = ("DL", "DO", "VL", "VO", "VA")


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


def _wave_speed_um_s(params, seconds=4.0):
    body = _settled(params)
    ids = {s: _ids(body, s + ":", LONGITUDINAL) for s in SEGS}
    for k in range(int(seconds * 1000)):
        phase = (k * 1e-3) % 1.0
        acts = {}
        for j, s in enumerate(SEGS):
            on = (phase - j * 0.65 / len(SEGS)) % 1.0 < 0.35
            for i in ids[s]:
                acts[i] = 1.0 if on else 0.0
        body.set_fiber_activations(acts)
        body.step(1e-3)
        if k == 999:
            start = body.node_positions_m().mean(0)
    return -(body.node_positions_m().mean(0) - start)[0] / (seconds - 1.0) * 1e6


@pytest.mark.slow
def test_posterior_to_anterior_wave_moves_forward_only_with_denticle_anisotropy():
    forward = _wave_speed_um_s(MujocoBodyParameters())
    isotropic = _wave_speed_um_s(MujocoBodyParameters(drag_forward_n_s_per_m=0.05))
    assert forward > 10.0
    assert abs(isotropic) < 0.2 * forward
