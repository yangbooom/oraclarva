"""Causal controls on fixture graphs only. No brain or body simulation."""
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

np = pytest.importorskip("numpy")
sp = pytest.importorskip("scipy.sparse")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import track_d_controls as d  # noqa: E402


def test_swap_preserves_degrees_counts_blocks_and_autapses():
    graph = sp.csr_matrix(([2, 2, 3, 4, 7], ([0, 1, 2, 3, 4], [2, 3, 1, 0, 4])), shape=(5, 5))
    groups = np.array([0, 0, 1, 1, 1])
    got = d.shuffle(graph, groups, seed=1, rounds=1)
    assert got[0, 3] == got[1, 2] == 2
    assert got[4, 4] == 7 and got[2, 1] == 3
    assert graph[0, 2] == 2
    assert (d.shuffle(graph, groups, 1, rounds=1) != got).nnz == 0
    assert d.graph_delta(graph, got, groups)["changed_targets"] == 2
    for key, value in d.graph_delta(graph, got, groups).items():
        if key != "changed_targets":
            assert value == 0


def test_no_swap_across_hemisphere_or_into_duplicate_edges():
    graph = sp.csr_matrix(([2, 2, 1], ([0, 1, 0], [2, 3, 3])), shape=(4, 4))
    assert not (d.shuffle(graph, np.zeros(4, int), 4) != graph).nnz
    graph[0, 3] = 0
    graph.eliminate_zeros()
    assert not (d.shuffle(graph, np.arange(4), 4) != graph).nnz
    with pytest.raises(ValueError):
        d.shuffle(graph, np.arange(3), 4)


def test_output_lesion_separates_recurrent_and_bridge_effects():
    w = sp.csr_matrix([[0., 5., 2.], [4., 0., 6.], [1., 8., 0.]])
    idx = np.array([1])
    cut = d.cut_outputs(w, idx)
    assert not cut[1].nnz
    assert (cut[[0, 2]] != w[[0, 2]]).nnz == 0
    assert w[1].nnz == 2
    with pytest.raises(ValueError):
        d.cut_outputs(w, np.array([], int))
    ctx = SimpleNamespace(groups={"PDM-DN": idx, "MDN": np.array([0])})
    read = d.bridge_groups(ctx.groups, "PDM-DN")
    assert not read["PDM-DN"].size and ctx.groups["PDM-DN"].size == 1
    assert list(read["MDN"]) == [0]


def test_archive_requires_paired_grid_and_inactive_learning():
    rows = [dict(seed=1, condition=k, LI=0., pref_A_after_A=0.) for k in d.CONDITIONS]
    for r in rows:
        r.update({"pref_A_after_A+": 0., "pref_A_after_B+": 0.})
    assert d.check_li(rows, [1])["learning_off"] == 0
    for bad in [rows[:-1], rows + [rows[0]], [dict(r, seed=2) for r in rows]]:
        with pytest.raises(ValueError):
            d.check_li(bad, [1])
    next(r for r in rows if r["condition"] == "learning_off")["LI"] = 1
    with pytest.raises(ValueError):
        d.check_li(rows, [1])


def test_crawl_gate_counts_missing_cycles_as_failure_and_preserves_precision():
    row = dict(all_cycles=dict(period_s=5., stride_um=140., contraction_percent={k: 41. for k in d.crawl.SEGS}))
    assert d.pilot([row] * 6)["passed"]
    assert not d.pilot([row] * 5 + [dict(all_cycles=None)])["passed"]
    row["all_cycles"]["stride_um"] = 179.0001
    assert not d.pilot([row] * 6)["passed"]
    row["all_cycles"]["stride_um"] = 140.
    row["all_cycles"]["contraction_percent"]["A2"] = 40.999
    assert not d.pilot([row] * 6)["passed"]


def test_training_has_matched_exposure_and_learning_off_is_checked(monkeypatch):
    from oraclarva.brain_sim import BrainNetwork
    graph = sp.csr_matrix(([2.], ([0], [1])), shape=(4, 4))
    net = BrainNetwork(["a", "b", "c", "d"], np.ones(4), graph, graph)
    context = SimpleNamespace(background_hz=np.zeros(4), background_mv=6.)
    state = dict(kc=np.array([0]), mbon=np.array([1]), dan=np.array([2]),
                 sugar=np.array([3]), odor_a=np.array([0]), odor_b=np.array([1]))
    calls = []

    def record(*args, **kwargs):
        calls.append((args[1], args[2], kwargs["extra_inputs"], kwargs["plasticity"].learn))
        if kwargs["plasticity"].learn:
            kwargs["plasticity"].km *= .9

    monkeypatch.setattr(d.cond, "simulate", record)
    for condition in ["paired", "unpaired", "learning_off"]:
        trained, changed = d.train_memory(net, context, state, 1, "A+", condition)
        assert changed == int(condition != "learning_off")
        if condition == "learning_off":
            assert (trained.weights != net.weights).nnz == 0
    assert [r[0] for r in calls] == [10000.] * 9
    assert calls[0][2][0][1] == (0., 2000.)
    assert calls[3][2][0][1] == (3500., 5500.)
    assert calls[0][2][1] == calls[3][2][1]
    assert calls[0][:-1] == calls[6][:-1]
    assert [r[-1] for r in calls] == [True] * 6 + [False] * 3

    def corrupt(*args, **kwargs):
        kwargs["plasticity"].km *= .9

    monkeypatch.setattr(d.cond, "simulate", corrupt)
    with pytest.raises(ValueError, match="learning_off"):
        d.train_memory(net, context, state, 1, "A+", "learning_off")


def test_memory_score_uses_both_gradients_and_both_odors():
    values = {("A+", "A", 1): 5., ("B+", "B", -1): -3.}
    scores = {(g, o, side): values.get((g, o, side), 0.)
              for g in ("A+", "B+") for o in ("A", "B") for side in (-1, 1)}
    assert d.memory_score(scores) == {"A": 5., "B": 3., "reciprocal_um": 4.}
    del scores["A+", "A", 1]
    with pytest.raises(ValueError):
        d.memory_score(scores)


def test_steering_overlap_only_removed_for_output_lesion(monkeypatch):
    from oraclarva.brain_sim import BrainNetwork
    idx = np.array([1])
    weights = sp.csr_matrix([[0., 5.], [2., 0.]])
    net = BrainNetwork(["a", "b"], np.ones(2), weights, weights)
    ctx = d.crawl.BrainContext(None, {}, None, None, [], {"PDM-DN": idx}, np.zeros(2), 6.)
    monkeypatch.setattr(type(ctx), "network", lambda self, seed: net)
    steering = {"left": idx, "right": np.array([0])}
    for arm in ("cut:PDM-DN", "lesion:PDM-DN"):
        trial, steer, modified = d.controlled_context(ctx, arm, 1, None, steering)
        assert trial.groups["PDM-DN"].size == 0
        assert steer["left"].size == (arm == "cut:PDM-DN")
        assert modified.weights[1, 0] == (2. if arm == "cut:PDM-DN" else 0.)
        assert modified.weights[0, 1] == 5.
    assert ctx.groups["PDM-DN"].size == 1


def test_stratified_selection_does_not_treat_missing_pairs_as_a_shuffle_failure():
    def batch(speed):
        return [dict(seed=i, sign_seed=i, all_cycles=None,
                     full_motion=dict(signed_speed_um_s=speed, coverage=0.)) for i in range(6)]
    reference = batch(12.)
    probe = batch(9.)
    paired = d.compare_crawl(reference, probe)
    assert paired["signed_speed_delta_um_s"] == [-3.] * 6
    assert paired["stride_delta_um"] == [None] * 6
    assert paired["control_gate"]["passed"] is False
    for malformed in [probe[:5], probe + [probe[0]], [dict(r, sign_seed=0) for r in probe]]:
        with pytest.raises(ValueError):
            d.compare_crawl(reference, malformed)


def test_reciprocal_panel_needs_matching_seed_condition_and_zero_off():
    rows = [dict(seed=i, condition=kind, score={"reciprocal_um": float(kind == "paired")})
            for i in range(6) for kind in d.MEMORY_CONDITIONS]
    assert d.memory_panel(rows)["passed"]
    for broken in (rows[:-1], rows + [rows[-1]], rows[:-1] + [dict(rows[-1], score={"reciprocal_um": 1.})]):
        with pytest.raises(ValueError):
            d.memory_panel(broken)
    rows[0]["score"]["reciprocal_um"] = 0.
    rows[3]["score"]["reciprocal_um"] = 0.
    assert not d.memory_panel(rows)["passed"]


def test_closed_loop_memory_receives_matched_seeds_odor_sides_and_trained_matrix(monkeypatch):
    # No kernel, physics, local files, or training is used.
    net = object()
    base = SimpleNamespace(skids=list(range(12)))
    ctx = SimpleNamespace(state={"base": base}, background_hz=100., background_mv=6.,
                          network=lambda seed: net)
    params = dict(orn_max_hz=150, transducer_hz=48000, transducer_kw={}, baseline=.5)
    ref = dict(fit="fit", parameters=params)
    state = dict(state={"base": base}, odor_a=np.arange(6), odor_b=np.arange(6, 12))
    monkeypatch.setattr(d.cond, "_S", state)
    monkeypatch.setattr(d.cond, "_setup", lambda *a, **kw: None)
    monkeypatch.setattr(d.crawl.nav, "steering_groups", lambda ctx: {})
    monkeypatch.setattr(d, "train_memory", lambda *args: (net, 0))
    monkeypatch.setattr(d, "BrainStepper", lambda network, **kwargs: (network, kwargs["seed"]))
    calls = []

    class Loop:
        def __init__(self, ctx, seed, *args):
            self.seed = seed

        def steering(self):
            return {}

        def descending(self):
            return {}

    class Body:
        def run(self, field, **kwargs):
            loop = kwargs["descending_spike_source"].__self__
            assert loop.brain == (net, 4)
            assert loop.seed == 4
            assert kwargs["duration_s"] == 20 and not kwargs["posterior_touch"]
            calls.append((tuple(loop.left_orn), tuple(loop.right_orn), field.gradient_y_per_m))
            return SimpleNamespace(displacement_y_um=field.gradient_y_per_m / 100.)

    def make(args):
        assert args["seed"] == 4
        return Body(), {}

    monkeypatch.setattr(d.crawl.nav, "BrainLoop", Loop)
    monkeypatch.setattr(d.crawl.nav, "make_larva", make)
    result = d.memory_trial(ref, ctx, np.tile([1, 2], 6), "intact", 4, "learning_off")
    assert result["score"]["reciprocal_um"] == 0.
    assert len(calls) == 8 and calls[:4] == calls[4:]
    assert calls[0] == ((0, 2, 4), (1, 3, 5), -5000.)
    assert calls[3] == ((6, 8, 10), (7, 9, 11), 5000.)


def test_reports_are_routed_by_protocol_arm_and_seed(tmp_path, monkeypatch):
    monkeypatch.setattr(d, "LOCAL", tmp_path)
    seen = set()
    for protocol in ("crawl", *d.MEMORY_CONDITIONS):
        for arm in ("intact", "shuffle1", "lesion:PDM-DN"):
            for seed in (0, 1):
                path = d.trial_folder(protocol, arm, seed)
                assert path not in seen
                assert path.relative_to(tmp_path).parts == (
                    "mujoco_v1", "track_d", protocol, arm.replace(":", "_"), f"seed{seed}")
                seen.add(path)


def test_verify_stopped_trial_and_reject_corrupt_count(tmp_path):
    path = tmp_path / "seed0.npz"
    events = {"spikes_" + s: np.array([], dtype=int) for s in d.crawl.SEGS}
    np.savez(path, **events, casts=np.array([], dtype=int), center_um=np.zeros((12000, 2)),
             nodes_um=np.zeros((12000, 13, 2)), heading_deg=np.zeros(12000), lengths_um=np.ones((12000, 12)))
    row = dict(seed=0, sign_seed=0, all_cycles=None, cast_spikes=0,
               rejection_reasons={"missing": 0, "multiple": 0, "order": 0},
               a27h_spikes=dict.fromkeys(d.crawl.SEGS, 0),
               full_motion=dict(coverage=0., signed_speed_um_s=0.))
    assert d.check_trace(row, path) == 0.
    with pytest.raises(ValueError):
        d.check_trace(dict(row, cast_spikes=1), path)


def test_single_seed_diagnostic_uses_saved_reference_without_gate(monkeypatch):
    def sample(speed, n):
        return dict(seed=0, sign_seed=0, all_cycles=None, cast_spikes=n,
                    full_motion={"signed_speed_um_s": speed, "coverage": 0.})
    ref = dict(runs=[sample(4., 2)])
    monkeypatch.setattr(d, "read_reports", lambda a, c, seeds: [sample(1., 10)])
    monkeypatch.setattr(d, "check_trace", lambda row, path=None: 0.)
    report = d.single_crawl(ref, "shuffle1", 0)
    assert report["delta"]["cast_spikes"] == 8
    assert report["delta"]["signed_speed_um_s"] == -3
    assert report["delta"]["stride_um"] is None
    assert "passed" not in report


def test_sugar_windows_reserve_same_draws_without_extra_reward():
    first,second=[d.paired_sugar_windows([7,3,6,9],flag) for flag in (False,True)]
    for i,window in enumerate(((0.,2000.),(7000.,9000.))):
        a,b=first[i],second[i]
        assert a[1]==b[1]==window
        assert list(a[0])==list(b[0])==[3,6,7,9]
        assert set(a[0].values())=={150.*(1-i)}
        assert set(b[0].values())=={150.*i}


def test_omission_keeps_all_sugar_draw_slots():
    omitted=d.paired_sugar_windows([7,9,4,1],True,omit=True)
    assert omitted==d.paired_sugar_windows([7,9,4,1],False,omit=True)
    for rates,window in omitted:
        assert list(rates)==[1,4,7,9]
        assert set(rates.values())=={0.}
