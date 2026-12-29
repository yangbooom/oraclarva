from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "tools"
SRC = ROOT / "src"
for p in (TOOLS, SRC):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import m4_sensorimotor_screen as m4  # noqa: E402
from oraclarva import research_baseline  # noqa: E402


def test_dry_run_plan_executes_zero_simulations_and_imports_no_mujoco(capsys):
    was_loaded = "mujoco" in sys.modules
    rc = m4.main(["--dry-run"])
    assert rc == 0
    if not was_loaded:
        assert "mujoco" not in sys.modules

    payload = json.loads(capsys.readouterr().out)
    assert payload["mode"] == "dry_run_offline_plan"
    assert payload["simulations_executed"] == 0
    assert payload["unseen_seeds_locked"] is True
    assert payload["seeds"] == [0, 1, 2, 3, 4, 5]
    assert payload["baseline_cpp_parity_ready"] is True

    hypotheses = {c["hypothesis"] for c in payload["candidates"]}
    assert hypotheses == {"H-M4-1", "H-M4-2", "H-M4-3", "H-M4-4", "H-M4-5"}
    for cand in payload["candidates"]:
        assert cand["baseline_diff_keys"]
        assert cand["job_count"] >= 1


def test_research_baseline_compare_and_schema_validation():
    ref = research_baseline.baseline()
    m4.validate_candidate_params(ref["parameters"])
    assert m4.check_exporter_compatibility(ref["parameters"]) == []

    plan = m4.build_plan()
    by_id = {c["candidate_id"]: c for c in plan["candidates"]}
    assert by_id["h_m4_1_relax3"]["jobs"][0]["non_cli_keys"] == ["cast_overrides.contralateral_relaxation_s_1"]
    assert by_id["h_m4_4_steer_tonic09"]["jobs"][0]["non_cli_keys"] == []
    assert "--cast-tonic-fraction" in by_id["h_m4_4_steer_tonic09"]["jobs"][0]["command"]
    for cand in plan["candidates"]:
        expected_diffs = research_baseline.compare(cand["merged_parameters"])
        assert cand["baseline_diff_keys"] == expected_diffs
        assert set(cand["baseline_diff_values"]) == set(expected_diffs)
        for job in cand["jobs"]:
            assert job["env"]["PYTHONHASHSEED"] == "0"
            assert job["env"]["OPENBLAS_NUM_THREADS"] == "1"


def test_causal_contract_and_parameter_validation_rejects_violations():
    base = research_baseline.baseline()["parameters"]

    # Prohibited behavioral shortcut key
    bad = m4._deep_merge(base, {"action_command": True})
    with pytest.raises(ValueError, match="prohibited"):
        m4.validate_candidate_params(bad)

    # Prohibited rule-like turn_hold register
    bad_hold = m4._deep_merge(base, {"turn_hold_model": "register"})
    with pytest.raises(ValueError, match="lif"):
        m4.validate_candidate_params(bad_hold)

    # Unilateral shortening sensor disables bend/crawl separation
    bad_short = m4._deep_merge(base, {"axial_params": {"shortening_sensor_bilateral_min": 0.0}})
    with pytest.raises(ValueError, match="shortening_sensor_bilateral_min"):
        m4.validate_candidate_params(bad_short)

    # Invalid turn_hold_shift / fraction / swing_lateral_traction_fraction
    with pytest.raises(ValueError, match="turn_hold_shift"):
        m4.validate_candidate_params(m4._deep_merge(base, {"turn_hold_shift": 0}))
    with pytest.raises(ValueError, match="turn_hold_fraction"):
        m4.validate_candidate_params(m4._deep_merge(base, {"turn_hold_fraction": 1.5}))
    with pytest.raises(ValueError, match="swing_lateral_traction_fraction"):
        m4.validate_candidate_params(
            m4._deep_merge(base, {"mujoco_params": {"swing_lateral_traction_fraction": -0.1}})
        )


def test_unseen_seed_lock_governance(tmp_path: Path):
    assert m4.validate_seeds([0, 1, 2, 3, 4, 5]) == (0, 1, 2, 3, 4, 5)

    for bad_seeds in ([6], [0, 6], [100], [-1], [True]):
        with pytest.raises(ValueError):
            m4.validate_seeds(bad_seeds)

    with pytest.raises(ValueError, match="unseen seeds"):
        m4.build_plan(seeds=[0, 1, 6])

    prereg = tmp_path / "prereg.md"
    prereg.write_text("Pre-registered unseen seeds: 6..9\n", encoding="utf-8")

    # Below 0.80 pilot gate stays locked
    with pytest.raises(ValueError, match="0.80"):
        m4.validate_seeds(
            [6, 7],
            allow_unseen_seeds=True,
            pilot_pass_probability=0.79,
            prereg_doc_path=prereg,
        )

    # Missing prereg doc stays locked
    with pytest.raises(ValueError, match="pre-registration"):
        m4.validate_seeds(
            [6, 7],
            allow_unseen_seeds=True,
            pilot_pass_probability=0.85,
            prereg_doc_path=tmp_path / "missing.md",
        )

    assert m4.validate_seeds(
        [6, 7],
        allow_unseen_seeds=True,
        pilot_pass_probability=0.80,
        prereg_doc_path=prereg,
    ) == (6, 7)


def test_safe_output_layout_protects_step98_and_m1_m2_artifacts(tmp_path: Path):
    with pytest.raises(ValueError, match="below"):
        m4.validate_output_dir(tmp_path / "outside_local")

    protected_paths = (
        ROOT / "data/local/l1em_public_connectome/runs/control/mujoco_v1/crawl_v98",
        ROOT / "data/local/l1em_public_connectome/runs/control/mujoco_v1/matched_retention98/valence10/keystone_gradient",
        ROOT / "data/local/research98",
        ROOT / "data/local/research98/seed1_diag",
        ROOT / "data/local/research98/turn_touch_diag",
    )
    for path in protected_paths:
        with pytest.raises(ValueError, match="protected"):
            m4.validate_output_dir(path)

    safe = ROOT / "data/local/m4_candidate_screen_v1"
    assert m4.validate_output_dir(safe) == safe.resolve()


def test_exporter_compatibility_checks_match_native_constraints():
    plan = m4.build_plan()
    by_id = {c["candidate_id"]: c for c in plan["candidates"]}

    # Parity-clean candidates in current C++
    for cid in ("h_m4_1_relax3", "h_m4_4_steer_tonic09", "h_m4_5_pair1_tau28"):
        assert by_id[cid]["cpp_parity_ready"] is True
        assert by_id[cid]["python_ready"] is True

    # H-M4-1 A1-only relaxation scope requires Python + C++ cast/muscle sync
    a1_issues = by_id["h_m4_1_a1_relax_scope"]["exporter_issues"]
    assert by_id["h_m4_1_a1_relax_scope"]["cpp_parity_ready"] is False
    assert any(i["parameter"] == "structural.contralateral_relaxation_segments" for i in a1_issues)

    # H-M4-2 SEZ-DN1 A6-only is a Python config warning; C++ axial graph handles it automatically
    m4_2 = by_id["h_m4_2_sez_a6_adapt28"]
    assert m4_2["python_ready"] is False
    assert m4_2["cpp_parity_ready"] is True
    assert any(
        i["severity"] == "warning" and i["parameter"] == "structural.sez_dn1_target_segments"
        for i in m4_2["exporter_issues"]
    )

    # H-M4-3 hits turn_hold_shift != 1 AND swing_lateral_traction_fraction != None
    m4_3_blockers = {
        i["parameter"]: set(i["sync_targets"])
        for i in by_id["h_m4_3_hold_shift2_lat03"]["exporter_issues"]
        if i["severity"] == "blocker"
    }
    assert by_id["h_m4_3_hold_shift2_lat03"]["cpp_parity_ready"] is False
    assert "turn_hold_shift" in m4_3_blockers
    assert "native/mobile_cast.cpp" in m4_3_blockers["turn_hold_shift"]
    assert "mujoco_params.swing_lateral_traction_fraction" in m4_3_blockers
    assert "native/mobile_mujoco.cpp" in m4_3_blockers["mujoco_params.swing_lateral_traction_fraction"]

    # Additional exporter traps: invalid cast tonic params, gvli_current_a, log_c0 (while valid OLCAST02 tonic_tau_s is parity-clean)
    base = research_baseline.baseline()["parameters"]
    cast_tonic_ok = m4._deep_merge(
        base,
        {"cast_overrides": {"cast_generator": {"tonic_tau_s": 2.0, "tonic_fraction": 0.75, "tonic_init_gate": 1.0}}},
    )
    assert m4.check_exporter_compatibility(cast_tonic_ok) == []

    cast_tonic_bad = m4._deep_merge(base, {"cast_overrides": {"cast_generator": {"tonic_tau_s": -1.0}}})
    assert any(i.parameter == "cast_overrides.cast_generator.tonic_tau_s" for i in m4.check_exporter_compatibility(cast_tonic_bad))

    cast_frac_bad = m4._deep_merge(
        base, {"cast_overrides": {"cast_generator": {"tonic_tau_s": 2.0, "tonic_fraction": -0.1}}}
    )
    assert any(i.parameter == "cast_overrides.cast_generator.tonic_fraction" for i in m4.check_exporter_compatibility(cast_frac_bad))

    gvli = m4._deep_merge(base, {"gvli_current_a": 1e-9})
    assert any(i.parameter == "gvli_current_a" for i in m4.check_exporter_compatibility(gvli))

    weber = m4._deep_merge(base, {"transducer_kw": {"log_c0": 0.1}})
    assert any(i.parameter == "transducer_kw.log_c0" for i in m4.check_exporter_compatibility(weber))


def test_write_plan_serializes_valid_json_without_simulations(tmp_path: Path):
    plan = m4.build_plan(hypotheses=["H-M4-1", "H-M4-4"])
    plan["output_dir"] = str(tmp_path / "m4_plan_out")
    for cand in plan["candidates"]:
        cand["parameters_path"] = str(tmp_path / "m4_plan_out" / cand["candidate_id"] / "parameters.json")
    plan_path = m4.write_plan(plan, write_candidate_configs=True)
    assert plan_path.exists()
    loaded = json.loads(plan_path.read_text(encoding="utf-8"))
    assert loaded["simulations_executed"] == 0
    assert len(loaded["candidates"]) == 3
    assert {c["hypothesis"] for c in loaded["candidates"]} == {"H-M4-1", "H-M4-4"}
    for cand in loaded["candidates"]:
        p = Path(cand["parameters_path"])
        assert p.exists()
        cfg = json.loads(p.read_text(encoding="utf-8"))
        assert research_baseline.compare(cfg["parameters"]) == cand["baseline_diff_keys"]


def test_m4_candidate_eval_dry_run_stage_and_worker_guards(tmp_path: Path, monkeypatch, capsys):
    import m4_candidate_eval as m4_eval  # noqa: E402

    monkeypatch.setenv("PYTHONHASHSEED", "0")
    was_loaded = "mujoco" in sys.modules
    rc = m4_eval.main([
        "--candidate-id", "dry_td_test",
        "--stage", "track-d", "preference",
        "--workers", "6",
        "--dry-run",
        "--out-root", str(tmp_path),
    ])
    assert rc == 0
    if not was_loaded:
        assert "mujoco" not in sys.modules

    out = json.loads(capsys.readouterr().out)
    assert out["status"] == "dry_run_ok"
    assert out["job_counts"] == {"preference": 240, "track-d": 108}
    assert out["total_jobs"] == 348
    manifest = json.loads((tmp_path / "dry_td_test/manifest.json").read_text(encoding="utf-8"))
    assert manifest["workers"] == 6
    assert manifest["stages"] == ["track-d", "preference"]

    with pytest.raises(ValueError, match="MAX_WORKERS|6"):
        m4_eval.validate_workers(7)
    with pytest.raises(PermissionError, match="Unseen seeds"):
        m4_eval.validate_seeds(
            [6, 7],
            allow_unseen_preregistered=False,
            prereg_doc=None,
            candidate_id="dry_td_test",
        )


def test_run_track_d_stage_parallel_pool_order_and_unseen_6seed(tmp_path: Path, monkeypatch):
    import m4_candidate_eval as m4_eval  # noqa: E402
    import track_d_controls as td  # noqa: E402

    pool_calls: list[dict] = []

    class FakeFuture:
        def __init__(self, val):
            self._val = val

        def result(self):
            return self._val

    class FakePool:
        def __init__(self, max_workers=None, initializer=None, initargs=()):
            pool_calls.append({"max_workers": max_workers, "initializer": initializer, "initargs": initargs})
            self._futs: list[FakeFuture] = []

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def submit(self, fn, arg):
            fut = FakeFuture(fn(arg))
            self._futs.append(fut)
            return fut

    def fake_as_completed(futs):
        return reversed(list(futs))

    def fake_crawl_one(job):
        arm, s = job
        stride = 155.0 if arm == "intact" else 80.0
        return arm, s, {
            "seed": s,
            "sign_seed": s,
            "all_cycles": {
                "cycles": 20,
                "stride_um": stride,
                "period_s": 5.0,
                "contraction_percent": {seg: 45.0 for seg in ("A6", "A5", "A4", "A3", "A2", "A1")},
            },
        }

    def fake_mem_one(job):
        arm, c_name, s, group = job
        vals = {}
        for odor in ("A", "B"):
            for sign in (-1, 1):
                if c_name == "learning_off":
                    vals[group, odor, sign] = float(sign * 100.0)
                elif arm == "intact" and c_name == "paired":
                    match = (group == "A+" and odor == "A") or (group == "B+" and odor == "B")
                    vals[group, odor, sign] = float(sign * (50.0 if match else 10.0))
                else:
                    vals[group, odor, sign] = float(sign * 10.0)
        changed = 0 if c_name == "learning_off" else 15
        return arm, c_name, s, group, changed, vals

    monkeypatch.setattr(m4_eval, "ProcessPoolExecutor", FakePool)
    monkeypatch.setattr(m4_eval, "as_completed", fake_as_completed)
    monkeypatch.setattr(m4_eval, "_track_d_crawl_one", fake_crawl_one)
    monkeypatch.setattr(m4_eval, "_track_d_mem_one", fake_mem_one)

    cfg = m4_eval.resolve_candidate_config({})
    for seeds in ([0, 1, 2, 3, 4, 5], [10, 11, 12, 13, 14, 15]):
        pool_calls.clear()
        out_dir = tmp_path / f"td_{seeds[0]}"
        summary = m4_eval._run_track_d_stage(out_dir, cfg, seeds, workers=4)
        assert len(pool_calls) == 1
        assert pool_calls[0]["max_workers"] == 4
        assert pool_calls[0]["initializer"] is m4_eval._track_d_setup
        assert summary["crawl_specific"] is True
        assert summary["memory_specific"] is True

        saved = json.loads((out_dir / "track_d.json").read_text(encoding="utf-8"))
        assert [r["seed"] for r in saved["crawl"]["intact"]] == seeds
        expected_mem_order = [(c, s) for c in td.MEMORY_CONDITIONS for s in seeds]
        assert [(r["condition"], r["seed"]) for r in saved["memory"]["intact"]] == expected_mem_order
        assert (out_dir / "track_d.json.partial.jsonl").is_file()
        assert len((out_dir / "track_d.json.partial.jsonl").read_text().splitlines()) == 180

    with pytest.raises(ValueError, match=r"\[1, 6\]"):
        m4_eval._run_track_d_stage(tmp_path / "bad_w", cfg, [0, 1, 2, 3, 4, 5], workers=7)


def test_preference_stage_caches_training_across_four_probes(tmp_path: Path, monkeypatch):
    import types
    import m4_candidate_eval as m4_eval  # noqa: E402
    from oraclarva import brain_sim, steering  # noqa: E402

    sim_calls: list[tuple[int, int]] = []

    class FakeSparse:
        def __init__(self, marker):
            self.marker = marker
            self.nnz = marker

        def __ne__(self, other):
            class _Diff:
                def __init__(self, nnz):
                    self.nnz = nnz
            return _Diff(0 if self.marker == other.marker else 7)

    class FakeNet:
        def __init__(self, marker):
            self.weights = FakeSparse(marker)
            self.contacts = FakeContacts()

    class FakeMat:
        def toarray(self):
            return np.ones((2, 2))

    class FakeContacts:
        def __getitem__(self, item):
            return FakeSubContacts()

    class FakeSubContacts:
        def __getitem__(self, item):
            return FakeMat()

    class FakeCtx:
        background_hz = 100.0
        background_mv = 6.0

        def network(self, s):
            return FakeNet(s)

    class FakePlasticity:
        def __init__(self, kc, mbon, dan, modulation, eta, da_threshold, learn=True):
            self.learn = learn
            self._s = 0

        def attach(self, net):
            self._s = net.weights.marker
            return net

        def bake(self, stripped):
            return FakeNet(self._s + (100 if self.learn else 0) + getattr(self, "_trained_tag", 0))

    def fake_simulate(net, dur, stim, win, *, seed, plasticity, extra_inputs, background_hz, background_weight_mv):
        sim_calls.append((seed, len(extra_inputs)))
        if plasticity.learn:
            reinf_win = extra_inputs[0][1]
            plasticity._trained_tag = 1 if reinf_win == (0.0, 2000.0) else 2

    class FakeStepper:
        def __init__(self, trained, seed, background_hz, background_weight_mv):
            self.trained = trained
            self.seed = seed

    class FakeLoop:
        def __init__(self, ctx, s, steer, orn_max_hz, bridges, transducer_hz, transducer_kw):
            self.brain = None
            self.left_orn = None
            self.right_orn = None
            self.totals = {"gate": s, "left": 1, "right": 2}

        def descending(self):
            pass

        def steering(self):
            pass

    class FakeResult:
        def __init__(self, y):
            self.displacement_y_um = y

    class FakeLarva:
        def __init__(self, seed):
            self.seed = seed

        def run(self, field, posterior_touch, duration_s, record_trajectory_interval_s, descending_spike_source, steering_spike_source):
            y = float(steering_spike_source.__self__.brain.trained.weights.marker)
            odor_tag = 10.0 if int(steering_spike_source.__self__.left_orn[0]) == 1 else 20.0
            grad_sign = 1.0 if field.gradient_y_per_m > 0 else -1.0
            return FakeResult(grad_sign * (y + odor_tag))

    fake_cond = types.SimpleNamespace(
        _S={
            "kc": np.array([0, 1]),
            "mbon": np.array([0, 1]),
            "dan": np.array([0, 1]),
            "punish": [2],
            "sugar": [3],
            "odor_a": [4],
            "odor_b": [5],
        }
    )
    fake_nav = types.SimpleNamespace(
        make_larva=lambda p: (FakeLarva(p["seed"]), ()),
        BrainLoop=FakeLoop,
    )

    cfg = m4_eval.resolve_candidate_config({})
    m4_eval._PREF_TRAIN_CACHE.clear()
    m4_eval._PREF_STATE.clear()
    m4_eval._PREF_STATE.update(
        ctx=FakeCtx(),
        cond=fake_cond,
        nav=fake_nav,
        steer={},
        receptors={"A": (np.array([1]), np.array([2])), "B": (np.array([3]), np.array([4]))},
        cfg=cfg,
    )

    monkeypatch.setattr(brain_sim, "Plasticity", FakePlasticity)
    monkeypatch.setattr(brain_sim, "simulate", fake_simulate)
    monkeypatch.setattr(brain_sim, "BrainStepper", FakeStepper)
    monkeypatch.setattr(steering, "PlanarLinearField", lambda baseline, gradient_y_per_m: types.SimpleNamespace(gradient_y_per_m=gradient_y_per_m))

    class FakePool:
        def __init__(self, max_workers=None, initializer=None, initargs=()):
            self.max_workers = max_workers

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def map(self, fn, items):
            return [fn(x) for x in items]

    monkeypatch.setattr(m4_eval, "ProcessPoolExecutor", FakePool)

    seeds = [0, 1, 2, 3, 4, 5]
    jobs = m4_eval.build_stage_jobs(["preference"], seeds, cfg)["preference"]
    assert len(jobs) == 240

    out_dir = tmp_path / "pref_cached"
    m4_eval._run_preference_stage(out_dir, jobs, cfg, seeds, workers=4)
    # 60 unique (training, seed, order, group) tuples * 3 conditioning cycles = 180 simulate() calls (vs 720 uncached = 4x)
    assert len(sim_calls) == 180

    saved = json.loads((out_dir / "preference.json").read_text(encoding="utf-8"))
    assert len(saved["runs"]) == 240
    for job, row in zip(jobs, saved["runs"]):
        for k in ("seed", "training", "order", "group", "probe_odor", "gradient_y_per_m"):
            assert row[k] == job[k]
        assert row == m4_eval._pref_run_one(job)
    assert len(sim_calls) == 180


def test_native_accel_dry_run_and_validation(tmp_path: Path, monkeypatch, capsys):
    import m4_candidate_eval as m4_eval  # noqa: E402

    monkeypatch.setenv("PYTHONHASHSEED", "0")
    rc = m4_eval.main([
        "--candidate-id", "dry_accel_on",
        "--stage", "preference", "retention", "track-d",
        "--native-accel",
        "--dry-run",
        "--out-root", str(tmp_path),
    ])
    assert rc == 0
    out_on = json.loads(capsys.readouterr().out)
    assert out_on["native_accel"] is True
    assert json.loads((tmp_path / "dry_accel_on/manifest.json").read_text())["native_accel"] is True
    assert not (tmp_path / "dry_accel_on/_native_bundle").exists()

    rc_off = m4_eval.main([
        "--candidate-id", "dry_accel_off",
        "--stage", "preference",
        "--no-native-accel",
        "--dry-run",
        "--out-root", str(tmp_path),
    ])
    assert rc_off == 0
    out_off = json.loads(capsys.readouterr().out)
    assert out_off["native_accel"] is False

    bad_no_trans = m4_eval.resolve_candidate_config({"transducer_hz": None})
    with pytest.raises(ValueError, match="OrnTransducer"):
        m4_eval._validate_native_accel(bad_no_trans)

    bad_log = m4_eval.resolve_candidate_config({"transducer_kw": {"log_c0": 0.1}})
    with pytest.raises(ValueError, match="log_c0"):
        m4_eval._validate_native_accel(bad_log)


def test_native_accel_mock_parity_preference_retention_and_track_d(tmp_path: Path, monkeypatch):
    import sys as _sys
    import types
    import m4_candidate_eval as m4_eval  # noqa: E402
    import export_mobile_accel as accel_mod  # noqa: E402
    import fit_l1em_celltype_scales as fit_mod  # noqa: E402
    import run_l1em_conditioning as cond_mod  # noqa: E402
    from oraclarva import brain_body, brain_sim  # noqa: E402

    build_calls: list[int] = []
    export_calls: list[tuple[Path, list[int]]] = []
    probe_calls: list[dict] = []

    def fake_build(build_dir=None):
        build_calls.append(1)
        return tmp_path / "liboraclarva_m4_accel.dylib"

    def fake_export_bundle(bundle_dir, params, seeds=tuple(range(6))):
        export_calls.append((Path(bundle_dir), list(seeds)))
        Path(bundle_dir).mkdir(parents=True, exist_ok=True)
        return Path(bundle_dir)

    def fake_run_planar_probe(
        bundle_dir, seed, trained_net, background_hz, background_mv,
        left_orn, right_orn, steer, groups, params, *, baseline, gx=0.0, gy=0.0, duration_s=20.0, **kw
    ):
        probe_calls.append({
            "bundle_dir": Path(bundle_dir),
            "seed": seed,
            "gy": gy,
            "duration_s": duration_s,
            "left": left_orn.tolist(),
            "right": right_orn.tolist(),
        })
        disp = float(np.sign(gy)) * (100.0 + float(left_orn[0]) + seed)
        return {
            "displacement_y_um": disp,
            "displacement_x_um": 0.0,
            "pdm_dn_spikes": 12 + seed,
            "steering_dn_left": 30,
            "steering_dn_right": 25,
            "cast_steps": 1,
            "mdn_spikes": 4,
            "forward_dn_spikes": 50,
        }

    monkeypatch.setattr(accel_mod, "build_native_accel", fake_build)
    monkeypatch.setattr(accel_mod, "export_static_bundle", fake_export_bundle)
    monkeypatch.setattr(accel_mod, "run_planar_probe", fake_run_planar_probe)

    cfg = m4_eval.resolve_candidate_config({})
    bundle_path = m4_eval._prepare_native_accel(tmp_path / "cand_accel", cfg, [0, 1])
    assert len(build_calls) == 1
    assert export_calls == [(tmp_path / "cand_accel/_native_bundle", [0, 1])]
    cfg["native_accel_bundle"] = str(bundle_path)

    # 1. Preference _pref_probe_one routes to run_planar_probe with identical output schema
    class FakeWeights:
        nnz = 5

    fake_ctx = types.SimpleNamespace(
        background_hz=100.0,
        background_mv=6.0,
        groups={"MDN": np.array([1]), "dVNC_to_A8_A9": np.array([2]), "PDM-DN": np.array([3])},
    )
    m4_eval._PREF_STATE.clear()
    m4_eval._PREF_STATE.update(
        ctx=fake_ctx,
        cond=None,
        nav=None,
        steer={"left": np.array([4]), "right": np.array([5])},
        receptors={"A": (np.array([10]), np.array([11])), "B": (np.array([20]), np.array([21]))},
        cfg=cfg,
    )
    pref_job = {
        "seed": 1,
        "training": "paired",
        "order": "AB",
        "group": "A+",
        "probe_odor": "A",
        "gradient_y_per_m": 5000.0,
        "duration_s": 20.0,
    }
    pref_res = m4_eval._pref_probe_one(types.SimpleNamespace(weights=FakeWeights()), 42, pref_job)
    assert pref_res["displacement_y_um"] == 111.0
    assert pref_res["changed_weights"] == 42
    assert pref_res["pdm_dn_spikes"] == 13
    assert pref_res["steering_dn_left"] == 30
    assert pref_res["steering_dn_right"] == 25

    # 2. Track-D _track_d_mem_one routes all 4 probes to run_planar_probe
    class FakeArmCtx:
        background_hz = 100.0
        background_mv = 6.0
        groups = fake_ctx.groups

        def network(self, s):
            return types.SimpleNamespace(weights=FakeWeights())

    fake_td = types.SimpleNamespace(train_memory=lambda net, arm_ctx, state, s, group, c_name: (net, 7))
    m4_eval._TD_STATE.clear()
    m4_eval._TD_STATE.update(
        cfg=cfg,
        p=cfg["parameters"],
        arm_ctxs={"intact": FakeArmCtx()},
        arm_steers={"intact": {"left": np.array([4]), "right": np.array([5])}},
        state={},
        odor_sides={"A": [np.array([10]), np.array([11])], "B": [np.array([20]), np.array([21])]},
        nav=None,
        td=fake_td,
    )
    arm, cond_name, seed, grp, chg, vals = m4_eval._track_d_mem_one(("intact", "paired", 1, "A+"))
    assert (arm, cond_name, seed, grp, chg) == ("intact", "paired", 1, "A+", 7)
    assert vals == {
        ("A+", "A", -1): -111.0,
        ("A+", "A", 1): 111.0,
        ("A+", "B", -1): -121.0,
        ("A+", "B", 1): 121.0,
    }

    # 3. Retention _ret_run_seed routes all 48 probe_km calls (2*2*3*2*2) to run_planar_probe
    class FakePlasticity:
        def __init__(self, kc, mbon, dan, modulation, eta, da_threshold, learn=True):
            self.km = np.ones((1, 1))

        def attach(self, net):
            return net

        def bake(self, stripped):
            return stripped

    class FakeArchive:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def extractfile(self, name):
            import io
            return io.BytesIO(b"{}")

    fake_base = types.SimpleNamespace(ids=lambda members: np.array([10, 20] if members == "mw left" else [11, 21]))
    fake_ret_ctx = types.SimpleNamespace(
        background_hz=100.0,
        background_mv=6.0,
        groups=fake_ctx.groups,
        state={"base": fake_base},
        network=lambda s: types.SimpleNamespace(
            contacts=np.ones((25, 25)),
            weights=FakeWeights(),
        ),
    )
    # Provide sliceable contacts matrix
    class _Contacts:
        def __getitem__(self, item):
            return self

        def toarray(self):
            return np.ones((1, 1))

    fake_ret_ctx.network = lambda s: types.SimpleNamespace(contacts=_Contacts(), weights=FakeWeights())

    monkeypatch.setattr(brain_body.BrainContext, "load", staticmethod(lambda *a, **k: fake_ret_ctx))
    monkeypatch.setattr(cond_mod, "_setup", lambda *a, **k: None)
    monkeypatch.setattr(
        cond_mod,
        "_S",
        {
            "kc": np.array([0]),
            "mbon": np.array([1]),
            "dan": np.array([2]),
            "sugar": [3],
            "odor_a": [10, 11],
            "odor_b": [20, 21],
        },
    )
    monkeypatch.setattr(m4_eval.tarfile, "open", lambda *a, **k: FakeArchive())
    monkeypatch.setattr(fit_mod, "_members", lambda raw, label: label)
    monkeypatch.setattr(brain_sim, "Plasticity", FakePlasticity)
    monkeypatch.setattr(brain_sim, "simulate", lambda *a, **k: None)
    import run_brain_odor_navigation as nav_mod  # noqa: E402
    monkeypatch.setattr(nav_mod, "steering_groups", lambda ctx: {"left": np.array([4]), "right": np.array([5])})

    before = len(probe_calls)
    ret_out = m4_eval._ret_run_seed((0, cfg))
    assert len(probe_calls) - before == 96  # 2 orders * 2 groups * 3 arms * 2 term * 2 odors * 2 gradients
    assert ret_out["term_panel"].shape == (2, 2, 2, 2, 2, 2)
    assert ret_out["rest_panel"].shape == (2, 2, 2, 2, 2)
    # Verify exact expected probe values propagated into term_panel (odor A=110, B=120; -5000 neg, +5000 pos)
    assert ret_out["term_panel"][0, 0, 0, 0, 0, 0] == -110.0
    assert ret_out["term_panel"][0, 0, 0, 0, 1, 0] == 110.0
    assert ret_out["term_panel"][0, 0, 0, 0, 1, 1] == 120.0

    # 4. With retention_include_stages=True, _ret_run_seed probes initial (16) + unrewarded (32) + terminal (96) = 144
    stage_cfg = {**cfg, "retention_include_stages": True}
    before_stages = len(probe_calls)
    ret_stages_out = m4_eval._ret_run_seed((0, stage_cfg))
    assert len(probe_calls) - before_stages == 144
    assert ret_stages_out["init_panel"].shape == (2, 2, 2, 2)
    assert ret_stages_out["ext_panel"].shape == (2, 2, 2, 2, 2)


@pytest.mark.parametrize(
    "patch,match",
    [
        ({"cast_steering_input_current_a": 1e-10}, "Unknown top-level parameter key"),
        ({"parameters": {"cast_steering_input_current_a": 1e-10}}, "Unknown top-level parameter key"),
        ({"parameters": {"steering_current_a": 1e-10}, "bogus_meta": 1}, "Unknown top-level config key"),
        ({"transducer_kw": {"bad_kw": 1.0}}, "Unknown transducer_kw key"),
        ({"cast_overrides": {"bad_override": 1.0}}, "Unknown cast_overrides key"),
        ({"cast_overrides": {"cast_generator": {"bad_gen_key": 1.0}}}, "Unknown cast_overrides.cast_generator key"),
        ({"turn_hold_model": "register"}, "lif"),
        ({"axial_params": {"shortening_sensor_bilateral_min": 0.0}}, "shortening_sensor_bilateral_min"),
        ({"action_command": True}, "Unknown top-level parameter key|prohibited"),
        ({"turn_hold_shift": 2}, "cpp_parity_ready"),
        ({"mujoco_params": {"swing_lateral_traction_fraction": 0.3}}, "cpp_parity_ready"),
        ({"cast_overrides": {"cast_generator": {"tonic_tau_s": -1.0}}}, "cpp_parity_ready"),
        ({"cast_overrides": {"cast_generator": {"tonic_tau_s": 2.0, "tonic_fraction": -0.1}}}, "cpp_parity_ready"),
        ({"transducer_kw": {"log_c0": 0.1}}, "cpp_parity_ready"),
        ({"gvli_current_a": 1e-9}, "cpp_parity_ready"),
    ],
)
def test_m4_candidate_eval_resolve_candidate_config_rejects_invalid_and_non_parity(patch, match):
    import m4_candidate_eval as m4_eval  # noqa: E402

    with pytest.raises(ValueError, match=match):
        m4_eval.resolve_candidate_config(patch, strict=True)


def test_m4_candidate_eval_dry_run_all_stages_contract(tmp_path: Path, monkeypatch, capsys):
    import m4_candidate_eval as m4_eval  # noqa: E402

    monkeypatch.setenv("PYTHONHASHSEED", "0")
    patch_path = tmp_path / "valid_patch.json"
    patch_path.write_text(
        json.dumps(
            {
                "description": "parity-clean test patch",
                "parameters": {
                    "steering_current_a": 2e-10,
                    "turn_hold_fraction": 0.5,
                    "cast_overrides": {"cast_generator": {"steering_input_current_a": 1e-11}},
                },
                "learning": {"eta": 0.005, "da_threshold": 6.3},
            }
        ),
        encoding="utf-8",
    )

    was_loaded = "mujoco" in sys.modules
    rc = m4_eval.main(
        [
            "--candidate-id", "dry_all_contract",
            "--config", str(patch_path),
            "--stage", "all",
            "--native-accel",
            "--dry-run",
            "--out-root", str(tmp_path),
        ]
    )
    assert rc == 0
    if not was_loaded:
        assert "mujoco" not in sys.modules

    out = json.loads(capsys.readouterr().out)
    assert out["status"] == "dry_run_ok"
    assert out["native_accel"] is True
    assert out["fit_verified_step98"] is True
    assert out["cpp_parity_ready"] is True
    assert set(out["job_counts"]) == set(m4_eval.STAGES)
    assert out["total_jobs"] == sum(out["job_counts"].values())
    assert set(out["research_baseline_compare"]) == {
        "cast_overrides.cast_generator.steering_input_current_a",
        "steering_current_a",
        "turn_hold_fraction",
    }

    manifest = json.loads((tmp_path / "dry_all_contract/manifest.json").read_text(encoding="utf-8"))
    assert manifest["dry_run"] is True
    assert manifest["cpp_parity_ready"] is True
    assert manifest["stages"] == list(m4_eval.STAGES)
    assert manifest["stage_seeds"] == {st: [0, 1, 2, 3, 4, 5] for st in m4_eval.STAGES}
    assert manifest["learning"]["eta"] == 0.005
    assert manifest["learning"]["da_threshold"] == 6.3
    assert not (tmp_path / "dry_all_contract/_native_bundle").exists()

    # main() rejects non-cpp_parity_ready patch in --dry-run unless --allow-non-cpp-parity is passed
    bad_patch = tmp_path / "non_parity_patch.json"
    bad_patch.write_text(json.dumps({"turn_hold_shift": 2}), encoding="utf-8")
    with pytest.raises(ValueError, match="cpp_parity_ready"):
        m4_eval.main(
            [
                "--candidate-id", "dry_bad_parity",
                "--config", str(bad_patch),
                "--stage", "crawl",
                "--dry-run",
                "--out-root", str(tmp_path),
            ]
        )

    # Valid OLCAST02 patch (tonic_tau_s > 0, tonic_fraction >= 0, tonic_init_gate >= 0) is cpp_parity_ready
    olcast02_cfg = m4_eval.resolve_candidate_config(
        {"cast_overrides": {"cast_generator": {"tonic_tau_s": 2.0, "tonic_fraction": 0.75, "tonic_init_gate": 1.0}}},
        strict=True,
    )
    assert olcast02_cfg["cpp_parity_ready"] is True


def _synthetic_retention_seed_out(seed: int, *, init_delta: float, ext_delta: float, reacq_delta: float, omit_delta: float) -> dict:
    def _fill_grad_odor(delta: float) -> np.ndarray:
        # (order 2, group 2 [A+, B+], grad 2 [-5000, +5000], odor 2 [A, B])
        arr = np.zeros((2, 2, 2, 2))
        for i in range(2):
            for b in range(2):
                for j, gy in enumerate((-1.0, 1.0)):
                    for a in range(2):
                        sign = (1.0 if b == a else -1.0) * gy
                        arr[i, b, j, a] = 0.25 * delta * sign
        return arr

    init_panel = _fill_grad_odor(init_delta)
    ext_block = _fill_grad_odor(ext_delta)
    ext_panel = np.stack([ext_block, ext_block], axis=1)  # (order, omission_arm, group, grad, odor)

    rest_panel = np.empty((2, 2, 2, 2, 2))
    term_panel = np.empty((2, 2, 2, 2, 2, 2))
    reacq_block = _fill_grad_odor(reacq_delta)
    omit_block = _fill_grad_odor(omit_delta)
    for m, blk in enumerate((reacq_block, omit_block)):
        rest_panel[:, :, m, :, :] = blk
        term_panel[:, 0, :, m, :, :] = blk
        term_panel[:, 1, :, m, :, :] = blk
    return {
        "seed": seed,
        "init_panel": init_panel,
        "ext_panel": ext_panel,
        "rest_panel": rest_panel,
        "term_panel": term_panel,
    }


def test_run_retention_stage_emits_memory_stages_and_audits_with_m5(tmp_path: Path, monkeypatch):
    import m4_candidate_eval as m4_eval  # noqa: E402
    import m5_gate_audit as m5  # noqa: E402

    class FakePool:
        def __init__(self, max_workers=None):
            self.max_workers = max_workers

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def map(self, fn, items):
            return [fn(x) for x in items]

    def make_fake_ret(mode: str):
        def _fake(args_tuple):
            s, cfg = args_tuple
            assert cfg["retention_include_stages"] is True
            if mode == "valid":
                return _synthetic_retention_seed_out(s, init_delta=40.0, ext_delta=10.0, reacq_delta=50.0, omit_delta=5.0)
            if mode == "weak_ext":
                return _synthetic_retention_seed_out(s, init_delta=40.0, ext_delta=60.0, reacq_delta=70.0, omit_delta=5.0)
            if mode == "weak_reacq":
                return _synthetic_retention_seed_out(s, init_delta=40.0, ext_delta=10.0, reacq_delta=-5.0, omit_delta=-20.0)
            raise AssertionError(mode)
        return _fake

    monkeypatch.setattr(m4_eval, "ProcessPoolExecutor", FakePool)
    cfg = m4_eval.resolve_candidate_config({})

    # 1. Valid synthetic data (including unseen 6-seed list) emits complete memory_stages.json and passes m5 audit
    monkeypatch.setattr(m4_eval, "_ret_run_seed", make_fake_ret("valid"))
    out_ok = tmp_path / "ret_valid"
    summary_ok = m4_eval._run_retention_stage(out_ok, cfg, [6, 7, 8, 9, 10, 11], workers=2)
    assert summary_ok["supported"] is True
    assert summary_ok["stages_supported"] is True

    mem_stages = json.loads((out_ok / "memory_stages.json").read_text(encoding="utf-8"))
    expected_stage_keys = {"initial", "unrewarded", "rest_retrained", "retrained", "no_sugar", "shrink", "gain"}
    assert set(mem_stages["stages"]["seed"]) == expected_stage_keys
    assert set(mem_stages["stages"]["mean"]) == expected_stage_keys
    assert mem_stages["stages"]["extinction"] == [6, 6]
    assert mem_stages["stages"]["reacquisition"] == [6, 6]
    assert mem_stages["stages"]["supported"] == [True, True]

    audit_ok = m5.audit_track_b_memory(mem_stages)
    assert audit_ok["passed"] is True
    assert audit_ok["terminal_passed"] is True
    assert audit_ok["stages"]["passed"] is True

    # 2. Invalid synthetic data (extinction fails or reacquisition fails) fails m5 audit
    for bad_mode in ("weak_ext", "weak_reacq"):
        monkeypatch.setattr(m4_eval, "_ret_run_seed", make_fake_ret(bad_mode))
        out_bad = tmp_path / f"ret_{bad_mode}"
        summary_bad = m4_eval._run_retention_stage(out_bad, cfg, [0, 1, 2, 3, 4, 5], workers=2)
        assert summary_bad["stages_supported"] is False
        mem_bad = json.loads((out_bad / "memory_stages.json").read_text(encoding="utf-8"))
        assert m5.audit_track_b_memory(mem_bad)["passed"] is False

    # 3. Incomplete stages block fails m5 audit
    incomplete = copy.deepcopy(mem_stages)
    incomplete["stages"]["supported"] = [True, False]
    assert m5.audit_track_b_memory(incomplete)["passed"] is False
    incomplete_no_stages = {"center": mem_stages["center"]}
    assert m5.audit_track_b_memory(incomplete_no_stages)["passed"] is False
