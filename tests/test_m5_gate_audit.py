import json
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import m5_gate_audit as m5  # noqa: E402


def _make_crawl_run(seed: int, *, stride: float = 155.0, period: float = 5.0, contraction: float = 45.0, cycles: int = 20):
    if cycles == 0:
        return {"seed": seed, "sign_seed": seed, "all_cycles": None}
    return {
        "seed": seed,
        "sign_seed": seed,
        "all_cycles": {
            "cycles": cycles,
            "stride_um": stride,
            "period_s": period,
            "contraction_percent": {seg: contraction for seg in m5.SEGS},
        },
    }


def _make_crawl_panel(seeds=range(6), *, overrides: dict[int, dict] | None = None, params: dict | None = None):
    overrides = overrides or {}
    runs = [_make_crawl_run(s, **overrides.get(s, {})) for s in seeds]
    base_params = m5._load_research_baseline().baseline()["parameters"]
    return {"parameters": params if params is not None else dict(base_params, duration_s=120.0), "runs": runs}


def _make_touch_runs(seeds, *, ht_backup=6, ht_resume=6, spon_backup=0, mdn_backup=0):
    rows = []
    for idx, s in enumerate(seeds):
        b_ht = idx < ht_backup
        r_ht = idx < ht_resume and b_ht
        rows.append({"seed": s, "condition": "head_touch", "backup": b_ht, "forward_resumes": r_ht})
        rows.append({"seed": s, "condition": "spontaneous", "backup": idx < spon_backup, "forward_resumes": False})
        rows.append({"seed": s, "condition": "head_touch_mdn_lesion", "backup": idx < mdn_backup, "forward_resumes": False})
    return rows


def _make_chemo_payload(*, ni: float = 0.25, p1_wins: int = 6, l1_wins: int = 10, extra_ni: float = -0.5):
    runs = []
    gate_off = []
    angled_idx = 0
    pair_idx = 0
    for s in range(4):
        for b in (0.0, 90.0, 180.0, 270.0):
            late = 0.0
            if b != 0.0:
                late = 20.0 if angled_idx < l1_wins else 60.0
                angled_idx += 1
            runs.append({
                "kind": "chemo",
                "seed": s,
                "start_bearing_deg": b,
                "navigation_index_1s": ni,
                "late_abs_bearing_deg": late,
            })
            if s < 2 and b != 0.0:
                gate_ni = ni - 0.1 if pair_idx < p1_wins else ni + 0.1
                pair_idx += 1
                gate_off.append({
                    "kind": "gate_off",
                    "seed": s,
                    "start_bearing_deg": b,
                    "navigation_index_1s": gate_ni,
                    "late_abs_bearing_deg": 90.0,
                })
    # Seeds 4-5 should remain strictly separate and never alter seeds 0-3 pass/fail.
    for s in (4, 5):
        for b in (0.0, 90.0, 180.0, 270.0):
            runs.append({
                "kind": "chemo",
                "seed": s,
                "start_bearing_deg": b,
                "navigation_index_1s": extra_ni,
                "late_abs_bearing_deg": 170.0 if extra_ni < 0 else 10.0,
            })
    return {"runs": runs, "gate_off": gate_off}


def _make_pref_score(*, seed_vals: np.ndarray | None = None):
    if seed_vals is None:
        seed_vals = np.full((2, 6, 2), 50.0)
    means = seed_vals.mean(axis=1)
    pos = (seed_vals > 0).sum(axis=1)
    arms = [
        {
            "mean": means[m].tolist(),
            "seed": seed_vals[m].tolist(),
            "positive": pos[m].tolist(),
            "both": int((seed_vals[m] > 0).all(axis=1).sum()),
            "supported": bool((seed_vals[m] > 0).all(axis=1).sum() >= 5 and (means[m] > 0).all()),
        }
        for m in range(2)
    ]
    return {"arms": arms, "joint": int((seed_vals > 0).all(axis=(0, 2)).sum())}


def _make_learning_off(*, m4: float = 0.0, changed_weights: int = 0):
    return {
        "seeds": {
            str(s): {"m4_um": m4, "changed_weights": {"A+": changed_weights, "B+": changed_weights}}
            for s in range(6)
        }
    }


def _make_memory_motion(*, term_both: int = 6, term_mean: float = 40.0, init_pos: int = 6, ext_pos: int = 6, reacq_pos: int = 6):
    term_seeds = [[term_mean if s < term_both else -20.0, term_mean if s < term_both else -20.0] for s in range(6)]
    init_vals = [[30.0 if s < init_pos else -10.0, 30.0 if s < init_pos else -10.0] for s in range(6)]
    ext_vals = [[5.0 if s < ext_pos else 40.0, 5.0 if s < ext_pos else 40.0] for s in range(6)]
    reacq_vals = [[35.0 if s < reacq_pos else -5.0, 35.0 if s < reacq_pos else -5.0] for s in range(6)]
    shrink_vals = [[abs(init_vals[s][i]) - abs(ext_vals[s][i]) for i in range(2)] for s in range(6)]
    gain_vals = [[reacq_vals[s][i] - ext_vals[s][i] for i in range(2)] for s in range(6)]
    supported_ode = [
        bool(init_pos >= 5 and np.mean([r[i] for r in init_vals]) > 0
             and ext_pos >= 5 and np.mean([r[i] for r in shrink_vals]) > 0
             and reacq_pos >= 5 and np.mean([r[i] for r in gain_vals]) > 0 and np.mean([r[i] for r in reacq_vals]) > 0)
        for i in range(2)
    ]
    return {
        "center": {
            "both": term_both,
            "positive": [term_both, term_both],
            "mean": [float(np.mean([r[0] for r in term_seeds])), float(np.mean([r[1] for r in term_seeds]))],
            "seed": term_seeds,
        },
        "stages": {
            "seed": {
                "initial": init_vals,
                "unrewarded": ext_vals,
                "retrained": reacq_vals,
                "shrink": shrink_vals,
                "gain": gain_vals,
            },
            "mean": {
                "initial": np.mean(init_vals, axis=0).tolist(),
                "unrewarded": np.mean(ext_vals, axis=0).tolist(),
                "retrained": np.mean(reacq_vals, axis=0).tolist(),
                "shrink": np.mean(shrink_vals, axis=0).tolist(),
                "gain": np.mean(gain_vals, axis=0).tolist(),
            },
            "extinction": [ext_pos, ext_pos],
            "reacquisition": [reacq_pos, reacq_pos],
            "supported": supported_ode,
        },
    }


def _make_memory_neural(*, passed: bool = True, off_vals: list[float] | None = None):
    def entry(ok: bool):
        return {"mean": 1.0 if ok else -0.5, "positive": 6 if ok else 2, "passed": ok}
    return {
        **({"learning_off": off_vals} if off_vals is not None else {}),
        "combined": {
            "both": {
                "tests": {k: entry(passed) for k in ("trained", "retained", "vs_retained", "vs_rest", "reacquired", "gain")},
                "sugar": entry(passed),
            }
        },
    }


def _make_track_c(*, wall_per_sim: float = 0.80, ms_per_tick: float = 0.50, missed: int = 0, parity_exact_n: int = 6, err: float = 0.0, event_ms=None):
    pacing = [{"wall_s_per_sim_s": wall_per_sim, "ms_per_tick": ms_per_tick, "missed_slots": missed, "device_verified": True}]
    parity = {
        s: {
            "steps": 120000,
            "first_pose_ms": None if (s < parity_exact_n and err == 0.0) else 100,
            "max_error_um": err if s == 0 else 0.0,
            "first_event_ms": event_ms if s == 0 else None,
            "mismatched_channels": {"casts": event_ms} if (s == 0 and event_ms is not None) else {},
            "exact": (s < parity_exact_n and err == 0.0 and event_ms is None),
        }
        for s in range(6)
    }
    return pacing, parity


def _make_track_d_shuffles(*, fail_all: bool = True):
    return {
        arm: _make_crawl_panel(overrides={s: {"stride": 80.0 if fail_all else 155.0} for s in range(6)})
        for arm in m5.SHUFFLES
    }


def _make_track_d_memory(*, intact_pass: bool = True, shuffle_pass: bool = False, off_val: float = 0.0, off_cw: int = 0):
    def arm_block(ok: bool):
        vals = [40.0] * 6 if ok else [-10.0] * 6
        return {
            "paired": vals,
            "paired_minus_unpaired": vals,
            "learning_off": [off_val] * 6,
            "learning_off_changed_weights": [off_cw] * 6,
            "passed": ok and off_val == 0.0 and off_cw == 0,
        }
    return {
        "panels": {
            "intact": arm_block(intact_pass),
            "shuffle1": arm_block(shuffle_pass),
            "shuffle2": arm_block(False),
            "shuffle3": arm_block(False),
        }
    }


# --- Track A Tests ---
@pytest.mark.parametrize(
    "mode,overrides,expected",
    [
        ("pilot", {1: {"stride": 95.0}}, True),  # 5/6 stride passes
        ("pilot", {0: {"stride": 139.9}, 1: {"stride": 179.1}}, False),  # 4/6 stride fails
        ("pilot", {2: {"period": 3.74}}, False),  # period requires 6/6
        ("pilot", {3: {"period": 6.13}}, False),
        ("pilot", {1: {"contraction": 40.71}}, False),  # < 41% fails pilot
        ("final", {1: {"contraction": 40.71}}, True),   # >= 39% passes final
        ("final", {1: {"contraction": 38.99}}, False),  # < 39% fails final
        ("final", {1: {"contraction": 54.01}}, False),
        ("pilot", {4: {"cycles": 0}}, False),
    ],
)
def test_track_a_thresholds(mode, overrides, expected):
    panel = _make_crawl_panel(overrides=overrides)
    res = m5.audit_track_a(panel, mode=mode)
    assert res["passed"] is expected


# --- Track B Touch Tests ---
def test_track_b_touch_pilot_never_declares_final_pass():
    rows = _make_touch_runs(range(6), ht_backup=6, ht_resume=6, spon_backup=0, mdn_backup=0)
    res = m5.audit_track_b_touch(rows, mode="pilot")
    assert res["binding"] is False
    assert res["final_passed"] is False
    assert res["pilot_ratio_ok"] is True


@pytest.mark.parametrize(
    "ht_b,ht_r,sp_b,mdn_b,expected",
    [
        (5, 5, 2, 2, True),
        (4, 5, 2, 2, False),
        (5, 4, 2, 2, False),
        (5, 5, 3, 2, False),
        (5, 5, 2, 3, False),
    ],
)
def test_track_b_touch_final_10_seed_thresholds(ht_b, ht_r, sp_b, mdn_b, expected):
    rows = _make_touch_runs(range(10, 20), ht_backup=ht_b, ht_resume=ht_r, spon_backup=sp_b, mdn_backup=mdn_b)
    res = m5.audit_track_b_touch(rows, mode="final")
    assert res["binding"] is True
    assert res["final_passed"] is expected
    assert res["passed"] is expected


# --- Track B Chemotaxis Tests ---
@pytest.mark.parametrize(
    "ni,p1,l1,extra_ni,expected",
    [
        (0.16, 5, 9, -0.9, True),   # seeds 4-5 negative must not break seeds 0-3 pass
        (0.15, 6, 12, 0.9, False),  # H1 must be strictly > 0.15
        (0.25, 4, 12, 0.9, False),  # P1 >= 5/6
        (0.25, 6, 8, 0.9, False),   # L1 >= 9/12
    ],
)
def test_track_b_chemo_thresholds_and_extra_seed_isolation(ni, p1, l1, extra_ni, expected):
    payload = _make_chemo_payload(ni=ni, p1_wins=p1, l1_wins=l1, extra_ni=extra_ni)
    res = m5.audit_track_b_chemo(payload, mode="pilot")
    assert res["passed"] is expected
    assert res["extra_seeds_separate"]["seeds"] == [4, 5]


# --- Track B Learned Preference Tests ---
def test_track_b_preference_4contrast_and_raw_panel():
    # Build raw 192-trial panel (2, 6, 2, 2, 2, 2) where 5/6 seeds pass all 4 contrasts
    raw = np.zeros((2, 6, 2, 2, 2, 2))
    for m, s, i, b, a, j in np.ndindex(raw.shape):
        if s < 5:
            sign = (-1 if m else 1) * (1 if a == b else -1) * (1 if j else -1)
            raw[m, s, i, b, a, j] = sign * 25.0
        else:
            raw[m, s, i, b, a, j] = 0.0
    res = m5.audit_track_b_preference(raw, learning_off_data=_make_learning_off())
    assert res["joint"] == 5
    assert res["passed"] is True

    # Each arm 5/6 individually, but different failing seeds -> joint = 4/6 -> FAIL
    v = np.full((2, 6, 2), 30.0)
    v[0, 0, 0] = -1.0
    v[1, 1, 1] = -1.0
    fail_joint = m5.audit_track_b_preference(_make_pref_score(seed_vals=v), learning_off_data=_make_learning_off())
    assert fail_joint["joint"] == 4
    assert fail_joint["passed"] is False

    # Nonzero learning_off contrast or changed weights -> FAIL
    assert not m5.audit_track_b_preference(raw, learning_off_data=_make_learning_off(m4=1e-6))["passed"]
    assert not m5.audit_track_b_preference(raw, learning_off_data=_make_learning_off(changed_weights=1))["passed"]


# --- Track B Memory Stages Tests ---
@pytest.mark.parametrize(
    "kwargs,neural_ok,off_vals,expected",
    [
        ({}, True, [0.0, 0.0], True),
        ({"term_both": 4}, True, [0.0, 0.0], False),
        ({"init_pos": 4}, True, [0.0, 0.0], False),
        ({"ext_pos": 4}, True, [0.0, 0.0], False),
        ({"reacq_pos": 4}, True, [0.0, 0.0], False),
        ({}, False, [0.0, 0.0], False),
        ({}, True, [0.0, 0.1], False),
    ],
)
def test_track_b_memory_stages(kwargs, neural_ok, off_vals, expected):
    motion = _make_memory_motion(**kwargs)
    neural = _make_memory_neural(passed=neural_ok, off_vals=off_vals)
    res = m5.audit_track_b_memory(motion, neural_score=neural)
    assert res["passed"] is expected


# --- Track C Tests ---
@pytest.mark.parametrize(
    "kwargs,expected",
    [
        ({}, True),
        ({"wall_per_sim": 1.001}, False),
        ({"ms_per_tick": 0.601}, False),
        ({"missed": 1}, False),
        ({"err": 0.01}, False),
        ({"event_ms": 500}, False),
        ({"parity_exact_n": 5}, False),
    ],
)
def test_track_c_realtime_and_parity(kwargs, expected):
    pacing, parity = _make_track_c(**kwargs)
    res = m5.audit_track_c(pacing, parity)
    assert res["passed"] is expected


# --- Track D Tests ---
def test_track_d_specificity_and_section9():
    crawl_ok = _make_crawl_panel()
    shuf_fail = _make_track_d_shuffles(fail_all=True)
    shuf_pass = _make_track_d_shuffles(fail_all=False)
    mem_ok = _make_track_d_memory(intact_pass=True, shuffle_pass=False)

    assert m5.audit_track_d(intact_crawl=crawl_ok, shuffle_crawls=shuf_fail, memory_panels=mem_ok)["passed"] is True
    assert m5.audit_track_d(intact_crawl=crawl_ok, shuffle_crawls=shuf_pass, memory_panels=mem_ok)["passed"] is False
    assert m5.audit_track_d(
        intact_crawl=crawl_ok,
        shuffle_crawls=shuf_fail,
        memory_panels=_make_track_d_memory(intact_pass=True, shuffle_pass=True),
    )["passed"] is False
    assert m5.audit_track_d(
        intact_crawl=crawl_ok,
        shuffle_crawls=shuf_fail,
        memory_panels=_make_track_d_memory(intact_pass=True, shuffle_pass=False, off_cw=2),
    )["passed"] is False
    s9 = m5.audit_track_d(
        intact_crawl=crawl_ok,
        shuffle_crawls=shuf_fail,
        memory_panels=mem_ok,
        section9={
            "forward_wave_freq_hz": 0.8,
            "no_explicit_wave_programming": True,
            "optogenetic_match_pct": 85.0,
            "chemotaxis_time_ratio_vs_real": 1.5,
            "circuit_signatures_verified": True,
            "multi_behavior_and_3_predictions": True,
        },
    )["section9"]
    assert s9["fulfilled"] == 5 and s9["total"] == 5


# --- Candidate Dir, 80% Pilot Gate, Unseen-Seed Lock & Step 98 Immutability ---
def _write_candidate_dir(
    cand: Path,
    *,
    seeds=range(6),
    touch_seeds=range(6),
    crawl_fail: bool = False,
    chemo_fail: bool = False,
    track_d_fail: bool = False,
    prereg: bool = False,
):
    cand.mkdir(parents=True, exist_ok=True)
    crawl = _make_crawl_panel(seeds=seeds, overrides={s: {"stride": 80.0} for s in seeds} if crawl_fail else None)
    (cand / "crawl.json").write_text(json.dumps(crawl))
    touch_rows = _make_touch_runs(touch_seeds, ht_backup=len(list(touch_seeds)), ht_resume=len(list(touch_seeds)))
    (cand / "touch.json").write_text(json.dumps({"runs": touch_rows}))
    (cand / "chemo.json").write_text(json.dumps(_make_chemo_payload(l1_wins=2 if chemo_fail else 11)))
    (cand / "preference.json").write_text(json.dumps(_make_pref_score()))
    (cand / "learning_off.json").write_text(json.dumps(_make_learning_off()))
    (cand / "retention_motion.json").write_text(json.dumps(_make_memory_motion()))
    (cand / "neural_stages.json").write_text(json.dumps(_make_memory_neural()))
    pacing, parity = _make_track_c()
    (cand / "track_c_pacing.json").write_text(json.dumps(pacing))
    (cand / "parity.json").write_text(json.dumps({str(k): v for k, v in parity.items()}))
    for arm, data in _make_track_d_shuffles(fail_all=True).items():
        (cand / f"track_d_crawl_{arm}.json").write_text(json.dumps(data))
    (cand / "track_d_memory.json").write_text(json.dumps(_make_track_d_memory(intact_pass=not track_d_fail)))
    if prereg:
        (cand / "preregistration.json").write_text(json.dumps({
            "seeds": list(seeds),
            "duration_s": 120,
            "pass_rules": "SPEC.md section 1.1",
        }))


def test_pilot_80pct_gate_and_unseen_seed_lock(tmp_path: Path):
    # 8/9 (88.9% >= 80%) with Track D passing -> pilot_pass_gate True
    c_pass = tmp_path / "cand_pass_8_of_9"
    _write_candidate_dir(c_pass, chemo_fail=True)
    r_pass = m5.load_candidate_dir(c_pass, mode="pilot")
    assert r_pass["pilot_passed_gates"] == 8
    assert r_pass["pilot_pass_gate"] is True
    assert r_pass["unseen_seed_lock"]["lock_ok"] is True

    # 7/9 (77.8% < 80%) -> pilot_pass_gate False
    c_7 = tmp_path / "cand_fail_7_of_9"
    _write_candidate_dir(c_7, chemo_fail=True, crawl_fail=True)
    r_7 = m5.load_candidate_dir(c_7, mode="pilot")
    assert r_7["pilot_pass_gate"] is False

    # 8/9 (88.9%) but Track D fails -> pilot_pass_gate False
    c_td = tmp_path / "cand_fail_td"
    _write_candidate_dir(c_td, track_d_fail=True)
    r_td = m5.load_candidate_dir(c_td, mode="pilot")
    assert r_td["pilot_passed_gates"] == 8
    assert r_td["pilot_pass_gate"] is False

    # Unseen seeds in pilot mode -> lock_ok False & pilot_pass_gate False
    c_unseen_pilot = tmp_path / "cand_unseen_pilot"
    _write_candidate_dir(c_unseen_pilot, seeds=range(10, 16))
    r_up = m5.load_candidate_dir(c_unseen_pilot, mode="pilot")
    assert r_up["unseen_seed_lock"]["lock_ok"] is False
    assert r_up["pilot_pass_gate"] is False

    # Unseen seeds in final mode without preregistration -> lock_ok False
    c_unseen_nopre = tmp_path / "cand_unseen_final_nopre"
    _write_candidate_dir(c_unseen_nopre, seeds=range(10, 16), touch_seeds=range(10, 20), prereg=False)
    r_un = m5.load_candidate_dir(c_unseen_nopre, mode="final")
    assert r_un["unseen_seed_lock"]["lock_ok"] is False
    assert r_un["final_pass_gate"] is False

    # Unseen seeds in final mode with preregistration & 100% pass -> final_pass_gate True
    c_final_ok = tmp_path / "cand_final_ok"
    _write_candidate_dir(c_final_ok, seeds=range(10, 16), touch_seeds=range(10, 20), prereg=True)
    r_ok = m5.load_candidate_dir(c_final_ok, mode="final")
    assert r_ok["unseen_seed_lock"]["lock_ok"] is True
    assert r_ok["final_pass_gate"] is True


def test_step98_immutability_and_single_config_check(tmp_path: Path):
    base_res = m5.audit_step98_baseline()
    assert base_res["immutable"] is True

    tampered = tmp_path / "research_step98_tampered.json"
    doc = json.loads(m5.STEP98_MANIFEST.read_text())
    doc["fit_sha256"] = "0" * 64
    tampered.write_text(json.dumps(doc))
    assert m5.audit_step98_baseline(tampered, root=tmp_path)["immutable"] is False

    conflicting = m5.audit_step98_baseline(
        candidate_params={
            "track_a": {"pdm_input_gain": 12.0},
            "track_b": {"pdm_input_gain": 15.0},
        }
    )
    assert conflicting["single_config_ok"] is False


def test_step98_offline_archived_scorecard_and_cli(tmp_path: Path):
    report = m5.load_step98_archived(mode="pilot")
    assert report["step98_baseline"]["immutable"] is True
    assert report["track_a"]["stride_in_band"] == 5
    assert report["track_a"]["period_in_band"] == 6
    assert report["track_a"]["contraction_pilot_in_band"] == 5
    assert report["track_a"]["contraction_final_in_band"] == 6
    assert report["track_b"]["touch"]["binding"] is False
    assert report["track_b"]["touch"]["head_touch_backup"] == 4
    assert report["track_b"]["chemo"]["p1"] == 6
    assert report["track_b"]["chemo"]["l1"] == 4
    assert report["track_b"]["preference"]["joint"] == 0
    assert report["track_b"]["memory"]["terminal_both"] == 0
    assert report["pilot_pass_gate"] is False
    assert report["unseen_seed_lock"]["lock_ok"] is True

    json_out = tmp_path / "out.json"
    md_out = tmp_path / "out.md"
    assert m5.main(["--check-step98", "--json-out", str(json_out), "--markdown-out", str(md_out)]) == 0
    assert m5.main(["--check-step98", "--strict"]) == 1
    assert json_out.is_file() and md_out.is_file()


def _write_unified_m4_eval_dir(
    cand: Path,
    *,
    seeds=range(6),
    learning_off_cw: int = 0,
    learning_off_diverge: bool = False,
    fit_sha: str = m5.EXPECTED_STEP98_FIT_SHA256,
    track_d_fit_sha: str | None = None,
    include_full_retention_stages: bool = True,
):
    cand.mkdir(parents=True, exist_ok=True)
    seed_list = list(seeds)
    base_params = m5._load_research_baseline().baseline()["parameters"]
    (cand / "manifest.json").write_text(json.dumps({
        "candidate_id": cand.name,
        "seeds": seed_list,
        "fit_sha256": fit_sha,
        "parameters": dict(base_params, duration_s=120.0),
    }))
    (cand / "crawl.json").write_text(json.dumps({"summary": {}, "runs": [_make_crawl_run(s) for s in seed_list]}))
    (cand / "touch.json").write_text(json.dumps({"summary": {}, "runs": _make_touch_runs(seed_list, ht_backup=len(seed_list), ht_resume=len(seed_list))}))

    # m4_candidate_eval chemo.json uses gate_off boolean instead of "kind"
    chemo_payload = _make_chemo_payload(ni=0.35, p1_wins=6, l1_wins=11)
    chemo_runs = [dict({k: v for k, v in r.items() if k != "kind"}, gate_off=False) for r in chemo_payload["runs"]]
    chemo_runs.extend(dict({k: v for k, v in r.items() if k != "kind"}, gate_off=True) for r in chemo_payload["gate_off"])
    (cand / "chemo.json").write_text(json.dumps({"summary": {}, "runs": chemo_runs}))

    # m4_candidate_eval preference.json uses scored_4contrast + embedded learning_off runs
    pref_score = _make_pref_score()
    off_runs = []
    for s in seed_list:
        for group in ("A+", "B+"):
            for odor in ("A", "B"):
                for gy in (-5000.0, 5000.0):
                    disp = 123.0 if gy > 0 else -123.0
                    if learning_off_diverge and s == seed_list[0] and group == "B+" and odor == "A" and gy > 0:
                        disp += 5.0
                    off_runs.append({
                        "seed": s,
                        "training": "learning_off",
                        "order": "AB",
                        "group": group,
                        "probe_odor": odor,
                        "gradient_y_per_m": gy,
                        "displacement_y_um": disp,
                        "changed_weights": learning_off_cw,
                    })
    (cand / "preference.json").write_text(json.dumps({
        "scored_4contrast": {
            "seed": [arm["seed"] for arm in pref_score["arms"]],
            "mean": [arm["mean"] for arm in pref_score["arms"]],
            "joint": pref_score["joint"],
            "positive": [arm["positive"] for arm in pref_score["arms"]],
            "supported": True,
        },
        "learning_off_max_changed_weights": learning_off_cw,
        "runs": off_runs,
    }))

    if include_full_retention_stages:
        (cand / "retention_motion.json").write_text(json.dumps(_make_memory_motion()))
        (cand / "neural_stages.json").write_text(json.dumps(_make_memory_neural()))
    else:
        (cand / "retention.json").write_text(json.dumps({
            "n_seeds": len(seed_list),
            "retrained_minus_no_sugar_mean": [42.0, 38.0],
            "retrained_minus_no_sugar_seed": [[42.0, 38.0] for _ in seed_list],
            "positive_by_odor": [len(seed_list), len(seed_list)],
            "both_odors_positive": len(seed_list),
            "supported": True,
        }))

    pacing, parity = _make_track_c()
    (cand / "track_c_pacing.json").write_text(json.dumps(pacing))
    (cand / "parity.json").write_text(json.dumps({str(k): v for k, v in parity.items()}))

    # m4_candidate_eval track_d.json layout
    td_crawl = {"intact": [_make_crawl_run(s) for s in seed_list]}
    for arm in m5.SHUFFLES:
        td_crawl[arm] = [_make_crawl_run(s, stride=80.0) for s in seed_list]
    td_mem = {}
    for arm in ("intact", *m5.SHUFFLES):
        rows = []
        for cond in ("paired", "unpaired", "learning_off"):
            for s in seed_list:
                rec = 0.0 if cond == "learning_off" else (45.0 if (arm == "intact" and cond == "paired") else -10.0)
                rows.append({
                    "seed": s,
                    "condition": cond,
                    "changed_weights": {"A+": 0 if cond == "learning_off" else 10, "B+": 0 if cond == "learning_off" else 12},
                    "score": {"A": rec, "B": rec, "reciprocal_um": rec},
                })
        td_mem[arm] = rows
    td_payload: dict = {"summary": {}, "crawl": td_crawl, "memory": td_mem}
    if track_d_fit_sha is not None:
        td_payload["fit_sha256"] = track_d_fit_sha
    (cand / "track_d.json").write_text(json.dumps(td_payload))


def test_unified_m4_candidate_eval_schema_and_guards(tmp_path: Path):
    # Full unified candidate dir using m4_candidate_eval.py schema passes all 9/9 pilot gates
    c_ok = tmp_path / "unified_ok"
    _write_unified_m4_eval_dir(c_ok, include_full_retention_stages=True)
    res = m5.load_candidate_dir(c_ok, mode="pilot")
    assert res["track_b"]["chemo"]["p1"] == 6
    assert res["track_b"]["chemo"]["passed"] is True
    assert res["track_b"]["preference"]["passed"] is True
    assert res["track_b"]["preference"]["learning_off"]["zero_changed_weights"] is True
    assert res["track_d"]["passed"] is True
    assert res["pilot_passed_gates"] == 9
    assert res["pilot_pass_gate"] is True

    # retention.json without extinction/reacquisition stages scores terminal_passed=True, memory.passed=False, 8/9 >= 80%
    c_ret = tmp_path / "unified_ret_only"
    _write_unified_m4_eval_dir(c_ret, include_full_retention_stages=False)
    res_ret = m5.load_candidate_dir(c_ret, mode="pilot")
    assert res_ret["track_b"]["memory"]["terminal_passed"] is True
    assert res_ret["track_b"]["memory"]["passed"] is False
    assert res_ret["pilot_passed_gates"] == 8
    assert res_ret["pilot_pass_gate"] is True

    # learning_off nonzero changed_weights or divergent counterfactual fails preference gate
    c_cw = tmp_path / "unified_bad_cw"
    _write_unified_m4_eval_dir(c_cw, learning_off_cw=1)
    assert m5.load_candidate_dir(c_cw, mode="pilot")["track_b"]["preference"]["passed"] is False

    c_div = tmp_path / "unified_bad_div"
    _write_unified_m4_eval_dir(c_div, learning_off_diverge=True)
    assert m5.load_candidate_dir(c_div, mode="pilot")["track_b"]["preference"]["passed"] is False

    # Mismatched fit_sha256 across artifacts breaks single_config_ok
    c_fit = tmp_path / "unified_bad_fit"
    _write_unified_m4_eval_dir(c_fit, track_d_fit_sha="a" * 64)
    res_fit = m5.load_candidate_dir(c_fit, mode="pilot")
    assert res_fit["step98_baseline"]["single_config_ok"] is False
    assert res_fit["pilot_pass_gate"] is False

    # Preregistration seed coverage check: preregistering [6, 7] does not unlock [10..15]
    c_pre = tmp_path / "unified_bad_prereg"
    _write_unified_m4_eval_dir(c_pre, seeds=range(10, 16))
    (c_pre / "preregistration.json").write_text(json.dumps({
        "seeds": [6, 7],
        "duration_s": 120,
        "pass_rules": "docs/TRACK_B.md",
    }))
    res_pre = m5.load_candidate_dir(c_pre, mode="final")
    assert res_pre["unseen_seed_lock"]["lock_ok"] is False
    assert res_pre["final_pass_gate"] is False


def test_sensorimotor_summary_and_partial_dir_audit(tmp_path: Path):
    # Partial dir with m4_sensorimotor_run layout (candidate_config.json + summary.json) does not crash
    c_sm = tmp_path / "sm_partial"
    c_sm.mkdir(parents=True)
    base_params = m5._load_research_baseline().baseline()["parameters"]
    (c_sm / "candidate_config.json").write_text(json.dumps({
        "candidate_id": "sm_partial",
        "parameters": dict(base_params, duration_s=120.0),
        "meta": {"fit_sha256": m5.EXPECTED_STEP98_FIT_SHA256},
    }))
    (c_sm / "summary.json").write_text(json.dumps({
        "meta": {"fit_sha256": m5.EXPECTED_STEP98_FIT_SHA256},
        "crawl": {
            "per_seed": [
                {
                    "seed": s,
                    "cycles": 18,
                    "period_s": 5.05,
                    "stride_um": 150.0,
                    "contraction_percent": {seg: 44.0 for seg in m5.SEGS},
                }
                for s in range(6)
            ]
        },
        "touch_v5": {
            "summary": {
                "spontaneous": {"n": 6, "backup_runs": 1, "forward_resumes_runs": 1},
                "head_touch": {"n": 6, "backup_runs": 4, "forward_resumes_runs": 4},
                "head_touch_mdn_lesion": {"n": 6, "backup_runs": 0, "forward_resumes_runs": 0},
            },
            "per_seed": {"head_touch": [{"seed": s} for s in range(6)]},
        },
        "chemotaxis": {
            "step39_gates": {
                "H1_ni_1s_mean": 0.516,
                "H1_n": 16,
                "P1_gate_beats_off": 6,
                "P1_pairs": 6,
                "L1_late_bearing_lt45": 9,
                "L1_angled": 12,
            }
        },
    }))
    res = m5.load_candidate_dir(c_sm, mode="pilot")
    assert res["track_a"]["passed"] is True
    assert res["track_b"]["touch"]["pilot_ratio_ok"] is True
    assert res["track_b"]["chemo"]["passed"] is True
    assert res["track_b"]["preference"]["passed"] is False
    assert res["track_b"]["memory"]["passed"] is False
    assert res["pilot_passed_gates"] == 3
    assert res["pilot_pass_gate"] is False


def test_final_unseen_seed_split_with_memory_stages_and_touch_10_seeds(tmp_path: Path):
    c_split = tmp_path / "unified_unseen_split"
    core_seeds = list(range(6, 12))
    touch_seeds = list(range(6, 16))
    _write_unified_m4_eval_dir(c_split, seeds=core_seeds, include_full_retention_stages=False)

    # Replace touch.json with 10-seed unseen split (6..15) and retention.json with memory_stages.json
    (c_split / "touch.json").write_text(
        json.dumps({"summary": {}, "runs": _make_touch_runs(touch_seeds, ht_backup=10, ht_resume=10)})
    )
    (c_split / "retention.json").unlink()
    (c_split / "memory_stages.json").write_text(json.dumps(_make_memory_motion()))

    # Replace chemo.json with unseen seeds 6..11 (main=6..9, p1=6..7, extra=10..11)
    chemo_runs = []
    for s in core_seeds:
        for b in (0.0, 90.0, 180.0, 270.0):
            chemo_runs.append({
                "seed": s,
                "start_bearing_deg": b,
                "gate_off": False,
                "navigation_index_1s": 0.30,
                "late_abs_bearing_deg": 0.0 if b == 0.0 else 20.0,
            })
            if s in (6, 7):
                chemo_runs.append({
                    "seed": s,
                    "start_bearing_deg": b,
                    "gate_off": True,
                    "navigation_index_1s": 0.10,
                    "late_abs_bearing_deg": 90.0,
                })
    (c_split / "chemo.json").write_text(json.dumps({"summary": {}, "runs": chemo_runs}))

    # Replace parity.json with unseen seeds 6..11 via parity/seed{s}.json
    (c_split / "parity.json").unlink()
    (c_split / "parity").mkdir()
    _, parity_template = _make_track_c()
    for idx, s in enumerate(core_seeds):
        (c_split / f"parity/seed{s}.json").write_text(json.dumps(parity_template[idx]))

    # Simulate m4_candidate_eval manifest after touch ran second (stage_seeds tracks split, core seeds=6..11)
    manifest = json.loads((c_split / "manifest.json").read_text())
    manifest["stages"] = ["crawl", "chemo", "preference", "retention", "track-d", "touch"]
    manifest["stage_seeds"] = {
        **{st: core_seeds for st in ("crawl", "chemo", "preference", "retention", "track-d")},
        "touch": touch_seeds,
    }
    (c_split / "manifest.json").write_text(json.dumps(manifest))

    (c_split / "preregistration.json").write_text(json.dumps({
        "seeds": core_seeds,
        "touch_seeds": touch_seeds,
        "duration_s": 120,
        "pass_rules": "docs/TRACK_B.md",
    }))

    res = m5.load_candidate_dir(c_split, mode="final")
    assert res["track_a"]["seeds"] == core_seeds
    assert res["track_b"]["touch"]["seeds"] == touch_seeds
    assert res["track_b"]["touch"]["final_passed"] is True
    assert res["track_b"]["chemo"]["passed"] is True
    assert res["track_b"]["memory"]["passed"] is True
    assert res["track_c"]["parity"]["parity_ok"] is True
    assert res["unseen_seed_lock"]["lock_ok"] is True
    assert res["final_pass_gate"] is True
