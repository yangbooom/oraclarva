import json
from pathlib import Path

import pytest

from oraclarva.research_baseline import baseline, compare, verify_fit


def test_baseline_independent_copies():
    a = baseline()
    assert a["status"] == "experimental"
    p = a["parameters"]
    assert p["posterior_calibration"] and p["t1_wave_only"]
    assert "trace_dir" not in p
    p["axial_params"]["forward_intersegmental_delay_s"] = 0
    assert baseline()["parameters"]["axial_params"]["forward_intersegmental_delay_s"] == .57


def test_detects_hidden_overrides_and_missing_null():
    p = baseline()["parameters"]
    del p["sign_seed"]
    p["duration_s"] = 40
    p["cast_overrides"]["cast_generator"]["background_hz"] = 100
    p["posterior_calibration"] = 1
    p["trace_dir"] = "/tmp/anywhere"
    p["novel_gate"] = True
    assert set(compare(p, protocol_keys={"duration_s"})) == {
        "sign_seed", "cast_overrides.cast_generator.background_hz",
        "posterior_calibration", "novel_gate",
    }
    with pytest.raises(ValueError):
        compare(p, protocol_keys={"axial_params"})


def test_fit_content(tmp_path):
    fake = tmp_path / "fit.json"
    fake.write_text(json.dumps({}))
    with pytest.raises(ValueError, match="SHA"):
        verify_fit(fake)


def test_local_step98_when_present():
    root = Path(__file__).resolve().parents[1]
    file = root / "data/local/l1em_public_connectome/runs/control/mujoco_v1/crawl_v98.json"
    if not file.exists():
        pytest.skip("local traces absent")
    run = json.loads(file.read_text())
    assert compare(run["parameters"]) == []
    verify_fit(root / run["fit"])
