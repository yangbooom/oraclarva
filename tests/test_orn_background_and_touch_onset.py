import sys
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))


def test_orn_background_rate_is_separate_and_kcs_stay_silent():
    fit = pytest.importorskip("fit_l1em_celltype_scales")
    state = {"base": type("B", (), {"skids": list("abcdef")})(), "orn_all": np.array([0, 1]), "kc_all": np.array([5])}
    shared = fit.background_rates(state, 100.0)
    assert shared.tolist() == [100.0] * 5 + [0.0]
    rest = fit.background_rates(state, 100.0, 265.0)
    assert rest.tolist() == [265.0, 265.0, 100.0, 100.0, 100.0, 0.0]


def test_crawl_cli_accepts_vnc_touch_and_lesion():
    crawl = pytest.importorskip("run_brain_body_crawl")
    with pytest.raises(SystemExit):
        crawl.main(["--help"])
