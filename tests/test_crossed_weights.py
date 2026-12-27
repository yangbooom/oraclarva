import sys
from pathlib import Path
import pytest
np = pytest.importorskip("numpy")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"tools"))
from audit_crossed_weights import contrasts, loss


def test_order_balance_and_ties():
    a = np.array([5]*6)
    b = np.array([1]*6)
    assert contrasts(a,b,a,b)["direction"] == "A"
    assert contrasts(b,a,b,a)["direction"] == "B"
    result = contrasts(a,a,b,b)
    assert result["direction"] == "none" and result["slot_mean"] == 4
    assert contrasts(a,b,b,b)["direction"] == "none"


def test_denominator_and_increase():
    r = loss(np.array([1., -3., 0.]), np.array([1., -2., 0.]))
    assert r["pct"] == 25 and r["changed"] == 1 and r["edges"] == 2
    with pytest.raises(ValueError):
        loss(np.array([1.]), np.array([1.1]))
