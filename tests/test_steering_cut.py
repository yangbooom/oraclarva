import sys
from pathlib import Path
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from steering_cut import cut


def test_isolated_channel():
    raw = "id\nrng\nstream\n0.0 4e-10 10.0 0.3\n0.5 8e-12 1.0 8e-12 0.0 200.0 5e-11\n"
    assert cut(raw) == raw.replace("4e-10", "0.0")
    with pytest.raises(ValueError):
        cut(raw.replace("4e-10", "0.0"))
