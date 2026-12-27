import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))


def test_reject_mixed_or_missing_artifacts(tmp_path):
    from export_research_bundle import seal, verify
    for name in ("brain.olb", "brain.orn"):
        (tmp_path / name).write_bytes(b"original")
    seal(tmp_path, 0, ["brain.olb", "brain.orn"])
    assert verify(tmp_path)["seed"] == 0
    (tmp_path / "brain.olb").write_bytes(b"another fit")
    with pytest.raises(ValueError, match="brain.olb"):
        verify(tmp_path)
    (tmp_path / "brain.olb").write_bytes(b"original")
    (tmp_path / "brain.orn").unlink()
    with pytest.raises(ValueError, match="brain.orn"):
        verify(tmp_path)
    manifest = tmp_path / "manifest.json"
    spec = json.loads(manifest.read_text())
    spec["files"] = {}
    manifest.write_text(json.dumps(spec))
    with pytest.raises(ValueError):
        verify(tmp_path)
