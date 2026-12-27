"""Fixture-only checks. Never advance the circuit."""
from pathlib import Path
import sys

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
from check_mobile_posterior import BASE, PIN, fixtures, check_overlay


def test_original_and_output_identity(tmp_path):
    if not (BASE/"seed0"/"axial").is_file():
        pytest.skip("needs exported seed 0 fixtures")
    original = {name:(BASE/"seed0"/name).read_bytes() for name in PIN}
    out = fixtures(original)
    for name,data in original.items():
        with pytest.raises(ValueError):
            fixtures(original | {name:data+b"\n"})
    for name,data in out.items():
        (tmp_path/name).write_bytes(data)
    check_overlay(tmp_path,out)
    for name,data in out.items():
        (tmp_path/name).write_bytes(original[name])
        with pytest.raises(ValueError):
            check_overlay(tmp_path,out)
        (tmp_path/name).write_bytes(data)
    (tmp_path/"manifest.json").write_text("{}")
    with pytest.raises(ValueError):
        check_overlay(tmp_path,out)


def test_overlay_rejects_symlink(tmp_path):
    folder = tmp_path/"inputs"
    folder.mkdir()
    (tmp_path/"original").write_bytes(b"test")
    (folder/"axial").symlink_to(tmp_path/"original")
    with pytest.raises(ValueError):
        check_overlay(folder,{"axial":b"test"})
