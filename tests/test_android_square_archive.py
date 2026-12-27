import sys
from pathlib import Path
from zipfile import ZipFile
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"tools"))
from android_square_archive import package, verify


def test_reproducible_and_rejects_substituted_inputs(tmp_path):
    source = tmp_path/"brain.olb"
    source.write_bytes(b"fixed")
    inputs = {"graphs/0.olb": source}
    a,b = tmp_path/"a.zip", tmp_path/"b.zip"
    package(a, inputs, {"start":1000})
    package(b, inputs, {"start":1000})
    assert a.read_bytes() == b.read_bytes()
    verify(a, inputs, {"start":1000})
    with pytest.raises(FileExistsError):
        package(a, inputs, {"start":1000})
    with pytest.raises(ValueError):
        verify(a, inputs, {"start":999})
    source.write_bytes(b"other")
    with pytest.raises(ValueError):
        verify(a, inputs, {"start":1000})
    source.write_bytes(b"fixed")
    with ZipFile(a, "a") as z:
        z.writestr("../extra", b"")
    with pytest.raises(ValueError):
        verify(a, inputs, {"start":1000})


def test_no_traversal_or_symlink_sources(tmp_path):
    p = tmp_path/"input"
    p.write_bytes(b"fixed")
    link = tmp_path/"link"
    link.symlink_to(p)
    for name, source in [("../bad",p),("/bad",p),("a",link),("manifest.json",p)]:
        with pytest.raises(ValueError):
            package(tmp_path/"a.zip", {name: source}, {})
