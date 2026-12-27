import hashlib
import io
import sys
import tarfile
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from android_research_archive import archive, snapshot


def test_archive_is_deterministic():
    files = {"research98/seed0/axial": b"first", "research98/seed0/body.xml": b"second"}
    raw = archive(files)
    assert raw == archive(dict(reversed(list(files.items()))))
    with tarfile.open(fileobj=io.BytesIO(raw)) as tar:
        assert tar.getnames() == [*sorted(files), "SHA256SUMS"]
        assert all(t.isfile() and t.mtime == 0 and t.mode == 0o600 for t in tar)
        for line in tar.extractfile("SHA256SUMS").read().decode().splitlines():
            digest, name = line.split()
            assert hashlib.sha256(tar.extractfile(name).read()).hexdigest() == digest


def test_snapshot_rejects_bad_inputs(tmp_path):
    f = tmp_path / "touch.cfg"
    with pytest.raises(ValueError):
        snapshot(tmp_path, {"touch.cfg": hashlib.sha256(b"valid").hexdigest()}, "touch98")
    for invalid in (b"invalid", b"", b"x" * 1025):
        f.write_bytes(invalid)
        with pytest.raises(ValueError):
            checksum = "bad" if invalid == b"invalid" else hashlib.sha256(invalid).hexdigest()
            snapshot(tmp_path, {"touch.cfg": checksum}, "touch98")
    f.unlink()
    f.symlink_to(tmp_path.parent / (tmp_path.name + "-target"))
    f.write_bytes(b"valid")
    with pytest.raises(ValueError):
        snapshot(tmp_path, {"touch.cfg": hashlib.sha256(b"valid").hexdigest()}, "touch98")


@pytest.mark.parametrize("folder, training", [
    ("research98/seed0", False),
    ("conditioning98/android/seed0", True),
    ("conditioning98/android-dual/seed0", True),
])
def test_resealed_single_thoracic_graph_is_not_step98(tmp_path, folder, training):
    import json
    import shutil
    from android_research_archive import ROOT, THORACIC, bundle

    base = ROOT / "data/local" / folder
    if not (base / "manifest.json").is_file():
        pytest.skip("requires locally exported Step 98 bundle")
    bundle(base, training)
    copy = tmp_path / "copy"
    shutil.copytree(base, copy)
    graph = copy / "thoracic.lif"
    graph.write_bytes(b"".join(dict.fromkeys(graph.read_bytes().splitlines(keepends=True))))
    manifest = copy / "manifest.json"
    spec = json.loads(manifest.read_text())
    spec["files"]["thoracic.lif"] = hashlib.sha256(graph.read_bytes()).hexdigest()
    assert spec["files"]["thoracic.lif"] != THORACIC
    manifest.write_text(json.dumps(spec))
    with pytest.raises(ValueError, match="Unexpected Step 98 thoracic.lif"):
        bundle(copy, training)


@pytest.mark.parametrize("folder, training, name", [
    ("research98/seed0", False, "axial.bridge"),
    ("conditioning98/android/seed0", True, "muscles.map"),
    ("conditioning98/android-dual/seed0", True, "brain.olb"),
    ("conditioning98/android-dual/seed0", True, "brain.orn"),
])
def test_step98_archive_rejects_resealed_model_drift(tmp_path, folder, training, name):
    import json
    import shutil
    from android_research_archive import ROOT, bundle
    from export_android_conditioning import verify_training
    from export_research_bundle import verify

    base = ROOT / "data/local" / folder
    if not (base / "manifest.json").is_file():
        pytest.skip("requires locally exported Step 98 bundle")
    copy = tmp_path / "copy"
    shutil.copytree(base, copy)
    file = copy / name
    data = bytearray(file.read_bytes())
    if name == "brain.orn":
        # Exchange left/right receptor IDs while retaining the same six-cell set.
        data[48:52], data[64:68] = data[64:68], data[48:52]
    else:
        data[-2] ^= 1
    file.write_bytes(data)
    manifest = copy / "manifest.json"
    spec = json.loads(manifest.read_text())
    spec["files"][name] = hashlib.sha256(data).hexdigest()
    manifest.write_text(json.dumps(spec))
    (verify_training if training else verify)(copy)
    with pytest.raises(ValueError, match="Unexpected Step 98"):
        bundle(copy, training)


def test_android_loader_pins_same_models_before_native_open():
    from android_research_archive import ROOT, MODEL_DIGESTS

    loader = (ROOT / "android/app/src/main/kotlin/org/oraclarva/mobile/ResearchOrganism.kt").read_text()
    for schema, digest in MODEL_DIGESTS.items():
        assert f'{schema} -> "{digest}"' in loader
    assert loader.index("val verified = verify(") < loader.index("NativeBridge.nativeResearchCreate")
    assert loader.index("verifyStep98Files(directory, schema, required)") < loader.index(
        'if (!training) return "Uniform odor"')
    assert loader.index("hashes[name] = hash") < loader.index("verifyStep98Model(schema, hashes)") < loader.index(
        'if (!training) return "Uniform odor"')
