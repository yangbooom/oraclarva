"""No training. Validate the step-98 mobile package and mode separation."""
from pathlib import Path
import json
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"tools"))
from export_android_conditioning import pack, verify_training
from export_research_bundle import digest, seal


def test_android_conditioning_separate_package(tmp_path):
    base, inputs, result = (tmp_path/k for k in ("base","inputs","result"))
    base.mkdir()
    inputs.mkdir()
    from export_android_conditioning import BASE
    for name in BASE:
        (base/name).write_text(name)
    seal(base,0,BASE)
    (inputs/"brain.olb").write_text("brain.olb")
    (inputs/"brain.orn").write_text("odor A")
    (inputs/"training.cfg").write_text("OLTRAIN1 3066 0 A+ paired 0.002 8\n")
    metadata = dict(schema="OLTRAIN1", seed=0, neurons=3066, group="A+",training="paired",
                    fit_sha256=json.loads((base/"manifest.json").read_text())["fit"],
                    files={f.name:digest(f) for f in inputs.iterdir()})
    (inputs/"training.json").write_text(json.dumps(metadata))
    assert pack(base, inputs, result)["schema"] == 2
    assert (base/"brain.orn").read_text()=="brain.orn"
    assert (result/"brain.orn").read_text()=="odor A"
    spec = json.loads((result/"manifest.json").read_text())
    for change in ({"seed":1},{"training":"unpaired"},{"group":"B+"},{"schema":1}):
        (result/"manifest.json").write_text(json.dumps(spec|change))
        with pytest.raises(ValueError):
            verify_training(result)
    (result/"manifest.json").write_text(json.dumps(spec))
    (result/"brain.orn").write_text("wrong")
    with pytest.raises(ValueError):
        verify_training(result)


def test_training_is_explicit_and_precedes_probe():
    mobile = ROOT/"android/app/src/main/kotlin/org/oraclarva/mobile"
    source = (mobile/"ResearchOrganism.kt").read_text()
    bridge = (ROOT/"android/app/src/main/cpp/research_bridge.cpp").read_text()
    assert "nativeResearchCreateConditioned" in source and "training.cfg" in source
    assert "ConditionBeforeProbe" in bridge and "core.gradient" in bridge
    assert "conditioning98/seed0" in (mobile/"MainActivity.kt").read_text()
    assert "20000" in (mobile/"OraclarvaRenderer.kt").read_text()


def test_bilateral_probe_bundle_requires_distinct_measured_channels(tmp_path):
    import struct
    from export_android_conditioning import check_channels
    prefix = struct.pack("<8sI4d", b"OLORN001", 0, 1., .7, 1., 1.)
    def channel(ids):
        return prefix + struct.pack("<8I",3,*ids[:3],3,*ids[3:]) + b"shared"
    (tmp_path/"training.cfg").write_text("header\nkc\nmbon\ndan\n6 1 2 3 4 5 6\n6 7 8 9 10 11 12\n")
    (tmp_path/"brain.orn").write_bytes(channel([1,3,5,2,4,6]))
    b = channel([7,9,11,8,10,12])
    (tmp_path/"brain_b.orn").write_bytes(b)
    check_channels(tmp_path)
    for bad in (channel([1,3,5,2,4,6]),channel([7,7,11,8,10,12]),b+b"x",b[:50]):
        (tmp_path/"brain_b.orn").write_bytes(bad)
        with pytest.raises(ValueError):
            check_channels(tmp_path)


def test_odor_b_uses_independent_channels_and_unchanged_conditioning():
    mobile = ROOT/"android/app/src/main/kotlin/org/oraclarva/mobile"
    source = (mobile/"MainActivity.kt").read_text()
    assert "odor B +Y" in source and "odor B −Y" in source
    assert "brain_b.orn" in (ROOT/"native/research_loop.hpp").read_text()
    assert "odor_b ? input.odor_b : input.odor_a" in (ROOT/"native/mobile_plasticity.cpp").read_text()
