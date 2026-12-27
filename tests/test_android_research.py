"""Exercise the actual Android JNI research lifecycle without an emulator."""
import json
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
MOBILE = ROOT/"android/app/src/main/kotlin/org/oraclarva/mobile"
sys.path.insert(0, str(ROOT/"tools"))


def test_research_bundle_is_checked_before_open():
    source = (MOBILE/"ResearchOrganism.kt").read_text()
    ref = json.loads((ROOT/"data/validation/research_step98.json").read_text())
    assert ref["fit_sha256"] in source
    assert 'MessageDigest.getInstance("SHA-256")' in source
    assert "canonicalFile" in source
    assert 'files.length() == required.size' in source
    assert "nativeResearchCreate" in source
    assert "nativeResearchDestroy" in source
    assert "nativeResearchAdvance" in source
    renderer = (MOBILE/"OraclarvaRenderer.kt").read_text()
    assert "research?.let" in renderer
    assert "draw(it.frame)" in renderer


def test_full_research_jni_matches_native_and_mesh(tmp_path):
    np = pytest.importorskip("numpy")
    pytest.importorskip("mujoco")
    from check_android_touch_jni import build
    from build_android_host_bridge import jdk_home
    from export_research_bundle import verify
    bundle = ROOT/"data/local/research98/seed0"
    if not (bundle/"manifest.json").is_file():
        pytest.skip("requires a locally exported seed 0 bundle")
    verify(bundle)
    if not shutil.which("javac") or not (jdk_home()/"include/jni.h").is_file():
        pytest.skip("requires JDK")
    command = build(tmp_path, "ResearchProbe")
    result = subprocess.check_output([*command,bundle],text=True)
    xyz = np.fromstring(result,sep=" ").reshape(13,3)
    with np.load(ROOT/"data/local/l1em_public_connectome/runs/control/mujoco_v1/crawl_v98/seed0.npz") as z:
        np.testing.assert_array_equal((xyz[:,:2]*1e6).astype("f4"),z["nodes_um"][0])
