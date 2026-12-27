"""Compare native research-body physics with the Python MJCF producer."""
from pathlib import Path
import json
import shutil
import subprocess
import sys

import pytest

np = pytest.importorskip("numpy")
mj = pytest.importorskip("mujoco")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from export_mobile_body import export_body, reference_body  # noqa: E402


def build_body_probe(tmp_path_factory, profile=False, single_tree=False):
    compiler = shutil.which("c++")
    home = Path(mj.__file__).parent
    libs = [*home.glob("libmujoco.*dylib"), *home.glob("libmujoco.so*")]
    if not compiler or not libs:
        pytest.skip("requires MuJoCo headers and shared library from the Python wheel")
    binary = tmp_path_factory.mktemp("body")/"probe"
    if sys.platform == "darwin":
        # The wheel flattens a dylib whose Mach-O install name uses a framework.
        target = binary.parent/"mujoco.framework/Versions/A"
        target.mkdir(parents=True)
        (target/libs[0].name).symlink_to(libs[0])
    flags = ["-DORACLARVA_PROFILE_MUJOCO"] if profile else []
    if single_tree:
        flags.append("-DORACLARVA_SINGLE_TREE")
    subprocess.run([compiler, *flags, "-std=c++17", "-O3", "-ffp-contract=off", "-Wall", "-Wextra",
                    "-Werror", "-I", home/"include", "native/mobile_mujoco.cpp",
                    "native/mobile_mujoco_probe.cpp", libs[0], f"-Wl,-rpath,{home}", f"-Wl,-rpath,{binary.parent}",
                    "-o", binary], cwd=ROOT, check=True)
    return binary


@pytest.fixture(scope="module")
def body_probe(tmp_path_factory):
    return build_body_probe(tmp_path_factory)


def test_profile_preserves_binary_state_and_substep_counts(body_probe, tmp_path, tmp_path_factory):
    profiled = build_body_probe(tmp_path_factory, profile=True)
    body = reference_body()
    export_body(tmp_path, body)
    stimulus = b"1 A2:left:M1:DA1 0.7\n0\n0\n0\n"
    baseline = subprocess.run([body_probe,tmp_path],input=stimulus,capture_output=True,check=True)
    timed = subprocess.run([profiled,tmp_path],input=stimulus,capture_output=True,check=True)
    assert baseline.stdout == timed.stdout
    assert not baseline.stderr
    stats = json.loads(timed.stderr)
    assert stats["substeps"] == 40
    assert stats["island_disabled"] is False
    assert all(stats[k] > 0 for k in ("step1_us","passive_us","step2_us","normals_us"))
    assert stats["mujoco_us"]["position"] > 0


def test_fiber_commands_drive_native_research_body(body_probe, tmp_path):
    body = reference_body()
    export_body(tmp_path, body)
    fibers = list(body._act_index)
    assert len(fibers) == 460
    active = {f: .7 if ":left:" in f else .35 for f in fibers if f.startswith(("A2:", "A6:"))}
    assert active
    # Sparse commands preserve unspecified fibers. Compare the first 1 ms,
    # continued contraction, a second segment and an explicit release.
    commands = [active, {}, {fibers[0]: 1.}, {f: 0. for f in active}]
    plan = "".join(str(len(cmd))+" "+" ".join(f"{f} {value}" for f,value in cmd.items())+"\n"
                   for cmd in commands)
    output = subprocess.check_output([body_probe, tmp_path], input=plan.encode())
    offset = 0
    for command in commands:
        body.set_fiber_activations(command)
        body.step(.001)
        d = body.data
        for key, expected in (("qpos", d.qpos), ("qvel", d.qvel), ("act", d.act),
                              ("force", d.actuator_force), ("nodes_m",body.node_positions_m()),
                              ("maxwell",body._maxwell), ("normal",body._normal),
                              ("head_l",body.bilateral_surface_position_m(0,"left")),
                              ("head_r",body.bilateral_surface_position_m(0,"right"))):
            actual = np.frombuffer(output, "<f8", expected.size, offset).reshape(expected.shape)
            np.testing.assert_array_equal(actual, expected, err_msg=key)
            offset += expected.nbytes
    assert len(output) == offset
    assert np.any(body._normal > 0) and np.any(d.act > 0) and np.any(body._maxwell != 0)
    for bad in (b"1 invalid 1\n",f"1 {fibers[0]} 1.1\n".encode()):
        assert subprocess.run([body_probe,tmp_path], input=bad,capture_output=True).returncode == 1


def test_single_tree_optimization_keeps_exact_contact_dynamics(body_probe,tmp_path,tmp_path_factory):
    candidate = build_body_probe(tmp_path_factory, profile=True, single_tree=True)
    body = reference_body()
    export_body(tmp_path,body)
    assert body.model.ntree == 1
    ids = list(body._act_index)
    command = f"{len(ids)} " + " ".join(f"{k} {i%10/10}" for i,k in enumerate(ids))
    release = f"{len(ids)} " + " ".join(f"{k} 0" for k in ids)
    stimulus = ("0\n"+command+"\n0\n"+release+"\n").encode()
    reference = subprocess.check_output([body_probe,tmp_path],input=stimulus)
    result = subprocess.run([candidate,tmp_path],input=stimulus,capture_output=True,check=True)
    assert json.loads(result.stderr)["island_disabled"] is True
    assert reference == result.stdout
