"""CPU parity for the nonplastic step 98 connectome kernel."""
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("numba")
sparse = pytest.importorskip("scipy.sparse")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from export_mobile_brain import export_graph, fitted_graph  # noqa: E402
from oraclarva.brain_sim import BrainNetwork, BrainStepper  # noqa: E402


@pytest.fixture(scope="module")
def probe(tmp_path_factory):
    compiler = shutil.which("c++")
    if not compiler:
        pytest.skip("C++17 compiler required")
    out = tmp_path_factory.mktemp("brain") / "probe"
    subprocess.run([compiler, "-std=c++17", "-O3", "-ffp-contract=off", "-Wall",
                    "-Wextra", "-Werror", "native/mobile_brain.cpp",
                    "native/mobile_brain_probe.cpp", "-o", str(out)], cwd=ROOT, check=True)
    return out


def compare(probe, path, net, bg, weight, seed, chunks):
    export_graph(path, net, bg, weight, seed)
    plan = "".join(f"{steps} {len(rates)} " + " ".join(
        f"{i} {v}" for i,v in sorted(rates.items())) + "\n" for steps,rates in chunks)
    raw = subprocess.run([probe, path], input=plan.encode(), stdout=subprocess.PIPE,
                         check=True).stdout
    oracle = BrainStepper(net, seed=seed, background_hz=bg, background_weight_mv=weight)
    offset = 0
    for steps, rates in chunks:
        counts = oracle.advance(steps * 0.1, rates)
        for expected in (counts, *oracle.state[:5]):
            actual = np.frombuffer(raw, dtype=expected.dtype, count=expected.size,
                                   offset=offset).reshape(expected.shape)
            np.testing.assert_array_equal(actual, expected)
            offset += expected.nbytes
    assert offset == len(raw)
    return oracle


def test_per_tick_spikes_inhibition_noise_and_ring_wrap(probe, tmp_path):
    net = BrainNetwork(["a","b","c","d"], np.array([1,-1,1,1]),
                       sparse.csr_matrix([[0.,190.,0.,30.],[-90.,0.,0.,0.],
                                          [0.,0.,0.,110.],[0.,0.,0.,0.]]))
    oracle = compare(probe, tmp_path/"tiny", net, [100.,0.,4200.,150.], 6., 17,
                     [(1,{0: 48000.,1: 0.,2: 2400.} if i<65 else {}) for i in range(180)])
    assert (oracle.total_counts > 0).all()


def test_truncated_or_invalid_csr_rejected(probe, tmp_path):
    path = tmp_path/"bad"
    net = BrainNetwork(["a"], np.array([1]), sparse.csr_matrix([[1.]]))
    export_graph(path, net, [0.], 0., 0)
    valid = path.read_bytes()
    for data in (valid[:-1], b"broken", valid+b"x"):
        path.write_bytes(data)
        assert subprocess.run([probe, path], input=b"", capture_output=True).returncode == 1


def test_local_step98_graph(probe, tmp_path):
    ref = ROOT/"data/local/l1em_public_connectome/runs/control/mujoco_v1/crawl_v98.json"
    if not ref.exists():
        pytest.skip("requires local step 98 fit and L1EM snapshot")
    net, bg, weight, seed = fitted_graph(ref, 0)
    assert len(net.skids) == 3066
    oracle = compare(probe, tmp_path/"step98", net, bg, weight, seed,
                     [(10,{}) for _ in range(24)])
    assert oracle.total_counts.sum() > 0


@pytest.fixture(scope="module")
def jni(tmp_path_factory):
    tmp_path = tmp_path_factory.mktemp("brain-jni")
    from build_android_host_bridge import build, jdk_home
    if not (jdk_home()/"include/jni.h").is_file():
        pytest.skip("requires host JDK")
    classes = build(tmp_path)
    return ["java", f"-Djava.library.path={tmp_path}", "-cp", classes, "org.oraclarva.mobile.BrainProbe"]


def test_jni_observation_returns_independent_brain_counts(tmp_path,jni):
    net = BrainNetwork(["a","b"], np.array([1,-1]), sparse.csr_matrix([[0.,90.],[-5.,0.]]))
    graph = tmp_path/"tiny.olb"
    export_graph(graph, net, [900.,100.], 18., 3)
    output = subprocess.check_output([*jni, graph], text=True)
    expected = BrainStepper(net, seed=3, background_hz=[900.,100.], background_weight_mv=18.)
    assert list(map(int, output.split())) == expected.advance(24.).tolist()


def test_bilateral_odor_and_delayed_descending(probe, tmp_path):
    from types import SimpleNamespace
    from export_mobile_brain import export_channels

    net = BrainNetwork(list("abcdef"), np.ones(6), sparse.csr_matrix([
        [0.,0.,180.,0.,110.,0.], [0.,0.,0.,180.,0.,110.],
        [0.,0.,0.,0.,0.,0.], [0.,0.,0.,0.,0.,0.],
        [0.,0.,0.,0.,0.,0.], [0.,0.,0.,0.,0.,0.]]))
    ctx = SimpleNamespace(
        state={"odor_left": np.array([0]), "odor_right": np.array([1])},
        groups={"PDM-DN": np.array([2]), "MDN": np.array([3]), "dVNC_to_A8_A9": np.array([4,5])},
        stepper=lambda seed: BrainStepper(net,seed=seed,background_hz=265.,background_weight_mv=6.))
    steer = {"left":np.array([4]), "right":np.array([5])}
    params = dict(transducer_hz=48000., transducer_kw=dict(beta=1.,tau_s=1.,inhibition_scale=.05))
    export_graph(tmp_path/"brain",net,265.,6.,0)
    export_channels(tmp_path/"channels",ctx,steer,params,0)
    output = compare_channels(probe,tmp_path,ctx,steer,params)
    assert np.all(output[:, :5].sum(axis=0) > 0)


FIXTURE = [(.5,.5)]*3+[(1.,.5)]*15+[(.48,1.)]*12+[(.1,.49)]*8+[(.7,.8)]*18+[(.5,.5)]*10


def compare_channels(probe, directory, ctx, steer, params, indexed=False, *, fixture=FIXTURE, seed=0,
                     expected_factors=None, sensory_trace=None):
    from types import SimpleNamespace
    from run_brain_odor_navigation import BrainLoop
    bridges = ["descending:MDN","premotor:A27h:A6","descending:SEZ-DN1"]
    oracle = BrainLoop(ctx,seed,steer,150.,bridges,params["transducer_hz"],params["transducer_kw"])
    if indexed:
        oracle.brain.enable_indexed_retrieval()
    plan = "".join(f"{l} {r}\n" for l,r in fixture)
    raw = subprocess.check_output([probe,directory/"brain",directory/"channels"],input=plan.encode())
    offset = 0
    rows = []
    for step,(l,r) in enumerate(fixture):
        old = oracle.brain.total_counts.copy()
        out = oracle.descending(step*.001,.001,SimpleNamespace(left_intensity=l,right_intensity=r))
        if sensory_trace is not None:
            sensory_trace.append([(s.adapted, s.drive, s.factor) for s in oracle.transducers])
        if expected_factors is not None:
            assert [s.factor for s in oracle.transducers] == pytest.approx(
                expected_factors[step], rel=0., abs=1e-14)
        side = oracle.steering()
        rows.append([side["left"],side["right"],*(out.get(k,0) for k in bridges)])
        for expected in (np.array(rows[-1],dtype=np.int64),
                         np.array([[s.adapted,s.drive,s.factor] for s in oracle.transducers]),
                         oracle.brain.total_counts-old, oracle.brain.state[4],oracle.brain.state[0]):
            actual = np.frombuffer(raw, expected.dtype, expected.size, offset).reshape(expected.shape)
            np.testing.assert_array_equal(actual,expected)
            offset += expected.nbytes
    assert offset==len(raw)
    return np.array(rows)


def test_local_step98_bilateral_channels(probe,tmp_path):
    from export_mobile_brain import DEFAULT, context, export_channels
    from run_brain_odor_navigation import steering_groups
    if not DEFAULT.exists():
        pytest.skip("requires local step 98 fit and L1EM snapshot")
    ctx,params = context(DEFAULT)
    steer = steering_groups(ctx)
    export_graph(tmp_path/"brain",ctx.network(0),ctx.background_hz,ctx.background_mv,0)
    export_channels(tmp_path/"channels",ctx,steer,params,0)
    compare_channels(probe,tmp_path,ctx,steer,params)


def test_jni_bilateral_odor(jni, probe, tmp_path):
    from types import SimpleNamespace
    from export_mobile_brain import export_channels
    net = BrainNetwork(list("ab"),np.array([1,1]),sparse.csr_matrix([[0.,110.],[90.,0.]]))
    left, right = np.array([0]),np.array([1])
    ctx = SimpleNamespace(
        state={"odor_left":left,"odor_right":right},
        groups={"PDM-DN":left,"MDN":right,"dVNC_to_A8_A9":left},
        stepper=lambda seed: BrainStepper(net,seed=seed,background_hz=265.,background_weight_mv=6.))
    params = dict(transducer_hz=48000.,transducer_kw=dict(beta=1.,tau_s=1.,inhibition_scale=.05))
    steer = {"left":left,"right":right}
    export_graph(tmp_path/"brain",net,265.,6.,0)
    export_channels(tmp_path/"channels",ctx,steer,params,0)
    expected = compare_channels(probe,tmp_path,ctx,steer,params)
    args = [str(x) for values in FIXTURE for x in values]
    raw = subprocess.check_output([*jni,tmp_path/"brain",tmp_path/"channels",*args],text=True)
    np.testing.assert_array_equal(np.fromstring(raw,sep=" ",dtype=int).reshape(-1,5),expected)

def test_indexed_odor_step98(tmp_path):
    from export_mobile_brain import DEFAULT, context, export_channels
    from run_brain_odor_navigation import steering_groups
    if not DEFAULT.exists():
        pytest.skip("requires local Step 98")
    exe = tmp_path/"indexed"
    subprocess.run(["c++", "-std=c++17", "-O3", "-ffp-contract=off",
                    "-DORACLARVA_PROBE_COUNTER", "-DORACLARVA_PROBE_THIN",
                    "native/mobile_brain.cpp", "native/mobile_brain_probe.cpp",
                    "-o", exe], cwd=ROOT, check=True)
    ctx, params = context(DEFAULT)
    steer = steering_groups(ctx)
    export_graph(tmp_path/"brain",ctx.network(0),ctx.background_hz,ctx.background_mv,0)
    export_channels(tmp_path/"channels",ctx,steer,params,0)
    compare_channels(exe,tmp_path,ctx,steer,params,indexed=True)


def test_indexed_full_duration_crosses_counter_boundary(tmp_path):
    exe = tmp_path/'duration'
    subprocess.run(['c++','-std=c++17','-O3','-ffp-contract=off',
                    '-DORACLARVA_PROBE_COUNTER','-DORACLARVA_PROBE_THIN',
                    'native/mobile_brain.cpp','native/mobile_brain_probe.cpp',
                    '-o',exe],cwd=ROOT,check=True)
    net = BrainNetwork(['a','b'],np.array([1,1]),sparse.csr_matrix([[0.,110.],[90.,0.]]))
    path = tmp_path/'brain'
    export_graph(path,net,265.,6.,5)
    oracle = BrainStepper(net,seed=5,background_hz=265.,background_weight_mv=6.)
    oracle.enable_indexed_retrieval()
    chunks = [2**20-1,1,1,1200000-2**20-1]
    plan = ''.join(f'{n} 2 0 130 1 390\n' for n in chunks)
    raw = subprocess.check_output([exe,path], input=plan.encode())
    offset = 0
    for n in chunks:
        counts = oracle.advance(n*.1, {0:130.,1:390.})
        for expected in (counts,*oracle.state[:5]):
            actual = np.frombuffer(raw, expected.dtype, expected.size, offset).reshape(expected.shape)
            np.testing.assert_array_equal(actual,expected)
            offset += expected.nbytes
    assert oracle.step==1200000 and offset==len(raw)
    with pytest.raises(ValueError):
        oracle.advance(100000.)


@pytest.mark.parametrize("indexed", [False, True])
def test_asymmetric_orn_initialization_and_inhibition_edges(probe, tmp_path, indexed):
    """Synthetic onset and recovery with 2 ms and Step 98 time constants."""
    from types import SimpleNamespace
    from export_mobile_brain import export_channels

    if indexed:
        probe = tmp_path / "indexed"
        subprocess.run(["c++", "-std=c++17", "-O3", "-ffp-contract=off",
                        "-DORACLARVA_PROBE_COUNTER", "-DORACLARVA_PROBE_THIN",
                        "native/mobile_brain.cpp", "native/mobile_brain_probe.cpp",
                        "-o", probe], cwd=ROOT, check=True)
    net = BrainNetwork(["L", "R"], np.ones(2), sparse.csr_matrix((2, 2)))
    left, right = np.array([0]), np.array([1])
    ctx = SimpleNamespace(
        state={"odor_left": left, "odor_right": right},
        groups={"PDM-DN": left, "MDN": right, "dVNC_to_A8_A9": left},
        stepper=lambda seed: BrainStepper(net, seed=seed, background_hz=265., background_weight_mv=6.))
    steer = {"left": left, "right": right}
    params = dict(transducer_hz=48000., transducer_kw=dict(beta=1., tau_s=.002, inhibition_scale=.05))
    seed = 17
    export_graph(tmp_path/"brain", net, 265., 6., seed)
    export_channels(tmp_path/"channels", ctx, steer, params, seed)
    # Left factor goes 1 -> 1 (snap above .999) -> .9989 -> 0 -> 1.
    # Right starts below zero, then turns on while left is falling.
    samples = [(.5, -.25), (.49991, 0.), (.499845, .75), (.397, -.1), (.7, .8)]
    output = compare_channels(
        probe, tmp_path, ctx, steer, params, indexed, fixture=samples, seed=seed,
        expected_factors=[(1., 1.), (1., 1.), (.9989, 1.), (0., 0.), (1., 1.)])
    np.testing.assert_array_equal(output[0], np.zeros(5))

    # Full Step 98 time constant. A saturated left receptor loses all odor,
    # while the right receives the complementary step. No body is involved.
    from oraclarva.research_baseline import baseline
    params = baseline()["parameters"]
    export_channels(tmp_path/"channels", ctx, steer, params, seed)
    trace = []
    compare_channels(probe, tmp_path, ctx, steer, params, indexed, seed=seed,
                     fixture=[(1., 0.)] + [(0., 1.)]*9900 + [(1., 0.)], sensory_trace=trace)
    left_state, right_state = np.asarray(trace).transpose(1, 0, 2)
    adapted, drive, factor = left_state.T
    np.testing.assert_array_equal(left_state[0], [1., 0., 1.])
    np.testing.assert_array_equal(drive[1:-1], -adapted[1:-1])
    assert np.all(np.diff(adapted[:-1]) < 0)
    # 0.999**2995 < .05, but the first nonzero target is within the
    # 1e-3 background update deadband. Recovery to unity bypasses it.
    assert adapted[2994] > .05 > adapted[2995]
    assert 0 < 1 + drive[2995]/.05 < .001
    assert np.flatnonzero(factor[1:] > 0)[0] + 1 == 2996
    assert np.flatnonzero(factor[1:] == 1)[0] + 1 == 9899
    assert drive[-1] > .998 and factor[-1] == 1.
    assert np.all(np.diff(right_state[1:-1, 1]) < 0)
    assert right_state[-1, 1] < -.998 and right_state[-1, 2] == 0.


@pytest.mark.parametrize("indexed", [False, True])
def test_recast_cells_reconstruct_all_delayed_channels(tmp_path, indexed):
    """Use the actual host cell reader, including its one-ms pending buffer."""
    from types import SimpleNamespace
    from export_mobile_brain import export_channels
    from run_brain_odor_navigation import BrainLoop

    exe = tmp_path / "cells"
    flags = ["-DORACLARVA_PROBE_COUNTER", "-DORACLARVA_PROBE_THIN"] if indexed else []
    subprocess.run(["c++", "-std=c++17", "-O3", "-ffp-contract=off", *flags,
                    "native/mobile_brain.cpp", "native/recast_cells.cpp", "-o", exe],
                   cwd=ROOT, check=True)
    # Permute file order independently of graph order. Overlap populations so
    # that deduplication across output channels would change the result.
    n = 29
    ids = np.arange(n, dtype="<u4")[::-1].copy()
    net = BrainNetwork([str(i) for i in range(n)], np.ones(n), sparse.csr_matrix((n, n)))
    populations = [np.arange(0, n, 2), np.arange(1, n, 2), np.array([2, 10, 17]),
                   np.arange(n), np.array([0, 1, 10, 28])]
    ctx = SimpleNamespace(
        state={"odor_left": populations[0], "odor_right": populations[1]},
        groups=dict(zip(("MDN", "dVNC_to_A8_A9", "PDM-DN"), populations[2:], strict=True)),
        stepper=lambda seed: BrainStepper(net, seed=seed, background_hz=265., background_weight_mv=18.))
    steer = dict(zip(("left", "right"), populations[:2], strict=True))
    params = dict(transducer_hz=48000., transducer_kw=dict(beta=1., tau_s=1., inhibition_scale=.05))
    seed = 17
    export_graph(tmp_path/"brain", net, 265., 18., seed)
    export_channels(tmp_path/"channels", ctx, steer, params, seed)
    samples = np.asarray(FIXTURE, dtype="<f8")
    raw = subprocess.check_output([exe, tmp_path/"brain", tmp_path/"channels", str(len(samples))],
                                  input=ids.tobytes()+samples.tobytes())
    output = np.frombuffer(raw, dtype="<i8").reshape(len(samples), 5+n)
    assert not output[0].any()
    bridges = ["descending:MDN", "premotor:A27h:A6", "descending:SEZ-DN1"]
    oracle = BrainLoop(ctx, seed, steer, 150., bridges, params["transducer_hz"], params["transducer_kw"])
    if indexed:
        oracle.brain.enable_indexed_retrieval()
    emitted = []
    for tick, (left, right) in enumerate(samples):
        old = oracle.brain.total_counts.copy()
        relay = oracle.descending(tick*.001, .001, SimpleNamespace(left_intensity=left, right_intensity=right))
        emitted.append(oracle.brain.total_counts-old)
        side = oracle.steering()
        np.testing.assert_array_equal(output[tick, :5],
            [side["left"], side["right"], *(relay.get(k, 0) for k in bridges)])
    np.testing.assert_array_equal(output[1:, 5:], np.stack(emitted[:-1])[:, ids])
    by_id = output[:, 5:][:, np.argsort(ids)]
    assert not np.array_equal(by_id, np.stack(emitted))
    for channel, members in enumerate(populations):
        assert output[:, channel].max() > 1
        np.testing.assert_array_equal(by_id[:, members].sum(axis=1), output[:, channel])
