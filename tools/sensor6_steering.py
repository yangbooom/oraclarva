"""A3 direct steering versus crossed relaxation, in an isolated 2x2 build."""
import os
import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from sensor6_mechanics import DEST, FIELDS, N, apply_relay, build, host

MODES = ('control', 'no_direct', 'no_relax', 'neither')
ALL = FIELDS + ('due0', 'due1', 'cast0', 'cast1', 'motors0', 'motors1', 'impulse0', 'impulse1')


def patch(path, old, new):
    s = path.read_text()
    assert s.count(old) == 1, old
    path.write_text(s.replace(old, new))


def instrument(native):
    patch(native/'mobile_feedback.hpp', 'double,11> mech', 'double,19> mech')
    patch(native/'relay_crawl.cpp', '11*sizeof(double)', '19*sizeof(double)')
    patch(native/'mobile_cast.hpp', '    Currents axial;', '    std::array<bool,2> due{};\n    Currents axial;')
    cpp = native/'mobile_cast.cpp'
    patch(cpp, '  Frame frame;', '''  Frame frame;
  static const int cuts = std::atoi(std::getenv("A3_CUTS"));
  frame.due = {due_[4],due_[5]};''')
    patch(cpp, 'if (!due_[i]) continue;', 'if (!due_[i] || (i>=4 && (cuts&1))) continue;')
    patch(cpp, 'if (cast_[side]) frame.impulse', 'if (cast_[side] && !(seg==2 && (cuts&2))) frame.impulse')
    patch(native/'research_loop.hpp', '    const auto act = muscles_.bilateral_activation();', '''
    for (int side=0; side<2; ++side) {
      feedback_.mech[11+side]=frame.due[side];
      feedback_.mech[13+side]=frame.cast[side];
      feedback_.mech[15+side]=std::count_if(spikes.begin(),spikes.end(),[side](auto id){
        return id>=std::size_t(94+25*side) && id<std::size_t(119+25*side);
      });
      feedback_.mech[17+side]=frame.impulse[2][side];
    }
    const auto act = muscles_.bilateral_activation();''')


def run(exe, folder, mode):
    env = dict(os.environ, SENSOR6_MODE='0', A3_CUTS=str(mode))
    raw = subprocess.check_output([exe, folder, str(N)], env=env)
    a = np.frombuffer(raw, dtype=[('mech', '<f8', len(ALL)), ('trace', '<f8', 46), ('events', 'u1', 44)]).reshape(N)
    m, x, y = a['mech'], a['trace'], a['events']
    np.testing.assert_array_equal(x[:, 39:45], y[:, 13:19])
    np.testing.assert_array_equal(x[:, 45], m[:, 13:15].max(axis=1))
    if mode & 2:
        assert not m[:, 17:].any()
    assert np.isfinite(x).all() and np.isfinite(m).all()
    return m, x, y


def main():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        source = host.ROOT / 'data/local/research98/seed0'
        assert host.verify(source)['seed'] == 0
        folder = root / 'bundle'
        shutil.copytree(source, folder)
        apply_relay(folder)
        for side, row in enumerate((folder/'cast').read_text().splitlines()[10:12]):
            assert list(map(int, row.split()[2:])) == list(range(94+25*side, 119+25*side))
        exe = build(root, instrument)
        with ThreadPoolExecutor(2) as pool:
            results = list(pool.map(lambda mode: run(exe, folder, mode), range(len(MODES))))
    out = DEST / 'early_sensor'
    with np.load(out / 'mechanics_control.npz') as z:
        for arr, field in zip(results[0], ('mech', 'trace', 'events')):
            np.testing.assert_array_equal(arr[:, :z[field].shape[1]], z[field])
    for name, (m, x, y) in zip(MODES, results):
        np.savez_compressed(out / ('steering_' + name + '.npz'), trace=x, events=y, mech=m, fields=ALL)
        print(name, {i: np.flatnonzero(y[:, i]).tolist() for i in (6, 14, 15)})
        print({ALL[i]:np.flatnonzero(m[:, i])[:6].tolist() for i in range(9, len(ALL))})


if __name__ == '__main__':
    main()
