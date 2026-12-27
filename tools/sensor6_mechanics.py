"""Isolate early sensor 6 inputs in temporary native builds."""
import os
import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from relay_crawl import DEST, apply_relay, host

N = 9000
MODES = ('control', 'no_speed', 'no_strain', 'bypass_gate')
FIELDS = ('strain0', 'speed0', 'strain1', 'speed1', 'activation', 'gate',
          'forward', 'both', 'current_nA', 'activation0', 'activation1')


def build(root, instrument=None):
    original = host.ROOT
    native = root / 'native'
    native.mkdir()
    for path in (original / 'native').iterdir():
        if path.suffix in ('.cpp', '.hpp', '.h', '.inc'):
            shutil.copyfile(path, native / path.name)
    header = native / 'mobile_feedback.hpp'
    source = header.read_text()
    start = source.index('        both = std::min')
    end = source.index('      if (i == 0', start)
    header.write_text('#include <cstdlib>\n' + source[:start] + """
        if (i==2) {
          mech[2*side]=strain;
          mech[2*side+1]=speed;
        }
        both = std::min(both, (i==2 && mode==2 ? 0. : std::max(0., strain-strain0_) * strain_gain_) +
                              (i==2 && mode==1 ? 0. : std::max(0., speed-rate0_) * rate_gain_));
      }
      const double use_gate = i==2 && mode==3 ? 1. : gate;
      if (i==2) {
        mech[4]=tension[i]; mech[5]=use_gate; mech[6]=forward; mech[7]=both;
        mech[8]=std::max(0., both * use_gate * forward * maximum_ - adaptation_[i])*1e9;
      }
      Drive(i, both * use_gate * forward, external);
""" + source[end:])
    header.write_text(header.read_text().replace('  void Sample(', '''
  std::array<double,11> mech{};
  int mode = std::atoi(std::getenv("SENSOR6_MODE"));
  void Sample('''))
    loop = native / 'research_loop.hpp'
    loop.write_text(loop.read_text().replace('    muscles_.Step(spikes,', '''
    const auto act = muscles_.bilateral_activation();
    feedback_.mech[9]=act[2][0]; feedback_.mech[10]=act[2][1];
    muscles_.Step(spikes,''').replace('  friend class ContinuousExperience;', '''
  friend class ContinuousExperience;
 public:
  const auto& probe() const { return feedback_.mech; }
 private:'''))
    driver = native / 'relay_crawl.cpp'
    driver.write_text(driver.read_text().replace('    const auto row=loop.Step(.5,0.,0.);', '''
    const auto row=loop.Step(.5,0.,0.);
    std::cout.write(reinterpret_cast<const char*>(loop.probe().data()),11*sizeof(double));'''))
    if instrument is not None:
        instrument(native)
    host.ROOT = root
    try:
        return host.build(root, driver='relay_crawl')
    finally:
        host.ROOT = original


def run(exe, folder, mode):
    raw = subprocess.check_output([exe, folder, str(N)], env=dict(os.environ, SENSOR6_MODE=str(mode)))
    a = np.frombuffer(raw, dtype=[('mech', '<f8', 11), ('trace', '<f8', 46), ('events', 'u1', 44)]).reshape(N)
    m, x, y = a['mech'], a['trace'], a['events']
    np.testing.assert_array_equal(x[:, 39:45], y[:, 13:19])
    np.testing.assert_allclose(m[:, 4], m[:, 9:].min(axis=1), atol=1e-15)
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
        exe = build(root)
        with ThreadPoolExecutor(2) as pool:
            results = list(pool.map(lambda mode: run(exe, folder, mode), range(len(MODES))))
    out = DEST / 'early_sensor'
    out.mkdir(exist_ok=True)
    with np.load(out / 'control.npz') as z:
        for arr, field in zip(results[0][1:], ('trace', 'events')):
            np.testing.assert_array_equal(arr, z[field][:N])
    for name, (m, x, y) in zip(MODES, results):
        np.savez_compressed(out / ('mechanics_' + name + '.npz'), trace=x, events=y, mech=m, fields=FIELDS)
        print(name, {i: np.flatnonzero(y[:, i]).tolist() for i in (6, 14, 15)})
        print('first nonzero', [np.flatnonzero(v)[:1].tolist() for v in m.T])
        print('first event difference', np.flatnonzero((y != results[0][2]).any(axis=1))[:1])
        print('4530', m[4530])


if __name__ == '__main__':
    main()
