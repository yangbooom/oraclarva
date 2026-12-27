"""Twelve-second, single-worker screen of the A2 or A3 bilateral activation derivative."""
import argparse
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from sensor6_mechanics import DEST, apply_relay, build, host
from sensor6_steering import patch

N = 12000
OUT = DEST / 'recruitment'


def instrument(native, segment=3):
    assert segment in (2, 3)
    loop = native/'research_loop.hpp'
    patch(loop, '    const auto spikes = axial_.StepWithFeedback', '''
    feedback_.activation = muscles_.bilateral_activation()[2];
    const auto spikes = axial_.StepWithFeedback''')
    h = native/'mobile_feedback.hpp'
    patch(h, '  std::array<double,11> mech{};', '''
  std::array<double,11> mech{};
  std::array<double,2> activation{}, last{};
''')
    patch(h, '      const double use_gate = i==2 && mode==3 ? 1. : gate;', '''
      double use_gate = gate;
      if (i==2) {
        use_gate = std::max(0., std::min(activation[0]-last[0],activation[1]-last[1]))/0.002773923322852201;
        last=activation;
      }''')


    if segment == 2:
        patch(loop, 'activation = muscles_.bilateral_activation()[2]', 'activation = muscles_.bilateral_activation()[1]')
        patch(loop, 'act[2][0]', 'act[1][0]')
        patch(loop, 'act[2][1]', 'act[1][1]')
        patch(h, '/0.002773923322852201;', '/0.003072194200485434;')
        assert h.read_text().count('i==2') == 5
        h.write_text(h.read_text().replace('i==2', 'i==1'))


def run(exe, folder, seed, segment=3, out=OUT):
    source = host.ROOT / f'data/local/research98/seed{seed}'
    assert host.verify(source)['seed'] == seed
    shutil.copytree(source, folder)
    apply_relay(folder)
    rows = (folder/'muscles.map').read_text().splitlines()
    first = 22 + int(rows[20])
    rise = [float(row.split()[5]) for row in rows[first:first+348] if row.split()[1]==str(segment-1)]
    assert len(rise) == 58 and set(rise) == {0.002773923322852201 if segment == 3 else 0.003072194200485434}
    raw = subprocess.check_output([exe, folder, str(N)], env=dict(os.environ, SENSOR6_MODE='0'))
    a = np.frombuffer(raw, dtype=[('mech', '<f8', 11), ('trace', '<f8', 46), ('events', 'u1', 44)]).reshape(N)
    m, x, y = a['mech'], a['trace'], a['events']
    np.testing.assert_array_equal(x[:, 39:45], y[:, 13:19])
    delta = np.diff(m[:,9:11], axis=0, prepend=np.zeros((1,2)))
    np.testing.assert_allclose(m[:,5], np.maximum(0., delta.min(axis=1))/rise[0], atol=1e-13)
    assert np.isfinite(x).all() and np.isfinite(m).all() and m[:,5].max() <= 1.
    np.savez_compressed(out/f'seed{seed}.npz', trace=x, events=y, mech=m)
    with np.load(DEST/f'seed{seed}.npz') as ref:
        np.testing.assert_array_equal(np.flatnonzero(x[:,45]), ref['casts'][ref['casts']<N])
        old = ref['events'][:N]
        diff = np.flatnonzero((old != y).any(axis=1))
        if diff.size:
            np.testing.assert_array_equal(np.flatnonzero(old[diff[0]] != y[diff[0]]), [segment+3])
        print(seed, 'first diff', diff[:1], flush=True)
        for e in (old, y):
            print({i:np.flatnonzero(e[:,i]).tolist() for i in (segment+3,13,14,15,16,17)}, flush=True)


def report(segment=3, out=OUT):
    for arm in (DEST, out):
        totals = np.zeros((4, 4), dtype=int)
        for seed in range(6):
            with np.load(arm/f'seed{seed}.npz') as z:
                y = z['events'][:N]
            times = {k: np.flatnonzero(y[:, k]) for k in (segment+3,13,14,15,16,17)}
            first = [int(times[k][0]) if times[k].size else None for k in (segment+3,segment+12,segment+11)]
            print(arm.name, seed, first, end=' ')
            for col, k in enumerate((17,16,15,14)):
                lags = []
                for start in times[k]:
                    if start+900 >= N:
                        totals[col,3] += 1
                        continue
                    later = times[k-1][times[k-1] > start]
                    lag = int(later[0]-start) if later.size else None
                    lags.append(lag)
                    category = 2 if lag is None or lag>900 else int(lag>=300)
                    totals[col, category] += 1
                print(lags, end=' ')
            print()
        print('early, valid, late/missing, censored', totals)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--segment', type=int, choices=(2, 3), default=3)
    segment = parser.parse_args().segment
    out = OUT if segment == 3 else DEST/'recruitment_a2'
    out.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        exe = build(root, lambda native: instrument(native, segment))
        for seed in range(6):
            run(exe, root/str(seed), seed, segment, out)
    report(segment, out)
