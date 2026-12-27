"""Single-reset omission in a temporary native build, with archived prefix checks."""
import os
import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from relay_crawl import DEST, apply_relay, host

N = 34000
FLAG = 'ORACLARVA_OMIT_FIRST_A3'


def build(root):
    original = host.ROOT
    native = root / 'native'
    native.mkdir()
    for path in (original / 'native').iterdir():
        if path.suffix in ('.cpp', '.hpp', '.h', '.inc'):
            shutil.copyfile(path, native / path.name)
    header = native / 'mobile_feedback.hpp'
    source = header.read_text()
    reset = 'adaptation_[i] = std::max(adaptation_[i], maximum_ * (i < 6 ? fraction_ : recovery_fraction_));'
    assert source.count(reset) == source.count('void Adapt(') == 1
    source = source.replace('void Adapt(', f'bool omit_first_ = std::getenv("{FLAG}") != nullptr;\n  void Adapt(')
    header.write_text('#include <cstdlib>\n' + source.replace(reset, '{ if (i==2 && omit_first_) { omit_first_=false; continue; } ' + reset + ' }'))
    host.ROOT = root
    try:
        return host.build(root, driver='relay_crawl')
    finally:
        host.ROOT = original


def run(exe, folder, omit):
    env = os.environ.copy()
    env.pop(FLAG, None)
    if omit:
        env[FLAG] = '1'
    raw = subprocess.check_output([exe, folder, str(N)], env=env)
    a = np.frombuffer(raw, dtype=[('trace', '<f8', 46), ('events', 'u1', 44)]).reshape(N)
    x, y = a['trace'], a['events']
    np.testing.assert_array_equal(x[:, 39:45], y[:, 13:19])
    assert np.isfinite(x).all()
    return x, y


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
            results = list(pool.map(lambda omit: run(exe, folder, omit), (False, True)))
    out = DEST / 'early_sensor'
    out.mkdir(exist_ok=True)
    for name, (x, y) in zip(('control', 'omit'), results):
        np.savez_compressed(out / (name + '.npz'), trace=x, events=y)
        print(name, {i: np.flatnonzero(y[:, i]).tolist() for i in (5, 6, 13, 14, 15, 17)})
        for i in (15, 14):
            target = np.flatnonzero(y[:, i-1])
            lags = []
            for start in np.flatnonzero(y[:-900, i]):
                following = target[target > start]
                lags.append(int(following[0]-start) if following.size else None)
            print(i, lags)
    x, y = results[0]
    until = np.flatnonzero(y[:, 6])[0] + 1
    for a, b in zip(*results):
        np.testing.assert_array_equal(a[:until], b[:until])
        print('first difference', np.flatnonzero((a != b).any(axis=1))[:1])
    with np.load(DEST / 'seed0.npz') as z:
        np.testing.assert_array_equal(y, z['events'][:N])
        np.testing.assert_array_equal((x[::10, :39].reshape(-1, 13, 3)[:, :, :2]*1e6).astype('f4'), z['nodes_um'][:N//10])
        np.testing.assert_array_equal(np.flatnonzero(x[:, 45]), z['casts'][z['casts'] < N])


if __name__ == '__main__':
    main()
