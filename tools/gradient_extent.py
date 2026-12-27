"""Paired spatial scale control for the first B+ retrieval."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from observe_bilateral import DEST, base, prepare


def compare(root, exe, seed, sign):
    def simulate(slope):
        raw = subprocess.check_output([exe, root / f'seed{seed}', '20000', str(sign*slope)])
        x = np.frombuffer(raw, np.float64).reshape(20000, 46)
        if not np.isfinite(x).all():
            raise ValueError('nonfinite trace')
        return x

    with np.load(DEST / f'{seed}_{sign}.npz') as z:
        original = z['trace'][:20000, :46]
    if seed == 0:
        np.testing.assert_array_equal(original, simulate(5000))
    weak = simulate(500)
    np.savez_compressed(DEST / f'weak_{seed}_{sign}.npz', trace=weak)
    def center(x):
        return float(sign * x[-1, 1:39:3].mean() * 1e6)
    row = dict(seed=seed, sign=sign, original=center(original), weak=center(weak))
    print(row, flush=True)
    return row


if __name__ == '__main__':
    if os.environ.get('PYTHONHASHSEED') != '0':
        raise ValueError('set PYTHONHASHSEED=0')
    with tempfile.TemporaryDirectory(dir=DEST) as tmp:
        root = Path(tmp)
        exe = base.build(root, counter=True, thin=True)
        prepare(root)
        with ThreadPoolExecutor(5) as pool:
            jobs = [pool.submit(compare, root, exe, s, k) for s in range(6) for k in (-1, 1)]
            rows = [job.result() for job in jobs]
    delta = np.array([r['weak'] - r['original'] for r in rows]).reshape(6, 2).mean(1)
    stats = dict(delta=delta.tolist(), mean=float(delta.mean()),
                 passed=bool((delta > 0).sum() >= 5 and delta.mean() > 0))
    print(stats)
    (DEST / 'gradient_extent.json').write_text(json.dumps(dict(rows=rows, **stats), indent=2))
