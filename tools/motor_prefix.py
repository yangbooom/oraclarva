"""Diagnose first control divergence only, without advancing a body."""
import json
import subprocess
import tempfile
from pathlib import Path
import numpy as np
from movement_timing import DEST, compare, order


def run(exe, seed, sign):
    folder = order.ROOT/'data/local/research98'/f'seed{seed}'
    if order.verify(folder)['seed'] != seed:
        raise ValueError('seed mismatch')
    with np.load(DEST/f'{seed}-A+-{sign}.npz') as a, np.load(DEST/f'{seed}-B+-{sign}.npz') as b:
        pair = np.stack([a['trace'], b['trace']], axis=1)
    if not np.isfinite(pair).all() or pair.dtype != np.float64:
        raise ValueError('invalid trace')
    expected = compare(pair[:, 0], pair[:, 1])
    raw = subprocess.check_output([exe, folder], input=pair.tobytes())
    values = list(map(int, raw.split()))
    if len(values) != 21 or values[4] != (-1 if expected['xyz'] is None else expected['xyz']):
        raise ValueError('prefix mismatch')
    times = dict(zip(('controls','thorax','abdominal','motor','xyz'), values[:5]))
    if times['xyz'] >= 0 and not 0 <= times['controls'] <= times['xyz']:
        raise ValueError('missing control difference')
    masks = values[5:]
    driver = classify(masks) if times['controls'] >= 0 else None
    return dict(seed=seed, sign=sign, cast=expected['cast'], **times,
                driver=driver, mismatch=masks)


def classify(masks):
    # Mask bit set selects B+. Mismatch bit 0 rejects A+, bit 1 rejects B+.
    if len(masks) != 16 or masks[0]!=2 or masks[-1]!=1 or not set(masks) <= {1,2,3}:
        raise ValueError('invalid reference mismatch')
    for i, name in enumerate(('steer','mdn','forward','pdm')):
        if all(v == (1 if m & (1<<i) else 2) for m,v in enumerate(masks)):
            return name
    return 'mixed'


if __name__ == '__main__':
    with tempfile.TemporaryDirectory() as tmp:
        exe = order.build(Path(tmp),driver='motor_prefix')
        rows = [run(exe,s,k) for s in range(6) for k in (1,-1)]
    (DEST/'motor_factorial.json').write_text(json.dumps(rows,indent=2))
    for r in rows:
        print(*r.values())
