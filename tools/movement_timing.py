"""First differing closed-loop tick between reciprocal training histories."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import order_movement as order

DEST = order.DEST.parent / "movement_timing98"


def compare(a, b):
    if a.shape != (20000, 53) or b.shape != a.shape:
        raise ValueError("expected two complete 20 s traces")
    def first(mask):
        ids = np.flatnonzero(mask)
        return int(ids[0]) if ids.size else None
    delta = a != b
    distance = np.linalg.norm((a[:, :39]-b[:, :39]).reshape(-1, 13, 3), axis=2)
    return dict(xyz=first(delta[:, :39].any(1)), micron=first((distance >= 1e-6).any(1)),
                wave=first(delta[:, 39:45].any(1)), cast=first(delta[:, 51:].any(1)),
                **{name: first(delta[:, i]) for i, name in
                   enumerate(('left','right','mdn','forward','pdm'), 46)})


def run(job):
    exe, work, seed, group, sign, expected = job
    raw = subprocess.check_output([exe, work, str(sign*5000)])
    trace = np.frombuffer(raw, dtype=np.float64).reshape(20000, 53)
    if not np.isfinite(trace).all() or order.displacement_y_um(trace) != expected['y_um']:
        raise ValueError('trajectory mismatch')
    np.testing.assert_array_equal(np.flatnonzero(trace[:, 45]), expected['casts_ms'])
    np.testing.assert_array_equal(trace[:, 45], trace[:, 51:].any(1))
    with (DEST/f'{seed}-{group}-{sign}.npz').open('xb') as stream:
        np.savez_compressed(stream, trace=trace)
    print(seed, group, sign, flush=True)


def jobs(root, exe, params):
    learned = order.learned
    state = learned.cond._S
    for seed in range(6):
        folder = order.ROOT/'data/local/research98'/f'seed{seed}'
        spec = order.verify(folder)
        ref = json.loads((order.DEST/f'{seed}.json').read_text())
        if ref['seed'] != seed or spec['seed'] != seed:
            raise ValueError('seed mismatch')
        for group in ('A+', 'B+'):
            work = root/f'{seed}-{group}'
            work.mkdir()
            for name in spec['files']:
                if name not in ('brain.olb','brain.orn'):
                    shutil.copyfile(folder/name, work/name)
            x, y = state['odor_a'], state['odor_b']
            if group == 'B+':
                x, y = y, x
            plastic, stripped = learned.cond.train(learned._C['ctx'].network(seed), x, y,
                                                   'paired', seed, reward_second=True)
            with np.load(order.DEST.parent/'reward_order98'/f'{seed}-{group}.npz') as saved:
                np.testing.assert_array_equal(plastic.km, saved['trained'])
                np.testing.assert_array_equal(plastic.km_initial, saved['naive'])
            order.export_snapshot(work/'brain.olb', learned._C, params, seed, plastic, stripped)
            for sign in (1, -1):
                expected, = [r for r in ref['rows'] if (r['group'],r['odor'],r['sign']) == (group,'A',sign)]
                yield exe, work, seed, group, sign, expected


def report():
    rows = []
    for seed in range(6):
        for sign in (1, -1):
            with np.load(DEST/f'{seed}-A+-{sign}.npz') as a, np.load(DEST/f'{seed}-B+-{sign}.npz') as b:
                rows.append(dict(seed=seed, sign=sign, **compare(a['trace'], b['trace'])))
    return rows


if __name__ == '__main__':
    if os.environ.get('PYTHONHASHSEED') != '0':
        raise ValueError('Set PYTHONHASHSEED=0')
    DEST.mkdir(exist_ok=True)
    ref, _, _ = order.load_reference()
    order.setup(ref['fit'], ref['parameters'])
    with tempfile.TemporaryDirectory(dir=DEST) as tmp:
        root = Path(tmp)
        exe = order.build(root, driver='research_timing')
        with ThreadPoolExecutor(3) as pool:
            list(pool.map(run, jobs(root, exe, ref['parameters'])))
    (DEST/'report.json').write_text(json.dumps(report(), indent=2))


def summarize(rows):
    expected = {(seed, sign) for seed in range(6) for sign in (-1, 1)}
    if len(rows) != 12 or {(r['seed'], r['sign']) for r in rows} != expected:
        raise ValueError('expected six complete mirrored pairs')
    result = {}
    for key in ('xyz', 'micron', 'wave', 'left', 'right', 'mdn', 'forward', 'pdm'):
        early = [r['seed'] for r in rows if r[key] is not None and
                 (r['cast'] is None or r[key] < r['cast'])]
        times = [r[key] for r in rows if r[key] is not None]
        result[key] = dict(observed=len(times), median_ms=float(np.median(times)) if times else None,
                           before_cast=len(early), both_signs=sum(early.count(s)==2 for s in range(6)))
    result['cast_observed'] = sum(r['cast'] is not None for r in rows)
    return result
