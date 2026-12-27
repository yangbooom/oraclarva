"""Offline, full-resolution Step 98 scoring for the six event150 uniform traces."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from score_boundary_crawl import report
from track_d_native import N, d, extract, metrics

DEST = d.STEP.parent / 'event150_98'


def score_trace(seed, trace, initial):
    if trace.shape != (N, 46):
        raise ValueError(f'seed {seed}: expected {(N, 46)}, got {trace.shape}')
    arrays, lengths, center, heading = extract(trace)
    if np.any(lengths <= 0):
        raise ValueError(f'seed {seed}: nonpositive segment length')
    row = metrics(seed, initial, arrays, lengths, center, heading)
    # Recheck event counts, cycle exclusions and coverage on the usual 10 ms export.
    # Decisions above use the original 1 ms lengths and coordinates.
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / 'check.npz'
        np.savez(path, **arrays)
        residual = d.check_trace(row, path)
    return row, residual


def score(folder):
    ref = json.loads(d.STEP.read_text())
    original = sorted(ref['runs'], key=lambda row: row['seed'])
    for row in original:
        d.check_trace(row)
    rows, audit = [], []
    for seed in range(6):
        path = folder / f'{seed}.npz'
        with np.load(path, allow_pickle=False) as z:
            if 'seed' in z and z['seed'].item() != seed:
                raise ValueError(f'wrong seed in {path}')
            trace = z['trace']
        # Construct only the initial pose used for signed speed. No simulation steps.
        larva, _ = d.crawl.nav.make_larva(dict(ref['parameters'], seed=seed))
        initial = larva.body.mujoco.node_positions_m()[:, :2]*1e6
        row, residual = score_trace(seed, trace, initial)
        rows.append(row)
        audit.append(dict(seed=seed, sha256=d.digest(path), speed_residual_um_s=residual))
    return dict(original=report(original), candidate=report(rows), runs=rows, audit=audit)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--folder', type=Path, default=DEST)
    parser.add_argument('--no-write', action='store_true', help='print only, for archive checks')
    args = parser.parse_args()
    result = score(args.folder)
    if not args.no_write:
        (args.folder/'verified.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    for row in result['runs']:
        print(row['seed'], row['all_cycles'], row['rejection_reasons'])
    print('original', result['original'])
    print('candidate', result['candidate'])


if __name__ == '__main__':
    main()
