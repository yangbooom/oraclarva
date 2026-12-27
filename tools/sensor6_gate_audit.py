"""Compare simultaneous bilateral muscle recruitment and wall motion on archived poses."""
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'data/local/l1em_public_connectome/runs/control/mujoco_v1/relay_crawl98/early_sensor'


def audit(name):
    with np.load(OUT / f'steering_{name}.npz') as z:
        cols = dict(zip(z['fields'], z['mech'].T, strict=True))
        start = int(np.flatnonzero(z['events'][:, 15])[0])
    a = np.column_stack([cols['activation0'], cols['activation1']])
    change = np.diff(a, axis=0, prepend=np.zeros((1, 2)))
    d = np.maximum(0., change.min(axis=1))
    speed = np.minimum(cols['speed0'], cols['speed1'])
    gate = cols['gate']
    np.testing.assert_allclose(gate, np.minimum(1., 1000*a.min(axis=1)), atol=1e-14)
    rows = (ROOT/'data/local/research98/seed0/muscles.map').read_text().splitlines()
    first = 22 + int(rows[20])
    rise = [float(row.split()[5]) for row in rows[first:first+348]
            if len(row.split()) == 8 and row.split()[1]=='2' and row.split()[0].isdigit() and 94 <= int(row.split()[0]) <= 143]
    assert len(set(rise)) == 1 and len(rise) == 58
    assert d.max() <= rise[0] + 1e-14
    # Continuous diagnostic, no threshold, adaptation, or feedback into the trajectory.
    drive = d / rise[0] * cols['both'] * cols['forward']
    print(name, 'A3', start, 'dA@4530', change[4530], 'rise', rise[0])
    for key, mask in [('saturated', gate == 1), ('saturated_wall', (gate == 1) & (cols['both'] == 1)),
                      ('both_shortening', speed > 0), ('recruitment_wall', drive > 0),
                      ('recruitment_shortening', (d > 0) & (speed > 0))]:
        window = mask[start:start+329]
        print(key, int(mask[:start].sum()), int(window.sum()), np.flatnonzero(window)[:1])
    print('drive before, first positive after, peak after', drive[:start].max(),
          drive[start:][drive[start:] > 0][0], drive[start:start+329].max())


if __name__ == '__main__':
    for condition in ('control', 'no_direct', 'no_relax', 'neither'):
        audit(condition)
