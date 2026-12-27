"""Inspect frozen recall edges and brain readouts from local files only."""
import json
from pathlib import Path
import struct
import numpy as np

root = Path(__file__).resolve().parents[1] / 'data/local'
local = root / 'l1em_public_connectome'
runs = local / 'runs/control/mujoco_v1'
data = json.loads((local/'compiled/l1em_connectome_v0.json').read_text())
cells = [r for r in data['neurons'] if r['winding_2023']]
idx = {n['skid']: i for i,n in enumerate(cells)}
contacts = {(idx[r['pre']],idx[r['post']]):sum(r['contacts_by_confidence'])
            for r in data['edges'] if r['pre'] in idx and r['post'] in idx}
src = {2714,2757}
assert [cells[i]['skid'] for i in sorted(src)] == ['17379420','17537254']
groups = {}
for seed in range(6):
    with (root/f'research98/seed{seed}/brain.orn').open('rb') as f:
        assert struct.unpack('<8sI4d',f.read(44))[:2] == (b'OLORN001',seed)
        for name in ['odorL','odorR','left','right','MDN','forward','PDM']:
            size, = struct.unpack('<I',f.read(4))
            group = set(struct.unpack(f'<{size}I',f.read(4*size)))
            assert groups.setdefault(name, group) == group
cut = {(i,j) for i,j in contacts if i in src and j in groups['forward']}
assert len(cut) == 4
targets = {j for i,j in cut}
out = {(i,j) for i,j in contacts if i in targets}
weights = {e: set() for e in out | cut}
for seed in range(6):
    for slot in (1,2):
        for odor in 'AB':
            with (runs/f'cross_square98/{seed}-{slot}-{odor}+.olb').open('rb') as f:
                tag,n,m,s,*_ = struct.unpack('<8sIIIdd',f.read(36))
                assert (tag,n,s) == (b'OLBRAIN1',len(cells),seed)
                p = np.fromfile(f,'<u4',n+1)
                j = np.fromfile(f,'<u2',m)
                w = np.fromfile(f,'<f8',m)
            for i in src | targets:
                row = dict(zip(j[p[i]:p[i+1]].tolist(),w[p[i]:p[i+1]].tolist()))
                expected = {b for a,b in (out if i in targets else cut) if a==i}
                assert expected == (set(row) if i in targets else set(row)&groups['forward'])
                for b in expected:
                    assert row[b] and np.isfinite(row[b])
                    weights[i,b].add(round(row[b],6))
for i,j in sorted(weights):
    print('cut' if (i,j) in cut else 'out',i,j,cells[j]['skid'],cells[j]['name'],
          contacts[i,j],sorted(weights[i,j]),[k for k,g in groups.items() if j in g])
