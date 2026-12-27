"""Static clock-source invariants and archived spikes. No dynamic replay."""
from pathlib import Path
import json
import tarfile
import numpy as np

base=Path(__file__).resolve().parents[1]/'data'
local=base/'local/l1em_public_connectome'
runs=local/'runs/control/mujoco_v1'
for s in range(6):
    p=base/f'local/research98/seed{s}'
    lines=(p/'axial').read_text().splitlines()
    links=[v.split() for v in lines if v.startswith('synapse ')]
    for i in ('3','25'):
        assert [v for v in links if v[2]==i]==[['synapse','2',i,'1.8e-09','excitatory','0']]
    bridge=(p/'axial.bridge').read_text().splitlines()
    assert [v.split()[0] for v in bridge[:3]]==['2','18','43']
    assert bridge[-1].split()==list(map(str,range(13,19)))
    cast=(p/'cast').read_text().splitlines()
    for line in cast[6:12]+cast[18:30]:
        a=line.split()
        assert len(a)==int(a[1])+2 and all(int(j)>=44 for j in a[2:])
    assert (p/'axial.feedback').read_text().splitlines()[2].split()==list(map(str,range(4,12)))
for pat in ('touch_reignition98/*_original.npz','shared_pair_clock98/*-split.npz',
            'shared_pair_clock98/*-shared.npz','shared_conductance98/*.npz'):
    paths=sorted(runs.glob(pat))
    assert len(paths)==6
    rows=[]
    for p in paths:
        with np.load(p) as archive:
            e=archive['events']
        assert e.shape==(40000,344)
        if 'original' in pat or 'split' in pat:
            np.testing.assert_array_equal(e[:,3],e[:,25])
        np.testing.assert_array_equal(np.flatnonzero(e[:,2])+3,np.flatnonzero(e[:,25]))
        rows.append([int(e[:,i].sum()) for i in (2,3,25,43)]+[int((e[:,25]!=e[:,43]).sum())])
    print(pat,'MDN Pair1 A18b SEZ mismatched A18b/SEZ',np.sum(rows,axis=0))
with tarfile.open(local/'l1em-public-snapshot-2026-11-25.tar') as arc:
    raw=json.load(arc.extractfile('annotations_for_skeletons.json'))
def members(name):
    tag,=[i for i,v in raw['annotations'].items() if v==name]
    return {i for i,v in raw['skeletons'].items() if any(str(a['id'])==tag for a in v)}
data=json.loads((local/'compiled/l1em_connectome_v0.json').read_text())
cells={r['skid']:r for r in data['neurons']}
brain={i for i,n in cells.items() if n['winding_2023']}
mdn=members('MDNs')
for group in [members('Pair1'),{'4542433','4727546'}]:
    assert not group&brain
    print([(k,cells[k]['name']) for k in sorted(group)])
    for i in sorted(mdn):
        print(i,[(e['post'],sum(e['contacts_by_confidence'])) for e in data['edges']
                 if e['pre']==i and e['post'] in group])
motors=json.loads((base/'neuromuscular/l1_neural_muscle_identity_v2.json').read_text())['mappings']
a1={m['source_node_id'].split(':')[1] for m in motors if m['segment']=='A1'}
for g in [mdn,members('GDLs'),members('A27h'),a1]:
    print('group size, brain overlap',len(g),len(g&brain))
    if len(g)<=4:
        print([cells[k]['name'] for k in sorted(g)])
