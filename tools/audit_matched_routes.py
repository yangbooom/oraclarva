"""Read frozen OLBs to identify transmission routes from differentially updated MBONs."""
from pathlib import Path
from collections import Counter
import json
import struct
import hashlib
import numpy as np
from scipy.sparse import csr_matrix

root = Path(__file__).resolve().parents[1]/'data/local'
local = root/'l1em_public_connectome'
runs = local/'runs/control/mujoco_v1'
folder = runs/'matched_training98'
meta = json.loads((runs/'crossed_weights98/manifest.json').read_text())
data = json.loads((local/'compiled/l1em_connectome_v0.json').read_text())
cells = [n for n in data['neurons'] if n['winding_2023']]
ids = {n['skid']:i for i,n in enumerate(cells)}
kc,mb = [[ids[i] for i in meta[k]] for k in ('kc','mbon')]


def graph(seed, slot, label, omitted=False):
    d = folder/'omission' if omitted else folder
    p = d/f'{seed}-{slot}-{label}.olb'
    hashes = [r['graph'] for r in json.loads((d/f'{seed}.json').read_text())
              if r['slot']==slot and r['group']==label]
    assert len(hashes)==4 and set(hashes)=={hashlib.sha256(p.read_bytes()).hexdigest()}
    with p.open('rb') as f:
        tag,n,m,s,*_ = struct.unpack('<8sIIIdd', f.read(36))
        assert (tag,n,s)==(b'OLBRAIN1',len(cells),seed)
        ptr = np.fromfile(f,'<u4',n+1)
        col = np.fromfile(f,'<u2',m)
        val = np.fromfile(f,'<f8',m)
    return csr_matrix((val,col,ptr),shape=(n,n))


def routes(seed, order, arm):
    slot=order.index(arm[0])+1
    w=graph(seed,slot,arm)
    z=graph(seed,slot,arm,True)
    a=graph(seed,3-slot,('B+' if arm=='A+' else 'A+'),True)
    assert (a!=z).nnz==0
    delta=(z-w)[kc][:,mb].toarray()
    assert np.count_nonzero(delta)==(w!=z).nnz
    with (root/f'research98/seed{seed}/brain.orn').open('rb') as f:
        assert struct.unpack('<8sI4d',f.read(44))[:2]==(b'OLORN001',seed)
        groups={}
        for name in ['oL','oR','L','R','MDN','F','PDM']:
            groups[name]=set(np.fromfile(f,'<u4',struct.unpack('<I',f.read(4))[0]).tolist())
    steer=groups['L']|groups['R']
    change={i:abs(delta[:,j]).sum() for j,i in enumerate(mb) if np.any(delta[:,j])}
    direct={};via={}
    for i in change:
        d=set(w[i].indices)
        assert not d&groups['PDM']
        for j in d&steer:
            direct[i,int(j)]=w[i,j]
        for j in d-{i}:
            for k in set(w[j].indices)&groups['PDM']-{j,i}:
                via[i,int(j),int(k)]=w[i,j]*w[j,k]
    return change,direct,via


if __name__=='__main__':
    for arm in ('B+','A+'):
        rows=[routes(s,o,arm) for s in range(6) for o in ('AB','BA')]
        print(arm,'changed, direct, via', [tuple(map(len,row)) for row in rows])
        for j in range(3):
            c=Counter(k for row in rows for k in row[j])
            print(j,len(c),[k for k in c if c[k]==12])
        total=Counter()
        for a,_,_ in rows:
            total.update(a)
        for i,m in total.most_common(12):
            print(i,cells[i]['name'],round(float(m),2),
                  sorted({j for _,d,_ in rows for k,j in d if k==i}),
                  sorted({j for _,_,v in rows for k,j,l in v if k==i}))
        shared = [set.intersection(*(set(row[j]) for row in rows)) for j in (1,2)]
        edges = shared[0] | {e for path in shared[1] for e in (path[:2],path[1:])}
        counts = {(ids[e['pre']],ids[e['post']]):sum(e['contacts_by_confidence'])
                  for e in data['edges'] if e['pre'] in ids and e['post'] in ids}
        for i,j in sorted(edges):
            print('common',i,cells[i]['name'],j,cells[j]['name'],counts[i,j])
