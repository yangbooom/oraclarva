"""Enumerate observed routes into the exact frozen motor identity set."""
from collections import Counter,defaultdict
from map_thoracic_candidate import SOURCE,ROOT,make_larva,baseline,json
from steering_cells import DEST,inputs
from probe_indexed_steering import DEST as REPLAY
import numpy as np


def routes(cells,edges,src,dst):
    adj=defaultdict(Counter)
    for e in edges:
        adj[e['pre']][e['post']]+=sum(e['contacts_by_confidence'])
    rows=[]
    for i,side in src.items():
        for j,n in adj[i].items():
            if j==i or cells[j]['winding_2023']:
                continue
            def add(k,m):
                pre=[i] if m is None else [i,j]
                rows.append(dict(source=i,side=side,via=None if m is None else j,target=k,
                                 same=side==dst[k],first=n,last=m,
                                 minimum=n if m is None else min(n,m),
                                 known=all(cells[u]['sign_tier']=='MEASURED_PUBLISHED'
                                           and cells[u]['fast_sign'] in (-1,1) for u in pre)))
            if j in dst:
                add(j,None)
            else:
                for k,m in adj[j].items():
                    if k in dst:
                        add(k,m)
    return rows


def main():
    ids,_=inputs()
    larva,_=make_larva(dict(baseline()['parameters'],seed=0))
    lines=(ROOT/'data/local/research98/seed0/cast').read_text().splitlines()
    dst={}
    for side,line in zip(('left','right'),lines[6:8]):
        for idx in map(int,line.split()[2:]):
            label,k,s=larva.protocol.labels[idx].split(':')
            assert label=='motor_identity' and s==side and k not in dst
            dst[k]=s
    graph=json.loads(SOURCE.read_text())
    cells={n['skid']:n for n in graph['neurons']}
    assert len(dst)==50 and len(set(ids))==92 and not set(ids)&set(dst)
    src={k:'left' if i<46 else 'right' for i,k in enumerate(ids)}
    rows=routes(cells,graph['edges'],src,dst)
    muscle=json.loads((DEST.parent/'boundary_crawl98/a1_t1_identity.json').read_text())['rows']
    assert {r['skid']:r['side'] for r in muscle}==dst
    actuators={r['skid']:[f['A1']['actuator'] for f in r['fibers'] if f['A1']['actuator']>=0]
               for r in muscle}
    print('source signs',Counter(cells[i]['sign_tier'] for i in src))
    for r in rows:
        r['actuators']=actuators[r['target']]
    active=[]
    for s in range(6):
        with np.load(REPLAY/f'{s}.npz') as z:
            assert z['skids'].tolist()==ids
            mask=[k[2:]==['triangle','B'] for k in z['keys'].tolist()]
            assert sum(mask)==4
            active.append(z['counts'][mask,1000:3000].any(axis=(0,1)))
    counts=dict(zip(ids,np.sum(active,axis=0).tolist()))
    for r in rows:
        r['active_seeds']=counts[r['source']]
    for t in (1,3,5):
        sub=[r for r in rows if r['minimum']>=t]
        print(t,len(sub),len({r['source'] for r in sub}),len({r['target'] for r in sub}),
              sum(r['via'] is None for r in sub),sum(r['known'] for r in sub),
              sum(r['active_seeds']>=5 for r in sub),Counter((r['side'],r['same']) for r in sub))
        live=[r for r in sub if r['actuators']]
        print('mapped',len(live),len({r['target'] for r in live}),len({a for r in live for a in r['actuators']}),
              Counter((r['side'],r['same']) for r in live))
        if t==3:
            print(Counter((cells[r['source']]['name'],r['active_seeds']) for r in sub).most_common(12))
    (DEST/'motor_routes.json').write_text(json.dumps(rows,indent=2))


if __name__=='__main__':
    main()
