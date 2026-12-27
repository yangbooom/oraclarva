"""Single-source exclusions under the impulse bound, not realized activity."""
import json
import tarfile
import numpy as np
from sensory_bound import TARGETS,SENSORY,SOURCE,DEST,impulse_bound,context
from audit_candidate_sensory import SOURCE as SNAPSHOT


def main(relaxed=False):
    graph=json.loads(SOURCE.read_text())
    cells={c['skid']:c for c in graph['neurons'] if not c['winding_2023']}
    ids=TARGETS+sorted(set(cells)-set(TARGETS))
    idx={k:i for i,k in enumerate(ids)}
    with tarfile.open(SNAPSHOT/'l1em-public-snapshot-2026-11-25.tar') as t:
        raw=json.load(t.extractfile('annotations_for_skeletons.json'))
    proprio=[k for k in ids if any(raw['annotations'][str(a['id'])]=='proprioceptive SN'
                                  for a in raw['skeletons'].get(k,[]))]
    sensory=[k for k in ids if any(raw['annotations'][str(a['id'])]=='all sensory neurons'
                                  for a in raw['skeletons'].get(k,[]))]
    assert set(SENSORY)<=set(proprio)<=set(sensory)
    assert not set(TARGETS)&set(sensory)
    cap=context().fit.W_BASE*impulse_bound(relaxed)
    edges=[(idx[e['pre']],idx[e['post']],sum(e['contacts_by_confidence'])*cap)
           for e in graph['edges'] if e['pre'] in idx and e['post'] in idx
           and (cells[e['pre']]['fast_sign'] or 1)>0]
    a,b,w=map(np.asarray,zip(*edges))
    known=np.array([bool(cells[k]['fast_sign']) for k in ids])
    rows=[]
    for s in range(6):
        peak=np.load(DEST/f'external_peak_{s}.npy')
        for panel,inputs in [('direct_four',SENSORY),('proprio',proprio),('sensory',sensory)]:
            def solve(allow):
                active=peak>=7.-1e-9
                active[[idx[k] for k in inputs]]=True
                while True:
                    upper=peak+np.bincount(b,w*(active&allow)[a],minlength=len(ids))
                    new=(upper>=7.-1e-9)&~active
                    if not new.any():
                        return active
                    active|=new
            allow=np.ones(len(ids),bool)
            possible=solve(allow)
            dep={ids[i]:[] for i in np.flatnonzero(possible[:12])}
            if panel!='sensory':
                for j in np.flatnonzero(possible&~known):
                    allow[j]=False
                    lost=possible[:12]&~solve(allow)[:12]
                    allow[j]=True
                    for i in np.flatnonzero(lost):
                        dep[ids[i]].append(ids[j])
            confirmed=np.flatnonzero(solve(known)[:12]).tolist()
            print(s,panel,len(inputs),confirmed,{k:len(v) for k,v in dep.items()},flush=True)
            rows.append(dict(seed=s,panel=panel,known=confirmed,possible=list(dep),
                             necessary_unknown=dep if panel!='sensory' else None))
    (DEST/('sensory_relaxed_dependencies.json' if relaxed else 'sensory_dependencies.json')).write_text(json.dumps(dict(sensory=sensory,proprio=proprio,targets=TARGETS,rows=rows),indent=2))


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("--relaxed",action="store_true")
    main(parser.parse_args().relaxed)
