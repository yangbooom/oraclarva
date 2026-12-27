"""Check a sign-annotated thoracic opponent motif in the full local L1 snapshot."""
from collections import Counter
import json
from pathlib import Path
import tarfile
import re

ROOT=Path(__file__).resolve().parents[1]/'data/local/l1em_public_connectome'
T=('14242929','4538681')  # A03a3 T3, left/right
I=('18418512','17435371')  # Saaghi-1 A1
M=('14087339','14047945')  # MN4 A1


def main():
    net=json.loads((ROOT/'compiled/l1em_connectome_v0.json').read_text())
    c={n['skid']:n for n in net['neurons']}
    with tarfile.open(ROOT/'l1em-public-snapshot-2026-11-25.tar') as f:
        raw=json.load(f.extractfile('annotations_for_skeletons.json'))
    w=Counter()
    for e in net['edges']:
        w[e['pre'],e['post']]+=sum(e['contacts_by_confidence'])
    for side,name in enumerate(('left','right')):
        for k,tag in [(T[side],'acetylcholine'),(I[side],'GABA'),
                       (M[side],'rolling_lateral_muscles_CNS exit '+name)]:
            labels={raw['annotations'][str(a['id'])] for a in raw['skeletons'][k]}
            if tag not in labels:
                raise ValueError('missing side or transmitter annotation')
            print(k,c[k]['name'],tag)
    for src,dst in [(T,M),(T,I),(I,M),(T,T),(I,T)]:
        print(src,dst,[[w[a,b] for b in dst] for a in src])
    thor=[k for k,n in c.items() if re.search(r't[123][lr]',n['name'],re.I)]
    print('thoracic name screen',len(thor))
    for a in thor:
        for b in thor:
            if a<b and min(w[a,b],w[b,a])>=2:
                print(c[a]['name'],c[b]['name'],w[a,b],w[b,a],c[a]['fast_sign'],c[b]['fast_sign'])
    for cutoff in (1,2,3):
        print('minimum contacts',cutoff)
        for j,t in enumerate(T):
            # Search all signed one-interneuron inhibitory return paths.
            hits=[(k,c[k]['name'],w[t,k],w[k,T[1-j]]) for k in c if c[k]['fast_sign']==-1
                  and w[t,k]>=cutoff and w[k,T[1-j]]>=cutoff]
            motif=min(w[t,M[j]],w[t,I[j]],w[I[j],M[1-j]])>=cutoff
            print(t,'opponent output',motif,'cross inhibition of other A03a3',hits)


if __name__=='__main__':
    main()
