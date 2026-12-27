"""Audit named T3 premotor inputs and short directed SEZ routes in L1."""
from collections import Counter,defaultdict
import json
from audit_thoracic_opponency import ROOT,T

SEZ=('5308485','17350421')
EL=('12809923','8234099')
A23=('4538738','4729046')


def paths(adj,src,dst,threshold,depth=3):
    def walk(path):
        if path[-1]==dst:
            yield path
        elif len(path)<=depth:
            for post,n in adj[path[-1]].items():
                if n>=threshold and post not in path:
                    yield from walk(path+[post])
    return list(walk([src]))


def audit():
    data=json.loads((ROOT/'compiled/l1em_connectome_v0.json').read_text())
    cells={r['skid']:r for r in data['neurons']}
    adj=defaultdict(Counter)
    for edge in data['edges']:
        adj[edge['pre']][edge['post']]+=sum(edge['contacts_by_confidence'])
    for target in T:
        incoming={k:adj[k][target] for k in cells if adj[k][target]}
        print(target,len(incoming),sum(incoming.values()),'Winding',
              [(cells[k]['name'],v) for k,v in incoming.items() if cells[k]['winding_2023']])
    for sources in (SEZ,EL,A23):
        print([(cells[k]['name'],cells[k]['fast_sign'],cells[k]['sign_tier']) for k in sources],
              [[adj[k][t] for t in T] for k in sources])
    for threshold in (1,2,3):
        for src in SEZ:
            for dst in T:
                routes=paths(adj,src,dst,threshold)
                signed=[p for p in routes if all(cells[k]['fast_sign'] in (-1,1) for k in p[:-1])]
                print(threshold,src,dst,len(routes),len(signed))
                if threshold==2:
                    for p in signed:
                        print([cells[k]['name'] for k in p],[adj[a][b] for a,b in zip(p,p[1:])])


if __name__=='__main__':
    audit()
