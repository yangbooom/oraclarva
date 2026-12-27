"""Enumerate f1 outputs beyond the current brain and their observed return edges."""
from collections import defaultdict
from audit_candidate_sensory import SOURCE,json
from square_body import OUT,np,ix


def main():
    graph=json.loads((SOURCE/'compiled/l1em_connectome_v0.json').read_text())
    cells={n['skid']:n for n in graph['neurons']}
    with np.load(OUT/'key_cells.npz') as z:
        ids=z['ids'].astype(str)
    brain=set(ids)
    assert len(brain)==3066 and brain=={k for k,n in cells.items() if n['winding_2023']}
    edges=defaultdict(dict)
    for e in graph['edges']:
        a,b=e['pre'],e['post']
        assert b not in edges[a]
        edges[a][b]=sum(e['contacts_by_confidence'])
    _,ctx,_=ix.base.d.load_reference()
    outputs=set(ids[np.concatenate([ctx.groups[k] for k in ('dVNC_to_A8_A9','PDM-DN')])])
    sources=['15253921','4598109']
    outside=set().union(*(edges[a] for a in sources))-brain
    for a in sources:
        print(a,sum(edges[a].values()),sum(edges[a].get(i,0) for i in outside))
    for threshold in (1,2,5):
        keep={i for i in outside if max(edges[a].get(i,0) for a in sources)>=threshold}
        back={i:{j for j,n in edges[i].items() if j in brain and n>=threshold} for i in keep}
        direct={i:b&outputs for i,b in back.items() if b&outputs}
        print('min',threshold,'outside',len(keep),'returning',sum(map(bool,back.values())),
              'to descending',len(direct),'targets',len(set().union(*direct.values())))
        if threshold==1:
            for i in sorted(keep,key=lambda i:-sum(edges[a].get(i,0) for a in sources))[:8]:
                print(i,cells[i]['name'],[edges[a].get(i,0) for a in sources],cells[i]['fast_sign'],
                      len(back[i]),[(j,edges[i][j]) for j in sorted(direct.get(i,()))])
    (OUT/'f1_boundary.json').write_text(json.dumps({i:dict(name=cells[i]['name'],
        inputs=[edges[a].get(i,0) for a in sources],returns={j:n for j,n in edges[i].items() if j in brain})
        for i in sorted(outside)},indent=2))


if __name__=='__main__':
    main()
