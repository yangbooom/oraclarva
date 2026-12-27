"""Verify the two-segment graph, unchanged muscles, matched cast windows and B fields."""
from shift_two import DEST,fixture,ix,extract,events,Path,tempfile,np,json
from score_event150_behavior import fields
from score_event150 import score


def check_graph(path):
    lines=path.read_text().splitlines()
    edges=[q for q in lines if q.startswith('synapse ')]
    assert lines[0]=='neuron_count 43' and len(edges)==112
    for i in range(29,43):
        assert f'synapse {i} {i-14} 2e-08 excitatory 100' in edges
        assert f'synapse {i-18} {i} 2e-10 excitatory 0' in edges
        assert f'synapse {4+(i-29)//2} {i} 6e-10 excitatory 0' in edges
    return ix.base.digest(path)


def check_turns(digest):
    mus=[]
    angles=[]
    windows=json.loads((DEST/'turns.json').read_text())
    assert list(map(len,windows))==[5,4,5,4,3,4]
    for s in range(6):
        src=ix.base.ROOT/f'data/local/research98/seed{s}'
        assert ix.base.verify(src)['seed']==s
        mus.append(ix.base.digest(src/'muscles.map'))
        with np.load(DEST/f'{s}.npz') as z:
            assert z['hold'].item()==digest and z['muscles'].item()==mus[s]
            assert z['gy'].item()==0 and z['graph'].item()==ix.base.digest(src/'brain.olb')
            assert z['channels'].item()==ix.base.digest(src/'brain.orn')
            nodes,casts,waves=extract(z['trace'])
        with np.load(DEST.parent/f'crawl_v98/seed{s}.npz') as ref:
            np.testing.assert_array_equal(casts,ref['casts'])
            rows=events(ref['nodes_um'],casts,[ref[f'spikes_A{i}'] for i in range(5,0,-1)],nodes,waves)
        assert rows==windows[s]
        angles.append([float(np.median([r[k] for r in rows])) for k in ('rear10','cut10')])
    good=sum(b>a and b>=30 for a,b in angles)
    return mus,dict(angles=angles,good=good,supported=good>=5)


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        digest=check_graph(fixture(Path(tmp)))
    mus,turns=check_turns(digest)
    result=score(DEST)
    print(result['candidate'],turns,flush=True)
    field=fields(mus,DEST,digest)
    print({k:v for k,v in field.items() if k!='y'})
    result.update(turns=turns,field=field,hold=digest)
    (DEST/'verified.json').write_text(json.dumps(result,indent=2,allow_nan=False))
