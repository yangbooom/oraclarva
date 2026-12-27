"""Isolate one naturally observed Pre-goro3 spike, without advancing physics."""
from matched_pregoro_loop import OUT,DEST,A,np,Path,tempfile,subprocess,ix,product,GROUPS,json


def inputs(g,k):
    stem=f'5-AB-{k}-{g}-A-A.npz'
    with np.load(DEST/'forward_cells'/stem) as z:
        ids=z['ids']
        events=z['cells'][9807]
        assert sorted(ids[events>0])==[326,1377] and events.sum()==2
    pair=np.empty((9813,2,53))
    with np.load(A/f'5-AB-{g}-{k}.npz') as z:
        pair[:,0,:46]=z['trace'][:9813]
    with np.load(DEST/stem) as z:
        pair[:,0,46:]=z['events'][:9813,:7]
    with np.load(OUT/f'A-5-AB-{g}-{k}.npz') as z:
        pair[:,1]=z['trace'][:9813]
    cols=[i for i in range(53) if i not in (44,49)]
    np.testing.assert_array_equal(pair[:,0,cols],pair[:,1,cols])
    np.testing.assert_array_equal(pair[:-1,0,44],pair[:-1,1,44])
    np.testing.assert_array_equal(pair[-1,:,44],[1,0])
    np.testing.assert_array_equal(pair[9807,:,49],[2,1])
    return pair


if __name__=='__main__':
    results={}
    cache={}
    with tempfile.TemporaryDirectory() as tmp:
        exe=ix.base.build(Path(tmp),driver='pregoro_event')
        for g,k in product(GROUPS,(-1,1)):
            raw=inputs(g,k).tobytes()
            if raw not in cache:
                out=subprocess.check_output([exe,ix.base.ROOT/'data/local/research98/seed5'],input=raw)
                cache[raw]=np.fromstring(out,sep=' ').reshape(4,2)
            x=cache[raw]
            np.testing.assert_array_equal(x[:2,0],[1,0])
            results[f'{g}_{k}']=x.tolist()
        print(len(cache),'unique',next(iter(results.values())))
    (OUT/'event.json').write_text(json.dumps(results,indent=2))
