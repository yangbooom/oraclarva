"""Paired T1 sensory histories through one frozen brain and six detector streams."""
from matched_replay import (SOURCE,prepare,concentrations,graph_for,ix,DEST as REF,
    np,json,subprocess,tempfile,ThreadPoolExecutor,Path)
from t1_single import OUT
from relay_onset import compile_probe,first


def run(exe,folder,s,k):
    name=f'{s}-AB-B+-{k}.npz'
    graph=graph_for(s,'AB','B+')
    width=float((folder/'body.params').read_text().split()[21])/1000
    with np.load(SOURCE/name) as a,np.load(OUT/name) as b,np.load(REF/name) as ref:
        assert b['graph'].item()==ref['graphs'][0]==ix.base.digest(graph)
        c=np.column_stack([concentrations(z['trace'],k,width) for z in (a,b)])
        np.testing.assert_array_equal(c[:,:2],ref['concentration'])
        raw=subprocess.check_output([exe,graph,folder/'brain.orn',folder/'ids'],input=c.tobytes())
        values=np.frombuffer(raw,np.int64)
        dn=values[:-8].reshape(20000,2,5)
        np.testing.assert_array_equal(dn[:,0],ref['events'][:,0,:5])
        labels='positive background spike orn dn forward pdm sensory'.split()
        row=dict(zip(labels,values[-8:].tolist(),strict=True))
        for key,mask in [('dn',(dn[:,0]!=dn[:,1]).any(1)),('pdm',dn[:,0,4]!=dn[:,1,4]),
                         ('sensory',(c[:,:2]!=c[:,2:]).any(1))]:
            t=first(mask)
            assert row[key]==(-1 if t is None else t)
        np.savez_compressed(OUT/f'replay{s}_{k}.npz',dn=dn,c=c,onset=values[-8:])
        print(s,k,row,flush=True)


def main():
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        exe=compile_probe(root,'t1_onset.cpp')
        with ThreadPoolExecutor(6) as pool:
            jobs=[]
            for s in range(6):
                folder=root/str(s)
                folder.mkdir()
                assert len(list(prepare(folder,s)))==8
                (folder/'ids').write_text(' '.join(map(str,ix.learned.cond._S['odor_b'])))
                refs=json.loads((SOURCE/f'{s}.json').read_text())
                assert {r['channels'] for r in refs}=={ix.base.digest(folder/'brain.orn')}
                for k in (-1,1):
                    jobs.append(pool.submit(run,exe,folder,s,k))
            for j in jobs:
                j.result()


if __name__=='__main__':
    main()
