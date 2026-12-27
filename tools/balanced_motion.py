"""Physical reciprocal pilot with all ten conditioning slots preserved."""
from balanced_valence import DEST,ARMS,ORDERS,ix,np,os,Path,tempfile,json,restore
from threshold_motion import assess,components,ThreadPoolExecutor,subprocess,shutil

OUT=DEST/'motion'


def main(root, gap=False):
    out = DEST/"motion_gap" if gap else OUT
    out.mkdir(exist_ok=True)
    exe=ix.base.build(root,counter=True,thin=True)
    ref,ctx,labels=ix.base.d.load_reference()
    ix.setup(ref['fit'],ref['parameters'])
    st=ix.learned.cond._S
    jobs=[]
    for s in range(6):
        base=ix.base.ROOT/f'data/local/research98/seed{s}'
        assert ix.base.verify(base)['seed']==s
        net=ctx.network(s)
        p,stripped,_=restore(s,'AB','A+',net,ctx,st,root/'ref.olb')
        with np.load(DEST/f'{s}.npz') as z:
            np.testing.assert_array_equal(z['initial'],p.km_initial)
            np.testing.assert_array_equal(z['arms'],ARMS)
            weights=z['weights']
        if gap:
            with np.load(DEST/f'gap-{s}.npz') as z:
                np.testing.assert_array_equal(weights[:,0],z['weights'][:,0])
                weights=z['weights']
        for i,m,b in np.ndindex(2,2,2):
            folder=root/f'{s}-{i}-{m}-{b}'
            shutil.copytree(base,folder)
            p.km[:]=weights[i,1+2*m+b]
            baked=p.bake(stripped)
            graph=folder/'brain.olb'
            ix.base.export_graph(graph,baked,ctx.background_hz,ctx.background_mv,s)
            assert (ix.restore(graph,net,s).weights!=baked.weights).nnz==0
            sha=ix.base.digest(graph)
            for a in range(2):
                ids=st['odor_b']
                lr=[ix.learned._C['a_left'],ix.learned._C['a_right']] if not a else [
                    np.sort(ids[labels[ids]%4==k]) for k in (1,2)]
                ch=ix.base.SimpleNamespace(state=dict(zip(('odor_left','odor_right'),lr)),groups=ctx.groups)
                channel=folder/f'odor{a}'
                ix.base.export_channels(channel,ch,ix.learned._C['steer'],ref['parameters'],s)
                for j in range(2):
                    jobs.append(((m,s,i,b,a,j),folder,channel,sha))
    def run(job):
        key,folder,channel,sha=job
        gy=(2*key[-1]-1)*5000
        path=out/('-'.join(map(str,key))+'.npz')
        if not path.exists():
            with tempfile.TemporaryDirectory(dir=root) as tmp:
                d=Path(tmp)
                shutil.copytree(folder,d,dirs_exist_ok=True)
                shutil.copyfile(channel,d/'brain.orn')
                raw=subprocess.check_output([exe,d,'20000',str(gy)],stderr=subprocess.PIPE)
                x=np.frombuffer(raw,np.float64).reshape(20000,46)
                assert np.isfinite(x).all() and np.isin(x[:,39:],[0,1]).all()
                tmpfile=path.with_suffix('.partial.npz')
                np.savez_compressed(tmpfile,trace=x,graph=sha,channels=ix.base.digest(channel),gy=gy)
                tmpfile.replace(path)
        with np.load(path) as z:
            assert str(z['graph'])==sha and str(z['channels'])==ix.base.digest(channel) and z['gy']==gy
            return key,components(z['trace'])['center']
    panel=np.full((2,6,2,2,2,2),np.nan)
    with ThreadPoolExecutor(6) as pool:
        for n,(key,y) in enumerate(pool.map(run,jobs),1):
            panel[key]=y
            if n%24==0: print(n,flush=True)
    r=[assess(panel[0]),assess(-panel[1])]
    joint=int((np.array([v['seed'] for v in r])>0).all((0,2)).sum())
    np.save(out/'center.npy',panel)
    (out/'score.json').write_text(json.dumps(dict(arms=r,joint=joint),indent=2))
    print([(v['mean'],v['positive'],v['both']) for v in r],joint)


if __name__=='__main__':
    assert os.environ['PYTHONHASHSEED']=='0'
    with tempfile.TemporaryDirectory() as tmp:
        import argparse
        parser=argparse.ArgumentParser()
        parser.add_argument("--gap",action="store_true")
        main(Path(tmp),gap=parser.parse_args().gap)
