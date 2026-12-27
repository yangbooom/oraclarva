"""Initial reciprocal movement transfer for the fixed threshold-six diagnostic."""
from retention_threshold import DEST,OUT,ORDERS,ix,np,restore,tempfile,Path,json,os
from retention_motion import ThreadPoolExecutor,subprocess,shutil,components
from matched_odor_cross import A,SOURCE

MOTION=DEST/'initial_motion'


def assess(x):
    if x.shape!=(6,2,2,2,2) or not np.isfinite(x).all():
        raise ValueError('incomplete acquisition panel')
    gradient=x[...,1]-x[...,0]
    orders=(gradient[:,:,0]-gradient[:,:,1])*[1,-1]
    v=orders.mean(1)
    both=int((v>0).all(1).sum())
    return dict(mean=v.mean(0).tolist(),seed=v.tolist(),positive=(v>0).sum(0).tolist(),
                orders=orders.tolist(),both=both,supported=bool(both>=5 and (v.mean(0)>0).all()))


def prepare(root, threshold=6):
    if threshold not in (6,8): raise ValueError("invalid threshold")
    ref,ctx,labels=ix.base.d.load_reference()
    ix.setup(ref['fit'],ref['parameters'])
    st=ix.learned.cond._S
    jobs=[]
    for s in range(6):
        base=ix.base.ROOT/f'data/local/research98/seed{s}'
        assert ix.base.verify(base)['seed']==s
        net=ctx.network(s)
        log=json.loads((SOURCE/f'{s}.json').read_text())
        for i,b in np.ndindex(2,2):
            o,g=ORDERS[i],'AB'[b]+'+'
            p,stripped,digest=restore(s,o,g,net,ctx,st,root/'check.olb')
            with np.load(DEST/f'{s}-{o}-{g}.npz') as z:
                np.testing.assert_array_equal(z['naive'],p.km_initial)
                if threshold==6:
                    p.km[:]=z['trained']
            folder=root/f'{s}-{o}-{g}'
            shutil.copytree(base,folder)
            ix.base.export_graph(folder/'brain.olb',p.bake(stripped),ctx.background_hz,ctx.background_mv,s)
            sha=ix.base.digest(folder/'brain.olb')
            if threshold==8: assert sha==digest
            for a,odor in enumerate('AB'):
                ids=st['odor_b']
                lr=[ix.learned._C['a_left'],ix.learned._C['a_right']] if a==0 else [
                    np.sort(ids[labels[ids]%4==k]) for k in (1,2)]
                ch=ix.base.SimpleNamespace(state=dict(zip(('odor_left','odor_right'),lr)),groups=ctx.groups)
                channel=folder/f'odor{a}'
                ix.base.export_channels(channel,ch,ix.learned._C['steer'],ref['parameters'],s)
                for j,k in enumerate((-1,1)):
                    name=f'{s}-{o}-{g}-{k}.npz'
                    row,=[r for r in log if (r['order'],r['arm'],r['sign'])==(o,g,k)]
                    assert row['graph']==digest
                    with np.load((A if a==0 else SOURCE)/name) as z:
                        assert ix.base.digest(channel)==(str(z['channels']) if a==0 else row['channels'])
                        old=z['trace']
                    jobs.append(((s,i,b,a,j),folder,channel,sha,k,old[0].copy(),components(old)['center']))
    return jobs


def main(root):
    MOTION.mkdir(exist_ok=True)
    exe=ix.base.build(root,counter=True,thin=True)
    jobs=prepare(root)
    def run(job):
        key,folder,channel,sha,k,first,y=job
        path=MOTION/('-'.join(map(str,key))+'.npz')
        if not path.exists():
            with tempfile.TemporaryDirectory(dir=root) as tmp:
                d=Path(tmp)
                shutil.copytree(folder,d,dirs_exist_ok=True)
                shutil.copyfile(channel,d/'brain.orn')
                raw=subprocess.check_output([exe,d,'20000',str(k*5000)])
                x=np.frombuffer(raw,np.float64).reshape(20000,46)
                temp=path.with_suffix('.partial.npz')
                np.savez_compressed(temp,trace=x,graph=sha,channels=ix.base.digest(channel),gy=k*5000)
                temp.replace(path)
        with np.load(path) as z:
            assert str(z['graph'])==sha and str(z['channels'])==ix.base.digest(channel) and z['gy']==k*5000
            x=z['trace']
            assert x.shape==(20000,46) and np.isin(x[:,39:],[0,1]).all()
            np.testing.assert_array_equal(first,x[0])
            return key,y,components(x)['center']
    panel=np.full((6,2,2,2,2,2),np.nan)
    with ThreadPoolExecutor(6) as pool:
        for key,y,new in pool.map(run,jobs):
            panel[key]=y,new
    result={str(t):assess(panel[...,j]) for j,t in enumerate((8,6))}
    np.savez_compressed(MOTION/'panel.npz',center=panel)
    (MOTION/'score.json').write_text(json.dumps(result,indent=2))
    print([(k,v['mean'],v['positive'],v['both']) for k,v in result.items()])


if __name__=='__main__':
    assert os.environ['PYTHONHASHSEED']=='0'
    with tempfile.TemporaryDirectory() as tmp:
        main(Path(tmp))
