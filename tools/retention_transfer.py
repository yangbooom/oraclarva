"""Replay paired and omitted retraining on archived free-motion odor histories."""
from matched_odor_cross import (DEST,A,SOURCE,ORDERS,ix,np,Path,tempfile,concentrations,
                                subprocess,ThreadPoolExecutor,shutil,hashlib,json)
from matched_retention import OUT,restore,product,os


def measure(x,app,av):
    totals=x.sum(0,dtype=np.int64)
    mb=totals[7:]
    return np.array([mb[app].mean()-mb[av].mean(),totals[4],totals[3],totals[5:7].sum()])


def score(x):
    if x.shape!=(6,2,2,2,2,2,2,4) or not np.isfinite(x).all():
        raise ValueError('incomplete panel')
    gain=x[:,:,:,:,0]-x[:,:,:,:,1]
    delta=gain[:,:,:,0]-gain[:,:,:,1]
    delta[:,:,:,:,1]*=-1
    v=delta.mean((1,2,3))
    ok=(v[:,:,0]>0)&(v[:,:,1]<0)
    return dict(seed=v.tolist(),mean=v.mean(0).tolist(),joint=ok.sum(0).tolist(),
                both=int(ok.all(1).sum()),supported=((ok.sum(0)>=5)&(v[:,:,0].mean(0)>0)&
                     (v[:,:,1].mean(0)<0)).tolist())


def bilateral_mean(c):
    if c.ndim!=2 or c.shape[1]!=2 or not np.isfinite(c).all() or (c<0).any() or (c>1).any():
        raise ValueError('expected paired concentrations in [0,1]')
    return np.repeat(c.mean(1,keepdims=True),2,axis=1)


def donors(original,opposite):
    if original.shape!=opposite.shape or original.shape!=(6,2,2,2,2,2,2,4):
        raise ValueError('expected two complete history panels')
    first=original.copy()
    second=opposite.copy()
    first[...,1,:]=opposite[...,1,:]
    second[...,1,:]=original[...,1,:]
    return first,second


def main(root,uniform=False,mean=False,cross=False,post=False,onset=None,stages=False):
    if stages and onset is None:
        raise ValueError("stage readout requires a separate callback")
    if sum((uniform,mean,cross,post,onset is not None))>1:
        raise ValueError('choose one exposure control')
    native=ix.base.ROOT/'native'
    exe=root/'probe'
    subprocess.run(['c++','-O3','-std=c++17','-ffp-contract=off','-DORACLARVA_PROBE_COUNTER',
                    '-DORACLARVA_PROBE_THIN',*(['-DORACLARVA_ONSET_PROBE'] if onset else []),*(['-DORACLARVA_MEAN_ORN_PROBE'] if post else []),*(native/f'{k}.cpp' for k in
                    ('lif_core','mobile_brain','mobile_plasticity','mobile_cast','retention_onset' if onset else 'matched_odor_probe')),
                    '-o',exe],check=True)
    ref,ctx,labels=ix.base.d.load_reference()
    ix.setup(ref['fit'],ref['parameters'])
    st=ix.learned.cond._S
    app,av=st['app_local'],st['av_local']
    panel=np.full((6,2,2,2,2,2,2,4),np.nan)
    jobs={}
    for s in range(6):
        net=ctx.network(s)
        base=ix.base.ROOT/f'data/local/research98/seed{s}'
        assert ix.base.verify(base)['seed']==s
        width=float((base/'body.params').read_text().split()[21])/1000
        histories={}
        for a,odor in enumerate('AB'):
            folder=root/f'{s}{odor}'
            folder.mkdir()
            for suffix in ('','.steer','.hold'):
                shutil.copyfile(base/('cast'+suffix),folder/('cast'+suffix))
            (folder/'mbon.txt').write_text(' '.join(map(str,st['mbon'])))
            ids=st['odor_b']
            lr=[ix.learned._C['a_left'],ix.learned._C['a_right']] if odor=='A' else [
                np.sort(ids[labels[ids]%4==j]) for j in (1,2)]
            channel=ix.base.SimpleNamespace(state=dict(zip(('odor_left','odor_right'),lr)),groups=ctx.groups)
            ix.base.export_channels(folder/'brain.orn',channel,ix.learned._C['steer'],ref['parameters'],s)
            donor="AB"[1-a] if cross else odor
            for i,o in enumerate(ORDERS):
                for j,k in enumerate((-1,1)):
                    with np.load((A if donor=="A" else SOURCE)/f'{s}-{o}-omit-{k}.npz') as z:
                        c=concentrations(z['trace'],k,width)
                    h=hashlib.sha256(c.tobytes()).hexdigest()
                    with np.load(DEST/f'{s}-{o}-{k}-omit-{odor}-{donor}.npz') as z:
                        assert h==str(z['history'])
                    if uniform or mean:
                        c=np.full_like(c,0.5) if uniform else bilateral_mean(c)
                        h=hashlib.sha256(c.tobytes()).hexdigest()
                    histories[i,j,a]=(folder,c,h)
        for i,b in np.ndindex(2,2):
            o,g=ORDERS[i],'AB'[b]+'+'
            p,stripped,digest=restore(s,o,g,net,ctx,st,root/'check.olb')
            with np.load(OUT/f'{s}-{o}-{g}.npz') as z:
                assert str(z['graph'])==digest
                for u,m in np.ndindex(2,2):
                    if stages:
                        np.testing.assert_array_equal(z['trained'],z['retained'])
                        np.testing.assert_array_equal(z['trained'],z['rest'])
                        p.km[:]=z[ORDERS[u] if m==0 else 'rest_retrained']
                    else:
                        p.km[:]=z[ORDERS[u]+('_retrained' if m==0 else '_no_sugar')]
                    graph=root/f'{s}-{i}-{b}-{u}-{m}.olb'
                    ix.base.export_graph(graph,p.bake(stripped),ctx.background_hz,ctx.background_mv,s)
                    sha=ix.base.digest(graph)
                    for j,a in np.ndindex(2,2):
                        folder,c,h=histories[i,j,a]
                        jobs.setdefault((folder,sha,h),[]).append(((s,i,u,b,m,j,a),graph,c))
    if onset:
        return onset(exe,jobs,app,av)
    def run(job):
        (folder,_,_),items=job
        _,graph,c=items[0]
        raw=subprocess.check_output([exe,folder,graph],input=c.tobytes())
        x=np.frombuffer(raw,np.int64).reshape(20000,55)
        assert x.min()>=0 and not x[0,:5].any()
        value=measure(x,app,av)
        for key,_,_ in items:
            panel[key]=value
    print('unique',len(jobs),flush=True)
    with ThreadPoolExecutor(6) as pool:
        list(pool.map(run,jobs.items()))
    result=score(panel)
    name='uniform' if uniform else 'bilateral_mean' if mean else 'transfer'
    if cross:
        name='cross'
        with np.load(OUT/'transfer.npz') as z:
            first,second=donors(z['panel'],panel)
        with np.load(OUT/'uniform.npz') as z:
            background=z['panel']
        for label,v in [('donor_a',first),('donor_b',second),('balanced',(first+second)/2)]:
            result[label]=score(v)
            result[label]['net']=score(v-background)
        both=np.stack([result[k]['seed'] for k in ('donor_a','donor_b')])
        result['robust_count']=((both[...,0]>0)&(both[...,1]<0)).all(0).sum(0).tolist()
    if mean or post:
        if post:
            name="post_mean"
        with np.load(OUT/'uniform.npz') as z:
            result['net']=score(panel-z['panel'])
        with np.load(OUT/'transfer.npz') as z:
            result['change']=score(panel-z['panel'])
    if uniform:
        np.testing.assert_array_equal(panel[...,0,:,:],panel[...,1,:,:])
        np.testing.assert_array_equal(panel[...,0,:],panel[...,1,:])
        with np.load(OUT/'transfer.npz') as z:
            result['net']=score(z['panel']-panel)
    np.savez_compressed(OUT/(name+'.npz'),panel=panel)
    (OUT/(name+'.json')).write_text(json.dumps(result,indent=2))
    print(result)


if __name__=='__main__':
    assert os.environ['PYTHONHASHSEED']=='0'
    with tempfile.TemporaryDirectory() as tmp:
        import sys
        main(Path(tmp),uniform="--uniform" in sys.argv,mean="--mean" in sys.argv,cross="--cross" in sys.argv,post="--post" in sys.argv)
