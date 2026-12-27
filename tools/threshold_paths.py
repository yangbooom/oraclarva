"""Compare blank, common donor and own-path responses after acquisition."""
from threshold_motion import (DEST,MOTION,ORDERS,ix,np,restore,tempfile,Path,json,os,
                              ThreadPoolExecutor,subprocess,shutil,A,SOURCE)
from matched_odor_cross import DEST as CROSS,concentrations,hashlib

NAMES=('value','PDM','forward','MDN','left','right','castL','castR')


def measure(x,app,av):
    if x.shape!=(20000,55) or x.min()<0 or x.max()>255 or x[:,5:7].max()>1:
        raise ValueError('invalid events')
    t=x.sum(0,dtype=np.int64)
    return np.array([t[7:][app].mean()-t[7:][av].mean(),*t[[4,3,2,0,1,5,6]]])


def shared_weights(s,o,h):
    from score_threshold_paths import restore_shared
    weights=[]
    for g in ('A+','B+'):
        with np.load((DEST if h else DEST.parent)/f'{s}-{o}-{g}.npz') as z:
            if weights:
                np.testing.assert_array_equal(initial,z['naive'])
            initial=z['naive']
            weights.append(z['trained'])
    return restore_shared(initial,np.stack(weights))


def cut_br(network,pdm):
    from dataclasses import replace
    if network.skids[603]!='5745929' or len(pdm)!=2:
        raise ValueError('unexpected BR or PDM identity')
    np.testing.assert_array_equal(network.contacts[603,pdm].toarray(),[[16,14]])
    w=network.weights.tolil(copy=True)
    w[603,pdm]=0
    w=w.tocsr()
    if (w!=network.weights).nnz!=2:
        raise ValueError('unexpected lesion size')
    return replace(network,weights=w)


def main(root,restored=False,afferents=False,cut=False,timing=False,sensory=None):
    if sensory is not None and (any((restored,afferents,cut,timing)) or sensory not in ('raw','cap')):
        raise ValueError('invalid sensory panel')
    if timing and (cut or restored or afferents):
        raise ValueError('use original paths for timing')
    if cut and (restored or afferents): raise ValueError('isolate the BR cut')
    if restored and afferents: raise ValueError("separate diagnostics")
    native=ix.base.ROOT/'native'
    exe=root/'probe'
    subprocess.run(['c++','-O3','-std=c++17','-ffp-contract=off','-DORACLARVA_PROBE_COUNTER',
        '-DORACLARVA_PROBE_THIN',
        *(['-DORACLARVA_ONSET_PROBE','-DORACLARVA_RECEPTOR_PANEL'] if sensory else []),
        *(['-DORACLARVA_CAP_RECALL'] if sensory=='cap' else []),*(['-DORACLARVA_PDM_AFFERENTS'] if afferents else []),*(native/f'{k}.cpp' for k in
        ('lif_core','mobile_brain','mobile_plasticity','mobile_cast','matched_odor_probe')),'-o',exe],check=True)
    ref,ctx,labels=ix.base.d.load_reference()
    ix.setup(ref['fit'],ref['parameters'])
    st=ix.learned.cond._S
    app,av=st['app_local'],st['av_local']
    # threshold, seed, order, group, odor, gradient, donor A/B/blank/self, metric
    panel=np.full((2,6,2,2,2,2,4,len(NAMES)),np.nan)
    if sensory:
        sensory_counts=np.full((*panel.shape[:-2],3,228),-1,dtype=np.int64)
        with np.load(DEST/'paths.npz') as z:
            original=z['panel']
    if timing:
        from threshold_timing import bins
        shape=(*panel.shape[:-2],3)
        windows=np.full((*shape,40,8),np.nan)
        gates=np.full((*shape,20000),np.nan)
        with np.load(DEST/'paths.npz') as z:
            original=z['panel']
        def record(key,x):
            q,g=bins(x,app,av)
            np.testing.assert_allclose(q.sum(0),original[key],atol=1e-9,rtol=0)
            windows[key]=q
            gates[key]=g
    if afferents:
        counts=np.full((*panel.shape[:-2],3,84),-1,dtype=np.int64)
        weights=np.empty((6,84))
        with np.load(DEST/'paths.npz') as z:
            original=z['panel']
    work={}
    for s in range(6):
        base=ix.base.ROOT/f'data/local/research98/seed{s}'
        assert ix.base.verify(base)['seed']==s
        width=float((base/'body.params').read_text().split()[21])/1000
        if timing:
            assert float((base/'cast').read_text().split()[11])==.5
        net=ctx.network(s)
        if afferents:
            w=net.weights.tocsr()
            inputs=w[:,ctx.groups['PDM-DN']]
            ids=np.flatnonzero(inputs.getnnz(axis=1))
            relay=w[st['mbon']][:,ids].getnnz(axis=0)>0
            assert len(ids)==84 and relay.sum()==16
            if s==0:
                layout=ids,relay
            np.testing.assert_array_equal(ids,layout[0])
            np.testing.assert_array_equal(relay,layout[1])
            weights[s]=np.asarray(inputs[ids].sum(axis=1)).ravel()
        for i,b in np.ndindex(2,2):
            o,g=ORDERS[i],'AB'[b]+'+'
            p,stripped,digest=restore(s,o,g,net,ctx,st,root/'check.olb')
            for h in (0,1):
                graph=root/f'{s}-{i}-{b}-{h}.olb'
                if restored:
                    p.km[:]=shared_weights(s,o,h)[b]
                elif h:
                    with np.load(DEST/f'{s}-{o}-{g}.npz') as z:
                        p.km[:]=z['trained']
                baked=p.bake(stripped)
                if cut:
                    baked=cut_br(baked,ctx.groups['PDM-DN'])
                ix.base.export_graph(graph,baked,ctx.background_hz,ctx.background_mv,s)
                sha=ix.base.digest(graph)
                if not h and not restored and not cut:
                    assert sha==digest
                for a,j in np.ndindex(2,2):
                    folder=root/f'{s}-{a}'
                    k=2*j-1
                    if not folder.exists():
                        folder.mkdir()
                        for name in ('cast','cast.steer','cast.hold'):
                            shutil.copyfile(base/name,folder/name)
                        if afferents:
                            (folder/'pdm.txt').write_text(' '.join(map(str,ids)))
                        (folder/'mbon.txt').write_text(' '.join(map(str,st['mbon'])))
                        orn_ids=st['odor_b']
                        lr=[ix.learned._C['a_left'],ix.learned._C['a_right']] if not a else [
                            np.sort(orn_ids[labels[orn_ids]%4==side]) for side in (1,2)]
                        if sensory:
                            cells=np.concatenate([*lr,st['kc']])
                            assert len(set(cells))==len(cells)==228
                            (folder/'sensory.txt').write_text(' '.join(map(str,cells)))
                        ch=ix.base.SimpleNamespace(state=dict(zip(('odor_left','odor_right'),lr)),groups=ctx.groups)
                        ix.base.export_channels(folder/'brain.orn',ch,ix.learned._C['steer'],ref['parameters'],s)
                    with np.load(MOTION/f'{s}-{i}-{b}-{a}-{j}.npz') as z:
                        assert ix.base.digest(folder/'brain.orn')==str(z['channels'])
                        if h and not restored and not cut:
                            assert sha==str(z['graph'])
                    for d in range(3 if afferents or timing or sensory else 4):
                        key=(h,s,i,b,a,j,d)
                        cast=None
                        if d<2:
                            old=CROSS/f'{s}-{o}-{k}-{g}-{"AB"[a]}-{"AB"[d]}.npz'
                            with np.load((A,SOURCE)[d]/f'{s}-{o}-omit-{k}.npz') as z:
                                c=concentrations(z['trace'],k,width)
                            with np.load(old) as z:
                                assert str(z['graph'])==digest and str(z['history'])==hashlib.sha256(c.tobytes()).hexdigest()
                                if not h and not restored and not afferents and not cut and not sensory:
                                    x=z['events']
                                    panel[key]=measure(x,app,av)
                                    if timing:
                                        record(key,x)
                                    continue
                        elif d==2:
                            c=np.full((20000,2),.5)
                        else:
                            path=MOTION/f'{s}-{i}-{b}-{a}-{j}.npz' if h else (A,SOURCE)[a]/f'{s}-{o}-{g}-{k}.npz'
                            with np.load(path) as z:
                                x=z['trace']
                            c=concentrations(x,k,width)
                            if not restored and not cut:
                                cast=x[:,45].copy()
                        work.setdefault((folder,sha,hashlib.sha256(c.tobytes()).digest()),[]).append((key,graph,c,cast))
    def run(job):
        (folder,_,_),items=job
        _,graph,c,_=items[0]
        x=np.frombuffer(subprocess.check_output([exe,folder,graph],input=c.tobytes()),np.int64)
        if sensory:
            spikes=x[-228:]
            x=x[:-228]
        if afferents:
            totals=x[-84:]
            x=x[:-84]
        x=x.reshape(20000,55)
        v=measure(x,app,av)
        for key,_,_,cast in items:
            if cast is not None:
                np.testing.assert_array_equal(x[:,5:7].any(1),cast)
            if afferents:
                np.testing.assert_array_equal(v,original[key])
                counts[key]=totals
            if sensory:
                if sensory=='raw' or key[-1]==2:
                    np.testing.assert_array_equal(v,original[key])
                sensory_counts[key]=spikes
            if timing:
                record(key,x)
            panel[key]=v
    print('unique',len(work),flush=True)
    with ThreadPoolExecutor(6) as pool:
        for n,_ in enumerate(pool.map(run,work.items()),1):
            if n%48==0:print(n,flush=True)
    if sensory:
        assert sensory_counts.min()>=0 and np.isfinite(panel[...,:3,:]).all()
        np.savez_compressed(DEST/f'sensory_{sensory}.npz',counts=sensory_counts,panel=panel[...,:3,:])
        return
    if timing:
        assert np.isfinite(windows).all() and np.isfinite(gates).all()
        np.savez_compressed(DEST/'timing.npz',windows=windows,gates=gates)
        return
    if afferents:
        assert counts.min()>=0
        np.savez_compressed(DEST/'afferents.npz',counts=counts,weights=weights,ids=ids,relay=relay)
        return
    assert np.isfinite(panel).all()
    blank=panel[...,2,:]
    np.testing.assert_array_equal(blank[:,:,:,:,0],blank[:,:,:,:,1])
    np.savez_compressed(DEST/('br_cut.npz' if cut else 'restored_paths.npz' if restored else 'paths.npz'),panel=panel,names=NAMES)


if __name__=='__main__':
    assert os.environ['PYTHONHASHSEED']=='0'
    import argparse
    parser=argparse.ArgumentParser()
    group=parser.add_mutually_exclusive_group()
    for name in ('restore','afferents','cut-br','timing'):
        group.add_argument('--'+name,action='store_true')
    group.add_argument('--sensory',choices=('raw','cap'))
    args=parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        main(Path(tmp),args.restore,args.afferents,args.cut_br,args.timing,args.sensory)
