"""Replay frozen ten-slot graphs on shared donor, uniform and own histories."""
from balanced_motion import (OUT,DEST,ARMS,ORDERS,ix,np,os,Path,tempfile,restore,
                             ThreadPoolExecutor,subprocess,shutil)
from threshold_paths import A,SOURCE,concentrations,hashlib,measure

CACHE=DEST/'dynamic'


def main(root,clock=None,gap=False,alternate=False,own_gap=False):
    if own_gap and not gap:
        raise ValueError('own_gap requires gap')
    motion=DEST/'motion_gap' if own_gap else OUT
    if gap and alternate:
        raise ValueError('separate schedule controls')
    source=DEST/'alternate' if alternate else DEST
    cache=source/('dynamic_gap' if gap else 'dynamic')
    cache.mkdir(exist_ok=True)
    exe=root/'probe'
    native=ix.base.ROOT/'native'
    subprocess.run(['c++','-O3','-std=c++17','-ffp-contract=off','-DORACLARVA_PROBE_COUNTER',
        '-DORACLARVA_PROBE_THIN',*(native/f'{k}.cpp' for k in
        ('lif_core','mobile_brain','mobile_plasticity','mobile_cast','matched_odor_probe')),'-o',exe],check=True)
    ref,ctx,labels=ix.base.d.load_reference()
    ix.setup(ref['fit'],ref['parameters'])
    st=ix.learned.cond._S
    jobs={}
    def add(key,folder,graph,sha,ch,c,cast=None):
        digest=hashlib.sha256(c.tobytes()).hexdigest()
        jobs.setdefault((folder,sha,ch,digest),[]).append((key,graph,c,cast))
    for s in range(6):
        base=ix.base.ROOT/f'data/local/research98/seed{s}'
        assert ix.base.verify(base)['seed']==s
        width=float((base/'body.params').read_text().split()[21])/1000
        net=ctx.network(s)
        p,stripped,_=restore(s,'AB','A+',net,ctx,st,root/'check.olb')
        with np.load(source/f'{s}.npz') as z:
            np.testing.assert_array_equal(z['initial'],p.km_initial)
            np.testing.assert_array_equal(z['arms'],ARMS)
            weights=z['weights']
        if gap:
            with np.load(DEST/f'gap-{s}.npz') as z:
                np.testing.assert_array_equal(weights[:,0],z['weights'][:,0])
                weights=z['weights']
        for i,o in enumerate(ORDERS):
            donors={}
            for j,d in np.ndindex(2,2):
                k=2*j-1
                with np.load((A,SOURCE)[d]/f'{s}-{o}-omit-{k}.npz') as z:
                    donors[j,d]=concentrations(z['trace'],k,width)
            for g in range(5):
                p.km[:]=weights[i,g]
                graph=root/f'{s}-{i}-{g}.olb'
                ix.base.export_graph(graph,p.bake(stripped),ctx.background_hz,ctx.background_mv,s)
                sha=ix.base.digest(graph)
                for a in range(2):
                    folder=root/f'{s}-{a}'
                    if not folder.exists():
                        folder.mkdir()
                        for name in ('cast','cast.steer','cast.hold'):
                            shutil.copyfile(base/name,folder/name)
                        (folder/'mbon.txt').write_text(' '.join(map(str,st['mbon'])))
                        ids=st['odor_b']
                        lr=[ix.learned._C['a_left'],ix.learned._C['a_right']] if not a else [
                            np.sort(ids[labels[ids]%4==k]) for k in (1,2)]
                        ch=ix.base.SimpleNamespace(state=dict(zip(('odor_left','odor_right'),lr)),groups=ctx.groups)
                        ix.base.export_channels(folder/'brain.orn',ch,ix.learned._C['steer'],ref['parameters'],s)
                    ch=ix.base.digest(folder/'brain.orn')
                    add((s,i,g,a,4),folder,graph,sha,ch,np.full((20000,2),.5))
                    for (j,d),c in donors.items():
                        add((s,i,g,a,2*j+d),folder,graph,sha,ch,c)
                    if g and (own_gap or not (gap or alternate)):
                        m,b=divmod(g-1,2)
                        for j in range(2):
                            with np.load(motion/f'{m}-{s}-{i}-{b}-{a}-{j}.npz') as z:
                                assert str(z['graph'])==sha and str(z['channels'])==ch and z['gy']==(2*j-1)*5000
                                x=z['trace']
                            add((s,i,g,a,5+j),folder,graph,sha,ch,concentrations(x,2*j-1,width),x[:,45].copy())
    if clock is not None:
        return clock(root,jobs,st)
    panel=np.full((6,2,5,2,7,8),np.nan)
    def run(item):
        (folder,sha,ch,h),rows=item
        path=cache/('-'.join(map(str,rows[0][0]))+'.npz')
        if not path.exists():
            raw=subprocess.check_output([exe,folder,rows[0][1]],input=rows[0][2].tobytes())
            y=np.frombuffer(raw,np.int64).reshape(20000,55)
            assert y.min()>=0 and y.max()<256
            tmp=path.with_suffix('.partial.npz')
            np.savez_compressed(tmp,events=y.astype(np.uint8),graph=sha,channels=ch,history=h)
            tmp.replace(path)
        with np.load(path) as z:
            assert str(z['graph'])==sha and str(z['channels'])==ch and str(z['history'])==h
            x=z['events']
        v=measure(x,st['app_local'],st['av_local'])
        for key,_,_,cast in rows:
            if cast is not None: np.testing.assert_array_equal(x[:,5:7].any(1),cast)
            panel[key]=v
        return [(*r[0],path.stem) for r in rows]
    index=[]
    print('unique',len(jobs),flush=True)
    with ThreadPoolExecutor(5) as pool:
        for n,rows in enumerate(pool.map(run,jobs.items()),1):
            index.extend(rows)
            if n%100==0: print(n,flush=True)
    expected=600 if (gap or alternate) and not own_gap else 792
    assert len(index)==expected and np.isfinite(panel).sum()==expected*8
    np.testing.assert_array_equal(panel[:,:,:,0,4],panel[:,:,:,1,4])
    target=DEST/'dynamic_gap_own.npz' if own_gap else cache.with_suffix('.npz')
    np.savez_compressed(target,panel=panel,index=index,app=st['app_local'],av=st['av_local'])


if __name__=='__main__':
    assert os.environ['PYTHONHASHSEED']=='0'
    with tempfile.TemporaryDirectory() as tmp:
        import sys
        main(Path(tmp),gap="--gap" in sys.argv,alternate="--alternate" in sys.argv,own_gap="--own-gap" in sys.argv)
