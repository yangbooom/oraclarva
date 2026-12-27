"""Freeze movement history independently of recall odor and reinforcement."""
from matched_replay import (SOURCE,DEST as HISTORY,ORDERS,graph_for,ix,np,json,
                            concentrations,ThreadPoolExecutor,Path,subprocess,tempfile)
from matched_a import DEST as A,shutil
import hashlib

DEST=SOURCE.parent/'matched_odor_cross98'
GROUPS=('A+','B+','omit')


def main(root,swap=False,split=False,mirror=False,reverse=False):
    if reverse and (swap or mirror):
        raise ValueError('reverse gradient separately')
    if swap and (split or mirror):
        raise ValueError('seed swap must run separately')
    split=split or mirror or reverse
    cells_dir=DEST/('forward_reverse' if reverse else 'forward_mirror' if mirror else 'forward_cells')
    if split:
        cells_dir.mkdir(exist_ok=True)
    dest=DEST/'swap05' if swap else DEST
    dest.mkdir(exist_ok=True)
    native=ix.base.ROOT/'native'
    exe=root/'probe'
    subprocess.run(['c++','-O3','-std=c++17','-ffp-contract=off','-DORACLARVA_PROBE_COUNTER',
                    '-DORACLARVA_PROBE_THIN',*(['-DORACLARVA_TEST_FORWARD_LAYOUT'] if split else []),*(native/f'{k}.cpp' for k in
                    ('lif_core','mobile_brain','mobile_plasticity','mobile_cast','matched_odor_probe')),
                    '-o',exe],check=True)
    ref,ctx,labels=ix.base.d.load_reference()
    ix.setup(ref['fit'],ref['parameters'])
    st=ix.learned.cond._S
    app,av=st['app_local'],st['av_local']
    assert (len(app),len(av))==(16,12)
    jobs={}
    for s in ((0,5) if swap else range(6)):
        donor_seed=5-s if swap else s
        base=ix.base.ROOT/f'data/local/research98/seed{s}'
        assert ix.base.verify(base)['seed']==s
        width=float((base/'body.params').read_text().split()[21])/1000
        if swap:
            donor_base=ix.base.ROOT/f'data/local/research98/seed{donor_seed}'
            assert width==float((donor_base/'body.params').read_text().split()[21])/1000
        records=json.loads((SOURCE/f'{s}.json').read_text())
        for odor in 'AB':
            folder=root/f'{s}{odor}'
            folder.mkdir()
            for suffix in ('','.steer','.hold'):
                name='cast'+suffix
                shutil.copyfile(base/name,folder/name)
            (folder/'mbon.txt').write_text(' '.join(map(str,st['mbon'])))
            ids=st['odor_b']
            lr=[ix.learned._C['a_left'],ix.learned._C['a_right']] if odor=='A' else [
                np.sort(ids[labels[ids]%4==j]) for j in (1,2)]
            channel=ix.base.SimpleNamespace(state=dict(zip(('odor_left','odor_right'),lr)),groups=ctx.groups)
            ix.base.export_channels(folder/'brain.orn',channel,ix.learned._C['steer'],ref['parameters'],s)
            ch=ix.base.digest(folder/'brain.orn')
            for o in ORDERS:
                for k in (-1,1):
                    for g in GROUPS:
                        path=graph_for(s,o,g)
                        digest=ix.base.digest(path)
                        r,=[v for v in records if (v['order'],v['arm'],v['sign'])==(o,g,k)]
                        assert r['graph']==digest
                        if odor=='A':
                            with np.load(A/f'{s}-{o}-{g}-{k}.npz') as z:
                                assert z['channels'].item()==ch and z['graph'].item()==digest
                        else:
                            assert ch==r['channels']
                        for donor,src in zip('AB',(A,SOURCE)):
                            with np.load(src/f'{donor_seed}-{o}-omit-{k}.npz') as z:
                                c=concentrations(z['trace'],-k if reverse else k,width)
                            if mirror:
                                c=c[:,::-1].copy()
                            key=(folder,digest,hashlib.sha256(c.tobytes()).hexdigest())
                            jobs.setdefault(key,[]).append((s,o,k,g,odor,donor,path,c))
    def run(job):
        (folder,digest,h),items=job
        if split:
            res=subprocess.run([exe,folder,items[0][-2]],input=items[0][-1].tobytes(),capture_output=True,check=True)
            ids=np.fromstring(res.stderr,sep=' ',dtype=int)
            assert len(set(ids))==len(ids)==29
            x=np.frombuffer(res.stdout,np.int64).reshape(20000,84)
            cells=x[:,55:]
            np.testing.assert_array_equal(cells.sum(1),x[:,3])
            assert cells.min()>=0 and cells.max()<256
            for s,o,k,g,odor,donor,path,c in items:
                name=f'{s}-{o}-{k}-{g}-{odor}-{donor}.npz'
                with np.load(DEST/name) as z:
                    assert str(z['graph'])==digest
                    if reverse:
                        with np.load((A if donor=='A' else SOURCE)/f'{s}-{o}-omit-{k}.npz') as origin:
                            original=concentrations(origin['trace'],k,width)
                        assert str(z['history'])==hashlib.sha256(original.tobytes()).hexdigest()
                        np.testing.assert_allclose(c+original,1.,rtol=0,atol=2e-15)
                        np.savez_compressed(cells_dir/name,ids=ids,cells=cells.astype(np.uint8),
                                            events=x[:,:55].astype(np.uint8),history=h,graph=digest)
                        continue
                    if mirror:
                        assert str(z['history'])==hashlib.sha256(c[:,::-1].tobytes()).hexdigest()
                        np.savez_compressed(cells_dir/name,ids=ids,cells=cells.astype(np.uint8),history=h,graph=digest)
                        continue
                    assert str(z['history'])==h
                    np.testing.assert_array_equal(x[:,:55],z['events'])
                np.savez_compressed(cells_dir/name,ids=ids,cells=cells.astype(np.uint8))
            return
        raw=subprocess.check_output([exe,folder,items[0][-2]],input=items[0][-1].tobytes())
        x=np.frombuffer(raw,np.int64).reshape(20000,55)
        assert x.min()>=0 and x.max()<256 and not x[0,:5].any()
        for s,o,k,g,odor,donor,path,c in items:
            if not swap and g=='omit' and odor==donor:
                with np.load((A if donor=='A' else SOURCE)/f'{s}-{o}-omit-{k}.npz') as z:
                    np.testing.assert_array_equal(x[:,5:7].any(1),z['trace'][:,45])
            if not swap and odor==donor=='B' and g!='A+':
                with np.load(HISTORY/f'{s}-{o}-omit-{k}.npz') as z:
                    np.testing.assert_array_equal(z['concentration'],c)
                    old=z['events'][:,int(g=='omit')]
                    np.testing.assert_array_equal(x[:,:7],old[:,:7])
                    for j,idx in enumerate((app,av)):
                        np.testing.assert_array_equal(x[:,7+np.array(idx)].sum(1),old[:,7+j])
            np.savez_compressed(dest/f'{s}-{o}-{k}-{g}-{odor}-{donor}.npz',events=x.astype(np.uint8),
                                graph=digest,history=h,app=app,av=av,mb=st['mbon'])
    print('unique',len(jobs),flush=True)
    with ThreadPoolExecutor(5 if reverse else 6) as pool:
        for i,_ in enumerate(pool.map(run,jobs.items())):
            if i%24==0: print(i,flush=True)


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        import sys
        main(Path(tmp),'--swap05' in sys.argv,'--split' in sys.argv,'--mirror' in sys.argv,'--reverse' in sys.argv)
