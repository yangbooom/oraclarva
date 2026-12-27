"""Yoked KC input restoration at MBON-j1."""
from dataclasses import replace
from concurrent.futures import ThreadPoolExecutor
from sugar_cross import OUT as CROSS,GAP,ix,ORDERS,graph_for,np,json,os
from matched_delay import A,shutil,Path,tempfile,subprocess
from matched_replay import SOURCE as B
from probe_memory_transfer import intensity

OUT=CROSS.parent/'mbe_restore98'
IDS=('15421363','3299214')


def restore(w,v,kc,ids):
    patch=w.tolil(copy=True)
    for i in ids:
        patch[kc,i]=v[kc,i].toarray()
    result=patch.tocsr()
    result.eliminate_zeros()
    result.sort_indices()
    assert (result!=w).nnz==(w[kc][:,ids]!=v[kc][:,ids]).nnz
    np.testing.assert_array_equal(result[kc][:,ids].toarray(),v[kc][:,ids].toarray())
    return result


def paths(s,o,e):
    base=graph_for(s,o,'A+') if o[e]=='A' else CROSS/f'{s}-{o}-A+.olb'
    return base,GAP/f'{s}-{o}-{o[e]}+.olb',OUT/f'{s}-{o}-{e}.olb'


def bundle(root,ctx,labels,ref,s):
    st=ix.learned.cond._S
    net=ctx.network(s)
    ids=[net.skids.index(k) for k in IDS]
    mb=st['mbon']
    assert set(ids)<=set(mb) and not set(ids)&set(mb[np.union1d(st['app_local'],st['av_local'])])
    folder=root/str(s)
    src=ix.base.ROOT/f'data/local/research98/seed{s}'
    assert ix.base.verify(src)['seed']==s
    shutil.copytree(src,folder)
    (folder/'mbon.txt').write_text(''.join(f'1 {i}\n' for i in ids))
    orn=st['odor_b']
    for odor in 'AB':
        lr=[ix.learned._C['a_left'],ix.learned._C['a_right']] if odor=='A' else [
            np.sort(orn[labels[orn]%4==j]) for j in (1,2)]
        channel=ix.base.SimpleNamespace(state=dict(zip(('odor_left','odor_right'),lr)),groups=ctx.groups)
        ix.base.export_channels(folder/f'{odor}.orn',channel,ix.learned._C['steer'],ref['parameters'],s)
    logs=[]
    for o in ORDERS:
        for e in (0,1):
            base,gap,path=paths(s,o,e)
            u,v=[ix.restore(p,net,s) for p in (base,gap)]
            w=restore(u.weights,v.weights,st['kc'],ids)
            ix.base.export_graph(path,replace(u,weights=w),ctx.background_hz,ctx.background_mv,s)
            assert (ix.restore(path,net,s).weights!=w).nnz==0
            reuse='base' if path.read_bytes()==base.read_bytes() else 'gap' if path.read_bytes()==gap.read_bytes() else None
            assert (reuse=='gap')==((w!=v.weights).nnz==0)
            logs.append(dict(order=o,event=e,reuse=reuse,changed=(w!=u.weights).nnz,
                             hashes=[ix.base.digest(p) for p in (base,gap,path)]))
    (OUT/f'{s}.json').write_text(json.dumps(logs,indent=2))
    print(s,[(r['reuse'],r['changed']) for r in logs],flush=True)
    return folder


def probe(exe,folder,s):
    for odor in ('blank','A','B'):
        shutil.copyfile(folder/('B.orn' if odor=='B' else 'A.orn'),folder/'brain.orn')
        c=np.repeat(np.array([.5 if odor=='blank' else intensity(t) for t in range(4000)]),2)
        for o in ORDERS:
            for e in (0,1):
                base,_,path=paths(s,o,e)
                raw=subprocess.check_output([exe,folder,base,path],input=c.tobytes())
                x=np.frombuffer(raw,np.int64).reshape(4000,2,9)
                assert (x>=0).all()
                np.savez_compressed(OUT/f'{s}-{o}-{e}-{odor}.npz',events=x)


def main():
    OUT.mkdir(exist_ok=True)
    ref,ctx,labels=ix.base.d.load_reference()
    ix.setup(ref['fit'],ref['parameters'])
    native=ix.base.ROOT/'native'
    with tempfile.TemporaryDirectory() as tmp,ThreadPoolExecutor(6) as pool:
        root=Path(tmp)
        src=root/'probe.cpp'
        src.write_text((native/'hjk_sensory_replay.cpp').read_text().replace('t<20000','t<4000'))
        exe=root/'replay'
        subprocess.run(['c++','-O3','-std=c++17','-ffp-contract=off','-DORACLARVA_PROBE_COUNTER',
                        '-DORACLARVA_PROBE_THIN','-I',native,*(native/f'{k}.cpp' for k in
                        ('lif_core','mobile_brain','mobile_plasticity','mobile_cast')),src,'-o',exe],check=True)
        jobs=[pool.submit(probe,exe,bundle(root,ctx,labels,ref,s),s) for s in range(6)]
        for j in jobs:
            j.result()


if __name__=='__main__':
    main()
