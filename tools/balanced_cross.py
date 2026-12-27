"""Cross trained KC projections and indexed positive ORN draws on fixed histories."""
from balanced_dynamic import (DEST,CACHE,ix,np,os,Path,tempfile,ThreadPoolExecutor,
                              subprocess,main,hashlib,restore)

OUT=DEST/'cross'


def cross(root,jobs,st):
    OUT.mkdir(exist_ok=True)
    native=ix.base.ROOT/'native'
    exe=root/'cross'
    subprocess.run(['c++','-O3','-std=c++17','-ffp-contract=off','-DORACLARVA_PROBE_COUNTER',
        '-DORACLARVA_PROBE_THIN','-DORACLARVA_PULSE_CLOCK',*(native/f'{k}.cpp' for k in
        ('lif_core','mobile_brain','mobile_plasticity','balanced_cross')),'-o',exe],check=True)
    with np.load(DEST/'onset.npz') as z: times=z['onset']
    with np.load(DEST/'dynamic.npz') as z:
        lookup={tuple(map(int,r[:-1])):r[-1] for r in z['index']}
    ctx=ix.learned._C['ctx']
    graphs={}
    w=[]
    for s in range(6):
        net=ctx.network(s)
        layout=[net.skids[j] for k in ('kc','mbon') for j in st[k]]
        if not s: ids=layout
        assert ids==layout
        with np.load(DEST/f'{s}.npz') as z:
            if not s: initial=z['initial']
            np.testing.assert_array_equal(initial,z['initial'])
            w.append(z['weights'][:,1:3])
    for s in range(5):
        net=ctx.network(s)
        p,stripped,_=restore(s,'AB','A+',net,ctx,st,root/'ref.olb')
        np.testing.assert_array_equal(initial,p.km_initial)
        for i,b,r in np.ndindex(2,2,6):
            graph=root/f'cross-{s}-{i}-{b}-{r}.olb'
            p.km[:]=w[r][i,b]
            ix.base.export_graph(graph,p.bake(stripped),ctx.background_hz,ctx.background_mv,s)
            graphs[s,i,b,r]=graph,ix.base.digest(graph)
    work={}
    for (folder,sha,ch,digest),rows in jobs.items():
        for key,_,c,_ in rows:
            s,i,g,a,h=key
            if s==5 or a or g not in (1,2) or h>=4: continue
            for r in range(6):
                graph,actual=graphs[s,i,g-1,r]
                if s==r: assert sha==actual
                work.setdefault((folder,actual,ch,digest),[]).append((key,r,graph,c))
    def run(job):
        (folder,sha,ch,digest),items=job
        key,r,graph,c=items[0]
        s,i,g,a,h=key
        t=times[s,i,h]
        path=OUT/f'{sha}-{ch}-{digest}.npz'
        if not path.exists():
            raw=subprocess.check_output([exe,folder,graph,str(t)],input=c[:t+2000].tobytes())
            offset=0
            totals=[]
            hashes=[]
            for j in range(7):
                x=np.frombuffer(raw,np.int64,54,offset)
                offset+=432
                n=int(x[-1])*4
                assert 0<=n<=6*20000*4
                hashes.append(hashlib.sha256(raw[offset:offset+n]).hexdigest())
                offset+=n
                totals.append(x[:-1])
            assert offset==len(raw)
            temp=path.with_suffix('.partial.npz')
            np.savez_compressed(temp,totals=totals,hashes=hashes,start=t)
            temp.replace(path)
        with np.load(path) as z:
            assert t==z['start']
            v=z['totals']
            hashes=z['hashes']
        for key,r,_,_ in items:
            s,i,g,a,h=key
            assert t==times[s,i,h]
            if r==s:
                for j,u in ((s,h),(6,4)):
                    with np.load(CACHE/(lookup[s,i,g,a,u]+'.npz')) as z:
                        x=z['events'][t:t+2000].sum(0)
                    np.testing.assert_array_equal(v[j],np.r_[x[:5],x[7:]])
            panel[s,i,h,g-1,r]=v
            audit[s,i,h,g-1,r]=hashes
    panel=np.full((5,2,4,2,6,7,53),-1,np.int64)
    audit=np.empty(panel.shape[:-1],dtype='U64')
    print('unique',len(work),flush=True)
    with ThreadPoolExecutor(5) as pool:
        for n,_ in enumerate(pool.map(run,work.items()),1):
            if n%50==0: print(n,flush=True)
    assert panel.min()>=0 and (audit==audit[:,:,:,:1,:1]).all()
    np.savez_compressed(DEST/'cross.npz',panel=panel,events=audit,app=st['app_local'],av=st['av_local'])


if __name__=='__main__':
    assert os.environ['PYTHONHASHSEED']=='0'
    with tempfile.TemporaryDirectory() as tmp:
        main(Path(tmp),cross)
