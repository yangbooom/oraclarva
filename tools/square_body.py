"""Physical forward transfer with clamped square odor, paired versus gap."""
from balanced_motion import (DEST,ix,np,os,Path,tempfile,restore,ThreadPoolExecutor,
                             subprocess,shutil)
import hashlib

OUT=DEST/'square_body'


def main(root):
    OUT.mkdir(exist_ok=True)
    exe=ix.base.build(root,driver='square_body',counter=True,thin=True)
    ref,ctx,_=ix.base.d.load_reference()
    ix.setup(ref['fit'],ref['parameters'])
    st=ix.learned.cond._S
    ncell=len(ctx.network(0).skids)
    groups=[st['mbon'][st[k+'_local']] for k in ('app','av')]
    groups.extend([ctx.groups['dVNC_to_A8_A9'],ctx.groups['PDM-DN'],
                   *[ix.learned._C['steer'][k] for k in ('left','right')]])
    odors=[list(map(str,st['odor_'+a])) for a in 'ab']+[[]]
    def run(job):
        key,folder,sha,y,h=job
        path=OUT/f'{key}-{h}.npz'
        if not path.exists():
            raw=subprocess.check_output([exe,folder,*odors[h]])
            a=np.frombuffer(raw,np.float64)
            prefix=a[:1000*(46+ncell)].reshape(1000,(46+ncell))
            x=np.vstack([prefix[:,:46],a[1000*(46+ncell):-ncell].reshape(10000,46)])
            counts=a[-ncell:]
            assert np.isfinite(x).all()
            tmp=path.with_suffix('.partial.npz')
            np.savez_compressed(tmp,trace=x,counts=counts,graph=sha,
                prefix=hashlib.sha256(prefix.tobytes()).hexdigest())
            tmp.replace(path)
        with np.load(path) as z:
            assert z['graph']==sha
            rates=[z['counts'][ids].mean()/2 for ids in groups]
            np.testing.assert_allclose([rates[0]-rates[1],*rates[2:]],y,atol=1e-10,rtol=0)
            return key,str(z['prefix'])
    jobs=[]
    for s in range(6):
        base=ix.base.ROOT/f'data/local/research98/seed{s}'
        assert ix.base.verify(base)['seed']==s
        net=ctx.network(s)
        p,stripped,_=restore(s,'AB','A+',net,ctx,st,root/'ref.olb')
        for gap in range(2):
            with np.load(DEST/(('gap-' if gap else '')+f'{s}.npz')) as z:
                weights,values=z['weights'],z['values']
            for i,b in np.ndindex(2,4):
                key=f'{gap}-{s}-{i}-{b}'
                folder=root/key
                shutil.copytree(base,folder)
                p.km[:]=weights[i,b+1]
                graph=folder/'brain.olb'
                ix.base.export_graph(graph,p.bake(stripped),ctx.background_hz,ctx.background_mv,s)
                sha=ix.base.digest(graph)
                jobs.extend((key,folder,sha,values[i,b+1,h],h) for h in range(3))
    prefixes={}
    with ThreadPoolExecutor(6) as pool:
        for start in range(0,len(jobs),6):
            for key,digest in pool.map(run,jobs[start:start+6]):
                assert prefixes.setdefault(key,digest)==digest
            print(start+6,flush=True)
    assert len(prefixes)==96


if __name__=='__main__':
    assert os.environ['PYTHONHASHSEED']=='0'
    with tempfile.TemporaryDirectory() as tmp:
        main(Path(tmp))
