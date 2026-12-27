"""Delivered spike counts with clamped square odor, paired versus gap."""
from balanced_motion import (DEST,ix,np,os,Path,tempfile,restore,ThreadPoolExecutor,
                             subprocess,shutil)
import hashlib

OUT=DEST/'square_body'


def main(root):
    OUT.mkdir(exist_ok=True)
    native=ix.base.ROOT/'native'
    exe=root/'descending'
    subprocess.run(['c++','-O3','-std=c++17','-ffp-contract=off','-DORACLARVA_PROBE_COUNTER',
        '-DORACLARVA_PROBE_THIN',*(native/f'{k}.cpp' for k in
        ('lif_core','mobile_brain','mobile_plasticity','square_descending')),'-o',exe],check=True)
    dest=OUT/'descending'
    dest.mkdir(exist_ok=True)
    ref,ctx,_=ix.base.d.load_reference()
    ix.setup(ref['fit'],ref['parameters'])
    st=ix.learned.cond._S
    ncell=len(ctx.network(0).skids)
    odors=[list(map(str,st['odor_'+a])) for a in 'ab']+[[]]
    def run(job):
        key,folder,sha,y,h=job
        path=OUT/f'{key}-{h}.npz'
        raw=subprocess.check_output([exe,folder/'brain.olb',folder/'brain.orn',*odors[h]])
        a=np.frombuffer(raw,np.int64)
        prefix=a[:1000*(5+ncell)].reshape(1000,5+ncell)
        events=np.vstack([prefix[:,:5],a[1000*(5+ncell):-ncell].reshape(10000,5)])
        with np.load(path) as z:
            assert z['graph']==sha
            joined=np.hstack((z['trace'][:1000].view(np.int64),prefix[:,5:]))
            digest=hashlib.sha256(joined.tobytes()).hexdigest()
            assert digest==z['prefix']
            np.testing.assert_array_equal(a[-ncell:],z['counts'])
        np.savez_compressed(dest/path.name,events=events,graph=sha)
        return key,digest
    jobs=prepare(root,ref,ctx,st)
    prefixes={}
    with ThreadPoolExecutor(6) as pool:
        for start in range(0,len(jobs),6):
            for key,digest in pool.map(run,jobs[start:start+6]):
                assert prefixes.setdefault(key,digest)==digest
            print(start+6,flush=True)
    assert len(prefixes)==96


def prepare(root,ref,ctx,st):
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
    return jobs


if __name__=='__main__':
    assert os.environ['PYTHONHASHSEED']=='0'
    with tempfile.TemporaryDirectory() as tmp:
        main(Path(tmp))
