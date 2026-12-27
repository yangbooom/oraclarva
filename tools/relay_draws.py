"""Repeat only common ORN draws on archived paths, without changing network seeds."""
from relay_onset import (ix,DEST,MOVEMENT,np,json,prepare,Path,subprocess,tempfile,os,concentrations)


def run():
    onset={r['tag']:r for r in json.loads((DEST/'onset.json').read_text())}
    src=ix.base.ROOT/'native'
    results={}
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        for name in ('mobile_brain.cpp','mobile_brain.hpp','relay_draws.cpp'):
            text=(src/name).read_text()
            if name.endswith('.hpp'):
                text=text.replace(' private:', ' public:')
            (root/name).write_text(text)
        exe=root/'draws'
        subprocess.run(['c++','-O3','-std=c++17','-ffp-contract=off','-DORACLARVA_PROBE_COUNTER',
                        '-DORACLARVA_PROBE_THIN','-I',src,root/'mobile_brain.cpp',
                        root/'relay_draws.cpp',src/'mobile_plasticity.cpp','-o',exe],check=True)
        for s in range(6):
            folder=root/str(s)
            folder.mkdir()
            for source,l,g,n,t,target in prepare(folder,s,cut_forward=True):
                k=t['sign']
                tag=f'{s}-{l}-{g}-{k}'
                r=onset[tag]
                width=float((folder/'body.params').read_text().split()[21])/1000
                with np.load(source/'intact/paired'/f'seed{s}'/f'{g}B_{k}.npz') as z:
                    a=concentrations(z['trace'],k,width)
                with np.load(MOVEMENT/f'{tag}.npz') as z:
                    b=concentrations(z['trace'],k,width)
                raw=subprocess.check_output([exe,ix.GRAPHS/f'{s}-{l}-{g}.olb',folder/'brain.orn'],
                                            input=np.column_stack([a,b]).tobytes())
                x=np.fromstring(raw.decode(),dtype=int,sep=' ').reshape(129,2)
                if r['concentration'] is None:
                    assert (x[:,0]==-1).all()
                else:
                    for i in ('0','1'):
                        d=r[i]
                        assert tuple(x[0])==min((v,j) for j,v in enumerate([d['positive'],d['background']],1) if v>=0)
                results[tag]=x.tolist()
            print(s,flush=True)
    assert len(results)==48
    (DEST/'draws.json').write_text(json.dumps(results))


if __name__=='__main__':
    assert os.environ.get('PYTHONHASHSEED')=='0'
    run()
