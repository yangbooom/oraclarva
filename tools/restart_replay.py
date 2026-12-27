"""Matched odor histories, conditional on the same recorded A6 sensory train."""
from matched_replay import DEST,GROUPS,ORDERS,ix,graph_for,concentrations,np,subprocess,tempfile,Path
from score_restart_probe import load


def replay(exe,folder,pdm,forward,x):
    assert len(pdm)==len(forward)==len(x)==20000
    raw=''.join(f'{int(p)} {int(s)} {int(f)} {int(h)}\n' for p,s,f,h in zip(pdm,x[:,63],forward,x[:,64]))
    output=subprocess.check_output([exe,folder],input=raw,text=True)
    result=np.zeros((20000,44),dtype=bool)
    for line in output.splitlines():
        t,j=map(int,line.split())
        assert j in (17,18,23,24,43)
        result[t,j]=True
    return result


def run(root):
    native=ix.base.ROOT/'native'
    exe=root/'replay'
    subprocess.run(['c++','-O3','-std=c++17','-ffp-contract=off','-Wall','-Werror',
                    native/'lif_core.cpp',native/'restart_replay.cpp','-o',exe],check=True)
    folder=ix.base.ROOT/'data/local/research98/seed0'
    assert ix.base.verify(folder)['seed']==0
    width=float((folder/'body.params').read_text().split()[21])/1000
    records=[]
    for o in ORDERS:
        for i,g in enumerate(GROUPS):
            x=load(o,g)
            assert not x[:,[54,57]].any()
            with np.load(DEST/f'0-{o}-{g}--1.npz') as z:
                np.testing.assert_array_equal(z['graphs'],[ix.base.digest(graph_for(0,o,a)) for a in GROUPS])
                np.testing.assert_array_equal(z['concentration'],concentrations(x[:,:46],-1,width))
                e=z['events']
            np.testing.assert_array_equal(e[:,i,:7],x[:,98:])
            runs={(p,f):replay(exe,folder,e[:,p,4],e[:,f,3],x) for p in range(2) for f in range(2)}
            r=[runs[j,j] for j in range(2)]
            for (p,f),y in runs.items():
                np.testing.assert_array_equal(y[:,[17,23,43]],r[p][:,[17,23,43]])
                records.append((o,g,p,f,np.flatnonzero(y[:,18]).tolist()))
            np.testing.assert_array_equal(r[0][:,17],r[1][:,17])
            for id in (17,18,23,24,43):
                np.testing.assert_array_equal(r[i][:,id],x[:,54+id])
            print(o,g,'PDM diff',np.sum(e[:,0,4]!=e[:,1,4]),'43 diff',np.sum(r[0][:,43]!=r[1][:,43]),
                  'A5',[np.flatnonzero(y[:,17]).tolist() for y in r])
            for t in np.flatnonzero(x[:,63])+570:
                if t+10<20000:
                    print(int(t),[int(t)-int(np.flatnonzero(y[:t,43])[-1]) for y in r],
                          [int(y[t:t+11,17].any()) for y in r])


    return records


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        for row in run(Path(tmp)):
            print(row)
