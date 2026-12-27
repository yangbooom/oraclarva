"""Cross direct A1 steering with A1 postural drive under a dVNC cut."""
from cast_recovery import (ROOT, DEST, OUT, verify, build, Path, tempfile, subprocess,
                           np, ThreadPoolExecutor, native, instrument, patch, trains)
from score_cast_recovery import check_gate

TARGET=DEST/'hold_recovery'


def prepare(d):
    instrument(d)
    for name in ['research_pdm_routes.cpp','mobile_muscles.cpp','mobile_cast.cpp']:
        patch(d,name,'extern double audit_a1[9]', 'extern double audit_a1[11]')
    name='research_pdm_routes.cpp'
    patch(d,name,'double audit_a1[9]{}','double audit_a1[11]{}')
    patch(d,name,'audit_a1[7]=audit_a1[8]=0.', 'audit_a1[7]=audit_a1[8]=audit_a1[9]=audit_a1[10]=0.')
    patch(d,'mobile_cast.cpp','auto& motor = i < 6 ?', '''if (i==6 || i==7) { audit_a1[i+3]=trace_[i]; continue; }
    auto& motor = i < 6 ?''')


def validate(s,cut,x):
    folder=ROOT/f'data/local/research98/seed{s}'
    settings=(folder/'axial.feedback').read_text().splitlines()[-1]
    assert x.shape==(40000,65) and np.isfinite(x).all()
    check_gate(x,list(map(float,settings.split())))
    with np.load(DEST/'descending_lesion'/f'{s}.npz') as z:
        ref=z['trace']
    np.testing.assert_array_equal(x[:,45:54],ref[:,45:54])
    onset=np.flatnonzero(x[:,63:].any(1))
    t=int(onset[0]) if onset.size else len(x)
    with np.load(OUT/f'{s}_{cut}.npz') as z:
        prev=z['x']
    np.testing.assert_array_equal(x[:min(t,len(prev)),:63],prev[:t])
    if not cut:
        np.testing.assert_array_equal(x[:t,:54],ref[:t,:54])
        np.testing.assert_array_equal(x[:t,60],ref[:t,54])
    return t


def run(exe,job):
    s,cut=job
    folder=ROOT/f'data/local/research98/seed{s}'
    assert verify(folder)['seed']==s
    lines=(folder/'cast').read_text().splitlines()
    for side in range(2):
        ids=lambda i:set(map(int,lines[i].split()[2:]))
        assert len(ids(18+side))==6 and ids(18+side)<=ids(6+side)
    raw=subprocess.check_output([exe,folder,'1','1',str(cut),'40000'])
    x=np.frombuffer(raw,np.float64).reshape(40000,65)
    t=validate(s,cut,x)
    np.savez_compressed(TARGET/f'{s}_{cut}.npz',x=x)
    print(s,cut,t,np.flatnonzero(x[:,60]),x[:,44].sum(),len(trains(x)),flush=True)


if __name__=='__main__':
    TARGET.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        d=root/'native'
        d.mkdir()
        prepare(d)
        try:
            native.ROOT=root
            exe=build(root,driver='research_pdm_routes')
        finally:
            native.ROOT=ROOT
        with ThreadPoolExecutor(6) as pool:
            list(pool.map(lambda job:run(exe,job),[(s,c) for c in [1,0] for s in range(6)]))
