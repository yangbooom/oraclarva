"""Check onset timing using direct receptor samples and decompose crossed outcomes."""
from t1_feedback import OUT,ix,graph_for,prepare,compile_probe,np,Path,tempfile,subprocess,json


def split(y):
    if y.shape!=(2,2) or not np.isfinite(y).all():
        raise ValueError('need a complete body by history panel')
    h=np.diff(y,axis=1).ravel()
    b=np.diff(y,axis=0).ravel()
    np.testing.assert_allclose(b.mean()+h.mean(),y[1,1]-y[0,0],atol=1e-10,rtol=0)
    return dict(history=h.tolist(),body=b.tolist(),interaction=float(h[1]-h[0]),
                supported=bool((h>0).all() and abs(h.mean())>abs(b.mean())))


def check_onset():
    live=np.load(OUT/'native_live.npy')
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        exe=compile_probe(root,'t1_onset.cpp')
        assert len(list(prepare(root,2)))==8
        (root/'ids').write_text(' '.join(map(str,ix.learned.cond._S['odor_b'])))
        c=np.column_stack([x[:,53:] for x in live])
        raw=subprocess.check_output([exe,graph_for(2,'AB','B+'),root/'brain.orn',root/'ids'],input=c.tobytes())
        data=np.frombuffer(raw,np.int64)
        np.testing.assert_array_equal(data[:-8].reshape(20000,2,5),live[:,:,46:51].transpose(1,0,2))
        with np.load(OUT/'replay2_1.npz') as z:
            np.testing.assert_array_equal(data[-8:],z['onset'])
        print('native onset',data[-8:])


def score():
    x=np.load(OUT/'history.npy')
    assert x.shape==(2,2,20000,55) and np.isfinite(x).all()
    np.testing.assert_array_equal(x[0,:,:,46:],x[1,:,:,46:])
    live=np.load(OUT/'native_live.npy')
    np.testing.assert_array_equal(x[[0,1],[0,1]],live)
    y=x[:,:,:,1:39:3].mean(-1)*1e6
    rows={t:split(y[:,:,t]) for t in (12395,12805,13999,15981,19999)}
    print(rows)
    (OUT/'history.json').write_text(json.dumps(rows,indent=2))


if __name__=='__main__':
    check_onset()
    score()
