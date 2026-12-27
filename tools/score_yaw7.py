"""Summarize per-component absolute differences without attributing passive balance to lost work."""
from yaw7_probe import TARGET,OUT,np,json


def metrics(delta):
    if delta.shape!=(2500,8) or not np.isfinite(delta).all():
        raise ValueError('incomplete joint trace')
    np.testing.assert_allclose(delta[:,:4].sum(1),delta[:,4],rtol=1e-11,atol=2e-8)
    v=abs(delta[:,:7]).sum(0)*.001
    if not v[4]:
        raise ValueError('no net actuator change')
    return dict(integrals=v.tolist(),share=float(v[0]/v[:4].sum()),
                residual=float(abs(delta[:,4]+delta[:,5]).sum()*.001/v[4]),
                peak_deg=float(np.degrees(abs(delta[:,7]).max())))


if __name__=='__main__':
    rows=[]
    for s,k in ((2,-1),(3,1)):
        with np.load(OUT/f'{s}-AB-B+-{k}_00.npz') as z:
            start=int(np.flatnonzero(z['trace'][:,39])[0])
        a,b=[np.load(TARGET/f'{s}-{i}.npy') for i in (0,1)]
        rows.append(dict(seed=s,**metrics((a-b)[start:start+2500])))
    print(rows)
    (TARGET/'report.json').write_text(json.dumps(rows,indent=2))
