"""Compare receptor and KC spikes on the same recorded histories."""
from threshold_paths import DEST,ORDERS,A,SOURCE,ix,concentrations,np,json
from audit_movement_exposure import adaptation_drive
from score_threshold_paths import split


def net(panel):
    if panel.shape!=(6,2,2,2,2,3,8) or not np.isfinite(panel).all():
        raise ValueError('invalid panel')
    gain=panel[...,:2,:].mean(-2)-panel[...,2,:]
    return split((gain[:,:,0]-gain[:,:,1]).mean((1,3)))


def mask():
    high=np.zeros((6,2,2,2),bool)
    for s,i,j,d in np.ndindex(high.shape):
        k=2*j-1
        width=float((ix.base.ROOT/f'data/local/research98/seed{s}/body.params').read_text().split()[21])/1000
        with np.load((A,SOURCE)[d]/f'{s}-{ORDERS[i]}-omit-{k}.npz') as z:
            drive=adaptation_drive(concentrations(z['trace'],k,width))
        high[s,i,j,d]=drive.max()*48000>150
    return high


def compare(raw,cap,high):
    if raw.shape!=cap.shape or raw.shape!=(6,2,2,2,2,3,228) or high.shape!=(6,2,2,2):
        raise ValueError('missing receptor counts')
    np.testing.assert_array_equal(raw[...,2,:],cap[...,2,:])
    rates={}
    for label,sl in [('orn',slice(6)),('kc',slice(6,None))]:
        x,y=[a[...,:2,sl].mean(-1)/20 for a in (raw,cap)]
        eligible=np.broadcast_to(high[:,:,None,None],x.shape)
        np.testing.assert_array_equal(x[~eligible],y[~eligible])
        rates[label]=dict(mean=[float(q[eligible].mean()) for q in (x,y)],
                          lower=int((x[eligible]>y[eligible]).sum()),n=int(eligible.sum()))
    return rates


if __name__=='__main__':
    high=mask()
    result={}
    with np.load(DEST/'sensory_raw.npz') as raw,np.load(DEST/'sensory_cap.npz') as cap:
        baseline=json.loads((DEST/'paths_report.json').read_text())
        for h,label in enumerate(('8','6')):
            r=net(raw['panel'][h])
            np.testing.assert_allclose(r['seed'],baseline[label]['net']['seed'],atol=1e-9,rtol=0)
            v=net(cap['panel'][h])
            rates=compare(raw['counts'][h],cap['counts'][h],high)
            result[label]=dict(raw=r,cap=v,rates=rates)
            print(label,rates,v['positive'],v['joint'],np.round(v['mean'],3)[:,:3])
    (DEST/'sensory.json').write_text(json.dumps(result,indent=2))
