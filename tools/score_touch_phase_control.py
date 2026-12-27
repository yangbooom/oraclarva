"""Axes: seed, onset (12/14.5 s), treatment (both/sham/cord), readout."""
import json
import numpy as np
from score_touch_phase import DEST, endpoints
from touch_sham import DEST as SHAM


def analyze(x):
    if x.shape!=(6,2,3,2) or not np.isfinite(x).all():
        raise ValueError('incomplete factorial panel')
    retreat = x[:,:,:,0] < -20
    resume = retreat & (x[:,:,:,1] > 20)
    change = x[:,1,:,0]-x[:,0,:,0]
    contrasts = x[:,:,:2,0]-x[:,:,1:,0]
    interaction = contrasts[:,1]-contrasts[:,0]
    np.testing.assert_allclose(interaction.sum(1)+change[:,2],change[:,0],atol=1e-8,rtol=0)
    return dict(retreat=retreat.sum(0).tolist(),resume=resume.sum(0).tolist(),
                change=change.tolist(),mean=change.mean(0).tolist(),
                negative=(change<0).sum(0).tolist(),
                support=(((change<0).sum(0)>=5)&(change.mean(0)<0)).tolist(),
                contrasts=contrasts.tolist(),interaction=interaction.tolist())


def read():
    early = json.loads((SHAM/'report.json').read_text())
    late = json.loads((DEST/'report.json').read_text())['rows']
    panel = np.empty((6,2,3,2))
    for s in range(6):
        [a] = [r for r in early if r['seed']==s]
        [b] = [r for r in late if r['seed']==s]
        panel[s,0] = [a[key] for key in ('pair','sham','deleted')]
        np.testing.assert_allclose(panel[s,0,0],[b['early'][k] for k in ('backup','resume')],atol=1e-8,rtol=0)
        for i,prefix in enumerate(('','late_','late-cord_')):
            with np.load(DEST/f'{prefix}{s}.npz') as z:
                panel[s,1,i] = endpoints(z['trace'][:,:39].reshape(-1,13,3),14500)
        np.testing.assert_array_equal(panel[s,1,0],[b['late'][k] for k in ('backup','resume')])
    return panel


if __name__=='__main__':
    x=read()
    result=analyze(x)
    for k in ('retreat','resume','mean','negative','support','interaction'):
        print(k,np.array(result[k]).round(3) if k!='support' else result[k])
    (DEST/'controls.json').write_text(json.dumps(dict(panel=x.tolist(),**result),indent=2))
