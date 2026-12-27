"""Within-frozen-network odor identity across stimulus waveforms, archived data only."""
import hashlib
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]/'data/local/l1em_public_connectome/runs/control/mujoco_v1'


def load(folder,kinds):
    result={}
    refs={(r['seed'],r['group'],r['odor']):r for r in map(json.loads,(ROOT/'reward_order_response98/probes.jsonl').read_text().splitlines())}
    for line in (ROOT/folder/'trials.jsonl').read_text().splitlines():
        r=json.loads(line)
        key=r['kind'],r['seed'],r['group'],r['odor']
        v=np.array(r['spikes'])
        if key in result or v.shape!=(222,) or v.dtype.kind not in 'iu' or np.any(v<0):
            raise ValueError('invalid spike vector')
        if np.count_nonzero(v)!=r['active_kcs'] or not v.any():
            raise ValueError('empty or mismatched vector')
        np.testing.assert_allclose(v.mean()/2,r['kc_hz'],atol=1e-12,rtol=0)
        bins=r.get('bins_hz')
        if key[0]=='square':
            ref=refs[key[1:]]
            if hashlib.sha256((ROOT/'reward_order98'/f'{key[1]}-{key[2]}.npz').read_bytes()).hexdigest()!=ref['matrix_sha256']:
                raise ValueError('reference matrix mismatch')
            bins=ref['bins_hz']
        if bins is not None:
            np.testing.assert_allclose(v.mean(),sum(b['kc'] for b in bins[1:3]),atol=1e-12,rtol=0)
        result[key]=v
    if set(result)!={(k,s,g,o) for k in kinds for s in range(6) for g in ('A+','B+') for o in 'AB'}:
        raise ValueError('missing trials')
    return result


def similarity(a,b):
    return np.array([a@b/(np.linalg.norm(a)*np.linalg.norm(b)),
                     np.count_nonzero((a>0)&(b>0))/np.count_nonzero((a>0)|(b>0))])


if __name__=='__main__':
    ref=load('kc_overlap98',['square','triangle'])
    for label,probe in [('original',ref),('equal',load('equal_dose98',['triangle']))]:
        for odor in 'AB':
            other='B' if odor=='A' else 'A'
            scores=np.array([[[similarity(probe['triangle',s,g,odor],ref['square',s,g,k])
                               for k in (odor,other)] for g in ('A+','B+')] for s in range(6)])
            delta=scores[:,:,0]-scores[:,:,1]
            seed=delta.mean(1)
            print(label,odor,'same/other',scores.mean((0,1)).round(5),'positive trials',(delta>0).sum((0,1)),
                  'seed means',seed.round(5),'positive seeds',(seed>0).sum(0),'mean',seed.mean(0).round(5))
