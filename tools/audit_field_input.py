"""Evaluate 2 x 2 field transforms on archived B poses, with no neural replay."""
import json
import numpy as np
from audit_movement_exposure import ROOT, DEST, concentrations, adaptation_drive, measure


def blocked(drive):
    # The last applied retention persists across sub-threshold changes.
    result=np.empty_like(drive,dtype=bool)
    for side in range(2):
        factor=1.
        target=np.clip(1+np.minimum(0.,drive[:,side])/.05,0.,1.)
        target[target>.999]=1.
        for i,v in enumerate(target.tolist()):
            if abs(v-factor)>1e-3 or (v!=factor and v in (0.,1.)):
                factor=v
            result[i,side]=factor==0.
    return result


def assess(trace,sign,width):
    reference = concentrations(trace,sign,width)
    dx,dy = (trace[:-1,3:5]-trace[:-1,:2]).T
    yaw = np.unwrap(np.r_[0.,np.arctan2(dy,dx)])
    y = np.r_[0.,trace[:-1,1]][:,None]+np.cos(yaw)[:,None]*np.array([-width,width])
    out = {}
    for g in (5000,500):
        u = sign*g*y
        for label,c in [('clip',np.clip(.5+u,0.,1.)),('tanh',.5+.5*np.tanh(2*u))]:
            if label=='clip' and g==5000:
                np.testing.assert_array_equal(c,reference)
            drive=adaptation_drive(c)
            if np.any(drive[0]!=0):
                raise ValueError('bad adaptation')
            m=measure(c,drive=drive)
            masks=[(c==0)|(c==1),blocked(drive),drive*48000*.1/1000>=1,(c<=.01)|(c>=.99)]
            hist=np.array([np.bincount(v.sum(axis=1),minlength=3) for v in masks])
            np.testing.assert_array_equal(hist[[0,2]],[m['field_ms'],m['rate_ms']])
            out[f'{label}_{g}']=hist
    return out


def main():
    report={}
    for condition in ('learning_off','paired'):
        rows=[]
        for seed in range(6):
            width=float((ROOT/f'data/local/research98/seed{seed}/body.params').read_text().split()[21])/1000
            for order in (['indexed_memory98'] if condition=='learning_off' else ['indexed_memory98','indexed_second98']):
                root=DEST.parent/order/'intact'/condition/f'seed{seed}'
                for sign in (-1,1):
                    for group in ('A+','B+'):
                        with np.load(root/f'{group}B_{sign}.npz') as z:
                            trace=z['trace']
                        if condition=='learning_off' and group=='B+':
                            np.testing.assert_array_equal(trace,prev)
                            continue
                        prev=trace
                        rows.append(assess(trace,sign,width))
        report[condition]={}
        for k in rows[0]:
            hist=sum(r[k] for r in rows)
            np.testing.assert_array_equal(hist.sum(1),len(rows)*20000)
            report[condition][k]=hist.tolist()
            print(condition,k,'both %',np.round(100*hist[:,2]/(len(rows)*20000),3),'one %',np.round(100*hist[:,1]/(len(rows)*20000),3))
    long=[]
    for seed in range(6):
        width=float((ROOT/f'data/local/research98/seed{seed}/body.params').read_text().split()[21])/1000
        for sign in (-1,1):
            with np.load(DEST.parent/'bilateral_recovery98'/f'{seed}_{sign}.npz') as z:
                x=z['trace']
            with np.load(DEST.parent/'indexed_memory98/intact/paired'/f'seed{seed}/B+B_{sign}.npz') as z:
                np.testing.assert_array_equal(x[:20000,:46],z['trace'])
            long.append(assess(x,sign,width))
    report['long']={}
    for k in long[0]:
        hist=sum(r[k] for r in long)
        np.testing.assert_array_equal(hist.sum(1),1440000)
        report['long'][k]=hist.tolist()
        print('long',k,'both %',np.round(100*hist[:,2]/1440000,3),'one %',np.round(100*hist[:,1]/1440000,3))
    print(json.dumps(report))


if __name__=='__main__':
    main()
