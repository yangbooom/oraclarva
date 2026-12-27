"""Resolve signed displacement using the pre-tick tail-to-midpoint axis."""
import json
import numpy as np
import cross_indexed_order as cross


def components(trace):
    if trace.ndim!=2 or trace.shape[1]!=46 or not len(trace) or not np.isfinite(trace).all():
        raise ValueError('invalid trajectory')
    xy=trace[:,:39].reshape(-1,13,3)[:,:,:2]*1e6
    center=xy.mean(axis=1)
    step=np.diff(center,axis=0,prepend=center[:1])
    step[0,1]=center[0,1]
    axis=np.vstack(([1.,0.],xy[:-1,6]-xy[:-1,12]))
    length=np.linalg.norm(axis,axis=1)
    if (length<=1e-9).any():
        raise ValueError('undefined posterior axis')
    axis/=length[:,None]
    along=(step*axis).sum(1)
    lateral=step[:,1]-along*axis[:,1]
    forward=np.maximum(along,0)*axis[:,1]
    backward=np.minimum(along,0)*axis[:,1]
    parts=[float(v.sum()) for v in (forward,backward,lateral)]
    end=cross.base.displacement_y_um(trace)
    if abs(sum(parts)-end)>1e-8:
        raise ValueError('component sum drift')
    return dict(forward=parts[0],backward=parts[1],lateral=parts[2],center=end,
                head=float(xy[-1,0,1]),mid=float(xy[-1,6,1]),tail=float(xy[-1,12,1]))


def run():
    scores=[]
    for s in range(6):
        slots=[]
        for root in (cross.FIRST,cross.DEST):
            folder=root/'intact/paired'
            data=json.loads((folder/f'{s}.json').read_text())
            slot={}
            for row in data['trials']:
                g,o,k=row['group'],row['odor'],row['sign']
                with np.load(folder/f'seed{s}'/f'{g}{o}_{k}.npz') as z:
                    values=components(z['trace'])
                if values['center']!=row['displacement_y_um']:
                    raise ValueError('endpoint mismatch')
                slot[g,o,k]=values
            slots.append(slot)
        result={}
        for key in values:
            a,b=[{k:v[key] for k,v in slot.items()} for slot in slots]
            result[key]={}
            for order,left,right in [('AB',a,b),('BA',b,a)]:
                merged={k:(left if k[0]=='A+' else right)[k] for k in a}
                result[key][order]=cross.base.d.memory_score(merged)
            for odor in 'AB':
                result[key][odor]=(result[key]['AB'][odor]+result[key]['BA'][odor])/2
        scores.append(result)
    return scores


if __name__=='__main__':
    rows=run()
    (cross.DEST/'kinematics.json').write_text(json.dumps(rows,indent=2))
    for key in rows[0]:
        for o in 'AB':
            v=np.array([r[key][o] for r in rows])
            print(key,o,round(v.mean(),3),sum(v>0),v.round(2))
