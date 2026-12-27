"""Static pre-step A2 wall drive at inferred sensor-5 ticks. No integration."""
from pathlib import Path
from xml.etree import ElementTree as ET
from itertools import product
import numpy as np
from score_pregoro import trains

root=Path(__file__).resolve().parents[1]/'data/local'
base=root/'l1em_public_connectome/runs/control/mujoco_v1/matched_odor_cross98/pair_cut'


def geometry(s):
    folder=root/f'research98/seed{s}'
    xml=ET.parse(folder/'body.xml')
    origin=[]
    parent=xml.find('worldbody')
    for j in range(13):
        parent=parent.find(f"body[@name='n{j}']")
        assert not any(v in parent.attrib for v in ('quat','axisangle','euler','xyaxes','zaxis'))
        origin.append(np.fromstring(parent.get('pos'),sep=' '))
    lines=(folder/'axial.feedback').read_text().splitlines()
    widths=np.fromstring(lines[0],sep=' ')
    assert np.fromstring(lines[3],sep=' ').tolist()==[1e-8,1e8,0.,1000.]
    return np.cumsum(origin,axis=0)/1000,widths


def terms(x,origin,widths):
    p=np.concatenate([origin[None],x[:-1,:39].reshape(-1,13,3)])
    def wall(j):
        v=p[:,j-1,:2]-p[:,j+1,:2]
        n=np.stack([-v[:,1],v[:,0]],1)/np.linalg.norm(v,axis=1)[:,None]
        return p[:,None,j]+np.c_[n*widths[j],np.zeros(len(v))][:,None]*np.array([1,-1])[None,:,None]
    length=np.linalg.norm(wall(5)-wall(6),axis=2)
    strain=np.maximum(0,(length[0]-length)/length[0]-1e-8)*1e8
    speed=np.maximum(0,-np.diff(length,axis=0,prepend=length[:1])/.001/length[0])*1000
    return np.stack([np.minimum(1,v.min(1)) for v in (strain,speed,strain+speed)],axis=1)


if __name__=="__main__":
    rows=[]
    for s in range(6):
        origin,widths=geometry(s)
        for d,o,g,k in product('AB',('AB','BA'),('A+','B+','omit'),(-1,1)):
            with np.load(base/f'{d}-{s}-{o}-{g}-{k}.npz') as z:
                x=z['trace']
            v=terms(x,origin,widths)
            a1=np.flatnonzero(x[:,39])
            a2=np.flatnonzero(x[:,40])
            complete={seq[-1] for seq in trains(x)}
            for i,t in enumerate(a1):
                u=t-572
                assert u>=172
                if s==4 and g!='B+' and k==-1:
                    assert t==5666+5008*i and t not in complete
                rows.append((s,d,o,g,k,i,t,0 if not i else t-a1[i-1],t in complete,
                             any(300<=t-a2t<=900 for a2t in a2),v[u],(v[u-172:u+1]==1).sum(0)))


    def show(name,group):
        if not group:return
        a=np.stack([r[-2] for r in group])
        b=np.stack([r[-1] for r in group])
        print(name,len(group),'at',(a==1).sum(0),'full',(b==173).sum(0),'med',np.median(b,axis=0),'range',b.min(0),b.max(0))


    for s in (4,None):
        for mode in ('first','5008','other'):
            for ok in (False,True):
                sub=[r for r in rows if (s==None or r[0]==s) and r[9]==ok and ('first' if r[5]==0 else '5008' if r[7]==5008 else 'other')==mode]
                show((s,mode,ok),sub)
    for i in (0,1,2):
        show(('fixed',i),[r for r in rows if r[0]==4 and r[3]!='B+' and r[4]==-1 and r[5]==i])
    for group in ([r for r in rows if r[7]==5008],[r for r in rows if r[5] and r[7]!=5008]):
        print('complete',sum(r[8] for r in group),'minmax',min(r[7] for r in group),max(r[7] for r in group))
        for ok in (False,True):
            show(('full train',ok),[r for r in group if r[8]==ok])
    print('first support exception',[(r[:10],r[10]) for r in rows if r[10][2]<1])
