"""Static A3 tendon Jacobians at q=0 from XML, without a physics step."""
from xml.etree import ElementTree as ET
from pathlib import Path
import json
import numpy as np

ROOT=Path(__file__).resolve().parents[1]/'data/local'
SOURCE=ROOT/'research98'
OUT=ROOT/'l1em_public_connectome/runs/control/mujoco_v1/matched_hold_cut98/history/regions'


def vector(node):
    return np.fromstring(node.get('pos'),sep=' ')


def analyze(folder):
    root=ET.parse(folder/'body.xml')
    a=root.find(".//body[@name='n6']")
    b=a.find("body[@name='n7']")
    joint=b.find("joint[@name='yaw7']")
    assert joint.get('axis')=='0 0 1' and joint.get('pos','0 0 0')=='0 0 0'
    assert not any(k in b.attrib for k in ('quat','euler','axisangle','xyaxes','zaxis'))
    rows=(folder/'muscles.map').read_text().splitlines()
    first=22+int(rows[20])
    fibers=[tuple(map(int,r.split()[:4])) for r in rows[first:first+348]]
    activators=root.find('actuator')
    hold=(folder/'cast').read_text().splitlines()[22:24]
    result=[]
    for side,line in enumerate(hold):
        flag,count,*ids=map(int,line.split())
        assert flag==0 and count==len(ids)==6
        for mn,seg,lr,idx in fibers:
            if mn not in ids:
                continue
            assert seg==2 and lr==side
            if idx<0:
                continue
            act=activators[idx]
            tendon=root.find(".//spatial[@name='%s']"%act.get('tendon'))
            o,i=tendon.findall('site')
            p=vector(a.find("site[@name='%s']"%o.get('site')))
            q=vector(b.find("site[@name='%s']"%i.get('site')))
            r=vector(b)+q-p
            L=np.linalg.norm(r)
            unit=r/L
            gain=float(act.get('gainprm'))
            assert gain<0 and act.get('biasprm')=='0 0 0'
            jac=np.cross(q,unit)
            def length(t):
                c,s=np.cos(t),np.sin(t)
                return np.linalg.norm(vector(b)+np.array([[c,-s,0],[s,c,0],[0,0,1]])@q-p)
            h=1e-6
            np.testing.assert_allclose(jac[2],(length(h)-length(-h))/(2*h),atol=1e-10,rtol=0)
            result.append(dict(side=side,motor=mn,actuator=idx,name=act.get('name'),length_mm=float(L),
                               yaw_mm=float(jac[2]),yaw_nN_mm=float(gain*jac[2]),
                               pitch_nN_mm=float(gain*jac[1]),axial_nN=float(gain*unit[0])))
    assert len(result)==12
    for l,r in zip(result[:6],result[6:]):
        assert l['name'].replace('_left_','_right_')==r['name']
        np.testing.assert_allclose(l['yaw_mm'],-r['yaw_mm'],atol=1e-12)
        for k in ('length_mm','pitch_nN_mm','axial_nN'):
            np.testing.assert_allclose(l[k],r[k],atol=1e-12)
    return result


if __name__=='__main__':
    rows=analyze(SOURCE/'seed0')
    for s in range(1,6):
        assert analyze(SOURCE/f'seed{s}')==rows
    for r in rows:
        print(r['name'],r['motor'],round(1000*r['length_mm'],3),round(1000*r['yaw_mm'],3),round(r['yaw_nN_mm'],3))
    for side in range(2):
        print(side,{k:sum(r[k] for r in rows if r['side']==side) for k in ('yaw_mm','yaw_nN_mm','pitch_nN_mm','axial_nN')})
    (OUT/'a3_hold_moment.json').write_text(json.dumps(rows,indent=2))
