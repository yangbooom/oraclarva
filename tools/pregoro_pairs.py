"""Exact linear contributions through the first missing axial spike, not beyond."""
from itertools import combinations
from pathlib import Path
import json
import tempfile
import subprocess
import shutil
import numpy as np
import check_native_research as host
from pregoro_loop import OUT,DEST,base,read,first


def build(root, *, sources=False):
    native=root/'native'
    native.mkdir()
    for pattern in ('*.cpp','*.hpp','*.inc','*.h'):
        for src in (host.ROOT/'native').glob(pattern):
            shutil.copyfile(src,native/src.name)
    core=native/'lif_core.cpp'
    src=core.read_text()
    mark='    voltage_v_[neuron_id] += dv;'
    assert src.count(mark)==1
    core.write_text('double a6_peak;\n'+src.replace(mark,mark+'''
    if(neuron_count_==344 && neuron_id==18) a6_peak=voltage_v_[neuron_id];'''))
    path=native/'recast_axial.cpp'
    src=path.read_text()
    marker='std::cout.write(reinterpret_cast<const char*>(row),sizeof(row));'
    assert src.count(marker)==1
    path.write_text('extern double a6_peak;\n'+src.replace(marker,marker+'''
    std::cout.write(reinterpret_cast<char*>(&a6_peak),sizeof(a6_peak));'''))
    if sources:
        src=core.read_text().replace('double a6_peak;', 'double a6_peak, a6_external;')
        src=src.replace('a6_peak=voltage_v_[neuron_id];',
                        '{a6_peak=voltage_v_[neuron_id]; a6_external=external_a;}')
        core.write_text(src)
        src=path.read_text().replace('extern double a6_peak;', 'extern double a6_peak,a6_external;')
        src=src.replace('fired(43),fired(2),fired(3),fired(17),fired(18)',
                        'fired(0),fired(10),fired(3),fired(24),fired(43),fired(18)')
        src=src.replace('sizeof(a6_peak));','sizeof(a6_peak)); std::cout.write(reinterpret_cast<char*>(&a6_external),8);')
        path.write_text(src)
    prev=host.ROOT
    try:
        host.ROOT=root
        return host.build(root,driver='recast_axial')
    finally:
        host.ROOT=prev


def losses(counts,fired,voltage,pairs):
    current=np.zeros(counts.shape[1])
    v=current.copy()
    out=np.full(len(pairs),-1,int)
    ref=0
    for t,c in enumerate(counts):
        current=(current+c*1.5e-10)*np.exp(-.2)
        if ref:
            assert not fired[t]
            ref-=1
            continue
        v=.95*v+5e6*current
        assert fired[t]==(voltage[t]>=-.05)
        if fired[t]:
            residual=voltage[t]+.05-v[pairs].sum(axis=1)
            if np.any(abs(residual)<1e-12):
                raise ValueError('ambiguous threshold')
            out[(out<0)&(residual<0)]=t
            ref=2
            v.fill(0)
    return out


def calculate():
    data=json.loads((DEST/'cells.json').read_text())
    ids=data['skids']
    pairs=np.array(list(combinations(range(len(ids)),2)))
    target=sorted([ids.index(k) for k in ('3620633','3946166')])
    index=pairs.tolist().index(target)
    result=[]
    with tempfile.TemporaryDirectory() as tmp:
        exe=build(Path(tmp))
        for r in data['rows']:
            s,l,g,k=r['tag']
            folder=base.ROOT/f'data/local/research98/seed{s}'
            cfg=(folder/'axial').read_text().splitlines()
            assert cfg[:10]==['neuron_count 344','config dt_s 0.001','config tau_m_s 0.02',
                'config tau_exc_s 0.005','config tau_inh_s 0.01','config resistance_ohm 100000000.0',
                'config v_rest_v -0.065','config v_reset_v -0.065','config v_threshold_v -0.05','config refractory_s 0.002']
            assert (folder/'axial.bridge').read_text().splitlines()[1]=='18 1.5e-10'
            x=read((s,l,g,-k))
            raw=subprocess.check_output([exe,folder],input=x.tobytes())
            y=np.frombuffer(raw,dtype=[('spikes','u1',5),('voltage','<f8')])
            np.testing.assert_array_equal(y['spikes'][:,4],x[:,44])
            with np.load(DEST/f'cells-{s}-{l}-{g}-high.npz') as z:
                counts=z['counts']
            np.testing.assert_array_equal(counts.sum(1),x[:len(counts),49])
            lost=losses(counts,x[:,44],y['voltage'],pairs)
            result.append(dict(tag=[s,l,g,-k],stop=len(counts),lost=lost.tolist()))
    return dict(ids=ids,pairs=pairs.tolist(),index=index,rows=result)


def verify(data):
    assert len(data['rows'])==20 and len(data['pairs'])==406
    i=data['index']
    for r in data['rows']:
        tag=r['tag']
        x=read(tag)
        with np.load(OUT/('-'.join(map(str,tag))+'.npz')) as z:
            y=z['trace']
        t=first(x[:r['stop'],44]!=y[:r['stop'],44])
        assert (-1 if t is None else t)==r['lost'][i]
    n=(np.array([r['lost'] for r in data['rows']])>=0).sum(0)
    return dict(target=int(n[i]),at_least=int((n>=n[i]).sum()),greater=int((n>n[i]).sum()),
                median=float(np.median(n)),maximum=int(n.max()))


if __name__=='__main__':
    data=calculate()
    (OUT/'pairs.json').write_text(json.dumps(data))
    print(verify(data),flush=True)
