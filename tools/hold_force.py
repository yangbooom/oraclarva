"""Host-only, read-only measurement of A3–A6 during matched sensory replay."""
import xml.etree.ElementTree as ET
from hold_regions import (DEST,OUT,unique,remove,ix,graph_for,prepare,os,Path,
                          tempfile,ThreadPoolExecutor,shutil,np,json)
import subprocess

TARGET=DEST/'forces'


def layout(src):
    actuators=list(ET.parse(src/'body.xml').getroot().find('actuator'))
    groups=[]
    for seg in range(3,7):
        for side in ('left','right'):
            ids=[i for i,v in enumerate(actuators) if v.get('name','').startswith(f'a_A{seg}_{side}_')]
            assert ids and max(ids)<460
            groups.append(ids)
    motors=[list(map(int,line.split()[2:])) for line in (src/'cast').read_text().splitlines()[-8:]]
    assert all(len(v)==6 for v in motors) and len(set(sum(motors,[])))==48
    return motors,groups


def build(root, detail=False):
    native=ix.base.ROOT/'native'
    text=(native/'research_loop.hpp').read_text()
    old='auto counts = brain_.Advance(sample(true), sample(false), input.brain);'
    assert text.count(old)==1
    text=text.replace(old,'auto counts = brain_.Advance(::odor[0], ::odor[1], input.brain); (void)sample;')
    motors,groups=layout(ix.base.ROOT/'data/local/research98/seed2')
    before='::probe.fill(0);\n'
    after=''
    for j,ids in enumerate(motors):
        before+='for (auto id : {'+','.join(map(str,ids))+'}) { auto it=frame.axial.find(id); if(it!=frame.axial.end()) ::probe['+str(j)+']+=it->second; }\n'
        after+='for (std::size_t id : {'+','.join(map(str,ids))+'}) ::probe['+str(8+j)+']+=std::find(spikes.begin(),spikes.end(),id)!=spikes.end();\n'
        after+='for (auto id : {'+','.join(map(str,groups[j]))+'}) ::probe['+str(16+j)+']-=body_.data().actuator_force[id];\n'
    after+='std::copy(body_.normal().begin(),body_.normal().end(),::probe.begin()+24);'
    width=37
    if detail:
        ids=groups[0]+groups[1]
        assert len(ids)==46
        for i,index in enumerate(ids):
            after+=f'::probe[{37+i}]=muscles_.spike_ms()[{index}]; ::probe[{83+i}]=muscles_.controls()[{index}]; ::probe[{129+i}]=-body_.data().actuator_force[{index}];\n'
        width=175
    text=text.replace('    mark(1);' ,before+'    mark(1);').replace('    mark(4);',after+'    mark(4);')
    (root/'t1_instrumented.hpp').write_text(text.replace('#include "',f'#include "{native}/'))
    driver=(native/'t1_history.cpp').read_text().replace('#include <iostream>','#include <iostream>\n#include <array>\nstd::array<double,37> probe{};')
    driver=driver.replace('    auto row=','    if(!replay) return 5;\n    auto row=').replace('    std::cout.write(reinterpret_cast<char*>(odor),sizeof(odor));','    std::cout.write(reinterpret_cast<char*>(odor),sizeof(odor));\n    std::cout.write(reinterpret_cast<char*>(probe.data()),sizeof(probe));')
    (root/'driver.cpp').write_text(driver.replace('array<double,37>',f'array<double,{width}>'))
    return ix.base.build(root,driver=os.path.relpath(root/'driver',native),counter=True,thin=True)


def run(exe,work,key,ablate,detail=False):
    tag='-'.join(map(str,key))
    s,o,a,k=key
    folder=work.parent/f'{tag}_{ablate}'
    shutil.copytree(work,folder)
    shutil.copyfile(graph_for(s,o,a),folder/'brain.olb')
    if ablate:
        hold=folder/'cast.hold'
        hold.write_text(remove(hold.read_text(),'a3_a6'))
    path=DEST/f'{tag}_a3_a6.npz' if ablate else OUT/f'{tag}_00.npz'
    with np.load(path) as z:
        ref=z['trace']
    raw=subprocess.check_output([exe,folder,'replay'],input=ref[:,53:].tobytes())
    x=np.frombuffer(raw,np.float64).reshape(20000,230 if detail else 92)
    np.testing.assert_array_equal(x[:,:55],ref)
    assert np.isfinite(x).all() and (x[:,55:92]>=0).all()
    if detail:
        with np.load(TARGET/f'{tag}_{ablate}.npz') as z:
            np.testing.assert_array_equal(x[:,55:92],z['probe'])
        np.savez_compressed(TARGET/f'detail_{tag}_{ablate}.npz',trace=x[:,92:])
        return
    np.savez_compressed(TARGET/f'{tag}_{ablate}.npz',probe=x[:,55:])
    print(tag,ablate,flush=True)


def main(detail=False):
    assert os.environ['PYTHONHASHSEED']=='0'
    TARGET.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp,ThreadPoolExecutor(6) as pool:
        root=Path(tmp)
        assert layout(ix.base.ROOT/'data/local/research98/seed2')==layout(ix.base.ROOT/'data/local/research98/seed3')
        exe=build(root,detail)
        for s in (2,3):
            work=root/str(s)
            work.mkdir()
            assert len(list(prepare(work,s)))==8
        jobs=[pool.submit(run,exe,root/str(k[0]),k,i,detail) for k in unique() if not detail or k[1:3]==("AB","B+") for i in (0,1)]
        for j in jobs:
            j.result()


if __name__=='__main__':
    main()
