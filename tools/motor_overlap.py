"""Read-only observation of the intact 120 s Step 98 motor output."""
from hold_force import layout,ix,Path,tempfile,ThreadPoolExecutor,subprocess,np,json,os
from track_d_native import extract,d

DEST=d.STEP.parent/'motor_overlap98'


def mapping(src):
    groups,act=layout(src)
    ids=sum(groups[:2],[])
    actuators=sum(act[:2],[])
    lines=(src/'muscles.map').read_text().splitlines()
    j,=[j for j,l in enumerate(lines) if l.startswith('348 ')]
    mapping={int(q[3]):int(q[0]) for q in (l.split() for l in lines[j+1:j+349]) if int(q[3])>=0}
    owners=[mapping[a] for a in actuators]
    assert len(ids)==12 and len(actuators)==46 and len(set(owners)&set(ids))==10
    return ids,actuators,owners


def build(root):
    native=ix.base.ROOT/'native'
    ids,act,_=mapping(ix.base.ROOT/'data/local/research98/seed0')
    text=(native/'research_loop.hpp').read_text()
    before='::probe.fill(0);\n'
    after=''
    for j,i in enumerate(ids):
        before+=f'if(frame.axial.count({i})) ::probe[{j}]=frame.axial.at({i});\n'
        after+=f'::probe[{j+12}]=std::find(spikes.begin(),spikes.end(),{i})!=spikes.end();\n'
    for j,i in enumerate(act):
        after+=f'::probe[{j+24}]=-body_.data().actuator_force[{i}];\n'
    text=text.replace('    mark(1);',before+'    mark(1);').replace('    mark(4);',after+'    mark(4);')
    (root/'loop.hpp').write_text(text.replace('#include "',f'#include "{native}/'))
    (root/'driver.cpp').write_text('''#include <iostream>
#include <array>
std::array<double,70> probe{};
#include "loop.hpp"
int main(int argc,char** argv) {
  if(argc!=2) return 2;
  oraclarva::ResearchLoop loop(argv[1]);
  for(int t=0;t<120000;++t) {
    auto row=loop.Step(.5,0.,0.);
    std::cout.write(reinterpret_cast<char*>(row.data()),sizeof(row));
    std::cout.write(reinterpret_cast<char*>(probe.data()),sizeof(probe));
  }
  return std::cout.good()?0:3;
}
''')
    return ix.base.build(root,driver=os.path.relpath(root/'driver',native))


def run(exe,s):
    src=ix.base.ROOT/f'data/local/research98/seed{s}'
    assert ix.base.verify(src)['seed']==s
    assert mapping(src)==mapping(src.parent/'seed0')
    raw=subprocess.check_output([exe,src])
    x=np.frombuffer(raw,np.float64).reshape(120000,116)
    assert np.isfinite(x).all() and (x[:,46:]>=0).all() and np.isin(x[:,58:70],[0,1]).all()
    arrays,*_=extract(x[:,:46])
    with np.load(d.STEP.with_suffix('')/f'seed{s}.npz') as z:
        for name in ['nodes_um','casts']+[f'spikes_A{i}' for i in range(1,7)]:
            np.testing.assert_array_equal(arrays[name],z[name])
    np.savez_compressed(DEST/f'{s}.npz',probe=x[:,46:],events=x[:,39:46])
    print(s,flush=True)


if __name__=='__main__':
    DEST.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp,ThreadPoolExecutor(6) as pool:
        exe=build(Path(tmp))
        jobs=[pool.submit(run,exe,s) for s in range(6)]
        for j in jobs:
            j.result()
