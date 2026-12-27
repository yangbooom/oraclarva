"""Host-only sensory replay. Leave recipient spike adaptation and mechanics live."""
from shift_two import (ix,fixture,native_sources,DEST,Path,subprocess,shutil,tempfile,
                       np,json,ThreadPoolExecutor,patch,extract)
from shift_two_order import order

N=40000
OUT=DEST.parent/'shift_recovery98'
MASKS=(255,2,4,64,253,251)


def edit(file,old,new):
    s=file.read_text()
    assert s.count(old)==1
    file.write_text(s.replace(old,new))


def build(root,shift,driver=None,configure=None):
    root.mkdir()
    native=native_sources(root)
    if configure is not None:
        configure(native)
    if shift==1:
        shutil.copyfile(ix.base.ROOT/'native/mobile_cast.cpp',native/'mobile_cast.cpp')
    edit(native/'mobile_feedback.hpp','namespace oraclarva {','''namespace oraclarva {
inline double raw_drive[8], donor[8], fired[44];
inline int replay_mask;''')
    edit(native/'mobile_feedback.hpp','const double current = value','''raw_drive[i]=value;
    if (replay_mask & (1<<i)) value=donor[i];
    const double current = value''')
    edit(native/'mobile_axial.hpp','feedback.Adapt(spikes);','''feedback.Adapt(spikes);
    std::fill_n(fired,44,0.);
    for(auto j:spikes) if(j<44) fired[j]=1.;''')
    (native/'probe.cpp').write_text(driver or '''#include "research_loop.hpp"
#include <iostream>
using namespace oraclarva;
int main(int,char** argv){
  ResearchLoop loop(argv[1],false);
  replay_mask=std::stoi(argv[3]);
  for(int i=0;i<std::stoi(argv[2]);++i){
    if(replay_mask && !std::cin.read((char*)donor,sizeof donor)) return 2;
    auto row=loop.Step(.5,0.,0.);
    std::cout.write((char*)row.data(),46*sizeof(double));
    std::cout.write((char*)raw_drive,sizeof raw_drive);
    std::cout.write((char*)fired,sizeof fired);
  }
}''')
    with patch.dict(ix.base.build.__globals__,ROOT=root):
        return ix.base.build(root,driver='probe',counter=True,thin=True)


def check(s,x):
    if s==2:
        with np.load(DEST/'0.npz') as z:
            np.testing.assert_array_equal(x[:,:46],z['trace'][:N])
    else:
        nodes,casts,waves=extract(x[:,:46])
        with np.load(DEST.parent/'crawl_v98/seed0.npz') as z:
            np.testing.assert_array_equal(nodes,z['nodes_um'][:N//10])
            for name,t in zip(['casts']+[f'spikes_A{i}' for i in range(5,0,-1)],[casts]+waves):
                np.testing.assert_array_equal(t,z[name][z[name]<N])


def summarize(x):
    seq=order({i:np.flatnonzero(x[:,38+i]) for i in range(1,6)})
    return next((r for r in seq if r['a']>=30000),None)


def main(root):
    OUT.mkdir(exist_ok=True)
    src=ix.base.ROOT/'data/local/research98/seed0'
    assert ix.base.verify(src)['seed']==0
    hold=fixture(root)
    second=root/'second'
    shutil.copytree(src,second)
    shutil.copyfile(hold,second/'cast.hold')
    arms={s:(build(root/str(s),s),folder) for s,folder in [(1,src),(2,second)]}
    live={}
    def run(job):
        s,m=job
        data=live[3-s][:,46:54].tobytes() if m else None
        raw=subprocess.check_output([*arms[s],str(N),str(m)],input=data)
        x=np.frombuffer(raw,np.float64).reshape(N,98)
        assert np.isfinite(x).all()
        if not m:
            check(s,x)
            live[s]=x
        tag=f'{s}-{m}'
        np.savez_compressed(OUT/f'{tag}.npz',trace=x)
        result=summarize(x)
        print(tag,result,flush=True)
        return tag,result
    with ThreadPoolExecutor(6) as pool:
        rows=dict(pool.map(run,[(1,0),(2,0)]))
        rows.update(pool.map(run,[(s,m) for m in MASKS for s in (1,2)]))
    (OUT/'results.json').write_text(json.dumps(rows,indent=2))


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        main(Path(tmp))
