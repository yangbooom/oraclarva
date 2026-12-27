"""Exchange lateral Poisson draws in a temporary host-only cast build."""
from score_mbe_panel import ROOT, np, json
from mbe_restore import Path, ix, tempfile, subprocess, ThreadPoolExecutor

DRIVER=r"""
#include "mobile_cast.hpp"
#include <iostream>
int main(int argc,char** argv) {
  if(argc!=2) return 1;
  oraclarva::MobileCast cast(argv[1]);
  for(int t=0;t<20000;++t) {
    oraclarva::MobileCast::Counts row;
    if(!std::cin.read(reinterpret_cast<char*>(row.data()),sizeof(row))) return 2;
    auto f=cast.Begin(row);
    std::cout.put(f.cast[0]+2*f.cast[1]);
    cast.End({});
  }
}
"""


def build(tmp,swap):
    native=ix.base.ROOT/'native'
    code=(native/'mobile_cast.cpp').read_text()
    if swap:
        mark='  auto& external = steering_external_;'
        assert code.count(mark)==1 and code.count('Poisson() * background_')==2
        code=code.replace('Poisson() * background_', 'draw[2*(1-side)] * background_',1)
        code=code.replace('Poisson() * background_', 'draw[2*(1-side)+1] * background_')
        code=code.replace(mark,mark+'\n  const auto draw=std::array<double,4>{double(Poisson()),double(Poisson()),double(Poisson()),double(Poisson())};')
    src=tmp/'cast.cpp'
    src.write_text(code+'\n'+DRIVER)
    exe=tmp/str(int(swap))
    subprocess.run(['c++','-std=c++17','-O3','-ffp-contract=off','-I',native,src,
                    native/'lif_core.cpp','-o',exe],check=True)
    return exe


def first(x):
    t=np.flatnonzero(x)
    return (int(t[0]),int(x[t[0]])) if t.size else (-1,0)


def run(exes,key):
    s=int(key[0])
    path=ix.base.ROOT/f'data/local/research98/seed{s}/cast'
    with np.load(ROOT/f'{key}.npz') as z:
        x=z['events']
    def replay(exe,row):
        raw=subprocess.check_output([exe,path],input=row.tobytes())
        assert len(raw)==20000
        return np.frombuffer(raw,np.uint8)
    pairs=[]
    for i in (0,1):
        row=x[:,i,:][:,[0,1,4]]
        original=replay(exes[0],row)
        np.testing.assert_array_equal(original,x[:,i,5]+2*x[:,i,6])
        mirror=replay(exes[1],row[:,[1,0,2]])
        np.testing.assert_array_equal(mirror,2*x[:,i,5]+x[:,i,6])
        swapped=replay(exes[1],row)
        pairs.append([first(original),first(swapped)])
    return key,pairs


def main():
    keys=json.loads((ROOT/'report.json').read_text())
    assert len(keys)==216
    with tempfile.TemporaryDirectory() as td,ThreadPoolExecutor(6) as pool:
        exes=[build(Path(td),swap) for swap in (False,True)]
        rows=dict(pool.map(lambda k:run(exes,k),keys))
    (ROOT/'swap.json').write_text(json.dumps(rows,indent=2))
    for s in range(6):
        pairs=[(t,u,a,b) for k,v in rows.items() if k.startswith(f'{s}-')
               for (t,a),(u,b) in v if a in (1,2)]
        print(s,len(pairs),sum(a+b==3 for t,u,a,b in pairs),
              sum(a+b==3 and t==u for t,u,a,b in pairs),sum(b==0 for t,u,a,b in pairs))


if __name__=='__main__':
    main()
