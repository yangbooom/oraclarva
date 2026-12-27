"""Trace sensory and descending activity during matched B trials, no intervention."""
from shift_recovery import build,Path,shutil,tempfile,subprocess,ThreadPoolExecutor,np,json
from matched_movement import DEST as SOURCE,prepare,ix
from matched_a import graph_for,ORDERS,ARMS

OUT=SOURCE.parent/'restart_probe98'
DRIVER='''#include "research_loop.hpp"
#include <iostream>
using namespace oraclarva;
int main(int,char** argv){
  ResearchLoop loop(argv[1],false);
  const double gy=std::stod(argv[2]);
  ResearchLoop::Timing timing{};
  for(int i=0;i<20000;++i){
    auto row=loop.Step(.5,0.,gy,{},nullptr,&timing);
    std::cout.write((char*)row.data(),46*sizeof(double));
    std::cout.write((char*)raw_drive,sizeof raw_drive);
    std::cout.write((char*)fired,sizeof fired);
    std::cout.write((char*)timing.data(),7*sizeof(double));
  }
}'''


def main(root,cut=False,sign=-1):
    assert sign in (-1,1)
    dest=OUT/"cut43" if cut else OUT
    dest.mkdir(exist_ok=True)
    exe=build(root/'host',1,DRIVER)
    refs=json.loads((SOURCE/'0.json').read_text())
    def run(tag):
        folder=root/tag
        raw=subprocess.check_output([exe,folder,str(sign*5000)])
        x=np.frombuffer(raw,np.float64).reshape(20000,105)
        assert np.isfinite(x).all()
        with np.load(SOURCE/f'{tag}.npz') as z:
            n=1000 if cut else len(x)
            np.testing.assert_array_equal(x[:n,:46],z['trace'][:n])
        np.testing.assert_array_equal(x[:,39:45],x[:,67:73])
        np.testing.assert_array_equal(x[:,45],x[:,103:].any(1))
        np.savez_compressed(dest/f'{tag}.npz',trace=x)
        print(tag,flush=True)
    jobs=[]
    for o in ORDERS:
        for a in ARMS:
            tag=f'0-{o}-{a}-{sign}'
            folder=root/tag
            folder.mkdir()
            assert len(list(prepare(folder,0)))==8
            shutil.copyfile(graph_for(0,o,a),folder/'brain.olb')
            r,=[r for r in refs if (r['order'],r['arm'],r['sign'])==(o,a,sign)]
            assert r['graph']==ix.base.digest(folder/'brain.olb')
            assert r['channels']==ix.base.digest(folder/'brain.orn')
            if cut:
                path=folder/'axial'
                assert not path.is_symlink()
                lines=path.read_text().splitlines(keepends=True)
                edge='synapse 43 17 4e-09 inhibitory 0\n'
                assert lines.count(edge)==1
                lines.remove(edge)
                path.unlink()
                path.write_text(''.join(lines))
            jobs.append(tag)
    with ThreadPoolExecutor(6) as pool:
        list(pool.map(run,jobs))


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        import sys
        main(Path(tmp),cut="--cut43" in sys.argv,sign=1 if "--positive" in sys.argv else -1)
