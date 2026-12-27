"""Closed-loop path attribution with two brains sensing the same moving head."""
from restart_probe import (SOURCE,OUT,DRIVER,build,Path,shutil,tempfile,subprocess,
                           ThreadPoolExecutor,np,json,prepare,ix,graph_for,ORDERS)
from shift_recovery import edit

DEST=SOURCE.parent/'forward_cross98'


def configure(native):
    h=native/'research_loop.hpp'
    edit(h,'class ResearchLoop {','''inline MobileOdorLoop* second_brain=nullptr;
inline double original_forward;
class ResearchLoop {''')
    edit(h,'auto counts = brain_.Advance(sample(true), sample(false), input.brain);','''const auto l=sample(true),r=sample(false);
    auto counts=brain_.Advance(l,r,input.brain);
    const auto other=second_brain->Advance(l,r,input.brain);
    if(brain_.sensory()!=second_brain->sensory()) throw std::runtime_error("sensory mismatch");
    original_forward=counts[3];
    counts[3]=other[3];''')


def main(root):
    DEST.mkdir(exist_ok=True)
    driver=DRIVER.replace('  ResearchLoop loop', '''  MobileOdorLoop other(argv[3],std::string(argv[1])+"/brain.orn");
  second_brain=&other;
  ResearchLoop loop''').replace('7*sizeof(double));','7*sizeof(double));\n    std::cout.write((char*)&original_forward,sizeof(double));')
    exe=build(root/'host',1,driver,configure)
    refs=json.loads((SOURCE/'0.json').read_text())
    jobs=[]
    for o in ORDERS:
        for a,b in [('omit','B+'),('B+','omit')]:
            folder=root/f'{o}-{a}'
            folder.mkdir()
            assert len(list(prepare(folder,0)))==8
            shutil.copyfile(graph_for(0,o,a),folder/'brain.olb')
            for g in (a,b):
                for k in (-1,1):
                    ref,=[r for r in refs if (r['order'],r['arm'],r['sign'])==(o,g,k)]
                    assert ix.base.digest(graph_for(0,o,g))==ref['graph']
                    assert ix.base.digest(folder/'brain.orn')==ref['channels']
            if o=='AB':
                jobs.append((folder,o,a,a,-1))
            jobs.extend((folder,o,a,b,k) for k in (-1,1))
    def run(job):
        folder,o,a,b,k=job
        tag=f'{o}-{a}-{b}-{k}'
        raw=subprocess.check_output([exe,folder,str(k*5000),graph_for(0,o,b)])
        x=np.frombuffer(raw,np.float64).reshape(20000,106)
        assert np.isfinite(x).all()
        np.testing.assert_array_equal(x[:,39:45],x[:,67:73])
        if a==b:
            with np.load(OUT/f'0-{o}-{a}-{k}.npz') as z:
                np.testing.assert_array_equal(x[:,:105],z['trace'])
            np.testing.assert_array_equal(x[:,101],x[:,105])
        np.savez_compressed(DEST/f'{tag}.npz',trace=x)
        print(tag,np.flatnonzero(x[:,44]),np.flatnonzero(x[:,43]),flush=True)
    with ThreadPoolExecutor(6) as pool:
        list(pool.map(run,jobs))


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        main(Path(tmp))
