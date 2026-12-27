"""Add only the cast PDM branch to forward crossing, preserving axial PDM."""
from forward_cross import (DEST,configure,edit,build,DRIVER,Path,shutil,tempfile,
                           subprocess,ThreadPoolExecutor,np,json,prepare,ix,graph_for,ORDERS,SOURCE)
OUT=DEST.parent/'forward_cast_cross98'


def cast_config(native):
    configure(native)
    h=native/'research_loop.hpp'
    edit(h,'auto frame = cast_.Begin({counts[0], counts[1], counts[4]});',
           'auto frame = cast_.Begin({counts[0], counts[1], other[4]});')
    edit(h,'inline double original_forward;', 'inline double original_forward,cast_pdm;')
    edit(h,'original_forward=counts[3];','original_forward=counts[3]; cast_pdm=other[4];')


def main(root):
    OUT.mkdir(exist_ok=True)
    driver=DRIVER.replace('  ResearchLoop loop','''  MobileOdorLoop other(argv[3],std::string(argv[1])+"/brain.orn");
  second_brain=&other;
  ResearchLoop loop''').replace('7*sizeof(double));','''7*sizeof(double));
    std::cout.write((char*)&original_forward,sizeof(double));
    std::cout.write((char*)&cast_pdm,sizeof(double));''')
    exe=build(root/'host',1,driver,cast_config)
    refs=json.loads((SOURCE/'0.json').read_text())
    for o in ORDERS:
        folder=root/o
        folder.mkdir()
        assert len(list(prepare(folder,0)))==8
        shutil.copyfile(graph_for(0,o,'omit'),folder/'brain.olb')
        for r in refs:
            if r['order']==o:
                assert r['channels']==ix.base.digest(folder/'brain.orn')
                assert r['graph']==ix.base.digest(graph_for(0,o,r['arm']))
    def run(job):
        o,k=job
        raw=subprocess.check_output([exe,root/o,str(k*5000),graph_for(0,o,'B+')])
        x=np.frombuffer(raw,np.float64).reshape(20000,107)
        assert np.isfinite(x).all()
        np.testing.assert_array_equal(x[:,39:45],x[:,67:73])
        np.testing.assert_array_equal(x[:,45],x[:,103:105].any(1))
        np.savez_compressed(OUT/f'{o}-{k}.npz',trace=x)
        print(o,k,np.flatnonzero(x[:,45]),flush=True)
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(run,[(o,k) for o in ORDERS for k in (-1,1)]))


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        main(Path(tmp))
