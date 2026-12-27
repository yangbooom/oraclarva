"""Native sampling, self-replay and two crossed sensory controls for T1."""
import os
from t1_single import OUT,SOURCE,ix,single,prepare,graph_for,shutil,Path,np,tempfile,subprocess,ThreadPoolExecutor
from matched_replay import concentrations


def build(root):
    native=ix.base.ROOT/'native'
    text=(native/'research_loop.hpp').read_text()
    old='auto counts = brain_.Advance(sample(true), sample(false), input.brain);'
    assert text.count(old)==1
    text=text.replace(old,'''if (!::replay) { ::odor[0]=sample(true); ::odor[1]=sample(false); }
    auto counts = brain_.Advance(::odor[0], ::odor[1], input.brain);''')
    (root/'t1_instrumented.hpp').write_text(text.replace('#include "',f'#include "{native}/'))
    shutil.copyfile(native/'t1_history.cpp',root/'driver.cpp')
    return ix.base.build(root,driver=os.path.relpath(root/"driver",native),counter=True,thin=True)


def run(exe,folder,c=None):
    raw=subprocess.check_output([exe,folder,'live' if c is None else 'replay'],
                                input=None if c is None else c.tobytes())
    x=np.frombuffer(raw,np.float64).reshape(20000,55)
    assert np.isfinite(x).all() and (x[:,53:]>=0).all() and (x[:,53:]<=1).all()
    return x


def main():
    with tempfile.TemporaryDirectory() as tmp,ThreadPoolExecutor(2) as pool:
        root=Path(tmp)
        exe=build(root)
        a,b=root/'a',root/'b'
        a.mkdir()
        assert len(list(prepare(a,2)))==8
        shutil.copyfile(graph_for(2,'AB','B+'),a/'brain.olb')
        shutil.copytree(a,b)
        f=b/'thoracic.lif'
        f.write_text(single(f.read_text()))
        folders=[a,b]
        live=list(pool.map(lambda p:run(exe,p),folders))
        width=float((a/'body.params').read_text().split()[21])/1000
        for i,base in enumerate((SOURCE,OUT)):
            x=live[i]
            with np.load(base/'2-AB-B+-1.npz') as z:
                np.testing.assert_array_equal(x[:,:46],z['trace'])
            with np.load(OUT/'replay2_1.npz') as z:
                np.testing.assert_array_equal(x[:,46:51],z['dn'][:,i])
            print('reconstruction',i,abs(concentrations(x[:,:46],1,width)-x[:,53:]).max(),flush=True)
        np.save(OUT/'native_live.npy',live)
        same=list(pool.map(lambda i:run(exe,folders[i],live[i][:,53:]),range(2)))
        np.testing.assert_array_equal(live,same)
        print('self replay exact',flush=True)
        cross=list(pool.map(lambda i:run(exe,folders[i],live[1-i][:,53:]),range(2)))
        for i,x in enumerate(cross):
            np.testing.assert_array_equal(x[:,46:],live[1-i][:,46:])
        panel=np.array([[live[0],cross[0]],[cross[1],live[1]]])
        np.save(OUT/'history.npy',panel)
        y=panel[:,:,-1,1:39:3].mean(-1)*1e6
        print(y,'odor',np.diff(y,axis=1).ravel(),'body',np.diff(y,axis=0).ravel())


if __name__=='__main__':
    main()
