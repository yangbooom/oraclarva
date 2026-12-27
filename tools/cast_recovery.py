"""Trace A1 input and interrupt only direct cast drive to abdominal A1."""
from recovery_lesion import ROOT, DEST, verify, build, Path, shutil, tempfile, subprocess, np, ThreadPoolExecutor, trains
import check_native_research as native

OUT=DEST/'cast_recovery'


def patch(folder,name,old,new):
    p=folder/name
    text=p.read_text()
    if text.count(old)!=1:
        raise ValueError((name,old))
    p.write_text(text.replace(old,new))


def instrument(d):
    for pattern in ('*.cpp','*.hpp','*.h','*.inc'):
        for f in (ROOT/'native').glob(pattern):
            shutil.copyfile(f,d/f.name)
    for name in ['research_pdm_routes.cpp','mobile_muscles.cpp','mobile_cast.cpp']:
        p=d/name
        p.write_text('extern double audit_a1[9]; extern bool cut_a1;\n'+p.read_text())
    patch(d,'research_loop.hpp','counts[2], counts[3], sez_input','counts[2], 0, sez_input')
    patch(d,'mobile_cast.cpp','frame.axial[j] = drive_[i];',
          'if (i<2) audit_a1[7+i]=drive_[i]; if (!cut_a1 || i>=2) frame.axial[j] = drive_[i];')
    patch(d,'mobile_muscles.cpp','result[i/2] = i%2','if (i<2) audit_a1[i]=mean; result[i/2] = i%2')
    patch(d,'mobile_feedback.hpp','Drive(i == 0 ?', '''if (i==0) {
          audit_a1[2]=rate; audit_a1[3]=gate; audit_a1[4]=forward;
          audit_a1[5]=std::max(0.,recovery*gate*forward*maximum_-adaptation_[6]);
        }
        Drive(i == 0 ?''')
    name='research_pdm_routes.cpp'
    patch(d,name,'int main','double audit_a1[9]{}; bool cut_a1=false;\nint main')
    patch(d,name,'if (argc!=4)','if (argc!=6)')
    patch(d,name,'i<40000','i<std::stoi(argv[5])')
    patch(d,name,'const auto row=', 'cut_a1=argv[4][0]==\'1\'; audit_a1[7]=audit_a1[8]=0.; const auto row=')
    patch(d,name,'sizeof(double));\n  }','''sizeof(double));
    audit_a1[6]=loop.touch_spikes[10];
    std::cout.write(reinterpret_cast<const char*>(audit_a1),sizeof(audit_a1));
  }''')


def run(exe,job):
    s,cut=job
    folder=ROOT/f'data/local/research98/seed{s}'
    assert verify(folder)['seed']==s
    with np.load(DEST/'descending_lesion'/f'{s}.npz') as z:
        orig=z['trace']
    events=np.flatnonzero(orig[:,54])
    n=40000 if cut or not events.size else int(events[0])+604
    raw=subprocess.check_output([exe,folder,'1','1',str(cut),str(n)])
    x=np.frombuffer(raw,np.float64).reshape(n,63)
    assert np.isfinite(x).all()
    np.testing.assert_array_equal(x[:,45:54],orig[:n,45:54])
    direct=np.flatnonzero(x[:,61:].any(1))
    stop=int(direct[0]) if cut and direct.size else n
    np.testing.assert_array_equal(x[:stop,:54],orig[:stop,:54])
    np.testing.assert_array_equal(x[:stop,60],orig[:stop,54])
    np.savez_compressed(OUT/f'{s}_{cut}.npz',x=x)
    print(s,cut,n,np.flatnonzero(x[:,60]),x[:,44].sum(),len(trains(x)),flush=True)


if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        d=root/'native'
        d.mkdir()
        instrument(d)
        try:
            native.ROOT=root
            exe=build(root,driver='research_pdm_routes')
        finally:
            native.ROOT=ROOT
        with ThreadPoolExecutor(6) as pool:
            list(pool.map(lambda job:run(exe,job),[(s,c) for c in [0,1] for s in [3,5,2,1,4,0]]))
