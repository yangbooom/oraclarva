"""Check bilateral detector readout against the exact live JNI display path."""
from check_indexed_live import (PACKAGE,ROOT,DATA,jdk_home,paired_references,references,
                                subprocess,tempfile,Path,json,hashlib,np,reference_path,
                                bilateral_reference,ThreadPoolExecutor,run)
from audit_movement_exposure import concentrations
import argparse


def prepare(tmp):
    controls=references()
    _,expected=paired_references(controls)
    expected.update({'off/'+k:v for k,v in controls.items()})
    source=ROOT/'data/local/conditioning98/android-dual/seed0'
    jdk=jdk_home()/'bin'
    subprocess.run([jdk/'javac','--release','17','-d',tmp,
                    ROOT/'android/app/src/debug/java'/PACKAGE/'IndexedProbe.java',
                    ROOT/'tools/android_host_bridge'/PACKAGE/'IndexedInputs.java'],check=True)
    subprocess.check_output([jdk/'java','-cp',tmp,'org.oraclarva.mobile.IndexedInputs',source,tmp])
    native=ROOT/'native'
    exe=tmp/'reference'
    subprocess.run(['c++','-std=c++17','-O3','-ffp-contract=off','-DORACLARVA_PROBE_COUNTER',
                    '-DORACLARVA_PROBE_THIN',*(native/(k+'.cpp') for k in
                    ('lif_core','mobile_brain','mobile_plasticity','mobile_cast','indexed_cast_reference')),
                    '-o',exe],check=True)
    jobs={}
    for key,values in expected.items():
        group,odor,sign=key.split('/')
        folder=tmp/odor
        graph=folder/'brain.olb' if group=='off' else DATA/f'cross_square98/0-1-{group}.olb'
        with np.load(reference_path(group,odor,sign)) as z:
            trace=z['trace']
        files=[(folder/'brain.orn').read_bytes(),trace.tobytes()]
        if group!='off':
            files.insert(0,graph.read_bytes())
        if '/'.join(hashlib.sha256(b).hexdigest() for b in files)!=values:
            raise ValueError('reference mismatch '+key)
        width=float((folder/'body.params').read_text().split()[21])/1000
        jobs[key]=(exe,folder,graph,concentrations(trace,int(sign),width),trace)
    assert len(jobs)==12
    return jobs


def replay(item):
    key,(exe,folder,graph,c,trace)=item
    raw=subprocess.check_output([exe,folder,graph],input=c.tobytes())
    sides=np.frombuffer(raw,np.uint8).reshape(20000,2)
    np.testing.assert_array_equal(sides.max(1),trace[:,45])
    original=bilateral_reference(*key.split('/'),trace)
    if original is not None:
        np.testing.assert_array_equal(sides,original)
    return key,sides


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--live',type=Path,help='JNI library folder. Omit for build and inputs only.')
    args=parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        jobs=prepare(Path(tmp))
        print(len(jobs),'inputs verified',flush=True)
        if args.live:
            with ThreadPoolExecutor(6) as pool:
                sides=dict(pool.map(replay,jobs.items()))
            print('12 sensory replays verified',flush=True)
            result=run(args.live.resolve(strict=True),workers=6,side_refs=sides)
            (args.live.parent/'indexed_bilateral.json').write_text(json.dumps({
                k:dict(frame=result[k],events=np.argwhere(v).tolist()) for k,v in sides.items()},indent=2))
