"""Isolate the A2 shortening sensor contribution to residual A1 startup."""
from hold_recovery import (TARGET,ROOT,verify,prepare,patch,Path,tempfile,subprocess,
                           np,ThreadPoolExecutor,native,build,check_gate,trains)
from score_hold_recovery import first_tick
import shutil
import json


def remove_sensor_link(text):
    lines=text.splitlines(keepends=True)
    links=[line for line in lines if line.startswith('synapse ') and line.split()[2]=='13' and line.split()[4]=='excitatory']
    if len(links)!=1 or links[0].strip()!='synapse 5 13 1.8e-09 excitatory 570':
        raise ValueError('unexpected A1 excitation')
    lines.remove(links[0])
    return ''.join(lines)


def run(exe,s):
    src=ROOT/f'data/local/research98/seed{s}'
    spec=verify(src)
    assert spec['seed']==s
    with tempfile.TemporaryDirectory() as tmp:
        d=Path(tmp)
        for name in spec['files']:
            shutil.copyfile(src/name,d/name)
        axial=d/'axial'
        axial.write_text(remove_sensor_link(axial.read_text()))
        raw=subprocess.check_output([exe,d,'1','1','1','40000'])
    x=np.frombuffer(raw,np.float64).reshape(40000,66)
    assert np.isfinite(x).all()
    check_gate(x,list(map(float,(src/'axial.feedback').read_text().splitlines()[-1].split())))
    with np.load(TARGET/f'{s}_1.npz') as z:
        ref=z['x']
    np.testing.assert_array_equal(x[:,45:54],ref[:,45:54])
    t=first_tick(x[:,65])
    end=min(len(x),t+570) if t is not None else len(x)
    np.testing.assert_array_equal(x[:end,:65],ref[:end])
    row=dict(seed=s,sensor=t,original_a1=first_tick(ref[:,39]),a1=first_tick(x[:,39]),
             recovery=first_tick(x[:,60]),a6=int(x[:,44].sum()),complete=len(trains(x)))
    print(row,flush=True)
    np.savez_compressed(TARGET/f'a2_{s}.npz',x=x)
    return row


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        d=root/'native'
        d.mkdir()
        prepare(d)
        patch(d,'research_pdm_routes.cpp','sizeof(audit_a1));','''sizeof(audit_a1));
    const double sensor=loop.touch_spikes[5];
    std::cout.write(reinterpret_cast<const char*>(&sensor),sizeof(sensor));''')
        try:
            native.ROOT=root
            exe=build(root,driver='research_pdm_routes')
        finally:
            native.ROOT=ROOT
        with ThreadPoolExecutor(6) as pool:
            rows=list(pool.map(lambda s:run(exe,s),range(6)))
    (TARGET/'a2.json').write_text(json.dumps(rows,indent=2))
