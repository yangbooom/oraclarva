"""Last-substep actuator moments at the A3/A4 joint, on fixed sensory histories."""
from hold_force import (ix,Path,tempfile,ThreadPoolExecutor,subprocess,np,json,os,
                        OUT,DEST,prepare,graph_for,remove,shutil)
from motor_overlap import mapping

TARGET=DEST/'yaw7'


def build(root):
    import mujoco
    native=ix.base.ROOT/'native'
    text=(native/'research_loop.hpp').read_text()
    src=ix.base.ROOT/'data/local/research98/seed2'
    m=mujoco.MjModel.from_xml_path(str(src/'body.xml'))
    dof=int(m.joint('yaw7').dofadr[0])
    assert m.nu==499 and m.nv==39
    ids,act,owners=mapping(src)
    group=[2]*460+[3]*39
    for i,owner in zip(act,owners):
        group[i]=0 if owner in ids else 1
    old='auto counts = brain_.Advance(sample(true), sample(false), input.brain);'
    assert text.count(old)==1
    text=text.replace(old,'auto counts = brain_.Advance(::odor[0], ::odor[1], input.brain); (void)sample;')
    code='static constexpr int group[499]={'+','.join(map(str,group))+'};\n'
    code+=f'constexpr int yaw={dof};\n'
    code+="""
    const auto& md=body_.data();
    ::torque.fill(0);
    for(int i=0;i<499;++i) {
      int start=md.moment_rowadr[i];
      for(int j=start;j<start+md.moment_rownnz[i];++j)
        if(md.moment_colind[j]==yaw)
          ::torque[group[i]]+=md.actuator_moment[j]*md.actuator_force[i];
    }
    ::torque[4]=md.qfrc_actuator[yaw];
    ::torque[5]=md.qfrc_passive[yaw];
    ::torque[6]=md.qfrc_constraint[yaw];
    ::torque[7]=md.qpos[yaw];
"""
    text=text.replace('    mark(4);',code+'    mark(4);')
    (root/'t1_instrumented.hpp').write_text(text.replace('#include "',f'#include "{native}/'))
    driver=(native/'t1_history.cpp').read_text().replace('#include <iostream>','#include <iostream>\n#include <array>\nstd::array<double,8> torque{};')
    driver=driver.replace('    auto row=','    if(!replay) return 5;\n    auto row=').replace('    std::cout.write(reinterpret_cast<char*>(odor),sizeof(odor));','    std::cout.write(reinterpret_cast<char*>(odor),sizeof(odor));\n    std::cout.write(reinterpret_cast<char*>(torque.data()),sizeof(torque));')
    (root/'driver.cpp').write_text(driver)
    return ix.base.build(root,driver=os.path.relpath(root/'driver',native),counter=True,thin=True)


def run(exe,folder,s,k,ablate):
    tag=f'{s}-AB-B+-{k}'
    if ablate:
        hold=folder/'cast.hold'
        hold.write_text(remove(hold.read_text(),'a3_a6'))
    refpath=DEST/f'{tag}_a3_a6.npz' if ablate else OUT/f'{tag}_00.npz'
    with np.load(refpath) as z:
        ref=z['trace']
    raw=subprocess.check_output([exe,folder,'replay'],input=ref[:,53:].tobytes())
    x=np.frombuffer(raw,np.float64).reshape(20000,63)
    np.testing.assert_array_equal(x[:,:55],ref)
    y=x[:,55:]
    assert np.isfinite(y).all()
    np.testing.assert_allclose(y[:,:4].sum(1),y[:,4],atol=1e-8,rtol=1e-12)
    np.save(TARGET/f'{s}-{ablate}.npy',y)
    return y


if __name__=='__main__':
    TARGET.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp,ThreadPoolExecutor(4) as pool:
        root=Path(tmp)
        exe=build(root)
        jobs={}
        for s,k in ((2,-1),(3,1)):
            work=root/str(s)
            work.mkdir()
            assert len(list(prepare(work,s)))==8
            shutil.copyfile(graph_for(s,'AB','B+'),work/'brain.olb')
            for i in range(2):
                folder=root/f'{s}-{i}'
                shutil.copytree(work,folder)
                jobs[s,i]=pool.submit(run,exe,folder,s,k,i)
        for s,k in ((2,-1),(3,1)):
            with np.load(OUT/f'{s}-AB-B+-{k}_00.npz') as z:
                ref=z['trace']
            t=int(np.flatnonzero(ref[:,39])[0])
            assert t>np.flatnonzero(ref[:,45])[0]
            delta=(jobs[s,0].result()-jobs[s,1].result())[t:t+2500]
            v=abs(delta[:,:7]).sum(0)*.001
            print(s,v,v[0]/v[:4].sum(),np.degrees(abs(delta[:,7]).max()))
