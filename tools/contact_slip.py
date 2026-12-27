"""Load-weighted pad velocity at actual ground contacts in two archived conditions."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np
from scipy import sparse

from boundary_movement import DEST, SOURCE, ix, graph_for, prepare, clock, isolate, extend, export_graph
from shared_conductance import build, host, substitute

OUT = DEST.parent/'contact_slip98'
NAME = '0-AB-B+-1.npz'
N = 20000
# Evaluate the material velocity of the pad point at the world contact position.
# Match these values to the same contacts after the constraint force solve.
BEFORE = """
    static std::ofstream log_slip(std::getenv("SLIP_PATH"),std::ios::binary);
    const auto* m=model_.get();
    auto* d=data_.get();
    std::array<std::array<double,5>,13> slip{};
    std::array<int,13> cid{};
    cid.fill(-1);
    if (m->nv>128 || m->opt.timestep!=.0001) throw std::runtime_error("unexpected model");
    for(int c=0; c<d->ncon; ++c) {
      const auto& con=d->contact[c];
      if(con.geom[0]!=floor_ && con.geom[1]!=floor_) continue;
      const int pad=con.geom[0]==floor_?con.geom[1]:con.geom[0];
      const auto it=std::find(pads_.begin(),pads_.end(),pad);
      if(it==pads_.end() || std::abs(con.frame[2])<.999999) throw std::runtime_error("unexpected floor");
      const int i=it-pads_.begin();
      if(cid[i]!=-1) throw std::runtime_error("multiple pad contacts");
      cid[i]=c;
      double jac[3*128], v[3];
      mj_jac(m,d,jac,nullptr,con.pos,m->geom_bodyid[pad]);
      mju_mulMatVec(v,jac,d->qvel,3,m->nv);
      const auto* R=d->xmat+9*nodes_[i];
      const double norm=std::hypot(R[0],R[3]);
      slip[i]={0.,v[0],v[1],-(v[0]*R[0]+v[1]*R[3])/norm,(v[0]*R[3]-v[1]*R[0])/norm};
    }
    Passive();"""
AFTER = """
    for(int i=0;i<13;++i) if(cid[i]>=0){
      double w[6]{};
      mj_contactForce(m,d,cid[i],w);
      if(w[0]<0.) throw std::runtime_error("negative normal reaction");
      slip[i][0]=w[0];
    }
    log_slip.write(reinterpret_cast<const char*>(slip.data()),sizeof(slip));
    UpdateNormals();"""


def binaries(root):
    original = host.ROOT
    native = root/'native'
    native.mkdir()
    for p in (original/'native').iterdir():
        if p.suffix in ('.h','.hpp','.inc','.cpp'):
            shutil.copyfile(p,native/p.name)
    cpp = native/'mobile_mujoco.cpp'
    substitute(cpp,'#include <fstream>','#include <fstream>\n#include <cstdlib>')
    substitute(cpp,'    Passive();',BEFORE)
    substitute(cpp,'    UpdateNormals();',AFTER)
    host.ROOT = root
    try:
        other = root/'other'
        other.mkdir()
        return host.build(root,counter=True,thin=True), build(other,driver='research_host',preserve_feedback=True,pair_boundary=True,indexed=True)
    finally:
        host.ROOT = original


def folders(root):
    original, boundary = root/'step', root/'boundary'
    original.mkdir()
    assert len(list(prepare(original,0)))==8
    graph = graph_for(0,'AB','B+')
    shutil.copyfile(graph,original/'brain.olb')
    shutil.copytree(original,boundary)
    p = boundary/'axial'
    bridge = boundary/'axial.bridge'
    bridge.write_text(clock(bridge.read_text(),p.read_text()))
    p.write_text(isolate(p.read_text()))
    _,ctx,_ = ix.base.d.load_reference()
    edges = json.loads(ctx.fit.COMPILED.read_text())['edges']
    net = extend(ctx,0,edges)
    trained = ix.restore(graph,ctx.network(0),0)
    w = sparse.bmat([[trained.weights,net.weights[:3066,3066:]],[None,net.weights[3066:,3066:]]],format='csr')
    export_graph(boundary/'brain.olb',replace(net,weights=w),np.r_[ctx.background_hz,np.zeros(6)],ctx.background_mv,0)
    with np.load(DEST/NAME) as z:
        assert z['graph'].item()==ix.base.digest(boundary/'brain.olb')
        assert z['source'].item()==ix.base.digest(graph)
        assert z['channels'].item()==ix.base.digest(original/'brain.orn')
        assert z['gy'].item()==ix.base.d.GRADIENT
    return original,boundary


def run(exe,folder,archive):
    log = folder/'slip.bin'
    raw = subprocess.check_output([exe,folder,str(N),str(ix.base.d.GRADIENT)],env=dict(os.environ,SLIP_PATH=str(log)))
    trace = np.frombuffer(raw,dtype=np.float64,count=46*N).reshape(N,46)
    with np.load(archive/NAME) as z:
        np.testing.assert_array_equal(trace,z['trace'])
    slip = np.fromfile(log,dtype=np.float64).reshape(N,10,13,5)
    assert np.isfinite(slip).all()
    np.testing.assert_allclose(np.hypot(slip[...,1],slip[...,2]),np.hypot(slip[...,3],slip[...,4]),atol=1e-12)
    np.savez_compressed(OUT/(folder.name+'.npz'),slip=slip,fields=['normal_nN','vx_mm_s','vy_mm_s','forward_mm_s','lateral_mm_s'])
    print(folder.name, 'verified',flush=True)


if __name__ == '__main__':
    OUT.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        cases=folders(root)
        exes=binaries(root)
        with ThreadPoolExecutor(2) as pool:
            list(pool.map(run,exes,cases,(SOURCE,DEST)))
