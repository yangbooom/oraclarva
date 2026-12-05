"""Lag between head odor decrease (-dC/dt, 0.3 s low-pass) and PDM-DN rate in body runs.

Cross-correlates the two (z-scored) over lags -0.5..3 s on the slip + SEZ-DN1 9e-10 body,
train seeds 0-1, bearings 0/90/180/270, 100/m, 60 s.
usage: diagnose_pdm_lag.py ORN_HZ ORN_TAU_S out.json [ORACLE_K]
With ORACLE_K the PDM-DN gate input is the oracle of diagnose_oracle_gate.py (diagnostic only)."""
import sys, os, json, numpy as np
from math import cos, sin, radians, exp
sys.path.insert(0,'tools'); sys.path.insert(0,'src')
import run_brain_chemotaxis as rc, run_brain_odor_navigation as nav
from oraclarva.steering import PlanarLinearField
from concurrent.futures import ProcessPoolExecutor
FIT='data/local/l1em_public_connectome/runs/control/joint_v7_orn/fit_intact.json'
HZ, TAU = sys.argv[1], sys.argv[2]
K = float(sys.argv[4]) if len(sys.argv) > 4 else None
ARGS=["--steering-current-a","4e-10","--forward-current-a","2e-10","--mdn-current-a","1.5e-10","--cast-body","--steering-crossed-inhibition-a","4e-10","--transducer-hz",HZ,"--transducer-beta","1","--transducer-tau-s",TAU,"--transducer-inhibition","0.05","--gate-current-a","1.2e-11","--cast-steering-input-a","1e-10","--lateral-slip-tau-s","1","--resist-backward-slip","--sez-current-a","9e-10"]
def params():
    p=rc.argparse.ArgumentParser()
    for a in ("--steering-current-a","--forward-current-a","--mdn-current-a"): p.add_argument(a,type=float)
    nav.add_body_args(p); args=p.parse_args(ARGS)
    a=dict(orn_max_hz=150.0, steering_current_a=args.steering_current_a, forward_current_a=args.forward_current_a, mdn_current_a=args.mdn_current_a)
    a.update(nav.body_params(args)); a['cast_body']=True; return a
def init(*a):
    if K is not None:
        os.environ['ORACLE_K']=str(K)
        import diagnose_oracle_gate as og; og.K = K; nav.BrainLoop = og.OracleLoop
    rc._setup(*a)
def one(job):
    seed,b0=job; a=params(); a['duration_s']=60.0
    larva,bridges=nav.make_larva(a)
    loop=nav.BrainLoop(rc._C['ctx'],seed,rc._C['steer'],150.0,bridges,a.get('transducer_hz'),a.get('transducer_kw'))
    gd=float(rc.wrap_deg(180.0-b0)); g=100.0
    field=PlanarLinearField(baseline=0.5,gradient_x_per_m=g*cos(radians(gd)),gradient_y_per_m=g*sin(radians(gd)))
    res=larva.run(field,posterior_touch=False,duration_s=60.0,record_trajectory_interval_s=0.02,descending_spike_source=loop.descending,steering_spike_source=loop.steering)
    S=res.trajectory_samples; t=np.array([s['time_s'] for s in S])
    conc=np.array([field.sample(rc._vec(np.asarray(s['nodes_um'])[0,:2]),0.0) for s in S])
    pdm=np.asarray(loop.pdm_per_ms,float); k=20
    n=min(len(t), len(pdm)//k)
    pdm_hz=np.array([pdm[i*k:(i+1)*k].sum() for i in range(n)])/0.02/2.0
    return dict(conc=conc[:n].tolist(), pdm=pdm_hz.tolist())
def main():
    jobs=[(s,b) for s in range(2) for b in (0.0,90.0,180.0,270.0)]
    with ProcessPoolExecutor(4,initializer=init,initargs=(FIT,100.0,6.0,8.0)) as pool: res=list(pool.map(one,jobs))
    json.dump(res,open(sys.argv[3],'w'))
    lags=np.arange(-25,151)  # x 20 ms
    acc=np.zeros(len(lags)); cnt=0
    for r in res:
        c=np.array(r['conc']); p=np.array(r['pdm'])
        d=-np.gradient(c)/0.02
        a=1-exp(-0.02/0.3); f=np.zeros_like(d)
        for i in range(1,len(d)): f[i]=f[i-1]+a*(d[i]-f[i-1])
        f=(f-f.mean())/(f.std()+1e-12); p=(p-p.mean())/(p.std()+1e-12)
        for j,L in enumerate(lags):
            if L>=0: acc[j]+=np.mean(f[:len(f)-L]*p[L:])
            else: acc[j]+=np.mean(f[-L:]*p[:len(p)+L])
        cnt+=1
    acc/=cnt; j=int(np.argmax(acc))
    print('peak corr %.3f at lag %.2f s; corr at 0: %.3f, 0.5s: %.3f, 1s: %.3f, 2s: %.3f'%(acc[j],lags[j]*0.02,acc[25],acc[50],acc[75],acc[125]))
if __name__=='__main__': main()
