"""Compare arc-based first head sweep and delayed rear alignment."""
from boundary_choice import DEST, SOURCE, ORDERS, ARMS, trains, np, json
from audit_turn_transfer import arc_point, wrap, angle
from run_brain_cast import head_sweeps


def follow(front, rear, paths, horizon=10000):
    sweeps = head_sweeps(wrap(front-rear), start_deg=40)
    if not sweeps:
        return dict(status="absent")
    t, end, peak = sweeps[0]
    sign = int(np.sign(peak))
    stop = t+horizon
    row = dict(side=sign, start=t, peak=peak, closure=end if end<len(front) else None)
    if stop>=len(front):
        return dict(**row,status="censored")
    yaw = np.degrees(np.unwrap(np.radians(rear[t:stop+1])))
    turn = sign*float(yaw[-1]-yaw[0])
    waves = [p for p in paths if t<p[0] and p[-1]<=stop]
    return dict(**row,status="complete",degrees=turn,passed=turn>=30, waves=len(waves),
                first_wave=waves[0][0]-t if waves else None)


def measure(x):
    p = x[:,:39].reshape(-1,13,3)[:,:,:2]
    front = angle(p[:,0]-arc_point(p,.25))
    rear = angle(arc_point(p,.5)-p[:,12])
    return follow(front,rear,trains(x))


def main():
    rows = []
    for s in range(6):
        for o in ORDERS:
            for a in ARMS:
                for k in (-1,1):
                    r = dict(seed=s,order=o,arm=a,sign=k)
                    for label, folder in (("base",SOURCE),("candidate",DEST)):
                        with np.load(folder/f"{s}-{o}-{a}-{k}.npz") as z:
                            r[label] = measure(z["trace"])
                    rows.append(r)
    pairs = [r for r in rows if r["base"]["status"]==r["candidate"]["status"]=="complete"
             and r["base"]["side"]==r["candidate"]["side"]]
    print("pairs", len(pairs))
    for label in ("base","candidate"):
        ok = [r[label] for r in rows if r[label]["status"]=="complete"]
        print(label, {k:sum(r[label]["status"]==k for r in rows) for k in ("absent","censored","complete")},
              "pass",sum(r["passed"] for r in ok))
        for a in ARMS:
            sub = [r[label] for r in pairs if r["arm"]==a]
            print(a,len(sub),sum(r["passed"] for r in sub),sum(r["waves"]>0 for r in sub),
                  np.median([r["degrees"] for r in sub]) if sub else None)
        print("pass with/without waves",[(sum(r["passed"] for r in ok if bool(r["waves"])==w),
                sum(bool(r["waves"])==w for r in ok)) for w in [True,False]])
    (DEST/"follow.json").write_text(json.dumps(rows,indent=2))


if __name__=="__main__":
    main()
