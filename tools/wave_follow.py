"""Retained front heading versus rear rotation across completed forward waves."""
from boundary_progress import DEST, d, np, json
from boundary_follow import arc_point, wrap, angle, head_sweeps, trains


def trace(front,rear,paths,dt=10):
    bend = wrap(front-rear)
    sweeps = head_sweeps(bend,start_deg=40)
    rows = []
    for i,(on,off,_) in enumerate(sweeps):
        if not on:
            continue
        peak = int(on+np.argmax(np.abs(bend[on:off])))
        end = sweeps[i+1][0] if i+1<len(sweeps) else len(front)
        target = front[peak]
        base = rear[on-1]
        delta = wrap(target-base)
        side = np.sign(delta)
        samples = []
        for path in paths:
            j = (path[-1]+dt-1)//dt
            if path[0] <= peak*dt or j >= end:
                continue
            samples.append(dict(ms=int(j*dt), turn=float(side*wrap(rear[j]-base)),
                                error=float(abs(wrap(target-rear[j]))),
                                aligned=float(abs(wrap(front[j]-rear[j]))),
                                front_loss=float(abs(wrap(front[j]-target)))))
            if len(samples)==6:
                break
        rows.append(dict(start=int(on*dt), peak=int(peak*dt), next_sweep=end<len(front),
                         target=float(delta), samples=samples))
    return rows


def load(folder,seed):
    with np.load(folder/f"seed{seed}.npz") as z:
        p = z["nodes_um"].astype(float)
        events = np.zeros((120000,44),np.uint8)
        for j in range(5):
            events[z[f"spikes_A{j+1}"],39+j] = 1
        front = angle(p[:,0]-arc_point(p,.25))
        back = angle(arc_point(p,.5)-p[:,-1])
        return [dict(seed=seed,**r) for r in trace(front,back,trains(events))]


def summarize(rows):
    out = []
    for n in range(1,7):
        sub = [r for r in rows if len(r["samples"])>=n]
        if not sub:
            out.append(dict(wave=n,count=0))
            continue
        final = [r["samples"][n-1] for r in sub]
        rec = {k:float(np.median([x[k] for x in final])) for k in ("turn","error","aligned","front_loss")}
        out.append(dict(wave=n,count=len(sub),seeds=len({r["seed"] for r in sub}),
                        first_error=float(np.median([r["samples"][0]["error"] for r in sub])),
                        original_error=float(np.median([abs(r["target"]) for r in sub])),
                        rotated=sum(x["turn"]>=30 for x in final),**rec))
    return out


if __name__=="__main__":
    report = {}
    for key,folder in (("base",d.STEP.with_suffix("")),("candidate",DEST)):
        rows = [r for s in range(6) for r in load(folder,s)]
        data = summarize(rows)
        print(key,len(rows),sum(not r["samples"] and r["next_sweep"] for r in rows))
        for r in data:
            print({k:round(v,2) for k,v in r.items()})
        report[key] = dict(rows=rows,summary=data)
    (DEST/"wave_follow.json").write_text(json.dumps(report,indent=2))
