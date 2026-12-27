"""Replace the short posterior relay only, retaining the slow MDN-linked gate."""
import shutil
from boundary_touch import (DEFAULT, DEST as SOURCE, context, extend, export_graph,
    cases_for_touch, build, ThreadPoolExecutor, Path, tempfile, subprocess, np, json)
from shared_pair_clock import clock
from score_shared_pair_touch import score

DEST = SOURCE.parent/"boundary_loop98"


def isolate(text):
    edge = "synapse 2 3 1.8e-09 excitatory 0\n"
    if text.count(edge)!=1:
        raise ValueError("unexpected Pair1 input")
    result = text.replace(edge, "")
    if any(r.split()[2] in ("3","43") for r in result.splitlines() if r.startswith("synapse ")):
        raise ValueError("unexpected remaining relay input")
    return result


def run(exe, target, seed, stimulus, *, conductance=False):
    raw = subprocess.check_output([exe, target], input=stimulus)
    dest = DEST.parent/"boundary_conductance98" if conductance else DEST
    if conductance:
        low = float(np.frombuffer(raw[-8:],np.float64)[0])
        assert -.075 <= low <= -.065
        raw = raw[:-8]
    dt = np.dtype([("trace","<f8",46), ("events","u1",344), ("boundary","<f8",(6,2))])
    data = np.frombuffer(raw, dt).reshape(40000)
    x, y, b = data["trace"], data["events"], data["boundary"]
    assert not y[:,[3,43]].any()
    with np.load(SOURCE/f"{seed}.npz") as z:
        np.testing.assert_array_equal(b[12000:27000], z["trace"][:,0])
    if conductance:
        with np.load(DEST/f"{seed}.npz") as z:
            np.testing.assert_array_equal(b, z["boundary"])
    np.savez_compressed(dest/f"{seed}.npz", trace=x, events=y, boundary=b)
    row = dict(seed=seed, **score(x,y), pair=b[:,2:4,0].sum(0).tolist())
    if conductance:
        row["min_mv"] = low*1000
    print(row, flush=True)
    return row


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--conductance",action="store_true")
    args = parser.parse_args()
    dest = DEST.parent/"boundary_conductance98" if args.conductance else DEST
    ctx, _ = context(DEFAULT)
    edges = json.loads(ctx.fit.COMPILED.read_text())["edges"]
    dest.mkdir(exist_ok=True)
    cases = cases_for_touch()
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        if args.conductance:
            from shared_conductance import build as build_probe
            exe = build_probe(root, driver="boundary_loop", preserve_feedback=True)
        else:
            exe = build(root, driver="boundary_loop")
        with ThreadPoolExecutor(3) as pool:
            jobs = []
            for folder,s,stimulus,_,_ in cases:
                target = root/f"seed{s}"
                shutil.copytree(folder,target)
                axial = (folder/"axial").read_text()
                (target/"axial.bridge").write_text(clock((folder/"axial.bridge").read_text(), axial))
                (target/"axial").write_text(isolate(axial))
                export_graph(target/"brain.olb", extend(ctx,s,edges), np.r_[ctx.background_hz,np.zeros(6)],
                             ctx.background_mv,s)
                jobs.append(pool.submit(run,exe,target,s,stimulus,conductance=args.conductance))
            rows = [j.result() for j in jobs]
    (dest/"report.json").write_text(json.dumps(rows,indent=2))
