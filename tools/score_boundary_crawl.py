"""Recheck hashes, measured intervals and all-six regression for the Pair1 model."""
from boundary_crawl import DEST, d, json, np
from score_shared_crawl import summarize


def audit(folder, s):
    r = json.loads((folder/f"{s}.json").read_text())
    row = r["run"]
    path = folder/f"seed{s}.npz"
    assert row["seed"] == s and d.digest(path) == r["trace"]
    assert d.check_trace(row,path) == r["speed_residual"]
    assert -.075 <= r["low"] <= -.065
    with np.load(path) as z:
        assert z["nodes_um"].shape == (12000,13,2)
        events = {key:z["spikes_"+key].tolist() for key in d.crawl.SEGS}
    cycles, reasons = d.crawl.interval_audit(events)
    assert row["rejection_reasons"] == reasons
    assert (row["all_cycles"] or {}).get("cycles",0) == len(cycles)
    return row


def report(rows):
    if len(rows)!=6 or sorted(r["seed"] for r in rows)!=list(range(6)):
        raise ValueError("incomplete panel")
    missing = [r["seed"] for r in rows if not r["all_cycles"]]
    result = dict(no_cycles=missing, rejected=[r["rejection_reasons"] for r in rows])
    if missing:
        return dict(**result, pilot=False)
    out = summarize(rows)
    return dict(**result, **out, pilot=bool(out["stride_ok"]>=5 and
                                          out["period_ok"]==out["pilot_ok"]==6))


if __name__ == "__main__":
    base = sorted(json.loads(d.STEP.read_text())["runs"], key=lambda r:r["seed"])
    for r in base:
        d.check_trace(r)
    result = dict(original=report(base),candidate=report([audit(DEST,s) for s in range(6)]))
    (DEST/"verified.json").write_text(json.dumps(result,indent=2))
    print(result)
