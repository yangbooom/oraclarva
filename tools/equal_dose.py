"""Compare triangular readout to a 150 Hz square at matched positive input."""
import json
from probe_memory_transfer import intensity
from probe_kc_overlap import ROOT, main as probe, selectivity
from probe_pdm_slope import score, summarize


def gain():
    adapted = intensity(0)
    total = 0.
    for ms in range(3000):
        x = intensity(ms)
        adapted += .001 * (x-adapted)
        if ms >= 1000:
            total += max(0., x-adapted)*.001
    return 300./total


if __name__ == "__main__":
    original = json.loads((ROOT/"kc_overlap98/report.json").read_text())["av"]["scores"]["triangle"]
    rows = probe(matched_gain=gain())
    pdm = score(rows)
    values = [selectivity({(r["group"],r["odor"]):r["av"]["q"] for r in rows if r["seed"]==s})
              for s in range(6)]
    change = summarize([x-y for x,y in zip(values, original, strict=True)],1)
    result = dict(gain=gain(), q=values, q_change=change, pdm=pdm,
                  passed=change["passed"] and pdm["combined"]["passed"])
    (ROOT/"equal_dose98/report.json").write_text(json.dumps(result,indent=2))
    print(result)
