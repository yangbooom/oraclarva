"""Predefined nonoverlapping 5 s net responses from verified 1 ms group sums."""
import json
from fractions import Fraction

import numpy as np

from replay_naive_ms import DEST, SOURCE
from replay_naive_path import summarize


def audit():
    blocks = [[] for _ in range(4)]
    ref = json.loads((SOURCE / "report.json").read_text())
    checked = 0
    for seed in range(6):
        entries = json.loads((SOURCE / f"{seed}.json").read_text())
        trials = {}
        paths = {}
        for entry in entries:
            slot, group, odor, sign = [entry[k] for k in ("slot","group","odor","sign")]
            path = DEST / f"{seed}-{slot}-{group}-{odor}-{sign}.npz"
            with np.load(path) as z:
                raw = z["counts"]
                sizes = z["sizes"]
                names = z["names"].tolist()
                c = z["concentration"]
            if raw.shape != (20000,7) or np.any(raw<0) or c.shape != (20000,2):
                raise ValueError("Invalid 1 ms record")
            np.testing.assert_array_equal(c, paths.setdefault((odor,sign),c))
            np.testing.assert_array_equal(raw.sum(0)/sizes/20,[entry["hz"][k] for k in names])
            trials[slot,group,odor,sign] = raw.reshape(4,5000,-1).sum(1)
            checked += 1
        if len(trials)!=20:
            raise ValueError("Incomplete seed")
        for slot in (1,2):
            for group in ("A+","B+"):
                for odor in "AB":
                    counts = (trials[slot,group,odor,1] + trials[slot,group,odor,-1]
                              - 2*trials[slot,group,"A",0])
                    for idx, hz in enumerate(counts):
                        rates = {k: Fraction(int(v),10*int(n)) for k,v,n in zip(names,hz,sizes,strict=True)}
                        blocks[idx].append(dict(seed=seed,slot=slot,group=group,odor=odor,
                                               valence=rates["app"]-rates["av"],**rates))
    reports = [summarize(rows,[*names,"valence"]) for rows in blocks]
    reports = json.loads(json.dumps(reports,default=float))
    for key, values in ref.items():
        for contrast, original in values.items():
            balanced = np.mean([r[key][contrast]["delta"] for r in reports],axis=0)
            np.testing.assert_allclose(balanced, original["delta"], rtol=0,atol=1e-12)
    return dict(checked=checked,names=names,sizes=sizes.tolist(),windows_s=[[i,i+5] for i in range(0,20,5)],
                reports=reports)


if __name__ == "__main__":
    output = audit()
    (DEST/"report.json").write_text(json.dumps(output,indent=2))
    print("verified",output["checked"])
    for r in output["reports"]:
        for key in ("valence","PDM-DN","forward"):
            print(key,[(round(r[key][o]["mean"],4),r[key][o]["positive"],r[key][o]["negative"])
                       for o in ("A","B","combined")])
