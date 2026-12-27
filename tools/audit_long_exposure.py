"""Compare pre-step bilateral field clipping and y-side persistence, with no replay."""
import json

import numpy as np

from audit_long_heading import SOURCE, ROOT
from audit_movement_exposure import concentrations, adaptation_drive, measure


def detail(c, drive):
    result = measure(c, drive=drive)
    low = (c==0).all(1)
    starts = np.flatnonzero(low & ~np.r_[False,low[:-1]])
    ends = np.flatnonzero(low & ~np.r_[low[1:],False])+1
    assert int((ends-starts).sum()) == result["both_low_ms"]
    assert sum(result["field_ms"]) == sum(result["rate_ms"]) == len(c)
    result.update(low_intervals_ms=list(zip(starts.tolist(),ends.tolist())),
                  longest_low_ms=int(max(ends-starts,default=0)),
                  any_positive_ms=int((drive>0).any(1).sum()))
    return result


def audit():
    rows=[]
    for r in json.loads((SOURCE/"heading.json").read_text()):
        seed, sign = r["seed"], r["sign"]
        params = ROOT.parents[3]/"research98"/f"seed{seed}"/"body.params"
        width=float(params.read_text().split()[21])/1000
        with np.load(SOURCE/f"{seed}_{sign}.npz") as data:
            trace=data["trace"]
        with np.load(ROOT/"indexed_memory98/intact/paired"/f"seed{seed}"/f"B+B_{sign}.npz") as data:
            short=data["trace"]
        np.testing.assert_array_equal(trace[:20000,:46],short)
        c=concentrations(trace,sign,width)
        expected=concentrations(short,sign,width)
        np.testing.assert_array_equal(c[:20000],expected)
        drive=adaptation_drive(c)
        if measure(c[:20000],drive=drive[:20000]) != measure(expected):
            raise ValueError("20 s reconstruction mismatch")
        early=detail(c[:20000],drive[:20000])
        late=detail(c[20000:],drive[20000:])
        late["low_intervals_ms"]=[[a+20000,b+20000] for a,b in late["low_intervals_ms"]]
        rows.append(dict(seed=seed,sign=sign,first=r["first"],center20=r["center"]["at20"],
                         center120=r["center"]["final"],early=early,late=late))
    if {(r["seed"],r["sign"]) for r in rows}!={(i,s) for i in range(6) for s in (-1,1)} or len(rows)!=12:
        raise ValueError("Incomplete gradient pairs")
    return rows


if __name__=="__main__":
    print(json.dumps(audit(),indent=2))
