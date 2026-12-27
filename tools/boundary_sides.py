"""Condition on observed resets when testing missing A5 lateral input."""
from boundary_convergence import ROOT, inputs, np, json, updates, crossings


def assay(y, b):
    z = y[:,[18,9,17,43,25,23,10]].astype(float)
    results = {}
    for label, mask in (("both",[1,1]),("left",[1,0]),("right",[0,1]),("none",[0,0])):
        z[:,3] = b[:,2:4,0] @ mask
        currents = inputs(z)
        exc = currents[:,0]
        inh = -currents[:,[1,3,4]].sum(axis=1)
        a, bias = updates(exc,inh,-75,1)
        results[label] = crossings(a,bias,y[:,17])
    assert not results["both"]
    return results


if __name__ == "__main__":
    rows = []
    for s in range(6):
        with np.load(ROOT/f"{s}.npz") as z:
            row = assay(z["events"],z["boundary"])
        rows.append(row)
        print(s,row)
    (ROOT/"sides.json").write_text(json.dumps(rows,indent=2))
