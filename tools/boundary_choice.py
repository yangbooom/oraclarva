"""Explain the endpoint contrasts using matched reference and candidate kinematics."""
from boundary_movement import DEST, SOURCE, ARMS, ORDERS, np, json, components, paired, stats
from audit_first_heading import classify
from score_pregoro import trains


def decompose(x, k):
    h = classify(x,k)
    return dict(**components(x), first=h["first5"]*k, last=h["last5"]*k,
                waves=len(trains(x))*k, cast=int(h["cast_tick"] is not None)*k)


def compare(original, candidate):
    rows = {}
    for name in ("center","forward","backward","lateral","head","tail","first","last","waves","cast"):
        before, after = [paired({key:r[name] for key,r in arm.items()})
                         for arm in (original,candidate)]
        rows[name] = {key:dict(before=stats(before[key]),after=stats(after[key]),
                               change=stats(after[key]-before[key]))
                      for key in ("reciprocal_B","reward_vs_blank")}
    for key in rows["center"]:
        for case in ("before","after","change"):
            terms = [rows[name][key][case]["seed"] for name in ("forward","backward","lateral")]
            np.testing.assert_allclose(np.sum(terms,axis=0), rows["center"][key][case]["seed"],
                                       rtol=0,atol=1e-8)
    return rows


if __name__ == "__main__":
    original, candidate = {}, {}
    for s in range(6):
        for o in ORDERS:
            for a in ARMS:
                for k in (-1,1):
                    for folder,panel in ((SOURCE,original),(DEST,candidate)):
                        with np.load(folder/f"{s}-{o}-{a}-{k}.npz") as z:
                            panel[s,o,a,k] = decompose(z["trace"],k)
    rows = compare(original,candidate)
    verified = json.loads((DEST/"verified.json").read_text())
    for key in rows["center"]:
        assert rows["center"][key]["after"]==verified[key]
        print(key,{name:round(r[key]["after"]["mean"],3) for name,r in rows.items()})
        print("center change",rows["center"][key]["change"])
    print("first changed",sum(original[key]["first"]!=candidate[key]["first"] for key in original))
    (DEST/"choice.json").write_text(json.dumps(rows,indent=2))
