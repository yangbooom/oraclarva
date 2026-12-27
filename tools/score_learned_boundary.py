"""Pair matched odor probes within each training seed before testing direction."""
from learned_boundary import DEST, GROUPS, ORDERS, read, np, json


def measure(events, boundary):
    if boundary.shape != (20000,2,6) or events.shape != (20000,2,9):
        raise ValueError("incomplete paired probe")
    if not np.isin(boundary, [0,1]).all():
        raise ValueError("invalid spike counts")
    total = boundary.astype(np.int64).sum(axis=0)
    d = total[0]-total[1]
    brain = events[:,0].sum(axis=0)-events[:,1].sum(axis=0)
    return np.array([3*brain[7]-4*brain[8], brain[4], d[2:4].sum(), d[4:].sum(), d[:2].sum()])


def summarize(panel):
    if panel.shape != (6,2,2,2,5):
        raise ValueError("incomplete panel")
    totals = panel.sum(axis=(1,2,3))
    hz = totals / (160*np.array([48,1,1,1,1]))
    result = dict(columns=["mbon","pdm","pair","signed_pair","a08m"],
                  hz=hz.tolist(), mean=hz.mean(axis=0).tolist())
    for col, name in [(2,"pair"),(3,"signed_pair")]:
        joint = int(((totals[:,0]>0)&(totals[:,col]<0)).sum())
        result[name] = dict(joint=joint, supported=bool(joint>=5 and totals[:,0].sum()>0
                                                      and totals[:,col].sum()<0))
    return result


def main():
    panel = np.zeros((6,2,2,2,5),dtype=np.int64)
    a08 = 0
    for s in range(6):
        for i,o in enumerate(ORDERS):
            for a,k in [("blank",0)]+[(a,k) for a in GROUPS for k in (-1,1)]:
                with np.load(DEST/f"{s}-{o}-{a}-{k}.npz") as z:
                    b = z["events"]
                a08 += int(b[:,:,:2].sum())
                v = measure(read(s,o,a,k),b)
                if k == 0:
                    blank = v
                else:
                    panel[s,i,GROUPS.index(a),int(k>0)] = v-blank
    result = summarize(panel)
    result["a08_total"] = a08
    print(result)
    (DEST/"verified.json").write_text(json.dumps(result,indent=2))


if __name__ == "__main__":
    main()
