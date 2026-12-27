"""Randomize inter-event order, preserving simultaneous PDM bursts and endpoints."""
from pathlib import Path
import subprocess
import tempfile
import numpy as np
from export_research_bundle import ROOT, verify

HOME = ROOT/"data/local/research98"


def permute(train, rng):
    t = np.flatnonzero(train)
    if t.size < 2:
        raise ValueError("Insufficient events")
    order = rng.permutation(t.size-1)
    out = np.zeros_like(train)
    out[t[0]] = train[t[0]]
    out[t[0]+np.cumsum(np.diff(t)[order])] = train[t[1:][order]]
    return out


def main():
    b,k,t,n = np.loadtxt(HOME/"cast_cross.txt",dtype=int).T
    raw = np.zeros((6,120000),dtype=np.uint8)
    mask = k == -1
    raw[b[mask],t[mask]] = n[mask]
    rng = np.random.default_rng(98)
    inputs = np.stack([raw]+[np.stack([permute(v,rng) for v in raw]) for _ in range(8)])
    counts = []
    with tempfile.TemporaryDirectory() as tmp:
        exe = Path(tmp)/"cast"
        subprocess.run(["c++","-O3","-std=c++17","-ffp-contract=off",
                        *(ROOT/f"native/{name}.cpp" for name in ("lif_core","mobile_cast","cast_intervals")),
                        "-o",exe],check=True)
        for noise in range(6):
            folder = HOME/f"seed{noise}"
            if verify(folder)["seed"] != noise:
                raise ValueError("Wrong noise identity")
            data = subprocess.check_output([exe, folder/"cast"],input=inputs.tobytes())
            traces = np.frombuffer(data,dtype=np.uint8).reshape(inputs.shape)
            for brain in range(6):
                np.testing.assert_array_equal(np.flatnonzero(traces[0,brain]),t[(b==brain)&(k==noise)])
            counts.append(traces.sum(axis=2))
    a = np.stack(counts)
    gap = a[:,:,1] - np.delete(a,1,axis=2).mean(axis=2)
    np.savez_compressed(HOME/"cast_intervals.npz",counts=a,gap=gap)
    print("original",gap[:,0],"permuted",gap[:,1:].mean(axis=1))
    print("halved",sum((gap[:,0]>0)&(gap[:,1:].mean(axis=1)<gap[:,0]/2)))


if __name__ == "__main__":
    main()
