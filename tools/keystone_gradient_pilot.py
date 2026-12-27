"""Pre-registered 20 s gradient recall Keystone (5030808, 10831005) output-cut pilot.

Reuses the archived 384 intact trajectories in valence10/motion/ and valence10/motion_gap/,
verifies intact replay parity (<= 1e-8 um), and simulates only the 384 output-cut trials
with at most 4 worker threads.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import numpy as np

from balanced_valence import DEST, ORDERS, ix, restore
from threshold_motion import components

KEYSTONE_SKIDS = (5030808, 10831005)
OUT_ROOT = DEST / "keystone_gradient"
MAX_WORKERS = 4
PARITY_TOL_UM = 1e-8


def prepare_jobs(root: Path):
    ref, ctx, labels = ix.base.d.load_reference()
    ix.setup(ref["fit"], ref["parameters"])
    st = ix.learned.cond._S

    jobs = []
    parity_jobs = []
    for regime, gap in (("paired", False), ("gap", True)):
        archived_dir = DEST / ("motion_gap" if gap else "motion")
        for s in range(6):
            base = ix.base.ROOT / f"data/local/research98/seed{s}"
            assert ix.base.verify(base)["seed"] == s
            net = ctx.network(s)
            ids = list(map(int, net.skids))
            cells = [ids.index(k) for k in KEYSTONE_SKIDS]
            p, stripped, _ = restore(s, "AB", "A+", net, ctx, st, root / f"ref_{regime}_{s}.olb")
            with np.load(DEST / f"{s}.npz") as z:
                np.testing.assert_array_equal(z["initial"], p.km_initial)
                weights = z["weights"]
            if gap:
                with np.load(DEST / f"gap-{s}.npz") as z:
                    np.testing.assert_array_equal(weights[:, 0], z["weights"][:, 0])
                    weights = z["weights"]

            for i, m, b in np.ndindex(2, 2, 2):
                folder = root / f"{regime}-{s}-{i}-{m}-{b}"
                shutil.copytree(base, folder)
                p.km[:] = weights[i, 1 + 2 * m + b]
                baked = p.bake(stripped)

                intact_graph = folder / "brain.intact.olb"
                ix.base.export_graph(intact_graph, baked, ctx.background_hz, ctx.background_mv, s)
                intact_sha = ix.base.digest(intact_graph)

                w = baked.weights.copy()
                for cell in cells:
                    lo, hi = w.indptr[cell : cell + 2]
                    assert hi > lo
                    w.data[lo:hi] = 0
                w.eliminate_zeros()
                cut_baked = replace(baked, weights=w)
                cut_graph = folder / "brain.cut.olb"
                ix.base.export_graph(cut_graph, cut_baked, ctx.background_hz, ctx.background_mv, s)
                restored = ix.restore(cut_graph, net, s).weights
                assert not restored[cells].nnz
                assert set((restored != baked.weights).nonzero()[0]) == set(cells)
                cut_sha = ix.base.digest(cut_graph)

                for a in range(2):
                    odor_b_ids = st["odor_b"]
                    lr = (
                        [ix.learned._C["a_left"], ix.learned._C["a_right"]]
                        if not a
                        else [np.sort(odor_b_ids[labels[odor_b_ids] % 4 == k]) for k in (1, 2)]
                    )
                    ch = ix.base.SimpleNamespace(state=dict(zip(("odor_left", "odor_right"), lr)), groups=ctx.groups)
                    channel = folder / f"odor{a}"
                    ix.base.export_channels(channel, ch, ix.learned._C["steer"], ref["parameters"], s)
                    ch_sha = ix.base.digest(channel)

                    for j in range(2):
                        gy = (2 * j - 1) * 5000
                        arch_path = archived_dir / f"{m}-{s}-{i}-{b}-{a}-{j}.npz"
                        with np.load(arch_path) as z:
                            assert str(z["graph"]) == intact_sha
                            assert str(z["channels"]) == ch_sha
                            assert int(z["gy"]) == gy
                        job = dict(
                            regime=regime,
                            key=(m, s, i, b, a, j),
                            folder=folder,
                            intact_graph=intact_graph,
                            cut_graph=cut_graph,
                            channel=channel,
                            intact_sha=intact_sha,
                            cut_sha=cut_sha,
                            ch_sha=ch_sha,
                            gy=gy,
                            cells=cells,
                            arch_path=arch_path,
                        )
                        jobs.append(job)
                        # Pick 2 representative trials per seed (covering both regimes, m, i, b, a, j).
                        if (not gap and (m, i, b, a, j) == (0, 0, 0, 0, s % 2)) or (
                            gap and (m, i, b, a, j) == (1, 1, 1, 1, (s + 1) % 2)
                        ):
                            parity_jobs.append(job)

    assert len(jobs) == 384
    assert len(parity_jobs) == 12
    return jobs, parity_jobs


def run_sim(exe: Path, root: Path, folder: Path, graph_path: Path, channel_path: Path, gy: int) -> np.ndarray:
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        d = Path(tmp)
        shutil.copytree(folder, d, dirs_exist_ok=True)
        shutil.copyfile(graph_path, d / "brain.olb")
        shutil.copyfile(channel_path, d / "brain.orn")
        raw = subprocess.check_output([exe, d, "20000", str(gy)], stderr=subprocess.PIPE)
    x = np.frombuffer(raw, np.float64).reshape(20000, 46)
    assert np.isfinite(x).all() and np.isin(x[:, 39:], [0, 1]).all()
    return x


def verify_intact_parity(exe: Path, root: Path, parity_jobs: list[dict], workers: int) -> dict:
    def check_one(job: dict) -> dict:
        x = run_sim(exe, root, job["folder"], job["intact_graph"], job["channel"], job["gy"])
        with np.load(job["arch_path"]) as z:
            arch = z["trace"]
        max_pose_diff_um = float(np.max(np.abs(x[:, :39] - arch[:, :39])) * 1e6)
        max_event_diff = int(np.max(np.abs(x[:, 39:] - arch[:, 39:])))
        c_new = components(x)["center"]
        c_old = components(arch)["center"]
        center_diff_um = float(abs(c_new - c_old))
        if center_diff_um > PARITY_TOL_UM or max_pose_diff_um > PARITY_TOL_UM or max_event_diff != 0:
            raise AssertionError(
                f"Intact replay parity failed for {job['regime']} {job['key']}: "
                f"pose={max_pose_diff_um} um, center={center_diff_um} um, event={max_event_diff}"
            )
        return dict(
            regime=job["regime"],
            key=list(job["key"]),
            max_pose_diff_um=max_pose_diff_um,
            center_diff_um=center_diff_um,
            max_event_diff=max_event_diff,
            exact_array_equal=bool(np.array_equal(x, arch)),
        )

    with ThreadPoolExecutor(workers) as pool:
        rows = list(pool.map(check_one, parity_jobs))
    report = dict(
        tolerance_um=PARITY_TOL_UM,
        checked=len(rows),
        max_pose_diff_um=max(r["max_pose_diff_um"] for r in rows),
        max_center_diff_um=max(r["center_diff_um"] for r in rows),
        all_exact=all(r["exact_array_equal"] for r in rows),
        trials=rows,
    )
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    (OUT_ROOT / "intact_parity.json").write_text(json.dumps(report, indent=2))
    print(
        f"Intact replay parity verified ({len(rows)} trials): "
        f"max_center_diff_um={report['max_center_diff_um']}, all_exact={report['all_exact']}",
        flush=True,
    )
    return report


def run_cut_pilot(exe: Path, root: Path, jobs: list[dict], workers: int) -> None:
    for regime in ("paired", "gap"):
        (OUT_ROOT / regime).mkdir(parents=True, exist_ok=True)

    def run_one(job: dict) -> tuple[str, tuple[int, ...], float]:
        path = OUT_ROOT / job["regime"] / ("-".join(map(str, job["key"])) + ".npz")
        if not path.exists():
            x = run_sim(exe, root, job["folder"], job["cut_graph"], job["channel"], job["gy"])
            tmpfile = path.with_suffix(".partial.npz")
            np.savez_compressed(
                tmpfile,
                trace=x,
                graph=job["cut_sha"],
                intact_graph=job["intact_sha"],
                channels=job["ch_sha"],
                gy=job["gy"],
                cut_skids=np.array(KEYSTONE_SKIDS, dtype=np.int64),
                cut_indices=np.array(job["cells"], dtype=np.int64),
                regime=job["regime"],
            )
            tmpfile.replace(path)
        with np.load(path) as z:
            assert str(z["graph"]) == job["cut_sha"]
            assert str(z["intact_graph"]) == job["intact_sha"]
            assert str(z["channels"]) == job["ch_sha"]
            assert int(z["gy"]) == job["gy"]
            assert np.array_equal(z["cut_skids"], KEYSTONE_SKIDS)
            x = z["trace"]
            assert x.shape == (20000, 46) and np.isfinite(x).all()
            return job["regime"], job["key"], components(x)["center"]

    with ThreadPoolExecutor(workers) as pool:
        for n, _ in enumerate(pool.map(run_one, jobs), 1):
            if n % 24 == 0 or n == len(jobs):
                print(f"cut_pilot progress: {n}/{len(jobs)}", flush=True)


def main() -> None:
    assert os.environ.get("PYTHONHASHSEED") == "0", "PYTHONHASHSEED=0 is required"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=MAX_WORKERS, help="Worker count (1..4)")
    parser.add_argument("--parity-only", action="store_true", help="Only run intact replay parity verification")
    parser.add_argument("--skip-parity", action="store_true", help="Skip intact replay parity if already verified")
    args = parser.parse_args()
    if not 1 <= args.workers <= MAX_WORKERS:
        raise ValueError(f"workers must be in 1..{MAX_WORKERS} (got {args.workers})")

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        exe = ix.base.build(root, counter=True, thin=True)
        jobs, parity_jobs = prepare_jobs(root)
        if not args.skip_parity:
            verify_intact_parity(exe, root, parity_jobs, args.workers)
        if not args.parity_only:
            run_cut_pilot(exe, root, jobs, args.workers)


if __name__ == "__main__":
    main()
