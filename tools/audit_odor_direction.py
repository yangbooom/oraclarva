"""Decompose paired retrieval into common training-group and odor-specific contrasts."""
import json
from math import isclose
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1] / "data/local/l1em_public_connectome/runs/control/mujoco_v1"


def audit():
    result, receptors = {}, {}
    for mode in ("order", "counter", "thin"):
        rows = []
        for seed in range(6):
            data = json.loads((ROOT/f"{mode}_movement98"/f"{seed}.json").read_text())
            trials = {(r["group"], r["odor"], r["sign"]): r for r in data["rows"]}
            if data["seed"] != seed or len(trials) != 8 or len(data["rows"]) != 8:
                raise ValueError("Incomplete or duplicated trials")
            for k, trial in trials.items():
                sides = trial["left"], trial["right"]
                if receptors.setdefault(k[1], sides) != sides:
                    raise ValueError("Changed odor receptors")
            row = dict(seed=seed)
            for sign, suffix in ((1, "plus"), (-1, "minus")):
                a, b = [sign*(trials["A+",o,sign]["y_um"] - trials["B+",o,sign]["y_um"]) for o in "AB"]
                row.update({f"A_{suffix}":a, f"B_{suffix}":-b, f"C_{suffix}":(a+b)/2,
                            f"R_{suffix}":(a-b)/2})
            for key in "ABCR":
                row[key] = row[f"{key}_plus"] + row[f"{key}_minus"]
            for name, key in (("A","A"), ("B","B"), ("reciprocal_um","R")):
                if not isclose(row[key], data["score"][name], abs_tol=1e-10, rel_tol=0):
                    raise ValueError("Mismatched score")
            rows.append(row)
        summary = {k:mean(r[k] for r in rows) for k in rows[0] if k != "seed"}
        for suffix in ("", "_plus", "_minus"):
            summary["opposed"+suffix] = [r["seed"] for r in rows if r["A"+suffix]*r["B"+suffix] < 0]
        result[mode] = dict(rows=rows, summary=summary)
    return result


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2))
