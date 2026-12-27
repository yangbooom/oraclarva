"""Read saved Python retention matrices without importing neural or body code."""
import numpy as np

STAGES = {"naive", "trained", "retained"} | {
    arm + suffix for arm in ("AB", "BA", "rest") for suffix in ("", "_retrained", "_no_sugar")
}


def reference(path, digest, initial):
    with np.load(path, allow_pickle=False) as z:
        if set(z.files) != STAGES | {"graph"} or z["graph"].item() != digest:
            raise ValueError("incomplete retention archive or mismatched graph")
        result = {name: z[name] for name in sorted(STAGES)}
    for name, matrix in result.items():
        if matrix.shape != (222, 48) or matrix.dtype != np.dtype("<f8") or not np.isfinite(matrix).all():
            raise ValueError(f"invalid reference matrix {name}")
        if name in initial and matrix.tobytes() != initial[name].tobytes():
            raise ValueError(f"wrong reference {name}")
    return result
