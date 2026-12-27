"""Describe failed A5 arrivals on intact histories, without closed-loop interventions."""
import json

import numpy as np

from longitudinal_a5 import voltage
from relay_phase import DEST


def panel(events):
    z = events[:, [18, 9, 17, 43, 25, 23, 10]]
    # In this uniform-field fixture the MDN clock is silent. Its column
    # would otherwise double-count a synaptic path absent in the shared model.
    if z[:, 4].any():
        raise ValueError("requires silent MDN clock")
    components = voltage(z)
    failures = []
    arrivals = np.flatnonzero(z[:, 1]) + 570
    complete = arrivals[arrivals + 100 <= len(z)]
    for t in complete:
        if z[t:t + 100, 2].any():
            continue
        peak = t + np.argmax(components[t:t + 100].sum(axis=1))
        terms = components[peak]
        window = components[t:t + 100]
        without_sez = (window.sum(axis=1) - window[:, 1]).max()
        failures.append(dict(t=int(t), peak_mv=float(terms.sum()),
                             without_sez_peak=float(without_sez), excitation=float(terms[0]), sez=float(terms[1]),
                             clock_syn=float(terms[2]), gdl=float(terms[3]),
                             clock_gate=float(terms[4])))
    return dict(complete=len(complete), failures=failures)


if __name__ == "__main__":
    results = {}
    for seed in range(6):
        with np.load(DEST / f"seed{seed}.npz") as data:
            events = data["events"]
        assert events.shape == (120000, 44) and not events[:, 25].any()
        results[seed] = panel(events)
        print(seed, results[seed]["complete"], len(results[seed]["failures"]))
    (DEST / "panel.json").write_text(json.dumps(results, indent=2))
