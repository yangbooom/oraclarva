"""Step 61 research geometry and A7 lead, derived from calibration animals only."""

from dataclasses import replace
import json
from math import isfinite
from pathlib import Path
from statistics import median

from .body import BodyModelSpec, l1_30h_spec_path, load_body_spec
from .kinematics import default_kinematic_path

_CALIBRATION = (0, 1, 3, 4, 6, 7, 9, 10, 12, 13, 15, 16)
_MEASURED = ("T3", "A1", "A2", "A3", "A4", "A5", "A6", "A7")


def calibrate_posterior(path: Path | None = None) -> tuple[BodyModelSpec, int]:
    """Return a 30 h body and the kinematic lead in ms, not a measured neural delay.

    The four unobserved lengths share the remaining length in their original
    proportions. Width and material parameters retain their original estimates.
    """
    data = json.loads((path or default_kinematic_path()).read_text(encoding="utf-8"))
    rows = [r for r in data["animal_records"] if r["split"] == "calibration"]
    indices = sorted(r["source_larva_index"] for r in rows)
    if tuple(indices) != _CALIBRATION or data["split"]["calibration_source_indices"] != indices:
        raise ValueError("unexpected Greaney calibration animal split")

    spec = load_body_spec(l1_30h_spec_path())
    total_um = spec.total_length.nominal * 1e6
    observed = {}
    for name in _MEASURED:
        lengths = [r["segments"][name]["rest_length_um"] for r in rows]
        if not all(isfinite(v) and v > 0 for v in lengths):
            raise ValueError(f"invalid calibration lengths for {name}")
        observed[name] = median(lengths) / total_um
    leads = [
        r["segments"]["A7"]["adjacent_onset_delay_cycle_fraction"]
        * r["cycle_metrics"]["cycle_period_s"] for r in rows
    ]
    if not all(isfinite(v) for v in leads):
        raise ValueError("nonfinite calibration lead")
    lead_ms = round(1000 * median(leads))
    # Match the original pilot’s sequential addition of NumPy scalars.
    used = 0.0
    for fraction in observed.values():
        used += fraction
    residual = 1 - used
    if residual <= 0 or lead_ms <= 0:
        raise ValueError("incompatible calibration geometry or A7 timing")
    scale = residual / sum(s.length_fraction for s in spec.segments if s.id not in observed)
    segments = tuple(
        replace(s, length_fraction=observed.get(s.id, s.length_fraction * scale))
        for s in spec.segments
    )
    model_id = spec.model_id + "_greaney_calibration"
    raw = dict(spec.raw, model_id=model_id)
    raw["segments"] = [
        dict(row, length_fraction=s.length_fraction)
        for row, s in zip(spec.raw["segments"], segments, strict=True)
    ]
    raw["posterior_calibration"] = {
        "source_indices": indices,
        "dataset_id": data["dataset_id"],
        "measured_segments": list(_MEASURED),
        "kinematic_lead_ms": lead_ms,
        "unobserved_length_scale": scale,
        "provenance": "derived",
    }
    result = replace(spec, model_id=model_id, segments=segments, raw=raw)
    result.validate()
    return result, lead_ms


class PosteriorHistory:
    """Derived A7 receives current A6 output. Physical A6 receives its history.

    Only the actuator and feedback readouts are delayed. The underlying LIF
    network and activation kinetics keep their own undelayed states.
    """

    def __init__(self, delay_steps, motor_by_fiber):
        from collections import deque

        if delay_steps < 1 or not motor_by_fiber:
            raise ValueError("posterior output needs a positive delay and A6 fibers")
        self.delay_steps = delay_steps
        self._history = deque()
        self._motors = frozenset(motor_by_fiber.values())
        self._a7_ids = {k: "A7" + k[2:] for k in motor_by_fiber}
        self.a7_sources = {self._a7_ids[k]: v for k, v in motor_by_fiber.items()}
        self.a7 = {}
        self.a7_spikes = {}

    def advance(self, frame, sources, times, traces):
        ids = self._a7_ids
        self.a7 = {v: frame.activations[k] for k, v in ids.items()}
        self.a7_spikes = {v: times[k] for k, v in ids.items()}
        events = tuple(k for k in frame.applied_event_fibers if k in ids)
        self._history.append((
            {k: frame.activations[k] for k in ids},
            {k: sources[k] for k in ids},
            {k: times[k] for k in ids},
            {k: dict(traces[k]) for k in self._motors if k in traces},
            {k: frame.mapping_provenance_by_fiber[k] for k in events},
        ))
        if len(self._history) > self.delay_steps:
            values, prior_sources, prior_times, prior_traces, provenance = self._history.popleft()
        else:
            values = dict.fromkeys(ids, 0.0)
            prior_sources, prior_times = dict.fromkeys(ids), dict.fromkeys(ids)
            prior_traces, provenance = {}, {}
        src = {**sources, **prior_sources}
        ts = {**times, **prior_times}
        feedback = {k: v for k, v in traces.items() if k not in self._motors}
        feedback.update(prior_traces)
        applied = tuple(k for k in frame.applied_event_fibers if k not in ids) + tuple(provenance)
        delayed = replace(
            frame, activations={**frame.activations, **values},
            applied_event_fibers=applied,
            applied_source_by_fiber={k: src[k] for k in applied},
            applied_spike_time_s_by_fiber={k: ts[k] for k in applied},
            mapping_provenance_by_fiber={
                k: provenance[k] if k in ids else frame.mapping_provenance_by_fiber[k]
                for k in applied
            },
        )
        return delayed, src, ts, feedback
