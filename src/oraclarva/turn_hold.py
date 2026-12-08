"""Turn hold: the cast bend is kept and handed back along the body by forward waves.

Lahiri et al. 2011 (PLoS One, L1/L2): head sweeps are centred on A1. After a
sweep the bend "gradually propagates posteriorly, starting from the initial
bend at T3-A3", about 2 more segments per wave, until "the entire larva has
made its way around the bend". Berni 2015 (Curr Biol, L1): the turning
asymmetry is generated in the thorax and "is propagated posteriorly through
a descending pathway as the movement progresses". Luo et al. 2010 (L1): the
run after a turn follows the final head orientation.

The neurons of that pathway are not identified. They are reduced here, like
the Pair1 and GVLI gates of the axial layer, to one hold gate per
hemisegment (MODEL_HYPOTHESIS):
- a cast-neuron spike sets the gates of the cast window on its side to 1 and
  clears them on the other side;
- when the forward-wave premotor neuron of a segment fires (A27h, or the
  derived thoracic premotor), that segment's gates take the values of the
  segment ``shift`` places anterior (0 beyond the head). The wave runs
  posterior -> anterior, so one wave moves the whole pattern ``shift``
  segments back. A segment hands on at most once per ``refractory_s``
  (premotor bursts within one wave are ignored);
- a gate adds ``hold_current_a`` x gate to the motor neurons of its
  hemisegment.
Body capacity for this pattern: docs/L1_MUJOCO_BODY_V1.md step 29.
"""
from __future__ import annotations

from typing import Iterable, Mapping

SIDES = ("left", "right")


class TurnHoldRegister:
    def __init__(
        self,
        segments_anterior_first: Iterable[str],
        cast_window: Iterable[str],
        sources_by_channel: Mapping[tuple[str, str], Iterable[str]],
        hold_current_a: float,
        shift: int = 2,
        refractory_s: float = 1.0,
        recruit_fraction: float = 1.0,
    ) -> None:
        self.segments = tuple(segments_anterior_first)
        self.cast_window = tuple(cast_window)
        if not set(self.cast_window) <= set(self.segments):
            raise ValueError("cast window must be inside the register")
        if shift < 1 or hold_current_a < 0:
            raise ValueError("shift must be >= 1 and hold current >= 0")
        self.shift = int(shift)
        self.hold_current_a = float(hold_current_a)
        # graded hold by recruitment: MN events drive muscle activation
        # towards one target, so a gate cannot grade a single MN; it recruits
        # round(fraction x n) of the hemisegment's MNs, evenly spaced over the given order
        if not 0.0 < recruit_fraction <= 1.0:
            raise ValueError("recruit_fraction must be in (0, 1]")
        self.recruit_fraction = float(recruit_fraction)
        # evenly spaced over the given order (callers order MNs by muscle
        # group, so every group is recruited in proportion)
        def pick(v):
            v = tuple(v)
            n = max(1, round(self.recruit_fraction * len(v)))
            return tuple(v[int(i * len(v) / n)] for i in range(n))

        self.sources = {key: pick(v) for key, v in sources_by_channel.items()}
        self.gate = {(s, side): 0.0 for s in self.segments for side in SIDES}
        # causal origin per gate: the cast-neuron spike that set it, and the
        # time the gate was set or last handed on (processed after the spike
        # within the step, so it precedes the next step's motor current)
        self.origin: dict[tuple[str, str], dict] = {}
        self.shift_events = 0
        # one hand-on per segment per wave: premotor bursts within
        # refractory_s of the last hand-on are ignored (L1 wave period ~5 s)
        self.refractory_s = float(refractory_s)
        self.last_shift_s: dict[str, float] = {}

    def cast_spike(self, side: str, time_s: float = 0.0, dt_s: float = 1e-3) -> None:
        other = "right" if side == "left" else "left"
        for s in self.cast_window:
            self.gate[(s, side)] = 1.0
            self.gate[(s, other)] = 0.0
            self.origin[(s, side)] = {
                "body_state_time_s": time_s,
                "sensor_node_id": f"cast:{side}",
                "sensor_spike_time_s": time_s,
                "direction": f"turn_hold_{side}",
                "premotor_node_id": f"turn_hold:{s}:{side}",
                "premotor_spike_time_s": time_s + 0.5 * dt_s,
                "path_provenance": "MODEL_HYPOTHESIS",
            }

    def wave_spike(self, segment: str, time_s: float = 0.0, dt_s: float = 1e-3) -> None:
        if segment not in self.segments:
            return
        last = self.last_shift_s.get(segment)
        if last is not None and time_s - last < self.refractory_s:
            return
        self.last_shift_s[segment] = time_s
        i = self.segments.index(segment)
        j = i - self.shift
        for side in SIDES:
            source = (self.segments[j], side) if j >= 0 else None
            self.gate[(segment, side)] = self.gate[source] if source else 0.0
            if source and self.gate[source] > 0.0 and source in self.origin:
                self.origin[(segment, side)] = {
                    **self.origin[source],
                    "premotor_node_id": f"turn_hold:{segment}:{side}",
                    "premotor_spike_time_s": time_s + 0.5 * dt_s,
                }
        self.shift_events += 1

    def advance(self, time_s: float, dt_s: float = 1e-3) -> None:
        """No dynamics: the register changes only on input spikes."""

    def motor_origins(self) -> dict[str, dict]:
        out: dict[str, dict] = {}
        for key, g in self.gate.items():
            if g > 0.0:
                for source in self.sources.get(key, ()):
                    out[source] = {**self.origin[key], "motor_node_id": source}
        return out

    def motor_currents(self) -> dict[str, float]:
        out: dict[str, float] = {}
        for key, g in self.gate.items():
            if g > 0.0:
                for source in self.sources.get(key, ()):
                    out[source] = out.get(source, 0.0) + self.hold_current_a * g
        return out
