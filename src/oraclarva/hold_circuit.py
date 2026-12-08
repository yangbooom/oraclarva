"""Turn hold as a LIF circuit (step 31; replaces the rule-like TurnHoldRegister).

Same target computation as ``turn_hold.TurnHoldRegister`` (Lahiri 2011: the
cast bend is handed back ~2 segments per wave; Berni 2015: thoracic
asymmetry passed back by an unidentified descending pathway), built only from
LIF neurons and synapses (derived, MODEL_HYPOTHESIS; no measured substrate):

- ``hold:s:side`` (one per hemisegment): persistent firing by delayed
  self-excitation (a self-sustaining spike chain, ~1 spike per
  ``self_delay``); its spikes drive a muscle-group-stratified fraction of the
  hemisegment's motor neurons through an excitatory synapse;
- ``in:cast:side`` (relay of the steering circuit's cast neuron): excites
  hold neurons of the cast window on its side, inhibits them on the other;
- ``in:wave:s`` (relay of the segment's forward-wave premotor neuron, A27h or
  the derived thoracic premotor): inhibits ``hold:s:*`` (reset), and gives a
  subthreshold input to ``and:s:side``;
- ``and:s:side`` (coincidence): subthreshold input from ``hold:(s-shift):side``
  and from ``in:wave:s``; fires only when both arrive together; excites
  ``hold:s:side`` after the reset inhibition has decayed (set);
- the two hold neurons of a segment inhibit each other, so at most one side
  is held (brain-driven casts fire both cast neurons within milliseconds; a
  hold on both sides cancels the bend: 37/78 episode ends before this).

The wave runs posterior -> anterior, so segment s copies the state of s-shift
before s-shift itself is overwritten: one wave moves the pattern ``shift``
segments back, as in the register. Relays receive a suprathreshold current
when their source neuron (another network) spiked: a cross-network synapse,
as for the thoracic relay and the brain->VNC bridges.
"""
from __future__ import annotations

from math import exp
from typing import Iterable, Mapping

from .lif import LIFConfig, SparseLIFNetwork, Synapse

SIDES = ("left", "right")
RELAY_A = 1e-8          # suprathreshold relay drive
SET_A = 3e-9            # one-step spike (set / self-sustain)
RESET_A = 5e-9          # reset inhibition (decays with tau_inh 10 ms; quenches the chain)
SELF_DELAY_S = 0.010    # persistent chain period
SET_EXT_A = 2e-8        # external set (cast relay, coincidence neuron): overrides
                        # a recent reset's hyperpolarization
MUTUAL_A = 3e-9         # hold:s:left <-> hold:s:right inhibition (one side held)
SET_DELAY_S = 0.100     # set after the reset inhibition and its hyperpolarization have decayed


class TurnHoldCircuit:
    def __init__(
        self,
        segments_anterior_first: Iterable[str],
        cast_window: Iterable[str],
        sources_by_channel: Mapping[tuple[str, str], Iterable[str]],
        hold_current_a: float,
        shift: int = 2,
        recruit_fraction: float = 1.0,
        and_hold_a: float = 2e-10,
        and_wave_a: float = 6e-10,
        dt_s: float = 1e-3,
    ) -> None:
        self.segments = tuple(segments_anterior_first)
        self.cast_window = tuple(cast_window)
        if not set(self.cast_window) <= set(self.segments):
            raise ValueError("cast window must be inside the circuit")
        if shift < 1 or hold_current_a <= 0 or not 0.0 < recruit_fraction <= 1.0:
            raise ValueError("shift >= 1, hold current > 0, fraction in (0, 1]")
        self.shift = int(shift)
        self.dt_s = float(dt_s)
        self.recruit_fraction = float(recruit_fraction)

        def pick(v):
            v = tuple(v)
            n = max(1, round(self.recruit_fraction * len(v)))
            return tuple(v[int(i * len(v) / n)] for i in range(n))

        self.sources = {key: pick(v) for key, v in sources_by_channel.items()}
        labels = [f"in:cast:{x}" for x in SIDES] + [f"in:wave:{s}" for s in self.segments]
        labels += [f"hold:{s}:{x}" for s in self.segments for x in SIDES]
        labels += [f"and:{s}:{x}" for i, s in enumerate(self.segments) if i >= self.shift for x in SIDES]
        self.labels = tuple(labels)
        self.index = {x: i for i, x in enumerate(self.labels)}
        steps = lambda t: max(1, round(t / self.dt_s))  # noqa: E731
        I = self.index
        syn = []
        for s in self.segments:
            for x in SIDES:
                h = I[f"hold:{s}:{x}"]
                syn.append(Synapse(h, h, SET_A, delay_steps=steps(SELF_DELAY_S)))
                syn.append(Synapse(I[f"in:wave:{s}"], h, RESET_A, kind="inhibitory"))
                other = "right" if x == "left" else "left"
                syn.append(Synapse(h, I[f"hold:{s}:{other}"], MUTUAL_A, kind="inhibitory"))
        for s in self.cast_window:
            for x in SIDES:
                other = "right" if x == "left" else "left"
                syn.append(Synapse(I[f"in:cast:{x}"], I[f"hold:{s}:{x}"], SET_EXT_A))
                syn.append(Synapse(I[f"in:cast:{x}"], I[f"hold:{s}:{other}"], RESET_A, kind="inhibitory"))
        for i, s in enumerate(self.segments):
            if i < self.shift:
                continue
            for x in SIDES:
                a = I[f"and:{s}:{x}"]
                syn.append(Synapse(I[f"hold:{self.segments[i - self.shift]}:{x}"], a, float(and_hold_a)))
                syn.append(Synapse(I[f"in:wave:{s}"], a, float(and_wave_a)))
                syn.append(Synapse(a, I[f"hold:{s}:{x}"], SET_EXT_A, delay_steps=steps(SET_DELAY_S)))
        # refractory just under the chain period: one spike per self-synapse
        # arrival (100 Hz), so the hold neuron's rate is set by the chain
        self.config = LIFConfig(dt_s=self.dt_s, refractory_s=SELF_DELAY_S - self.dt_s)
        self.network = SparseLIFNetwork(len(self.labels), syn, self.config)
        # hold -> MN synapse: current trace per hold neuron (tau_exc), scaled
        # so that the chain's mean equals hold_current_a
        self._decay = exp(-self.dt_s / self.config.tau_exc_s)
        rate = 1.0 / (steps(SELF_DELAY_S) * self.dt_s)
        self.hold_weight_a = float(hold_current_a) / (self.config.tau_exc_s * rate)
        self.trace = {(s, x): 0.0 for s in self.segments for x in SIDES}
        self._pending: dict[int, float] = {}
        self.origin: dict[tuple[str, str], dict] = {}
        self._cast_origin: dict[str, dict] = {}
        self.last_spiked: tuple[str, ...] = ()
        self.shift_events = 0

    # inputs (queued for the next advance)
    def cast_spike(self, side: str, time_s: float = 0.0, dt_s: float = 1e-3) -> None:
        self._pending[self.index[f"in:cast:{side}"]] = RELAY_A
        self._cast_origin[side] = {
            "body_state_time_s": time_s,
            "sensor_node_id": f"cast:{side}",
            "sensor_spike_time_s": time_s,
            "direction": f"turn_hold_{side}",
            "path_provenance": "MODEL_HYPOTHESIS",
        }

    def wave_spike(self, segment: str, time_s: float = 0.0, dt_s: float = 1e-3) -> None:
        key = f"in:wave:{segment}"
        if key in self.index:
            self._pending[self.index[key]] = RELAY_A

    def advance(self, time_s: float, dt_s: float = 1e-3) -> None:
        spikes = self.network.step(self._pending)
        self._pending = {}
        spiked = tuple(self.labels[i] for i in spikes)
        self.last_spiked = spiked
        for key in self.trace:
            self.trace[key] *= self._decay
        for label in spiked:
            kind, *rest = label.split(":")
            if kind == "in" and rest[0] == "cast":
                side = rest[1]
                for s in self.cast_window:
                    self.origin[(s, side)] = dict(self._cast_origin[side])
            elif kind == "and":
                s, x = rest
                src = (self.segments[self.segments.index(s) - self.shift], x)
                if src in self.origin:
                    self.origin[(s, x)] = dict(self.origin[src])
                self.shift_events += 1
            elif kind == "hold":
                key = (rest[0], rest[1])
                self.trace[key] += self.hold_weight_a
                if key in self.origin:
                    self.origin[key]["premotor_node_id"] = f"turn_hold:{key[0]}:{key[1]}"
                    self.origin[key]["premotor_spike_time_s"] = time_s + 0.5 * dt_s

    def hold_active(self) -> dict[tuple[str, str], bool]:
        return {k: v > 1e-13 for k, v in self.trace.items()}

    def motor_currents(self) -> dict[str, float]:
        out: dict[str, float] = {}
        for key, current in self.trace.items():
            if current > 1e-13 and key in self.origin and "premotor_spike_time_s" in self.origin[key]:
                for source in self.sources.get(key, ()):
                    out[source] = out.get(source, 0.0) + current
        return out

    def motor_origins(self) -> dict[str, dict]:
        out: dict[str, dict] = {}
        for key, current in self.trace.items():
            if current > 1e-13 and key in self.origin and "premotor_spike_time_s" in self.origin[key]:
                for source in self.sources.get(key, ()):
                    out[source] = {**self.origin[key], "motor_node_id": source}
        return out
