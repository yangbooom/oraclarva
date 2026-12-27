"""Thoracic motor pool by homology (MuJoCo body only; derived, not observed).

The public L1EM snapshot has no thoracic motor neurons, and the muscle atlas
covers A1-A6. Bate & Rushton (1993) describe the T2-T3 muscle patterns as
variations on the abdominal pattern, and larval turning is generated in the
thoracic/anterior nerve cord (Berni 2012, 2015). This pool gives T2/T3 one
derived Ib motor neuron per A1 Ib class and side, each receiving the same
premotor input as its A1 homolog. The pool covers only the steering and
cast input: thoracic segments do not join the forward wave here.

Optional forward wave (``forward_wave``, step 30, derived): a relay copies
each premotor:A27h:A1 spike into a derived premotor chain A1 -> T3 -> T2
(one intersegmental delay per link), and each thoracic premotor neuron
excites all motor neurons of its segment at the axial motor current. Lahiri
et al. 2011 and Berni 2015 (L1): thoracic segments contract in the forward
wave and take part in turning. Off by default.

Each derived neuron is a LIF unit. Its spikes drive the A1 muscle pattern
copied into the segment (``MujocoBodyParameters.thoracic_homolog_segments``)
through the same activation model and kinetics as A1. Cast crossed relaxation
of A1 also relaxes the same side of the thorax.
"""
from __future__ import annotations

from math import exp
from typing import Any, Mapping

from .axial import forward_intersegmental_delay_s
from .lif import SparseLIFNetwork, Synapse
from .muscles import (
    NeuralMuscleActivationModel,
    NeuralMuscleIdentityMapping,
    NeuralMuscleIdentityProjection,
)

PROVENANCE = "DERIVED_THORACIC_HOMOLOGY"


def thoracic_source_id(segment: str, a1_source: str) -> str:
    return f"derived_thoracic_motor_identity:{segment}:{a1_source}"


class ThoracicMotorPool:
    def __init__(
        self,
        axial_projection: NeuralMuscleIdentityProjection,
        axial_parameters: Mapping[str, Any],
        segments: tuple[str, ...] = ("T2", "T3"),
        forward_wave: bool = False,
        wave_only: tuple[str, ...] = (),
    ) -> None:
        if not segments or any(s not in ("T1", "T2", "T3") for s in segments):
            raise ValueError("thoracic segments must be a subset of T1-T3")
        a1 = [m for m in axial_projection.mappings if m.segment_id == "A1"]
        if not a1:
            raise ValueError("thoracic homology needs A1 motor mappings")
        self.wave_only = frozenset(wave_only)
        if self.wave_only and (not forward_wave or not self.wave_only.issubset(segments)):
            raise ValueError("wave-only segments require a forward wave and homolog muscles")
        self.segments = tuple(segments)
        mappings = tuple(
            NeuralMuscleIdentityMapping(
                source_node_id=thoracic_source_id(segment, item.source_node_id),
                fiber_id=segment + item.fiber_id[len("A1"):],
                segment_id=segment,
                side=item.side,
                muscle_number=item.muscle_number,
                mapping_provenance=PROVENANCE,
            )
            for segment in self.segments
            for item in a1
        )
        self.projection = NeuralMuscleIdentityProjection(
            model_id="dmel_l1_thoracic_homolog_motor_pool_v0",
            status="derived_homology_not_observed",
            mappings=mappings,
            atlas_fiber_ids=frozenset(item.fiber_id for item in mappings),
        )
        self.a1_sources = frozenset(item.source_node_id for item in a1)
        self.motor_labels = tuple(sorted(self.projection.source_node_ids))
        self.forward_wave = bool(forward_wave)
        # chain order: nearest to A1 first (T3, then T2, then T1)
        self.chain = tuple(x for x in ("T3", "T2", "T1") if x in self.segments)
        extra = (("relay:A27h:A1",) + tuple(f"premotor:A27h:{x}" for x in self.chain)) if self.forward_wave else ()
        self.labels = self.motor_labels + extra
        self.index = {label: i for i, label in enumerate(self.labels)}
        self.side_by_label = {item.source_node_id: item.side for item in mappings}
        p = axial_parameters
        self.dt_s = float(p["dt_s"])
        synapses = []
        if self.forward_wave:
            delay = round(forward_intersegmental_delay_s(p) / self.dt_s)
            previous = "relay:A27h:A1"
            for segment in self.chain:
                premotor = f"premotor:A27h:{segment}"
                synapses.append(Synapse(self.index[previous], self.index[premotor], float(p["premotor_current_a"]), delay_steps=delay))
                for item in mappings:
                    if item.segment_id == segment:
                        synapses.append(Synapse(self.index[premotor], self.index[item.source_node_id], float(p["motor_current_a"])))
                previous = premotor
        self.network = SparseLIFNetwork(len(self.labels), synapses)
        self.last_premotor_segments: tuple[str, ...] = ()

        def a1_only(key):
            return {segment: float(p[key]["A1"]) for segment in self.segments}

        self.activation_model = NeuralMuscleActivationModel(
            projection=self.projection,
            dt_s=self.dt_s,
            rise_tau_s=float(p["muscle_activation_rise_tau_s_by_segment"]["A1"]),
            decay_tau_s=float(p["muscle_activation_decay_tau_s_by_segment"]["A1"]),
            event_target=float(p["muscle_event_target"]),
            excitation_decay_tau_s=float(p["muscle_excitation_decay_tau_s"]),
            event_excitation=float(p["muscle_event_excitation"]),
            excitation_decay_tau_s_by_segment=a1_only("muscle_excitation_decay_tau_s_by_segment"),
            rise_tau_s_by_segment=a1_only("muscle_activation_rise_tau_s_by_segment"),
            decay_tau_s_by_segment=a1_only("muscle_activation_decay_tau_s_by_segment"),
        )
        self.spike_count = 0

    def step(
        self,
        time_s: float,
        a1_motor_current_by_source: Mapping[str, float],
        a1_side_relaxation_s_1: Mapping[str, float],
        *,
        a27h_a1_spiked: bool = False,
        extra_current_by_source: Mapping[str, float] | None = None,
    ) -> dict[str, float]:
        """Advance one step. Currents are the premotor currents delivered to
        the A1 motor neurons this step; relaxation is the A1 crossed-relaxation
        drive per side (s^-1). ``a27h_a1_spiked`` feeds the forward-wave relay;
        ``extra_current_by_source`` adds current to thoracic motor neurons by
        their own source id. Returns thoracic fiber activations."""
        external = {}
        for source, current in a1_motor_current_by_source.items():
            if source in self.a1_sources:
                for segment in self.segments:
                    if segment in self.wave_only:
                        continue
                    external[self.index[thoracic_source_id(segment, source)]] = float(current)
        for source, current in (extra_current_by_source or {}).items():
            i = self.index[source]
            external[i] = external.get(i, 0.0) + float(current)
        if self.forward_wave and a27h_a1_spiked:
            # a suprathreshold copy of the A1 premotor spike (relay)
            external[self.index["relay:A27h:A1"]] = 1e-8
        spikes = self.network.step(external)
        spiked_all = tuple(self.labels[i] for i in spikes)
        self.last_premotor_segments = tuple(x.split(":")[-1] for x in spiked_all if x.startswith("premotor:A27h:"))
        spiked = tuple(x for x in spiked_all if x in self.projection.source_node_ids)
        self.spike_count += len(spiked)
        frame = self.activation_model.step(time_s, self.projection.emit(spiked))
        activations = dict(frame.activations)
        excitations = self.activation_model.excitations
        for item in self.projection.mappings:
            drive = float(a1_side_relaxation_s_1.get(item.side, 0.0))
            if item.segment_id not in self.wave_only and drive > 0.0:
                factor = exp(-self.dt_s * drive)
                activations[item.fiber_id] *= factor
                excitations[item.fiber_id] *= factor
        self.activation_model.activations.update(activations)
        return activations
