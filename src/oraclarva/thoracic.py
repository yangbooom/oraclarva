"""Thoracic motor pool by homology (MuJoCo body only; derived, not observed).

The public L1EM snapshot has no thoracic motor neurons, and the muscle atlas
covers A1-A6. Bate & Rushton (1993) describe the T2-T3 muscle patterns as
variations on the abdominal pattern, and larval turning is generated in the
thoracic/anterior nerve cord (Berni 2012, 2015). This pool gives T2/T3 one
derived Ib motor neuron per A1 Ib class and side, each receiving the same
premotor input as its A1 homolog. The pool covers only the steering and
cast input: thoracic segments do not join the forward wave here.

Each derived neuron is a LIF unit. Its spikes drive the A1 muscle pattern
copied into the segment (``MujocoBodyParameters.thoracic_homolog_segments``)
through the same activation model and kinetics as A1. Cast crossed relaxation
of A1 also relaxes the same side of the thorax.
"""
from __future__ import annotations

from math import exp
from typing import Any, Mapping

from .lif import SparseLIFNetwork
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
    ) -> None:
        if not segments or any(s not in ("T1", "T2", "T3") for s in segments):
            raise ValueError("thoracic segments must be a subset of T1-T3")
        a1 = [m for m in axial_projection.mappings if m.segment_id == "A1"]
        if not a1:
            raise ValueError("thoracic homology needs A1 motor mappings")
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
        self.labels = tuple(sorted(self.projection.source_node_ids))
        self.index = {label: i for i, label in enumerate(self.labels)}
        self.side_by_label = {item.source_node_id: item.side for item in mappings}
        self.network = SparseLIFNetwork(len(self.labels))
        p = axial_parameters
        self.dt_s = float(p["dt_s"])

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
    ) -> dict[str, float]:
        """Advance one step. Currents are the premotor currents delivered to
        the A1 motor neurons this step; relaxation is the A1 crossed-relaxation
        drive per side (s^-1). Returns thoracic fiber activations."""
        external = {}
        for source, current in a1_motor_current_by_source.items():
            if source in self.a1_sources:
                for segment in self.segments:
                    external[self.index[thoracic_source_id(segment, source)]] = float(current)
        spikes = self.network.step(external)
        spiked = tuple(self.labels[i] for i in spikes)
        self.spike_count += len(spiked)
        frame = self.activation_model.step(time_s, self.projection.emit(spiked))
        activations = dict(frame.activations)
        excitations = self.activation_model.excitations
        for item in self.projection.mappings:
            drive = float(a1_side_relaxation_s_1.get(item.side, 0.0))
            if drive > 0.0:
                factor = exp(-self.dt_s * drive)
                activations[item.fiber_id] *= factor
                excitations[item.fiber_id] *= factor
        self.activation_model.activations.update(activations)
        return activations
