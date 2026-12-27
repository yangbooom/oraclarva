"""Axial-v1-integrated bilateral field steering without behavior commands.

A bounded world field is sampled at the current left and right head surface.
Only field values enter the sensory transform. Side-resolved sensory and
premotor LIF activity supplies current to the existing axial-v1 motor-neuron
nodes; their real spikes enter the shared muscle state. Body yaw is an outcome
of asymmetric activation and 3D contact mechanics.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field as dc_field
from math import acos, atan2, degrees, exp, isfinite, sqrt
from pathlib import Path
from typing import Any, Iterable, Mapping, Protocol

from .axial import (
    AXIAL_SEGMENTS,
    AxialLocomotionLarva,
    load_axial_locomotion_config,
)
from .body3d import ScientificBody3D, Vec3
from .lif import SparseLIFNetwork, Synapse
from .muscles import (
    NeuralMuscleIdentityProjection,
    load_neural_muscle_identity_for,
    load_neural_muscle_identity_projection,
)


SIDES = ("left", "right")


def default_axial_steering_path() -> Path:
    return (
        Path(__file__).resolve().parents[2]
        / "data"
        / "organism"
        / "l1_axial_steering_v1.json"
    )


def load_axial_steering_config(
    path: str | Path | None = None,
) -> dict[str, Any]:
    source = Path(path) if path else default_axial_steering_path()
    raw = json.loads(source.read_text(encoding="utf-8"))
    axial = load_axial_locomotion_config()
    if (
        raw.get("model_id") != "dmel_l1_axial_steering_v1"
        or raw.get("status") != "research_approximation"
        or raw.get("stage") != "L1"
        or raw.get("base_model_id") != axial["model_id"]
        or raw.get("release_validated") is not False
    ):
        raise ValueError("axial-steering model boundary is invalid")
    expected_contract = [
        "environment_scalar_field",
        "bilateral_head_sensory_transduction",
        "side_resolved_neural_dynamics",
        "side_resolved_motor_neurons",
        "shared_named_muscle_activation",
        "active_curvature_and_axial_body_physics",
        "continuous_ground_contact",
        "environment_scalar_field",
    ]
    topology = raw.get("topology", {})
    pivot = topology.get("anterior_pivot", {})
    if (
        raw.get("causal_contract") != expected_contract
        or topology.get("provenance") != "ANATOMY_DERIVED"
        or topology.get("action_command") is not False
        or topology.get("behavior_fsm") is not False
        or topology.get("external_policy") is not False
        or topology.get("target_heading_input") is not False
        or topology.get("yaw_input_to_body") is not False
        or topology.get("shared_axial_protocol") is not True
        or topology.get("shared_motor_and_muscle_atlas") is not True
        or topology.get("duplicated_motor_neuron_nodes") is not False
        or pivot.get("published_stage") != "L2"
        or tuple(pivot.get("published_segment_support", ()))
        != ("T3", "A1", "A2", "A3")
        or pivot.get("published_peak_segment") != "A1"
        or pivot.get("published_support_provenance")
        != "MEASURED_PUBLISHED"
        or tuple(pivot.get("modeled_motor_segments", ()))
        != ("A1", "A2", "A3")
        or tuple(pivot.get("mechanical_joint_support", ()))
        != ("T3-A1", "A1-A2", "A2-A3", "A3-A4")
        or tuple(pivot.get("allowed_dominant_joints", ()))
        != ("T3-A1", "A1-A2")
        or pivot.get("numeric_profile_provenance") != "MODEL_FITTED"
    ):
        raise ValueError("axial-steering causal topology is invalid")
    parameters = raw.get("parameters", {})
    positive = (
        "sensory_current_a",
        "premotor_current_a",
        "motor_current_a",
        "contrast_gain",
        "motor_delay_s",
        "active_curvature_gain",
        "default_lateral_gradient_per_m",
    )
    if any(
        not isfinite(float(parameters.get(name, 0.0)))
        or float(parameters.get(name, 0.0)) <= 0.0
        for name in positive
    ):
        raise ValueError("axial-steering parameters must be finite and positive")
    expected_segments = ("A1", "A2", "A3")
    current_scales = parameters.get("motor_current_scale_by_segment", {})
    if (
        not 0.0 <= float(parameters.get("contrast_threshold", -1.0)) < 1.0
        or not 0.0 <= float(parameters.get("default_field_baseline", -1.0)) <= 1.0
        or tuple(parameters.get("steering_segments", ())) != expected_segments
        or set(parameters.get("premotor_delay_s_by_segment", {}))
        != set(expected_segments)
        or set(current_scales) != set(expected_segments)
        or any(
            float(value) < 0.0
            for value in parameters["premotor_delay_s_by_segment"].values()
        )
        or any(
            not isfinite(float(value)) or not 0.0 < float(value) <= 1.0
            for value in current_scales.values()
        )
    ):
        raise ValueError("axial-steering bounded parameters are invalid")
    environment = raw.get("environment", {})
    mechanics = raw.get("mechanics", {})
    if (
        environment.get("range") != [0.0, 1.0]
        or environment.get("body_state_feedback") is not True
        or environment.get("desired_heading_input") is not False
        or mechanics.get("yaw_angle_input") is not False
        or mechanics.get("authored_translation") is not False
        or raw.get("parameter_provenance", {}).get("provenance")
        != "MODEL_FITTED"
        or raw.get("validation", {}).get("release_validated") is not False
    ):
        raise ValueError("axial-steering environment or mechanics boundary is invalid")
    return raw


# "Cast body": the axial-steering body plus head casts. Parameters were set on
# stopped-body probes (MODEL_FITTED, not measured):
# - active_curvature_gain 0.18: an alternating unilateral sweep of about 1.65 s
#   bends the head-midpoint/midpoint-tail angle to about +/-52-57 deg, matching
#   the first head-sweep size of L2 larvae (53-57 deg, Lahiri et al. 2011) and
#   L1 head swings that are on average well above 45 deg (Luo et al. 2010).
# - contralateral relaxation: a cast-neuron spike relaxes the opposite A1-A3
#   hemisegments, so the latched muscle state can switch sides. (Driven by
#   every steering premotor spike instead, it erased crawl contractions.)
# - cast_generator: two nerve-cord LIF interneurons (Berni 2012, 2015: turning
#   is generated in the thoracic/anterior nerve cord) gated by PDM-DN through a
#   slow trace; with PDM-DN driven near 100 Hz they alternate about 0.3 Hz
#   (lateral head oscillation, Wystrach et al. 2016, L3) and are silent at the
#   resting PDM-DN rate. The neurons are reduced and unidentified.
OTHER_SIDE = {"left": "right", "right": "left"}


def _sum_currents(a: Mapping[str, float], b: Mapping[str, float]) -> dict[str, float]:
    out = dict(a)
    for key, value in b.items():
        out[key] = out.get(key, 0.0) + value
    return out

CAST_BODY_PARAMETERS: dict[str, Any] = {
    "active_curvature_gain": 0.18,
    "contralateral_relaxation_s_1": 10.0,
    "contralateral_relaxation_tau_s": 0.3,
    "cast_generator": {
        "gate_tau_s": 0.5,
        "gate_current_a": 1e-11,
        "adaptation_tau_s": 1.0,
        "adaptation_current_a": 8e-12,
        "mutual_inhibition_a": 1e-9,
        "output_current_a": 4e-9,
        "crossed_relay_inhibition_a": 2e-9,
        "steering_input_current_a": 1e-10,
    },
}


def cast_body_config(
    overrides: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Axial-steering config with the cast-body parameters (see above)."""
    import copy  # noqa: PLC0415

    config = copy.deepcopy(load_axial_steering_config())
    parameters = config["parameters"]
    parameters.update(copy.deepcopy(CAST_BODY_PARAMETERS))
    for key, value in (overrides or {}).items():
        if key == "cast_generator":
            parameters["cast_generator"].update(value)
        else:
            parameters[key] = value
    return config


class ScalarField(Protocol):
    def sample(self, position_m: Vec3, time_s: float) -> float:
        """Return a bounded environmental intensity at a world position."""

    def as_mapping(self) -> Mapping[str, object]:
        """Return the reproducible field definition."""


@dataclass(frozen=True, slots=True)
class PlanarLinearField:
    baseline: float = 0.5
    gradient_x_per_m: float = 0.0
    gradient_y_per_m: float = 0.0

    def __post_init__(self) -> None:
        if not all(
            isfinite(value)
            for value in (
                self.baseline,
                self.gradient_x_per_m,
                self.gradient_y_per_m,
            )
        ):
            raise ValueError("field parameters must be finite")
        if not 0.0 <= self.baseline <= 1.0:
            raise ValueError("field baseline must be in [0, 1]")

    def sample(self, position_m: Vec3, time_s: float) -> float:
        del time_s
        value = (
            self.baseline
            + self.gradient_x_per_m * position_m.x
            + self.gradient_y_per_m * position_m.y
        )
        return min(1.0, max(0.0, value))

    def as_mapping(self) -> Mapping[str, object]:
        return {
            "type": "bounded_planar_linear_scalar",
            "baseline": self.baseline,
            "gradient_x_per_m": self.gradient_x_per_m,
            "gradient_y_per_m": self.gradient_y_per_m,
            "range": [0.0, 1.0],
            "provenance": "MODEL_FITTED",
        }


@dataclass(frozen=True, slots=True)
class BilateralFieldSample:
    time_s: float
    left_position_m: Vec3
    right_position_m: Vec3
    left_intensity: float
    right_intensity: float

    @property
    def signed_contrast(self) -> float:
        return self.left_intensity - self.right_intensity

    @classmethod
    def from_body(
        cls,
        body: ScientificBody3D,
        field: ScalarField,
        time_s: float,
    ) -> "BilateralFieldSample":
        left = body.bilateral_surface_position_m(0, "left")
        right = body.bilateral_surface_position_m(0, "right")
        return cls(
            time_s=time_s,
            left_position_m=left,
            right_position_m=right,
            left_intensity=field.sample(left, time_s),
            right_intensity=field.sample(right, time_s),
        )


@dataclass(frozen=True, slots=True)
class SteeringCircuitFrame:
    motor_current_by_source: Mapping[str, float]
    motor_origin_by_source: Mapping[str, Mapping[str, object]]
    field_sample: BilateralFieldSample
    rectified_contrast_by_side: Mapping[str, float]
    contralateral_relaxation_by_channel: Mapping[tuple[str, str], float] = (
        dc_field(default_factory=dict)
    )


class BilateralSteeringCircuit:
    """Side sensory/premotor LIF circuit targeting existing axial MNs."""

    def __init__(
        self,
        config: Mapping[str, Any],
        projection: NeuralMuscleIdentityProjection,
        *,
        lesion_node_ids: Iterable[str] = (),
    ) -> None:
        self.config = config
        self.parameters = config["parameters"]
        self.projection = projection
        self.segments = tuple(self.parameters["steering_segments"])
        mappings_by_source: dict[str, list[Any]] = {}
        muscle_numbers_by_channel: dict[tuple[str, str], set[str]] = {}
        for mapping in projection.mappings:
            if mapping.segment_id not in self.segments:
                continue
            mappings_by_source.setdefault(mapping.source_node_id, []).append(mapping)
            muscle_numbers_by_channel.setdefault(
                (mapping.segment_id, mapping.side), set()
            ).add(mapping.muscle_number)
        paired_numbers_by_segment = {
            segment: muscle_numbers_by_channel[(segment, "left")]
            & muscle_numbers_by_channel[(segment, "right")]
            for segment in self.segments
        }
        channel_by_source: dict[str, tuple[str, str]] = {}
        for source, mappings in mappings_by_source.items():
            channels = {(item.segment_id, item.side) for item in mappings}
            if len(channels) != 1:
                raise ValueError("steering motor identity crosses segment or side")
            channel = next(iter(channels))
            segment, _ = channel
            if any(
                item.muscle_number not in paired_numbers_by_segment[segment]
                for item in mappings
            ):
                continue
            channel_by_source[source] = channel
        self.channel_by_source = channel_by_source
        self.paired_muscle_numbers_by_segment = {
            segment: tuple(sorted(values, key=int))
            for segment, values in paired_numbers_by_segment.items()
        }
        self.motor_sources_by_channel = {
            (segment, side): tuple(
                sorted(
                    source
                    for source, channel in channel_by_source.items()
                    if channel == (segment, side)
                )
            )
            for segment in self.segments
            for side in SIDES
        }
        if any(not values for values in self.motor_sources_by_channel.values()):
            raise ValueError("steering requires mirror-paired A1-A2 MN outputs")
        for segment in self.segments:
            counts = {
                len(self.motor_sources_by_channel[(segment, side)]) for side in SIDES
            }
            if len(counts) != 1:
                raise ValueError("steering mirror-paired MN counts differ by side")

        labels = [f"field_sensory:{side}" for side in SIDES]
        labels.extend(
            f"premotor:steering:{segment}:{side}"
            for segment in self.segments
            for side in SIDES
        )
        # Optional graded recruitment (step 40a; docs/L1_MUJOCO_BODY_V1.md):
        # each steering premotor is split into ``premotor_levels`` neurons.
        # Level k (label suffix ":L<k>", level 0 keeps the plain label) gets
        # the relay synapse scaled by premotor_level_weight_ratio**k and drives
        # a disjoint share of the hemisegment's steering MNs, so brief relay
        # activity recruits only level 0 and sustained activity (temporal
        # summation) recruits all levels: size-principle recruitment. 1 = off.
        self.premotor_levels = int(self.parameters.get("premotor_levels", 1))
        if self.premotor_levels < 1:
            raise ValueError("premotor_levels must be >= 1")
        self.premotor_level_ratio = float(self.parameters.get("premotor_level_weight_ratio", 1.0))
        labels.extend(
            f"premotor:steering:{segment}:{side}:L{k}"
            for segment in self.segments
            for side in SIDES
            for k in range(1, self.premotor_levels)
        )
        self.level_sources_by_channel = {}
        for channel, sources in self.motor_sources_by_channel.items():
            n_levels = self.premotor_levels
            bounds = [round(i * len(sources) / n_levels) for i in range(n_levels + 1)]
            self.level_sources_by_channel[channel] = tuple(
                sources[bounds[k]:bounds[k + 1]] if n_levels > 1 else sources for k in range(n_levels)
            )
        # Optional nerve-cord cast generator (Berni 2012/2015: turning is
        # generated in the thoracic/anterior nerve cord). Two LIF interneurons
        # with mutual inhibition and spike-frequency adaptation, excited
        # tonically through a slow synaptic trace of descending "gate" spikes
        # (PDM-DN) and each exciting the same-side steering relay. Reduced and
        # unidentified; absent unless ``cast_generator`` is configured.
        self.cast = self.parameters.get("cast_generator") or None
        if self.cast is not None:
            labels.extend(f"cast:{side}" for side in SIDES)
        if len(labels) != len(set(labels)):
            raise ValueError("steering neural labels must be unique")
        self.labels = tuple(labels)
        self.index_by_id = {label: index for index, label in enumerate(labels)}
        dt = float(load_axial_locomotion_config()["parameters"]["dt_s"])
        synapses: list[Synapse] = []
        for segment in self.segments:
            premotor_delay = round(
                float(self.parameters["premotor_delay_s_by_segment"][segment]) / dt
            )
            for side in SIDES:
                sensory = f"field_sensory:{side}"
                for k in range(self.premotor_levels):
                    premotor = f"premotor:steering:{segment}:{side}" + (f":L{k}" if k else "")
                    synapses.append(
                        Synapse(
                            self.index_by_id[sensory],
                            self.index_by_id[premotor],
                            float(self.parameters["premotor_current_a"]) * self.premotor_level_ratio ** k,
                            delay_steps=premotor_delay,
                        )
                    )
        if self.cast is not None:
            for side, other in (("left", "right"), ("right", "left")):
                synapses.append(
                    Synapse(
                        self.index_by_id[f"cast:{side}"],
                        self.index_by_id[f"cast:{other}"],
                        float(self.cast["mutual_inhibition_a"]),
                        kind="inhibitory",
                    )
                )
                synapses.append(
                    Synapse(
                        self.index_by_id[f"cast:{side}"],
                        self.index_by_id[f"field_sensory:{side}"],
                        float(self.cast["output_current_a"]),
                    )
                )
                crossed_relay = float(self.cast.get("crossed_relay_inhibition_a", 0.0))
                if crossed_relay > 0.0:
                    synapses.append(
                        Synapse(
                            self.index_by_id[f"cast:{side}"],
                            self.index_by_id[f"field_sensory:{other}"],
                            crossed_relay,
                            kind="inhibitory",
                        )
                    )
        self.cast_gate = 0.0
        # Slow PDM-DN trace of the optional tonic-subtraction interneuron
        # (cast_generator "tonic_tau_s"/"tonic_fraction"; see step()).
        self.cast_tonic = 0.0
        # Optional initial state of that interneuron, in gate-trace units
        # (cast_generator "tonic_init_gate"; 0 = start unadapted): the run
        # starts adapted to a resting PDM-DN level, as the ORN transducers
        # start adapted to the starting concentration. Steady state of the
        # trace at gate level G is G * tonic_tau_s / gate_tau_s.
        if self.cast is not None and float(self.cast.get("tonic_tau_s", 0.0)) > 0.0:
            self.cast_tonic = (float(self.cast.get("tonic_init_gate", 0.0)) * float(self.cast["tonic_tau_s"])
                               / float(self.cast["gate_tau_s"]))
        self.cast_adaptation = dict.fromkeys(SIDES, 0.0)
        # Optional independent background input to each cast neuron (step 35;
        # off unless cast_generator "background_hz" > 0): Poisson excitatory
        # events, a tonic background drive (spec section 2 allowed). Without
        # it the two cast neurons get identical drive and fire in lockstep
        # when no bilateral input breaks the symmetry.
        self._cast_rng = None
        if self.cast is not None and float(self.cast.get("background_hz", 0.0)) > 0.0:
            import numpy as _np  # noqa: PLC0415

            self._cast_rng = _np.random.default_rng(int(self.cast.get("background_seed", 0)))
        self.network = SparseLIFNetwork(len(labels), synapses)
        lesions = tuple(lesion_node_ids)
        if len(lesions) != len(set(lesions)):
            raise ValueError("steering neural lesions must be unique")
        unknown = set(lesions) - set(labels)
        if unknown:
            raise ValueError(f"unknown steering neural lesion nodes: {sorted(unknown)}")
        self.network.lesion(self.index_by_id[node] for node in lesions)
        self.spike_counts = dict.fromkeys(labels, 0)
        self.first_spike_s: dict[str, float | None] = dict.fromkeys(labels, None)
        self.last_sensor_origin: dict[str, dict[str, object]] = {}
        self.last_premotor_origin: dict[tuple[str, str], dict[str, object]] = {}
        self.pending_motor_drive: list[
            tuple[float, str, Mapping[str, object]]
        ] = []

    @property
    def motor_source_ids(self) -> frozenset[str]:
        return frozenset(self.channel_by_source)

    def step(
        self,
        sample: BilateralFieldSample,
        brain_side_counts: Mapping[str, int] | None = None,
    ) -> SteeringCircuitFrame:
        """``brain_side_counts`` (left/right spike counts of a whole-brain
        descending group) replaces the field-contrast drive of the two side
        nodes: each spike adds ``brain_steering_current_a`` of excitatory
        current. The field is then only sensed by the brain."""
        p = self.parameters
        time_s = sample.time_s
        due = [
            item for item in self.pending_motor_drive
            if item[0] <= time_s + 1e-12
        ]
        self.pending_motor_drive = [
            item for item in self.pending_motor_drive
            if item[0] > time_s + 1e-12
        ]
        motor_current: dict[str, float] = {}
        motor_origins: dict[str, Mapping[str, object]] = {}
        current_scales = p["motor_current_scale_by_segment"]
        for _, source, origin in due:
            segment = str(origin["segment_id"])
            motor_current[source] = (
                float(p["motor_current_a"]) * float(current_scales[segment])
            )
            motor_origins[source] = origin

        threshold = float(p["contrast_threshold"])
        signed = sample.signed_contrast
        rectified = {
            "left": min(
                1.0,
                max(0.0, signed - threshold) * float(p["contrast_gain"]),
            ),
            "right": min(
                1.0,
                max(0.0, -signed - threshold) * float(p["contrast_gain"]),
            ),
        }
        if brain_side_counts is None:
            external = {
                self.index_by_id[f"field_sensory:{side}"]:
                value * float(p["sensory_current_a"])
                for side, value in rectified.items()
                if value > 0.0
            }
        else:
            rectified = {side: 0.0 for side in SIDES}
            external = {}
            crossed = float(p.get("brain_steering_crossed_inhibition_a", 0.0))
            for side in SIDES:
                count = int(brain_side_counts.get(side, 0))
                if count > 0:
                    index = self.index_by_id[f"field_sensory:{side}"]
                    self.network.excitatory_current_a[index] += count * float(
                        p["brain_steering_current_a"]
                    )
                    if crossed > 0.0:
                        # Feedforward crossed inhibition: a steering-DN spike
                        # also inhibits the opposite relay, so bilateral tonic
                        # DN activity cancels and the left-right difference
                        # drives the relays (reduced, unidentified interneuron).
                        other = self.index_by_id[f"field_sensory:{OTHER_SIDE[side]}"]
                        self.network.inhibitory_current_a[other] += count * crossed
        if self.cast is not None:
            c = self.cast
            dt = self.network.config.dt_s
            self.cast_gate *= exp(-dt / float(c["gate_tau_s"]))
            # Tonic subtraction: a reduced, unidentified inhibitory
            # interneuron integrates PDM-DN over tonic_tau_s and inhibits the
            # cast neurons, cancelling tonic_fraction of the steady gate
            # drive. The cast neurons then follow rises in PDM-DN activity
            # rather than its resting rate (MODEL_ASSUMPTION; 0 = off).
            tonic_tau = float(c.get("tonic_tau_s", 0.0))
            tonic_fraction = float(c.get("tonic_fraction", 0.0))
            if tonic_tau > 0.0:
                self.cast_tonic *= exp(-dt / tonic_tau)
            if brain_side_counts is not None:
                count = int(brain_side_counts.get("gate", 0))
                self.cast_gate += count
                if tonic_tau > 0.0:
                    self.cast_tonic += count
                # Same-side steering DN spikes also excite the cast neuron,
                # which breaks the left-right symmetry and biases direction.
                for side in SIDES:
                    count = int(brain_side_counts.get(side, 0))
                    if count > 0:
                        self.network.excitatory_current_a[
                            self.index_by_id[f"cast:{side}"]
                        ] += count * float(c.get("steering_input_current_a", 0.0))
            if self._cast_rng is not None:
                rate_dt = float(c["background_hz"]) * dt
                for side in SIDES:
                    n = int(self._cast_rng.poisson(rate_dt))
                    if n:
                        self.network.excitatory_current_a[self.index_by_id[f"cast:{side}"]] += n * float(c["background_current_a"])
                    if c.get("background_balanced"):
                        # Zero-mean background (step 44): an independent
                        # inhibitory Poisson stream at the same rate, sized so
                        # its charge equals the excitatory stream's (the
                        # inhibitory synapse decays tau_inh / tau_exc slower),
                        # breaks the left-right lockstep without the mean
                        # depolarization that lowers the effective threshold.
                        m = int(self._cast_rng.poisson(rate_dt))
                        if m:
                            cfg = self.network.config
                            self.network.inhibitory_current_a[self.index_by_id[f"cast:{side}"]] += (
                                m * float(c["background_current_a"]) * cfg.tau_exc_s / cfg.tau_inh_s)
            for side in SIDES:
                self.cast_adaptation[side] *= exp(
                    -dt / float(c["adaptation_tau_s"])
                )
                index = self.index_by_id[f"cast:{side}"]
                external[index] = external.get(index, 0.0) + (
                    float(c["gate_current_a"])
                    * (
                        self.cast_gate
                        - (
                            tonic_fraction
                            * self.cast_tonic
                            * float(c["gate_tau_s"])
                            / tonic_tau
                            if tonic_tau > 0.0
                            else 0.0
                        )
                    )
                    - float(c["adaptation_current_a"])
                    * self.cast_adaptation[side]
                )
        spikes = self.network.step(external)
        spiked = tuple(self.labels[index] for index in spikes)
        self.last_spiked = spiked
        if self.cast is not None:
            for side in SIDES:
                if f"cast:{side}" in spiked:
                    self.cast_adaptation[side] += 1.0
        for label in spiked:
            self.spike_counts[label] += 1
            if self.first_spike_s[label] is None:
                self.first_spike_s[label] = time_s
        for side in SIDES:
            sensor = f"field_sensory:{side}"
            if sensor in spiked:
                self.last_sensor_origin[side] = {
                    "body_state_time_s": time_s,
                    "sensor_node_id": sensor,
                    "drive": "field" if brain_side_counts is None else "brain_l1em",
                    "sensor_spike_time_s": time_s,
                    "field_left_intensity": sample.left_intensity,
                    "field_right_intensity": sample.right_intensity,
                }
        motor_delay = float(p["motor_delay_s"])
        for segment in self.segments:
            for side, k in ((s, k) for s in SIDES for k in range(self.premotor_levels)):
                premotor = f"premotor:steering:{segment}:{side}" + (f":L{k}" if k else "")
                origin = self.last_sensor_origin.get(side)
                if premotor in spiked and origin is not None:
                    if float(origin["sensor_spike_time_s"]) >= time_s:
                        continue
                    premotor_origin = {
                        **origin,
                        "premotor_node_id": premotor,
                        "premotor_spike_time_s": time_s,
                        "direction": f"steering_{side}",
                        "segment_id": segment,
                        "side": side,
                        "path_provenance": "ANATOMY_DERIVED",
                    }
                    self.last_premotor_origin[(segment, side)] = premotor_origin
                    for source in self.level_sources_by_channel[(segment, side)][k]:
                        self.pending_motor_drive.append(
                            (
                                time_s + motor_delay,
                                source,
                                {**premotor_origin, "motor_node_id": source},
                            )
                        )
        # Crossed inhibition from the cast generator: a cast-neuron spike
        # relaxes the opposite A1-A3 hemisegments (reduced, unidentified
        # inhibitory premotor; 0 = off). Steering during crawling is not
        # affected, because crawl contractions would be erased otherwise.
        crossed = float(p.get("contralateral_relaxation_s_1", 0.0))
        relaxation: dict[tuple[str, str], float] = {}
        if crossed > 0.0 and self.cast is not None:
            for side, other in (("left", "right"), ("right", "left")):
                if f"cast:{side}" in spiked:
                    for segment in self.segments:
                        relaxation[(segment, other)] = crossed
        return SteeringCircuitFrame(
            motor_current_by_source=motor_current,
            motor_origin_by_source=motor_origins,
            field_sample=sample,
            rectified_contrast_by_side=rectified,
            contralateral_relaxation_by_channel=relaxation,
        )


@dataclass(frozen=True, slots=True)
class AxialSteeringResult:
    model_id: str
    duration_s: float
    field: Mapping[str, object]
    displacement_x_um: float
    displacement_y_um: float
    anatomical_forward_displacement_um: float
    heading_change_deg: float
    maximum_abs_lateral_um: float
    maximum_abs_field_contrast: float
    field_sample_range: tuple[float, float]
    side_peak_activation: Mapping[str, Mapping[str, float]]
    steering_spike_counts: Mapping[str, int]
    steering_first_spike_s: Mapping[str, float | None]
    axial_spike_counts: Mapping[str, int]
    contact_retention_range: tuple[float, float]
    all_active_forces_sensory_traced: bool
    steering_active_force_samples: int
    steering_traced_force_samples: int
    steering_causal_trace_examples: Mapping[str, Mapping[str, object]]
    maximum_segment_extension_fraction: float
    minimum_head_tail_chord_ratio: float
    maximum_local_bend_deg: float
    integrated_local_bend_deg_s_by_joint: Mapping[str, float]
    integrated_planar_bend_deg_s_by_joint: Mapping[str, float]
    integrated_lateral_slip_um: float
    attachment_active_force_samples: int
    attachment_traced_force_samples: int
    maximum_attachment_net_force_model_units: float
    maximum_abs_attachment_torque_model_units_m: float
    attachment_torque_impulse_model_units_m_s: float
    attachment_force_trace_examples: Mapping[str, Mapping[str, object]]
    active_curvature_constraint_executed: bool
    trajectory_samples: tuple[dict[str, Any], ...]
    release_validated: bool = False


class AxialSteeringLarva:
    """Run field-driven bilateral steering on one frozen axial-v1 body."""

    def __init__(
        self,
        config: Mapping[str, Any] | None = None,
        *,
        lesion_sensory_sides: Iterable[str] = (),
        lesion_premotor_channels: Iterable[tuple[str, str]] = (),
        lesion_motor_channels: Iterable[tuple[str, str]] = (),
        lesion_muscle_channels: Iterable[tuple[str, str]] = (),
        lesion_attachment_channels: Iterable[tuple[str, str]] = (),
        lesion_axial_node_ids: Iterable[str] = (),
        lesion_circuit_node_ids: Iterable[str] = (),
        axial_parameter_overrides: Mapping[str, Any] | None = None,
    ) -> None:
        self.config = config or load_axial_steering_config()
        self.axial_config = load_axial_locomotion_config()
        # Axial-circuit options that must exist when the axial circuit is
        # built (e.g. the SEZ-DN1 relay, ``sez_dn1_inhibitory_current_a``).
        self.axial_config["parameters"].update(dict(axial_parameter_overrides or {}))
        if self.config["parameters"].get("body_engine") == "mujoco":
            # the MuJoCo body has every fiber as a tendon, so every Zarin 2019
            # Ib motor neuron is mapped (336 fibers instead of 146)
            self.axial_config["parameters"].setdefault("neural_muscle_identity", "v2")
            # muscle activation kinetics calibrated on this body (step 7)
            from .mujoco_body import MUSCLE_RISE_TAU_SCALE  # noqa: PLC0415

            parameters = self.axial_config["parameters"]
            parameters["muscle_activation_rise_tau_s"] = (
                float(parameters["muscle_activation_rise_tau_s"]) * MUSCLE_RISE_TAU_SCALE
            )
            parameters["muscle_activation_rise_tau_s_by_segment"] = {
                segment: float(tau) * MUSCLE_RISE_TAU_SCALE
                for segment, tau in parameters["muscle_activation_rise_tau_s_by_segment"].items()
            }
        self.force_projection_mode = str(
            self.config["mechanics"].get(
                "force_projection_mode",
                "local_tangent_axial_plus_active_curvature",
            )
        )
        self.active_curvature_gain = float(
            self.config["parameters"]["active_curvature_gain"]
        )
        if self.force_projection_mode not in {
            "local_tangent_axial_plus_active_curvature",
            "paired_activation_excess_attachment_3d",
        }:
            raise ValueError("unknown steering force projection mode")
        if (
            self.force_projection_mode == "paired_activation_excess_attachment_3d"
            and self.active_curvature_gain != 0.0
        ):
            raise ValueError(
                "named-attachment steering forbids active curvature"
            )
        steering_segments = tuple(self.config["parameters"]["steering_segments"])

        def validate_sides(values: Iterable[str]) -> tuple[str, ...]:
            result = tuple(values)
            if len(result) != len(set(result)) or set(result) - set(SIDES):
                raise ValueError("invalid steering sensory lesion sides")
            return result

        def validate_channels(
            values: Iterable[tuple[str, str]], name: str
        ) -> tuple[tuple[str, str], ...]:
            result = tuple(values)
            if (
                len(result) != len(set(result))
                or any(
                    len(item) != 2
                    or item[0] not in steering_segments
                    or item[1] not in SIDES
                    for item in result
                )
            ):
                raise ValueError(f"invalid steering {name} lesion channels")
            return result

        sensory_lesions = validate_sides(lesion_sensory_sides)
        premotor_lesions = validate_channels(
            lesion_premotor_channels, "premotor"
        )
        motor_lesions = validate_channels(
            lesion_motor_channels, "motor"
        )
        muscle_lesions = validate_channels(lesion_muscle_channels, "muscle")
        attachment_lesions = validate_channels(
            lesion_attachment_channels, "attachment"
        )
        if (
            attachment_lesions
            and self.force_projection_mode
            != "paired_activation_excess_attachment_3d"
        ):
            raise ValueError(
                "attachment lesions require named-attachment steering"
            )

        projection = load_neural_muscle_identity_for(self.axial_config["parameters"])
        mapping_circuit = BilateralSteeringCircuit(self.config, projection)
        muscle_fiber_lesions = tuple(
            mapping.fiber_id
            for mapping in projection.mappings
            if (mapping.segment_id, mapping.side) in muscle_lesions
        )
        motor_node_lesions = tuple(
            source
            for channel in motor_lesions
            for source in mapping_circuit.motor_sources_by_channel[channel]
        )
        axial_node_lesions = tuple(
            dict.fromkeys((*lesion_axial_node_ids, *motor_node_lesions))
        )
        self.axial = AxialLocomotionLarva(
            self.axial_config,
            lesion_node_ids=axial_node_lesions,
            lesion_fiber_ids=muscle_fiber_lesions,
        )
        circuit_lesions = [f"field_sensory:{side}" for side in sensory_lesions]
        circuit_lesions.extend(
            f"premotor:steering:{segment}:{side}"
            for segment, side in premotor_lesions
        )
        circuit_lesions.extend(lesion_circuit_node_ids)
        self.circuit = BilateralSteeringCircuit(
            self.config,
            self.axial.projection,
            lesion_node_ids=circuit_lesions,
        )
        self.motor_node_lesions = motor_node_lesions
        self.muscle_fiber_lesions = muscle_fiber_lesions
        self.body = self.axial.body
        self.protocol = self.axial.protocol
        self.coupling = self.axial.coupling
        self.transducer = self.axial.transducer
        # "xpbd" (reference body) or "mujoco" (body v1: tendons in newtons,
        # fixed ground physics; docs/L1_MUJOCO_BODY_V1.md). With "mujoco" the
        # fiber activations drive the body directly and proprioception reads
        # the MuJoCo body; the XPBD node forces are not computed, and the
        # curvature and retention outputs below are ignored by
        # MujocoSteeringBody.step.
        self.body_engine = str(self.config["parameters"].get("body_engine", "xpbd"))
        self.thoracic = None
        self.posterior_history = None
        calibrated = self.config["parameters"].get("posterior_calibration", False)
        wave_only = self.config["parameters"].get("t1_wave_only", False)
        if (calibrated or wave_only) and self.body_engine != "mujoco":
            raise ValueError("posterior calibration and T1 wave-only require mujoco")
        if self.config["parameters"].get("thoracic_homolog_segments") and self.body_engine != "mujoco":
            raise ValueError("thoracic homolog segments need the mujoco body")
        if self.body_engine == "mujoco":
            from .body_sensing import BodyStateSensoryTransducer
            from .mujoco_body import MujocoBodyParameters, MujocoLarvaBody, MujocoSteeringBody

            body_options = dict(self.config["parameters"].get("mujoco_body_parameters", {}))
            thoracic = tuple(self.config["parameters"].get("thoracic_homolog_segments", ()))
            if wave_only and "T1" not in thoracic:
                raise ValueError("T1 wave-only requires a T1 homolog")
            if thoracic:
                # derived T2/T3 muscles and motor neurons (src/oraclarva/thoracic.py)
                from .thoracic import ThoracicMotorPool

                body_options["thoracic_homolog_segments"] = thoracic
                self.thoracic = ThoracicMotorPool(
                    self.axial.projection, self.axial_config["parameters"], thoracic,
                    wave_only=("T1",) if wave_only else (),
                    forward_wave=bool(self.config["parameters"].get("thoracic_forward_wave", False)),
                )
            spec = None
            if calibrated:
                from .posterior_calibration import PosteriorHistory, calibrate_posterior

                spec, lead_ms = calibrate_posterior()
                dt = float(self.axial_config["parameters"]["dt_s"])
                delay = round(lead_ms / (1000 * dt))
                if abs(delay * dt * 1000 - lead_ms) > 1e-9:
                    raise ValueError("posterior lead must span whole neural steps")
                self.posterior_history = PosteriorHistory(delay, {
                    m.fiber_id: m.source_node_id for m in self.axial.projection.mappings
                    if m.segment_id == "A6"
                })
                body_options["thoracic_homolog_segments"] = (*thoracic, "A7")
            mujoco_parameters = MujocoBodyParameters(**body_options)
            self.body = MujocoSteeringBody(
                MujocoLarvaBody(params=mujoco_parameters, spec=spec)
                if calibrated else MujocoLarvaBody(params=mujoco_parameters)
            )
            self.coupling.forces_on_body = False
            self.transducer = BodyStateSensoryTransducer(
                self.body,
                self.axial_config["body_state_transduction"],
                ground_z_m=0.0,
            )
            # side-resolved contraction channels go with the bilateral
            # shortening sensor (axial shortening_sensor_bilateral_min; step 30)
            self.transducer.side_resolved = (
                float(self.axial_config["parameters"].get("shortening_sensor_bilateral_min", 0.0)) > 0.0
            )
        elif self.body_engine != "xpbd":
            raise ValueError("body_engine must be xpbd or mujoco")
        # Turn hold (src/oraclarva/turn_hold.py; step 30): off unless configured.
        self.turn_hold = None
        hold = self.config["parameters"].get("turn_hold")
        if hold:
            from .turn_hold import TurnHoldRegister  # noqa: PLC0415

            thor = self.thoracic.segments if self.thoracic is not None else ()
            abdominal = tuple(sorted(AXIAL_SEGMENTS, key=lambda x: int(x[1:])))  # A1 first
            order = tuple(x for x in ("T1", "T2", "T3") if x in thor) + abdominal
            from .muscles import load_muscle_atlas  # noqa: PLC0415

            group_of = {m.number: m.spatial_group for m in load_muscle_atlas().template}
            sources: dict = {}
            mappings = list(self.axial.projection.mappings)
            if self.thoracic is not None:
                mappings += list(self.thoracic.projection.mappings)
            for m in mappings:
                sources.setdefault((m.segment_id, m.side), {}).setdefault(m.source_node_id, group_of[m.muscle_number])
            # MNs ordered by muscle group, then id (for proportional recruitment)
            ordered = {k: [x for x, _ in sorted(v.items(), key=lambda kv: (kv[1], kv[0]))] for k, v in sources.items()}
            eligible = tuple(s for s in order if not (wave_only and s == "T1"))
            window = tuple(hold.get("cast_window") or (eligible[:4] if thor else eligible[:3]))
            if wave_only and "T1" in window:
                raise ValueError("T1 wave-only cannot receive cast hold")
            # model "register": rule-like placeholder (fails spec section 2;
            # docs/L1_MUJOCO_BODY_V1.md step 30 audit); "lif": the same
            # computation as a LIF circuit (hold_circuit.py, step 31)
            kind = TurnHoldRegister
            if str(hold.get("model", "register")) == "lif":
                from .hold_circuit import TurnHoldCircuit as kind  # noqa: PLC0415
            self.turn_hold = kind(order, window, ordered,
                                  float(hold["hold_current_a"]), int(hold.get("shift", 2)),
                                  recruit_fraction=float(hold.get("recruit_fraction", 1.0)))
        group_by_fiber = {
            item.fiber_id: item.spatial_group for item in self.coupling.geometries
        }
        muscle_numbers_by_channel = {
            (segment, side): {
                mapping.muscle_number
                for mapping in self.axial.projection.mappings
                if mapping.segment_id == segment and mapping.side == side
            }
            for segment in AXIAL_SEGMENTS
            for side in SIDES
        }
        paired_numbers = {
            segment: muscle_numbers_by_channel[(segment, "left")]
            & muscle_numbers_by_channel[(segment, "right")]
            for segment in AXIAL_SEGMENTS
        }
        self.axial_fibers_by_channel = {
            (segment, side): tuple(
                mapping.fiber_id
                for mapping in self.axial.projection.mappings
                if mapping.segment_id == segment
                and mapping.side == side
                and mapping.muscle_number in paired_numbers[segment]
                and group_by_fiber[mapping.fiber_id] != "T"
            )
            for segment in AXIAL_SEGMENTS
            for side in SIDES
        }
        if any(not values for values in self.axial_fibers_by_channel.values()):
            raise ValueError("steering requires paired non-transverse fibers")
        geometry_by_identity = {
            (item.segment_id, item.side, item.muscle_number): item
            for item in self.coupling.geometries
        }
        geometry_by_id = {
            item.fiber_id: item for item in self.coupling.geometries
        }
        attachment_pairs = []
        for segment in steering_segments:
            for muscle_number in sorted(
                self.circuit.paired_muscle_numbers_by_segment[segment], key=int
            ):
                left = geometry_by_identity[(segment, "left", muscle_number)]
                right = geometry_by_identity[(segment, "right", muscle_number)]
                if left.spatial_group == "T":
                    continue
                attachment_pairs.append((left.fiber_id, right.fiber_id))
        self.attachment_fiber_pairs = tuple(attachment_pairs)
        # 17 pairs is the v0 (146-fiber) XPBD attachment-steering contract; the
        # MuJoCo body applies every fiber itself and does not use these pairs
        if len(self.attachment_fiber_pairs) != 17 and self.config["parameters"].get("body_engine") != "mujoco":
            raise ValueError(
                "named-attachment steering requires 17 mirrored A1-A3 pairs"
            )
        attachment_channels = set(attachment_lesions)
        self.attachment_fiber_lesions = tuple(
            fiber_id
            for pair in self.attachment_fiber_pairs
            for fiber_id in pair
            if (
                geometry_by_id[fiber_id].segment_id,
                geometry_by_id[fiber_id].side,
            )
            in attachment_channels
        )
        self.last_field_trace_by_fiber: dict[
            str, Mapping[str, object]
        ] = {}

    @staticmethod
    def _center(body: ScientificBody3D) -> Vec3:
        count = len(body.particles)
        return Vec3(
            sum(item.position.x for item in body.particles) / count,
            sum(item.position.y for item in body.particles) / count,
            sum(item.position.z for item in body.particles) / count,
        )

    @staticmethod
    def _anatomical_forward_xy(body: ScientificBody3D) -> Vec3:
        vector = body.particles[0].position - body.particles[-1].position
        planar = Vec3(vector.x, vector.y, 0.0)
        return planar.normalized()

    def _shape_metrics(
        self,
    ) -> tuple[
        float,
        float,
        Mapping[str, float],
        Mapping[str, float],
    ]:
        lengths = [
            self.body.segment_length_m(index)
            for index in range(len(self.body.geometry))
        ]
        maximum_extension = max(
            max(0.0, length / geometry.rest_length_m - 1.0)
            for length, geometry in zip(lengths, self.body.geometry, strict=True)
        )
        chord = (
            self.body.particles[0].position
            - self.body.particles[-1].position
        ).norm()
        chord_ratio = chord / sum(lengths)
        local_bends = {}
        planar_bends = {}
        for index in range(1, len(self.body.particles) - 1):
            first = (
                self.body.particles[index].position
                - self.body.particles[index - 1].position
            ).normalized()
            second = (
                self.body.particles[index + 1].position
                - self.body.particles[index].position
            ).normalized()
            angle = degrees(acos(min(1.0, max(-1.0, first.dot(second)))))
            left_segment = self.body.geometry[index - 1].id
            right_segment = self.body.geometry[index].id
            joint = f"{left_segment}-{right_segment}"
            local_bends[joint] = angle
            first_xy = Vec3(first.x, first.y, 0.0)
            second_xy = Vec3(second.x, second.y, 0.0)
            if first_xy.norm() <= 1e-12 or second_xy.norm() <= 1e-12:
                planar_bends[joint] = 0.0
            else:
                first_xy = first_xy.normalized()
                second_xy = second_xy.normalized()
                planar_bends[joint] = abs(
                    degrees(
                        atan2(
                            first_xy.x * second_xy.y
                            - first_xy.y * second_xy.x,
                            first_xy.dot(second_xy),
                        )
                    )
                )
        return maximum_extension, chord_ratio, local_bends, planar_bends

    def run(
        self,
        field: ScalarField,
        *,
        posterior_touch: bool = True,
        anterior_touch: bool = False,
        duration_s: float | None = None,
        record_trajectory_interval_s: float | None = 0.01,
        descending_spike_source: Any = None,
        steering_spike_source: Any = None,
    ) -> AxialSteeringResult:
        """``descending_spike_source(time_s, dt_s, field_sample)`` returns axial
        brain-bridge counts; ``steering_spike_source()`` then returns the
        left/right counts of the brain steering group for the same step."""
        p = self.axial_config["parameters"]
        coupling = self.axial_config["named_fiber_body_coupling"]
        contact = self.axial_config["continuous_ground_contact"]
        dt = float(p["dt_s"])
        self._mouth_hook = 0.0
        self._hold_currents: dict[str, float] = {}
        self._hold_origins: dict[str, dict] = {}
        duration = float(p["duration_s"] if duration_s is None else duration_s)
        steps = round(duration / dt)
        if steps <= 0:
            raise ValueError("steering duration must span at least one step")
        stride = (
            None
            if record_trajectory_interval_s is None
            else max(1, round(record_trajectory_interval_s / dt))
        )
        initial_center = self._center(self.body)
        initial_forward = self._anatomical_forward_xy(self.body)
        initial_heading = degrees(atan2(initial_forward.y, initial_forward.x))
        initial_lateral = Vec3(-initial_forward.y, initial_forward.x, 0.0)
        previous_center = initial_center
        local_tension_drive = dict.fromkeys(AXIAL_SEGMENTS, 0.0)
        self._bilateral_tension = (
            float(self.axial_config["parameters"].get("shortening_sensor_bilateral_min", 0.0)) > 0.0
        )
        last_retention = {
            index: float(contact["planted_velocity_retention"])
            for index in range(len(self.body.particles))
        }
        samples: list[dict[str, Any]] = []
        minimum_retention = 1.0
        maximum_retention = 0.0
        minimum_field = 1.0
        maximum_field = 0.0
        maximum_contrast = 0.0
        maximum_lateral = 0.0
        maximum_extension = 0.0
        minimum_chord_ratio = 1.0
        maximum_bend = 0.0
        integrated_local_bend = {
            f"{self.body.geometry[index - 1].id}-{self.body.geometry[index].id}": 0.0
            for index in range(1, len(self.body.geometry))
        }
        integrated_planar_bend = {
            f"{self.body.geometry[index - 1].id}-{self.body.geometry[index].id}": 0.0
            for index in range(1, len(self.body.geometry))
        }
        integrated_slip = 0.0
        all_traced = True
        steering_active_force_samples = 0
        steering_traced_force_samples = 0
        trace_examples: dict[str, Mapping[str, object]] = {}
        side_peaks = {
            segment: {side: 0.0 for side in SIDES}
            for segment in AXIAL_SEGMENTS
        }
        attachment_active_force_samples = 0
        attachment_traced_force_samples = 0
        maximum_attachment_net_force = 0.0
        maximum_abs_attachment_torque = 0.0
        attachment_torque_impulse = 0.0
        attachment_trace_examples: dict[str, Mapping[str, object]] = {}
        last_attachment_frame = None
        steering_motor_counts = dict.fromkeys(
            self.circuit.motor_source_ids, 0
        )
        steering_motor_first: dict[str, float | None] = dict.fromkeys(
            self.circuit.motor_source_ids, None
        )

        def trajectory_sample(
            time_s: float,
            field_sample: BilateralFieldSample,
            side_activation: Mapping[str, tuple[float, float]],
        ) -> dict[str, Any]:
            forward = self._anatomical_forward_xy(self.body)
            heading = degrees(atan2(forward.y, forward.x))
            sample = {
                "time_s": round(time_s, 9),
                "nodes_um": [
                    [
                        round(item.position.x * 1e6, 9),
                        round(item.position.y * 1e6, 9),
                        round(item.position.z * 1e6, 9),
                    ]
                    for item in self.body.particles
                ],
                "field_left": round(field_sample.left_intensity, 9),
                "field_right": round(field_sample.right_intensity, 9),
                "heading_change_deg": round(
                    (heading - initial_heading + 180.0) % 360.0 - 180.0, 9
                ),
                "contact_retention_by_node": [
                    round(last_retention[index], 9)
                    for index in range(len(self.body.particles))
                ],
                "segment_activation_left": {
                    segment: round(side_activation.get(segment, (0.0, 0.0))[0], 9)
                    for segment in AXIAL_SEGMENTS
                },
                "segment_activation_right": {
                    segment: round(side_activation.get(segment, (0.0, 0.0))[1], 9)
                    for segment in AXIAL_SEGMENTS
                },
            }
            if (
                self.force_projection_mode
                == "paired_activation_excess_attachment_3d"
            ):
                sample.update(
                    {
                        "attachment_active_fiber_count": (
                            0 if last_attachment_frame is None
                            else last_attachment_frame.active_fiber_count
                        ),
                        "attachment_torque_z_model_units_m": round(
                            0.0 if last_attachment_frame is None
                            else last_attachment_frame.net_torque_model_units_m.z,
                            15,
                        ),
                    }
                )
            return sample

        first_sample = BilateralFieldSample.from_body(self.body, field, 0.0)
        if stride is not None:
            samples.append(trajectory_sample(0.0, first_sample, {}))
        motor_source_ids = self.circuit.motor_source_ids
        for step in range(steps):
            time_s = step * dt
            body_state = self.transducer.sample(time_s)
            field_sample = BilateralFieldSample.from_body(self.body, field, time_s)
            bridge_counts = (
                None
                if descending_spike_source is None
                else descending_spike_source(time_s, dt, field_sample)
            )
            circuit_frame = self.circuit.step(
                field_sample,
                None if steering_spike_source is None else steering_spike_source(),
            )
            activation = self.protocol.step(
                time_s,
                body_state,
                posterior_touch=posterior_touch,
                anterior_touch=anterior_touch,
                local_tension_drive=local_tension_drive,
                descending_spikes=bridge_counts,
                additional_motor_current_by_source=(
                    circuit_frame.motor_current_by_source
                    if self.turn_hold is None
                    else _sum_currents(circuit_frame.motor_current_by_source,
                                       {k: v for k, v in self._hold_currents.items() if not k.startswith("derived_thoracic")})
                ),
                additional_motor_origin_by_source=(
                    circuit_frame.motor_origin_by_source
                    if self.turn_hold is None
                    else {**self._hold_origins, **circuit_frame.motor_origin_by_source}
                ),
                side_relaxation_impulse_by_channel=(
                    circuit_frame.contralateral_relaxation_by_channel
                ),
                side_relaxation_tau_s=self.config["parameters"].get(
                    "contralateral_relaxation_tau_s"
                ),
            )
            for source in motor_source_ids.intersection(
                self.protocol.last_spiked_labels
            ):
                trace = self.protocol.pending_motor_trace.get((source, time_s))
                if trace is not None and trace.direction.startswith("steering_"):
                    steering_motor_counts[source] += 1
                    if steering_motor_first[source] is None:
                        steering_motor_first[source] = time_s
            sources = self.protocol.activation_model.last_applied_source
            spike_times = self.protocol.activation_model.last_applied_spike_s
            feedback = self.protocol.last_force_trace_by_source
            if self.posterior_history is not None:
                activation, sources, spike_times, feedback = self.posterior_history.advance(
                    activation, sources, spike_times, feedback
                )
            force = self.coupling.step(
                activation,
                last_source_by_fiber=sources,
                last_spike_time_s_by_fiber=spike_times,
                feedback_trace_by_source=feedback,
            )
            if force.active_fiber_count:
                all_traced = all_traced and (
                    force.feedback_driven_fiber_count
                    == force.active_fiber_count
                    == force.feedback_traced_fiber_count
                )
            for output in force.fibers.values():
                if (
                    output.activation > 0.0
                    and output.source_node_id in motor_source_ids
                    and output.feedback_sensor_node_id is not None
                    and output.feedback_sensor_node_id.startswith("field_sensory:")
                ):
                    steering_active_force_samples += 1
                    if (
                        output.feedback_body_state_time_s is not None
                        and output.feedback_sensor_spike_time_s is not None
                        and output.source_spike_time_s is not None
                        and output.feedback_body_state_time_s
                        <= output.feedback_sensor_spike_time_s
                        < output.source_spike_time_s
                        < time_s
                    ):
                        steering_traced_force_samples += 1
                        trace = feedback.get(
                            output.source_node_id
                        )
                        if trace is not None:
                            self.last_field_trace_by_fiber[
                                output.fiber_id
                            ] = trace
                            side = str(trace["direction"]).removeprefix("steering_")
                            key = f"{side}:{trace['segment_id']}"
                            trace_examples.setdefault(key, trace)

            last_attachment_frame = None
            if (
                self.force_projection_mode
                == "paired_activation_excess_attachment_3d"
            ):
                last_attachment_frame = (
                    self.coupling.paired_active_excess_forces(
                        force,
                        self.attachment_fiber_pairs,
                        spatial_force_scale=float(
                            self.config["parameters"][
                                "spatial_attachment_force_scale"
                            ]
                        ),
                        lesioned_fiber_ids=self.attachment_fiber_lesions,
                    )
                )
                attachment_active_force_samples += (
                    last_attachment_frame.active_fiber_count
                )
                maximum_attachment_net_force = max(
                    maximum_attachment_net_force,
                    last_attachment_frame.net_force_model_units.norm(),
                )
                attachment_torque = (
                    last_attachment_frame.net_torque_model_units_m.z
                )
                maximum_abs_attachment_torque = max(
                    maximum_abs_attachment_torque, abs(attachment_torque)
                )
                attachment_torque_impulse += attachment_torque * dt
                for fiber_id in (
                    last_attachment_frame.excess_tension_model_units_by_fiber
                ):
                    output = force.fibers[fiber_id]
                    trace = self.last_field_trace_by_fiber.get(fiber_id)
                    if (
                        trace is not None
                        and str(trace["sensor_node_id"]).startswith(
                            "field_sensory:"
                        )
                        and float(trace["body_state_time_s"])
                        <= float(trace["sensor_spike_time_s"])
                        < float(trace["premotor_spike_time_s"])
                        < float(trace["motor_spike_time_s"])
                        < time_s
                    ):
                        attachment_traced_force_samples += 1
                        attachment_trace_examples.setdefault(
                            fiber_id, {**trace, "fiber_id": fiber_id}
                        )

            side_activation: dict[str, tuple[float, float]] = {}
            for segment in AXIAL_SEGMENTS:
                values = []
                for side in SIDES:
                    fibers = self.axial_fibers_by_channel[(segment, side)]
                    value = sum(
                        activation.activations[fiber_id] for fiber_id in fibers
                    ) / len(fibers)
                    values.append(value)
                    side_peaks[segment][side] = max(
                        side_peaks[segment][side], value
                    )
                side_activation[segment] = (values[0], values[1])
            self.body.set_bilateral_activations(side_activation)
            contact_activation = {
                segment: sum(
                    activation.activations[fiber_id]
                    for fiber_id in self.axial.contact_fiber_ids_by_segment[segment]
                )
                / len(self.axial.contact_fiber_ids_by_segment[segment])
                for segment in AXIAL_SEGMENTS
            }
            contact_activation["T3"] = self.protocol.t3_contact_proxy_activation
            active_gain = float(coupling["active_tension_gain_model_units"])
            local_tension_drive = {
                segment: sum(
                    force.fibers[fiber_id].active_tension_model_units / active_gain
                    for fiber_id in self.axial.axial_fiber_ids_by_segment[segment]
                )
                / len(self.axial.axial_fiber_ids_by_segment[segment])
                for segment in AXIAL_SEGMENTS
            }
            if self._bilateral_tension:
                # step 30 (off by default): the segment's tension gate is the
                # smaller side's mean, so a one-sided (bending) hold does not
                # open the shortening/recovery sensor gates
                for segment in AXIAL_SEGMENTS:
                    by_side: dict = {}
                    for fiber_id in self.axial.axial_fiber_ids_by_segment[segment]:
                        by_side.setdefault(fiber_id.split(":")[1], []).append(
                            force.fibers[fiber_id].active_tension_model_units / active_gain
                        )
                    local_tension_drive[segment] = min(sum(v) / len(v) for v in by_side.values()) if len(by_side) == 2 else 0.0
            acceleration_scale = float(
                coupling["acceleration_scale_m_s2_per_model_force"]
            )
            accelerations = {}
            for index, raw_force in force.node_forces_model_units.items():
                tangent = self.body.node_tangent_xy(index)
                axial_force = tangent * raw_force.dot(tangent)
                applied_force = axial_force
                if last_attachment_frame is not None:
                    replaced = last_attachment_frame.replaced_axial_source_forces_model_units[
                        index
                    ]
                    replaced_axial = tangent * replaced.dot(tangent)
                    spatial = last_attachment_frame.spatial_node_forces_model_units[
                        index
                    ]
                    applied_force = axial_force - replaced_axial + spatial
                accelerations[index] = applied_force * acceleration_scale
            last_retention, _ = self.axial._contact_retention(contact_activation)
            if self.body_engine == "mujoco":
                fiber_activations = activation.activations
                if self.protocol.mouth_hook_enabled:
                    # MHD spike -> hook excitation 1, decaying over one
                    # intersegmental delay (the next premotor re-excites it)
                    from .axial import MOUTH_HOOK_MOTOR_NODE  # noqa: PLC0415
                    from .mujoco_body import MOUTH_HOOK_CHANNEL  # noqa: PLC0415

                    tau = float(self.axial_config["parameters"]["intersegmental_delay_s"])
                    self._mouth_hook *= exp(-dt / tau)
                    if MOUTH_HOOK_MOTOR_NODE in self.protocol.last_spiked_labels:
                        self._mouth_hook = 1.0
                    fiber_activations = {**fiber_activations, MOUTH_HOOK_CHANNEL: self._mouth_hook}
                if self.thoracic is not None:
                    fiber_activations = {
                        **fiber_activations,
                        **self.thoracic.step(
                            time_s,
                            circuit_frame.motor_current_by_source,
                            {
                                side: self.protocol.side_relaxation_drive.get(("A1", side), 0.0)
                                for side in SIDES
                            },
                            a27h_a1_spiked="premotor:A27h:A1" in self.protocol.last_spiked_labels,
                            extra_current_by_source=(
                                None if self.turn_hold is None
                                else {k: v for k, v in self._hold_currents.items() if k.startswith("derived_thoracic")}
                            ),
                        ),
                    }
                if self.turn_hold is not None:
                    for side in SIDES:
                        if f"cast:{side}" in getattr(self.circuit, "last_spiked", ()):
                            self.turn_hold.cast_spike(side, time_s, dt)
                    waves = [x.split(":")[-1] for x in self.protocol.last_spiked_labels if x.startswith("premotor:A27h:")]
                    if self.thoracic is not None:
                        waves += list(self.thoracic.last_premotor_segments)
                    for segment in waves:
                        self.turn_hold.wave_spike(segment, time_s, dt)
                    self.turn_hold.advance(time_s, dt)
                    self._hold_currents = self.turn_hold.motor_currents()
                    self._hold_origins = {k: v for k, v in self.turn_hold.motor_origins().items() if not k.startswith("derived_thoracic")}
                if self.posterior_history is not None:
                    fiber_activations = {**fiber_activations, **self.posterior_history.a7}
                self.body.set_fiber_activations(fiber_activations)
            self.body.step(
                dt,
                gravity=Vec3(0.0, 0.0, -9.81),
                ground_z=0.0,
                external_accelerations_m_s2=accelerations,
                velocity_retention=float(coupling["body_velocity_retention"]),
                ground_velocity_retention_by_node=last_retention,
                active_curvature_gain=self.active_curvature_gain,
                lateral_slip_tau_s=self.config["parameters"].get("lateral_slip_tau_s"),
                lateral_free_head_nodes=int(
                    self.config["parameters"].get("lateral_free_head_nodes", 0)
                ),
                resist_backward_slip=bool(
                    self.config["parameters"].get("resist_backward_slip", False)
                ),
                passive_planar_bending_stiffness_ratio=float(
                    coupling["passive_planar_bending_stiffness_ratio"]
                ),
                iterations=int(contact["body_iterations"]),
            )
            center = self._center(self.body)
            movement = center - previous_center
            current_forward = self._anatomical_forward_xy(self.body)
            current_lateral = Vec3(-current_forward.y, current_forward.x, 0.0)
            integrated_slip += abs(movement.dot(current_lateral)) * 1e6
            previous_center = center
            relative = center - initial_center
            maximum_lateral = max(
                maximum_lateral, abs(relative.dot(initial_lateral)) * 1e6
            )
            minimum_field = min(
                minimum_field,
                field_sample.left_intensity,
                field_sample.right_intensity,
            )
            maximum_field = max(
                maximum_field,
                field_sample.left_intensity,
                field_sample.right_intensity,
            )
            maximum_contrast = max(
                maximum_contrast, abs(field_sample.signed_contrast)
            )
            minimum_retention = min(minimum_retention, *last_retention.values())
            maximum_retention = max(maximum_retention, *last_retention.values())
            extension, chord_ratio, local_bends, planar_bends = self._shape_metrics()
            maximum_extension = max(maximum_extension, extension)
            minimum_chord_ratio = min(minimum_chord_ratio, chord_ratio)
            maximum_bend = max(maximum_bend, *local_bends.values())
            for joint, bend in local_bends.items():
                integrated_local_bend[joint] += bend * dt
                integrated_planar_bend[joint] += planar_bends[joint] * dt
            if stride is not None and (
                (step + 1) % stride == 0 or step + 1 == steps
            ):
                samples.append(
                    trajectory_sample((step + 1) * dt, field_sample, side_activation)
                )

        final_center = self._center(self.body)
        displacement = final_center - initial_center
        final_forward = self._anatomical_forward_xy(self.body)
        final_heading = degrees(atan2(final_forward.y, final_forward.x))
        heading_change = (
            final_heading - initial_heading + 180.0
        ) % 360.0 - 180.0
        return AxialSteeringResult(
            model_id=self.config["model_id"],
            duration_s=steps * dt,
            field=dict(field.as_mapping()),
            displacement_x_um=displacement.x * 1e6,
            displacement_y_um=displacement.y * 1e6,
            anatomical_forward_displacement_um=(
                displacement.dot(initial_forward) * 1e6
            ),
            heading_change_deg=heading_change,
            maximum_abs_lateral_um=maximum_lateral,
            maximum_abs_field_contrast=maximum_contrast,
            field_sample_range=(minimum_field, maximum_field),
            side_peak_activation=side_peaks,
            steering_spike_counts={
                **self.circuit.spike_counts,
                **steering_motor_counts,
            },
            steering_first_spike_s={
                **self.circuit.first_spike_s,
                **steering_motor_first,
            },
            axial_spike_counts=dict(self.protocol.spike_counts),
            contact_retention_range=(minimum_retention, maximum_retention),
            all_active_forces_sensory_traced=(
                all_traced
                and attachment_active_force_samples
                == attachment_traced_force_samples
            ),
            steering_active_force_samples=steering_active_force_samples,
            steering_traced_force_samples=steering_traced_force_samples,
            steering_causal_trace_examples=trace_examples,
            maximum_segment_extension_fraction=maximum_extension,
            minimum_head_tail_chord_ratio=minimum_chord_ratio,
            maximum_local_bend_deg=maximum_bend,
            integrated_local_bend_deg_s_by_joint=integrated_local_bend,
            integrated_planar_bend_deg_s_by_joint=integrated_planar_bend,
            integrated_lateral_slip_um=integrated_slip,
            attachment_active_force_samples=attachment_active_force_samples,
            attachment_traced_force_samples=attachment_traced_force_samples,
            maximum_attachment_net_force_model_units=(
                maximum_attachment_net_force
            ),
            maximum_abs_attachment_torque_model_units_m=(
                maximum_abs_attachment_torque
            ),
            attachment_torque_impulse_model_units_m_s=attachment_torque_impulse,
            attachment_force_trace_examples=attachment_trace_examples,
            active_curvature_constraint_executed=(self.active_curvature_gain > 0.0),
            trajectory_samples=tuple(samples),
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gradient-y", type=float)
    parser.add_argument("--duration", type=float)
    parser.add_argument("--trajectory-interval", type=float)
    args = parser.parse_args(argv)
    config = load_axial_steering_config()
    gradient = (
        float(config["parameters"]["default_lateral_gradient_per_m"])
        if args.gradient_y is None
        else args.gradient_y
    )
    field = PlanarLinearField(
        baseline=float(config["parameters"]["default_field_baseline"]),
        gradient_y_per_m=gradient,
    )
    result = AxialSteeringLarva(config).run(
        field,
        duration_s=args.duration,
        record_trajectory_interval_s=args.trajectory_interval,
    )
    summary = {
        "model_id": result.model_id,
        "duration_s": result.duration_s,
        "field": result.field,
        "displacement_x_um": result.displacement_x_um,
        "displacement_y_um": result.displacement_y_um,
        "anatomical_forward_displacement_um": (
            result.anatomical_forward_displacement_um
        ),
        "heading_change_deg": result.heading_change_deg,
        "all_active_forces_sensory_traced": (
            result.all_active_forces_sensory_traced
        ),
        "release_validated": result.release_validated,
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
