"""MuJoCo body v1 for the L1 larva: a 13-node chain driven by named muscle fibers.

Structure (see docs/L1_MUJOCO_BODY_V1.md):

- Nodes 0..12 run head (anterior, node 0) to tail. Each node is a rigid body
  carrying half of each adjacent segment's mass and a ventral contact pad.
- Node 0 is the root. Its joints translate in x, y, z and rotate about the
  vertical (yaw) and the transverse axis (pitch). There is no roll joint
  anywhere: the ventral side stays down, as in the XPBD body. Rolling escape
  is out of scope.
- Each later node k+1 hangs on node k through an axial slide (segment length),
  a yaw hinge and a pitch hinge (body bending at that node). The last node has
  only the slide.
- Segment mechanics: axial standard linear solid (SLS; Sun et al. 2022, scaled
  to L1) = joint stiffness k1 (long-term) in parallel with a Maxwell arm
  (k2 in series with c). Bending stiffness is derived from the axial
  stiffness of the body wall (two lateral wall strips at +-r).
- Muscles: every atlas fiber whose origin and insertion fall on different
  node bodies becomes a spatial tendon with a pulling actuator (force in N).
  Fibers whose both ends fall on one rigid node (transverse fibers) are kept
  but cannot shorten in a rigid-segment model; they are reported as inert.
- Ground: MuJoCo contacts hold the body on the agar, with a constant capillary
  adhesion per pad (water film). Traction is direction-dependent viscous drag
  per node along the node's own axes (backward and sideways high, forward low;
  denticle polarity), gated off when a node lifts. It is applied through
  velocity-proportional elements so the integrator treats it implicitly;
  MuJoCo's own anisotropic friction is fixed to the floor frame, and a
  Coulomb (stick-slip) form did not converge numerically.
- Overdamped regime: masses are scaled by mass_scale (gravity divided by it, so
  weight is unchanged). Crawl speed is the same at mass_scale 1e2 and 1e3 and
  at dt 1e-4 and 5e-5 s (docs/L1_MUJOCO_BODY_V1.md).

Units are SI throughout. No function here takes a motion, heading or gait
command: the only inputs are fiber activations in [0, 1].
"""
from __future__ import annotations

from dataclasses import dataclass
from math import atan2, cos, sin
from typing import Mapping, Sequence

import numpy as np

from .body import BodyModelSpec, l1_30h_spec_path, load_body_spec
from .hemisegment import derive_a1_left_attachment_geometry, load_a1_hemisegment_spec
from .muscles import load_muscle_atlas

SIDES = ("left", "right")

# Scale on the axial circuit's muscle activation rise time constants when it
# drives this body. The rise taus in l1_axial_locomotion_v1 were fitted on the
# XPBD body; with them, segments of this body shorten at about half the L1 rate.
# 0.5 is calibrated on Greaney 2026 L1 segment shortening rates (calibration
# animals; held-out rates 6/6 inside p10-p90), docs/L1_MUJOCO_BODY_V1.md step 7.
MUSCLE_RISE_TAU_SCALE = 0.5

# Internal MuJoCo units: mm, mg, s (force nN). SI masses of a few micrograms fall
# below MuJoCo's numerical floor, so the model is built in scaled units and every
# public method converts back to SI.
L = 1e3  # m -> mm
M = 1e6  # kg -> mg
F = M * L  # N -> nN
K_AX = F / L  # N/m -> nN/mm


MOUTH_HOOK_CHANNEL = "SEZ:mouth_hook_depressor"

@dataclass(frozen=True)
class MujocoBodyParameters:
    """Numbers the MJCF is built from. Provenance is kept in the v1 spec doc."""

    timestep_s: float = 1e-4
    gravity_m_s2: float = 9.81
    # Mass scaling for the overdamped regime: masses x S, gravity / S (weight
    # unchanged). Valid while inertial times (mass / damping) stay far below the
    # 35 ms muscle and ~1 s crawl timescales; checked by varying S.
    mass_scale: float = 1e3
    # axial SLS per segment (N/m, N/m, N s/m), L3 values scaled to L1
    k1_n_per_m: float | None = None
    k2_n_per_m: float | None = None
    c_n_s_per_m: float | None = None
    # Stiffness of a shortened segment relative to the SLS above (k1, k2 and c
    # all scaled, so the relaxation time is unchanged). Sun et al. measured the
    # SLS only in extension (~0.04 mm per segment); compression could not be
    # measured because larvae buckle, and they name extension/compression
    # asymmetry as a likely error. In a hydrostatic skeleton a shortening
    # segment can push fluid into its neighbours. 1.0 = symmetric (Sun's
    # assumption); the v1 value is calibrated on L1 contraction amplitude.
    compression_stiffness_scale: float = 0.3
    # If False, the Maxwell arm does not relax while a segment is shorter than
    # rest. Sun et al. measured relaxation (tau = c/k2 ~ 45 s) only in
    # extension; with relaxation in compression, cyclic crawling contractions
    # make the body creep shorter (~20% over 75 s; step 43 diagnostic).
    compression_relaxation: bool = False  # step 45 adopted (B1-B3 PASS)
    # extra axial damping on the slide joint (N s/m), numerical floor
    axial_damping_n_s_per_m: float = 0.01
    # bending: torque stiffness = bend_stiffness_scale * k1 * r^2 (N m/rad).
    # Not measured. None = derived from the compression scale s (a bend
    # stretches one wall, k1/2, and compresses the other, s k1/2: M/theta =
    # 2 s / (1 + s) k1 r^2 = 0.46 k1 r^2); that caps a full one-sided A1-A3
    # contraction at 26 deg, below L1/L2 head sweeps. 0.1 is the largest scale
    # whose one-sided A1-A3 capacity reaches the upper L2 first-sweep size
    # (57 deg; docs/L1_MUJOCO_BODY_V1.md step 11): a lower-bound calibration.
    bend_stiffness_scale: float | None = 0.1
    # dorsoventral (pitch) bending; None = bend_stiffness_scale. Step 11
    # calibrated lateral (yaw) bending only.
    pitch_stiffness_scale: float | None = None
    # Hydrostatic skeleton (step 18): the body is a fluid-filled tube whose
    # cuticle resists radial expansion, so shortening one segment raises the
    # internal pressure and pushes every segment to extend (the head and gut
    # move forward when the tail contracts: the "visceral piston" phase,
    # Heckscher et al. 2012). Pressure = scale * k1 * (volume deficit /
    # mean cross-section), acting on each segment in proportion to its
    # cross-section. 0 = independent segments (v1).
    hydrostatic_scale: float = 0.0
    # Mouth-hook anchor (Heckscher et al. 2012, L1: "contraction of external
    # head muscles move the mouth hooks to a more anterior location where they
    # act as a point of anchorage"). Activation of the mouth-hook depressor
    # channel MOUTH_HOOK_CHANNEL (0..1, set like a fiber activation) adds
    # (scale - 1) x the backward drag to the head node, ungated by contact
    # (the hooks engage the substrate). 1 = off.
    mouth_hook_anchor_scale: float = 1.0
    # Hooks engaged in the substrate also resist sideways slip of the head
    # node (step 26): extra lateral drag activation x this x drag_lateral on
    # node 0, which otherwise has no lateral friction (free_lateral_head_nodes).
    # 0 = off.
    mouth_hook_lateral_anchor_scale: float = 0.0
    # Lateral traction of a swinging (contracting) segment, as a fraction of
    # its stance lateral friction; None = swing_traction_fraction (both axes
    # gated alike, v1.3). Step 26b.
    swing_lateral_traction_fraction: float | None = None
    # Capillary adhesion (N per node): an L1 crawls in the water film on
    # agar; surface tension along the wetted ventral perimeter pulls each
    # segment onto the substrate (gamma 0.072 N/m x 2 x ~100 um ~ 1.4e-5 N,
    # several hundred times the segment's weight). Acts downward on a node
    # while its height is within ``adhesion_capture_m`` of its rest height
    # (the film bridge breaks beyond that). 0 = off (v1: gravity only).
    adhesion_n_per_node: float = 0.0
    # Stick-slip ground (step 23; Sun et al. 2022 stick friction, Pehlevan et
    # al. 2016 lift-gated friction): the ground force on a node is the drag
    # law above capped at this force (N), i.e. b_eff = min(b, F / |v|): stiff
    # "stick" at low speed, rate-independent slip above. Implicit-friendly
    # (re-linearised each step). 0 = off (pure viscous law).
    ground_stick_force_n: float = 0.0
    # Lateral stick force = ground_stick_force_n x this (step 25; 1 = the
    # symmetric step-23 law). The fore-aft symmetry needed to crawl both ways
    # (Loveless et al. 2019) says nothing about lateral vs axial friction.
    ground_lateral_stick_scale: float = 1.0
    adhesion_capture_m: float = 20e-6
    # bending damping time constant (s): damping = stiffness * tau
    bend_damping_tau_s: float = 0.2
    # max shortening of a segment (fraction of rest length) for joint range
    slide_range_fraction: float = 0.6
    # maximum force of the whole segment's muscles (N), split over fibers
    segment_max_force_n: float | None = None
    # ventral contact pad: ellipsoid radii as fractions of half-width/height
    pad_length_fraction: float = 0.5
    pad_height_fraction: float = 1.0
    ventral_flat_fraction: float = 1.0
    # Thoracic segments given the A1 muscle pattern by homology (e.g.
    # ("T2", "T3")). Empty = the atlas scope (A1-A6) only. Derived, not observed.
    thoracic_homolog_segments: tuple[str, ...] = ()
    # ground friction
    base_friction: float = 0.01
    # Ground law: direction-dependent viscous drag per node (N s/m), gated by
    # contact. Backward > forward follows denticle polarity (most rows point
    # posteriorly); no measurement exists. The ratio 3.5 is calibrated on L1
    # stride with segments shortening at L1 rates and the step-11 bending
    # stiffness (docs/L1_MUJOCO_BODY_V1.md, steps 7 and 11b; step 3b gave 2.2
    # under an unrealistically fast square drive); Sun et al. assumed 10.
    drag_forward_n_s_per_m: float = 0.05 / 3.5
    drag_backward_n_s_per_m: float = 0.05
    drag_lateral_n_s_per_m: float = 0.05
    # normal force at which the contact gate is fully open (N)
    contact_gate_force_n: float = 1e-6
    # low-pass time constant of the normal-force estimate used by the
    # denticle term (s); contact normal forces are noisy at solver scale
    normal_force_tau_s: float = 2e-3
    free_lateral_head_nodes: int = 2
    # Protopodium swing (Booth et al. 2023 eLife 12:RP87746): while a segment
    # shortens, its posterior denticle row moves to the anterior row, the
    # protopodium folds into a pocket and leaves the substrate (swing); it is
    # planted again when the segment re-extends (stance). Modelled as ground
    # physics: the traction of node i (anterior margin of segment i, where the
    # denticle belt sits) is scaled down with the segment's own compression,
    # from 1 at swing_strain_start to swing_traction_fraction at
    # swing_strain_full (fractions of rest length). A mechanical state, not a
    # command. swing_traction_fraction = 1 switches it off.
    swing_traction_fraction: float = 1.0
    swing_strain_start: float = 0.1
    swing_strain_full: float = 0.3
    # contact softness (MuJoCo solref time constant, s); used only when
    # contact_stiffness_n_per_m is None
    contact_timeconst_s: float = 2e-4
    # absolute (mass-independent) contact stiffness and damping, N/m and N s/m
    contact_stiffness_n_per_m: float | None = None
    contact_damping_n_s_per_m: float = 0.0
    # capillary adhesion of the agar water film, per contact pad (N). Constant
    # physical property of the body-substrate interface, not a command.
    adhesion_per_pad_n: float = 1e-5
    # muscle activation -> force time constant (s); Sun et al. 2022 tau_E 35 ms
    muscle_tau_s: float = 0.035


@dataclass(frozen=True)
class FiberSpec:
    fiber_id: str
    segment_index: int
    side: str
    muscle_number: str
    spatial_group: str
    origin_node: int
    origin_local_m: tuple[float, float, float]
    insertion_node: int
    insertion_local_m: tuple[float, float, float]
    max_force_n: float
    inert: bool
    reason: str = ""


def _fiber_specs(spec: BodyModelSpec, params: MujocoBodyParameters) -> list[FiberSpec]:
    atlas = load_muscle_atlas()
    geometry = spec.segment_geometry()
    index_by_id = {segment.id: i for i, segment in enumerate(geometry)}
    reference = {
        item.muscle_number: item
        for item in derive_a1_left_attachment_geometry(load_a1_hemisegment_spec(), atlas)
    }
    fibers = atlas.all_supported_fibers
    if params.thoracic_homolog_segments:
        # derived: the A1 pattern copied into thoracic segments (Bate & Rushton
        # 1993: T2-T3 patterns are variations on the abdominal one; T1 differs
        # more). Not observed geometry; off by default.
        from .muscles import MuscleFiberIdentity  # noqa: PLC0415

        a1 = atlas.fibers_for_segment("A1")
        fibers = fibers + tuple(
            MuscleFiberIdentity(segment, item.side, item.muscle, "derived_thoracic_homology")
            for segment in params.thoracic_homolog_segments
            for item in a1
        )
    per_segment = {}
    for fiber in fibers:
        per_segment[fiber.segment_id] = per_segment.get(fiber.segment_id, 0) + 1
    out: list[FiberSpec] = []
    for fiber in fibers:
        fid = f"{fiber.segment_id}:{fiber.side}:M{fiber.muscle.number}:{fiber.muscle.synonym}"
        k = index_by_id[fiber.segment_id]
        seg = geometry[k]
        fmax = 0.0 if params.segment_max_force_n is None else params.segment_max_force_n / per_segment[fiber.segment_id]
        ref = reference.get(fiber.muscle.number)
        if ref is None:
            out.append(FiberSpec(fid, k, fiber.side, fiber.muscle.number, fiber.muscle.spatial_group,
                                 k, (0.0, 0.0, 0.0), k, (0.0, 0.0, 0.0), fmax, True,
                                 "no attachment coordinates in the A1 reference"))
            continue
        sign = 1.0 if fiber.side == "left" else -1.0

        def place(coord):
            radial = 1.0 - coord.depth_fraction
            theta = sign * coord.theta_rad
            lateral = 0.5 * seg.width_m * radial * sin(theta) * L
            dorsal = 0.5 * seg.height_m * radial * cos(theta) * L
            if coord.s < 0.5:
                return k, (coord.s * seg.rest_length_m * L, lateral, dorsal)
            return k + 1, (-(1.0 - coord.s) * seg.rest_length_m * L, lateral, dorsal)

        on, ol = place(ref.origin)
        inn, il = place(ref.insertion)
        inert = on == inn
        out.append(FiberSpec(fid, k, fiber.side, fiber.muscle.number, fiber.muscle.spatial_group,
                             on, ol, inn, il, fmax, inert,
                             "both ends on one rigid node (rigid-segment limit)" if inert else ""))
    return out


def node_masses_kg(spec: BodyModelSpec) -> list[float]:
    geometry = spec.segment_geometry()
    masses = [0.0] * (len(geometry) + 1)
    for i, seg in enumerate(geometry):
        masses[i] += seg.mass_kg / 2
        masses[i + 1] += seg.mass_kg / 2
    return masses


def node_half_sizes_m(spec: BodyModelSpec) -> list[tuple[float, float, float]]:
    """(half length, half width, half height) of the body around each node."""
    geometry = spec.segment_geometry()
    n = len(geometry) + 1
    out = []
    for i in range(n):
        adjacent = [geometry[j] for j in (i - 1, i) if 0 <= j < len(geometry)]
        half_len = sum(s.rest_length_m for s in adjacent) / len(adjacent) / 2
        out.append((half_len,
                    sum(s.width_m for s in adjacent) / len(adjacent) / 2,
                    sum(s.height_m for s in adjacent) / len(adjacent) / 2))
    return out


def build_mjcf(spec: BodyModelSpec, params: MujocoBodyParameters, fibers: Sequence[FiberSpec]) -> str:
    geometry = spec.segment_geometry()
    mech = spec.scaled_mechanics()
    k1 = mech.segment_k1_n_per_m if params.k1_n_per_m is None else params.k1_n_per_m
    masses = [x * M * params.mass_scale for x in node_masses_kg(spec)]
    sizes = [tuple(v * L for v in t) for t in node_half_sizes_m(spec)]
    n = len(masses)
    if params.contact_stiffness_n_per_m is None:
        solref = f"{params.contact_timeconst_s:.6g} 1"
    else:
        solref = f"{-params.contact_stiffness_n_per_m * K_AX:.6g} {-params.contact_damping_n_s_per_m * K_AX:.6g}"

    def node_body(i: int) -> str:
        hl, hw, hh = sizes[i]
        rx = max(hl * params.pad_length_fraction * 2, 1e-6)
        ry, rz = hw, hh * params.pad_height_fraction
        m = masses[i]
        inertia = (m * (ry**2 + rz**2) / 5, m * (rx**2 + rz**2) / 5, m * (rx**2 + ry**2) / 5)
        parts = [f'<inertial pos="0 0 0" mass="{m:.6g}" diaginertia="{inertia[0]:.6g} {inertia[1]:.6g} {inertia[2]:.6g}"/>']
        parts.append(
            f'<geom name="pad{i}" type="ellipsoid" size="{rx:.6g} {ry:.6g} {rz:.6g}" '
            f'contype="1" conaffinity="2" condim="3" friction="{params.base_friction} 0.005 0.0001" '
            f'solref="{solref}" mass="0" rgba="0.95 0.85 0.7 1"/>'
        )
        parts.append(f'<site name="node{i}" pos="0 0 0" size="{hw*0.2:.6g}"/>')
        parts.append(f'<site name="ground{i}" pos="0 0 {-hh:.6g}" size="{hw*0.1:.6g}"/>')
        for f in fibers:
            if f.inert:
                continue
            if f.origin_node == i:
                parts.append(f'<site name="o_{_safe(f.fiber_id)}" pos="{_v(f.origin_local_m)}" size="1e-6"/>')
            if f.insertion_node == i:
                parts.append(f'<site name="i_{_safe(f.fiber_id)}" pos="{_v(f.insertion_local_m)}" size="1e-6"/>')
        return "\n".join(parts)

    body_xml = _nest(spec, params, node_body, sizes, k1)

    tendons, actuators = [], []
    for f in fibers:
        if f.inert:
            continue
        name = _safe(f.fiber_id)
        tendons.append(f'<spatial name="t_{name}" width="1e-6"><site site="o_{name}"/><site site="i_{name}"/></spatial>')
        actuators.append(
            f'<general name="a_{name}" tendon="t_{name}" ctrllimited="true" ctrlrange="0 1" '
            f'dyntype="filterexact" dynprm="{params.muscle_tau_s:.6g}" '
            f'gainprm="{-f.max_force_n * F:.6g}" biasprm="0 0 0"/>'
        )
    # Denticle traction (ground physics, not a command): per node an axial and a
    # lateral velocity-proportional resistance along the node's own axes. The
    # coefficient is updated each step from direction and normal force (lagged
    # regularised Coulomb), so the integrator can treat it implicitly.
    for i in range(len(node_half_sizes_m(spec))):
        for axis, gear in (("ax", "1 0 0 0 0 0"), ("lat", "0 1 0 0 0 0")):
            actuators.append(
                f'<general name="ground_{axis}{i}" site="ground{i}" gear="{gear}" '
                f'ctrllimited="true" ctrlrange="0 1" gainprm="0" biastype="affine" biasprm="0 0 0"/>'
            )
    if params.adhesion_per_pad_n > 0.0:
        for i in range(len(node_half_sizes_m(spec))):
            actuators.append(
                f'<adhesion name="adh{i}" body="n{i}" ctrlrange="0 1" '
                f'gain="{params.adhesion_per_pad_n * F:.6g}"/>'
            )
    return f"""<mujoco model="l1_larva_v1">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="{params.timestep_s:.6g}" gravity="0 0 {-params.gravity_m_s2 * L / params.mass_scale:.6g}" integrator="implicitfast"/>
  <worldbody>
    <light pos="0 0 0.01" dir="0 0 -1"/>
    <geom name="floor" type="plane" size="50 50 1" contype="2" conaffinity="1" condim="3"
          friction="{params.base_friction} 0.005 0.0001" solref="{solref}" rgba="0.3 0.35 0.3 1"/>
    {body_xml}
  </worldbody>
  <tendon>
    {chr(10).join(tendons)}
  </tendon>
  <actuator>
    {chr(10).join(actuators)}
  </actuator>
</mujoco>"""


def _nest(spec, params, node_body, sizes, k1) -> str:
    geometry = spec.segment_geometry()
    n = len(geometry) + 1
    k1 = k1 * K_AX
    sc = params.compression_stiffness_scale
    bend_scale = params.bend_stiffness_scale if params.bend_stiffness_scale is not None else 2.0 * sc / (1.0 + sc)
    xml = ""
    for i in reversed(range(n)):
        inner = node_body(i) + (("\n" + xml) if xml else "")
        if i == 0:
            joints = (
                '<joint name="root_x" type="slide" axis="1 0 0"/>'
                '<joint name="root_y" type="slide" axis="0 1 0"/>'
                '<joint name="root_z" type="slide" axis="0 0 1"/>'
                '<joint name="root_yaw" type="hinge" axis="0 0 1"/>'
                '<joint name="root_pitch" type="hinge" axis="0 1 0"/>'
            )
            xml = f'<body name="n0" pos="0 0 {sizes[0][2]:.6g}">{joints}\n{inner}</body>'
            continue
        seg = geometry[i - 1]
        kb = bend_scale * k1 * (0.5 * seg.width_m * L) ** 2
        pitch_scale = bend_scale if params.pitch_stiffness_scale is None else params.pitch_stiffness_scale
        kp = pitch_scale * k1 * (0.5 * seg.height_m * L) ** 2
        rng = params.slide_range_fraction * seg.rest_length_m * L
        dz = sizes[i][2] - sizes[i - 1][2]
        joints = (
            f'<joint name="ax{i}" type="slide" axis="1 0 0" stiffness="{k1:.6g}" '
            f'damping="{params.axial_damping_n_s_per_m * K_AX:.6g}" range="{-rng:.6g} {rng:.6g}"/>'
        )
        if i < n - 1:
            joints += (
                f'<joint name="yaw{i}" type="hinge" axis="0 0 1" stiffness="{kb:.6g}" '
                f'damping="{kb * params.bend_damping_tau_s:.6g}"/>'
                f'<joint name="pitch{i}" type="hinge" axis="0 1 0" stiffness="{kp:.6g}" '
                f'damping="{kp * params.bend_damping_tau_s:.6g}"/>'
            )
        xml = f'<body name="n{i}" pos="{seg.rest_length_m * L:.6g} 0 {dz:.6g}">{joints}\n{inner}</body>'
    return xml


def _safe(fiber_id: str) -> str:
    return fiber_id.replace(":", "_")


def _v(t) -> str:
    return " ".join(f"{x:.6g}" for x in t)


class MujocoLarvaBody:
    """Physics only: fiber activations in, node positions out."""

    def __init__(self, spec: BodyModelSpec | None = None, params: MujocoBodyParameters | None = None,
                 *, initial_yaw_rad: float = 0.0, origin_xy_m: tuple[float, float] = (0.0, 0.0)) -> None:
        import mujoco  # noqa: PLC0415

        self._mj = mujoco
        self.spec = spec or load_body_spec(l1_30h_spec_path())
        self.params = params or MujocoBodyParameters()
        mech = self.spec.scaled_mechanics()
        p = self.params
        if p.k2_n_per_m is None or p.c_n_s_per_m is None or p.segment_max_force_n is None:
            self.params = p = MujocoBodyParameters(**{
                **p.__dict__,
                "k2_n_per_m": mech.segment_k2_n_per_m if p.k2_n_per_m is None else p.k2_n_per_m,
                "c_n_s_per_m": mech.segment_c_n_s_per_m if p.c_n_s_per_m is None else p.c_n_s_per_m,
                "segment_max_force_n": mech.maximum_muscle_force_n if p.segment_max_force_n is None else p.segment_max_force_n,
            })
        self.geometry = self.spec.segment_geometry()
        self.fibers = _fiber_specs(self.spec, p)
        self.xml = build_mjcf(self.spec, p, self.fibers)
        self.model = mujoco.MjModel.from_xml_string(self.xml)
        self.data = mujoco.MjData(self.model)
        m, d = self.model, self.data
        self.n_nodes = len(self.geometry) + 1
        self._body_ids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"n{i}") for i in range(self.n_nodes)]
        self._pad_ids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"pad{i}") for i in range(self.n_nodes)]
        self._floor_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "floor")
        self._ax_dof = [None] + [m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"ax{i}")] for i in range(1, self.n_nodes)]
        self._ax_qpos = [None] + [m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"ax{i}")] for i in range(1, self.n_nodes)]
        self._act_index = {}
        for f in self.fibers:
            if not f.inert:
                self._act_index[f.fiber_id] = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, f"a_{_safe(f.fiber_id)}")
        self.inert_fibers = tuple(f.fiber_id for f in self.fibers if f.inert)
        self._ground_ax = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, f"ground_ax{i}") for i in range(self.n_nodes)]
        self._ground_lat = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, f"ground_lat{i}") for i in range(self.n_nodes)]
        self._k1 = float(mech.segment_k1_n_per_m if p.k1_n_per_m is None else p.k1_n_per_m) * K_AX
        # rest length (model units) of segment k = slide joint ax{k+1}
        self._rest_len = [seg.rest_length_m * L for seg in self.geometry]
        area = np.array([seg.width_m * seg.height_m for seg in self.geometry])
        self._area_w = area / area.mean()  # cross-section relative to the mean
        # Maxwell arm state (force in N) per segment slide
        self._maxwell = np.zeros(self.n_nodes)
        self._normal = np.zeros(self.n_nodes)
        qx, qy = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "root_x"), mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "root_y")
        qyaw = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "root_yaw")
        d.qpos[m.jnt_qposadr[qx]] = origin_xy_m[0] * L
        d.qpos[m.jnt_qposadr[qy]] = origin_xy_m[1] * L
        d.qpos[m.jnt_qposadr[qyaw]] = initial_yaw_rad
        self._root_pitch_q = m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "root_pitch")]
        for i in range(self.n_nodes):
            a = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, f"adh{i}")
            if a >= 0:
                d.ctrl[a] = 1.0
        mujoco.mj_forward(m, d)
        self._rest_z = np.array([d.xpos[b][2] for b in self._body_ids])
        self.time_s = 0.0
        self.mouth_hook_activation = 0.0

    # --- inputs -------------------------------------------------------------
    def set_fiber_activations(self, activations: Mapping[str, float]) -> None:
        ctrl = self.data.ctrl
        for fid, value in activations.items():
            if fid == MOUTH_HOOK_CHANNEL:
                v = float(value)
                if not 0.0 <= v <= 1.0:
                    raise ValueError("mouth-hook activation must be in [0, 1]")
                self.mouth_hook_activation = v
                continue
            idx = self._act_index.get(fid)
            if idx is None:
                continue
            v = float(value)
            if not 0.0 <= v <= 1.0:
                raise ValueError("fiber activation must be in [0, 1]")
            ctrl[idx] = v

    # --- physics ------------------------------------------------------------
    def _passive(self) -> None:
        """SLS Maxwell arm (qfrc_passive) and the ground drag coefficients."""
        mj, m, d, p = self._mj, self.model, self.data, self.params
        dt = m.opt.timestep
        k2, c = float(p.k2_n_per_m) * K_AX, float(p.c_n_s_per_m) * K_AX
        decay = np.exp(-dt * k2 / c) if c > 0 else 0.0
        soft = 1.0 - p.compression_stiffness_scale
        if p.adhesion_n_per_node > 0.0:
            f_adh = np.array([0.0, 0.0, -p.adhesion_n_per_node * F])
            capture = p.adhesion_capture_m * L
            zero = np.zeros(3)
            for i, b in enumerate(self._body_ids):
                if d.xpos[b][2] - self._rest_z[i] < capture:
                    mj.mj_applyFT(m, d, f_adh, zero, d.xpos[b], b, d.qfrc_passive)
        if p.hydrostatic_scale > 0.0:
            q_all = np.array([d.qpos[self._ax_qpos[i]] for i in range(1, self.n_nodes)])
            deficit = -float(self._area_w @ q_all)  # > 0 when the body is shorter than rest
            pressure = p.hydrostatic_scale * self._k1 * deficit
            for i in range(1, self.n_nodes):
                d.qfrc_passive[self._ax_dof[i]] += pressure * self._area_w[i - 1]
        for i in range(1, self.n_nodes):
            dof = self._ax_dof[i]
            v = d.qvel[dof]
            q = d.qpos[self._ax_qpos[i]]  # < 0: segment shorter than rest
            k2_eff = k2 if q >= 0.0 else k2 * p.compression_stiffness_scale
            # dF/dt = k2 * v - (k2 / c) * F   (exact decay for the relaxation part)
            relax = decay if (q >= 0.0 or p.compression_relaxation) else 1.0
            self._maxwell[i] = self._maxwell[i] * relax + k2_eff * v * dt
            d.qfrc_passive[dof] -= self._maxwell[i]
            if q < 0.0 and soft != 0.0:
                # the joint spring applies -k1 q; in compression it should be
                # -scale * k1 q
                d.qfrc_passive[dof] += soft * self._k1 * q
        self._update_ground()

    def _update_ground(self) -> None:
        """Set each ground element's damping from direction and normal force."""
        p, d = self.params, self.data
        gate_ref = p.contact_gate_force_n * F
        for i in range(self.n_nodes):
            v_ax = d.actuator_velocity[self._ground_ax[i]]  # + = toward the tail = backward
            gate = min(1.0, self._normal[i] / gate_ref) if gate_ref > 0 else 1.0
            gate_lat = gate
            if p.swing_traction_fraction < 1.0:
                k = min(i, self.n_nodes - 2)  # segment whose anterior margin is node i
                compression = -d.qpos[self._ax_qpos[k + 1]] / self._rest_len[k]
                span = max(1e-9, p.swing_strain_full - p.swing_strain_start)
                swing = min(1.0, max(0.0, (compression - p.swing_strain_start) / span))
                gate *= 1.0 - (1.0 - p.swing_traction_fraction) * swing
                f_lat_swing = p.swing_traction_fraction if p.swing_lateral_traction_fraction is None else p.swing_lateral_traction_fraction
                gate_lat *= 1.0 - (1.0 - f_lat_swing) * swing
            else:
                gate_lat = gate
            b_ax = gate * (p.drag_backward_n_s_per_m if v_ax > 0.0 else p.drag_forward_n_s_per_m) * K_AX
            if p.ground_stick_force_n > 0.0:
                b_ax = min(b_ax, gate * p.ground_stick_force_n * F / max(abs(v_ax), 1e-12))
            if i == 0 and v_ax > 0.0 and p.mouth_hook_anchor_scale != 1.0:
                b_ax += self.mouth_hook_activation * (p.mouth_hook_anchor_scale - 1.0) * p.drag_backward_n_s_per_m * K_AX
            lat = p.drag_lateral_n_s_per_m if i >= p.free_lateral_head_nodes else 0.0
            self.model.actuator_biasprm[self._ground_ax[i], 2] = -b_ax
            b_lat = gate_lat * lat * K_AX
            if p.ground_stick_force_n > 0.0:
                v_lat = d.actuator_velocity[self._ground_lat[i]]
                f_lat = p.ground_stick_force_n * p.ground_lateral_stick_scale
                b_lat = min(b_lat, gate_lat * f_lat * F / max(abs(v_lat), 1e-12))
            if i == 0 and p.mouth_hook_lateral_anchor_scale > 0.0:
                b_lat += self.mouth_hook_activation * p.mouth_hook_lateral_anchor_scale * p.drag_lateral_n_s_per_m * K_AX
            self.model.actuator_biasprm[self._ground_lat[i], 2] = -b_lat

    def _update_normals(self) -> None:
        mj, m, d = self._mj, self.model, self.data
        raw = np.zeros(self.n_nodes)
        f6 = np.zeros(6)
        pad_to_node = {g: i for i, g in enumerate(self._pad_ids)}
        for j in range(d.ncon):
            con = d.contact[j]
            g = con.geom1 if con.geom2 == self._floor_id else con.geom2
            if g in pad_to_node:
                mj.mj_contactForce(m, d, j, f6)
                raw[pad_to_node[g]] += abs(f6[0])
        tau = self.params.normal_force_tau_s
        a = 1.0 if tau <= 0 else 1.0 - np.exp(-m.opt.timestep / tau)
        self._normal += a * (raw - self._normal)

    def normal_forces_n(self) -> np.ndarray:
        return self._normal / F

    def step(self, dt_s: float) -> None:
        """Advance by dt_s (a multiple of the MuJoCo timestep)."""
        mj, m, d = self._mj, self.model, self.data
        n = max(1, round(dt_s / m.opt.timestep))
        if abs(n * m.opt.timestep - dt_s) > 1e-12:
            raise ValueError("dt_s must be a multiple of the MuJoCo timestep")
        for _ in range(n):
            mj.mj_step1(m, d)
            self._passive()
            mj.mj_step2(m, d)
            self._update_normals()
        self.time_s += dt_s

    # --- outputs ------------------------------------------------------------
    def node_positions_m(self) -> np.ndarray:
        return np.array([self.data.xpos[b] for b in self._body_ids]) / L

    @staticmethod
    def _tangent_xy(pos: np.ndarray, i: int) -> np.ndarray:
        a = pos[max(0, i - 1)]
        b = pos[min(len(pos) - 1, i + 1)]
        t = np.array([b[0] - a[0], b[1] - a[1], 0.0])
        nrm = np.hypot(t[0], t[1])
        return np.array([1.0, 0.0, 0.0]) if nrm == 0 else t / nrm

    def node_tangent_xy(self, i: int) -> np.ndarray:
        return self._tangent_xy(self.node_positions_m(), i)

    def roll_angles_rad(self) -> np.ndarray:
        """Angle of each node's local y axis out of the horizontal plane."""
        out = []
        for b in self._body_ids:
            r = self.data.xmat[b].reshape(3, 3)
            out.append(atan2(r[2, 1], np.hypot(r[0, 1], r[1, 1])))
        return np.array(out)

    def bilateral_surface_position_m(self, node_index: int, side: str) -> np.ndarray:
        if side not in SIDES:
            raise ValueError("side must be left or right")
        b = self._body_ids[node_index]
        r = self.data.xmat[b].reshape(3, 3)
        half_w = node_half_sizes_m(self.spec)[node_index][1]
        sign = -1.0 if side == "left" else 1.0
        return (self.data.xpos[b] + r[:, 1] * (sign * half_w * L)) / L

    def segment_lengths_m(self) -> np.ndarray:
        pos = self.node_positions_m()
        return np.linalg.norm(np.diff(pos, axis=0), axis=1)


class _NodeView:
    __slots__ = ("position",)

    def __init__(self, position) -> None:
        self.position = position


class MujocoSteeringBody:
    """The MuJoCo body seen through the interface steering.py reads.

    Motion comes only from fiber activations (``set_fiber_activations``).
    ``step`` accepts the XPBD body's keyword arguments and ignores all of them:
    external node accelerations, ground velocity retention set from muscle
    activation, active curvature and lateral slip settling are shortcuts of the
    XPBD body that this body replaces with tendons and fixed ground physics.
    ``set_bilateral_activations`` is a no-op for the same reason.
    """

    def __init__(self, body: MujocoLarvaBody) -> None:
        from .body3d import Vec3

        self._vec3 = Vec3
        self.mujoco = body
        self.geometry = body.geometry
        self.fiber_activation_calls = 0
        self._half_heights = [h[2] for h in node_half_sizes_m(body.spec)]
        self._particles: list[_NodeView] | None = None

    @property
    def particles(self) -> list[_NodeView]:
        if self._particles is None:
            v = self._vec3
            self._particles = [_NodeView(v(*map(float, p))) for p in self.mujoco.node_positions_m()]
        return self._particles

    def node_clearance_m(self, node_index: int) -> float:
        """Node centre to ventral pad surface (pad centred on the node)."""
        return float(self._half_heights[node_index])

    def segment_length_m(self, index: int) -> float:
        return float(self.mujoco.segment_lengths_m()[index])

    def node_tangent_xy(self, node_index: int):
        return self._vec3(*map(float, self.mujoco.node_tangent_xy(node_index)))

    def bilateral_surface_position_m(self, node_index: int, side: str):
        return self._vec3(*map(float, self.mujoco.bilateral_surface_position_m(node_index, side)))

    def set_bilateral_activations(self, activations) -> None:  # noqa: ARG002
        return None

    def set_fiber_activations(self, activations: Mapping[str, float]) -> None:
        self.fiber_activation_calls += 1
        self.mujoco.set_fiber_activations(activations)

    def step(self, dt: float, **_xpbd_only_options) -> None:
        self._particles = None
        self.mujoco.step(dt)
