# L1 body v1 in MuJoCo (step 1: skeleton, muscles, ground, numerics)

Follows `L1_DERIVATIVE_ORN_CHEMOTAXIS_V0.md` ("Next" item 3). The XPBD body (`body3d.py`, `fiber_body.py`) stays as the reference body; nothing in the neural loop uses the MuJoCo body yet.

Why a new body: the XPBD body spec is 28 of 36 items hypothesis, its length (0.90 mm) does not match the L1 used for behaviour (1.29 mm), and it bends and anchors through shortcuts: a curvature target set from the left/right activation difference, and ground retention set from muscle activation. In MuJoCo the same fibers act as real tendons in newtons and the ground acts through contact.

Code: `src/oraclarva/mujoco_body.py` (`MujocoLarvaBody`, `MujocoBodyParameters`), tests `tests/test_mujoco_body.py`. Optional dependency `mujoco` (extra `body`).

## Structure

| Part | v1 choice | Basis |
|---|---|---|
| Nodes | 13 nodes (PSC, T1-T3, A1-A8 boundaries), each a rigid body with half of each adjacent segment's mass | XPBD spec geometry (to be rescaled to 30 h L1, below) |
| Joints | root: x, y, z slides + yaw + pitch; each later node: axial slide + yaw + pitch hinges | **No roll joint anywhere**: crawling is ventral side down in every source (Kohsaka 2023 review); rolling escape (Basin activation, Ol1mpiad 2017) is out of scope. A cylinder chain with a roll freedom rolls over, which ended an earlier MuJoCo attempt |
| Axial mechanics | standard linear solid per segment: k1 in parallel with (k2 in series with c) | Sun et al. 2022 BMC Biol 20:130: k1 40.7, k2 58.3 mN/mm, c 2640 mN·s/mm per L3 segment (whole-body values × 11), scaled to L1 by length |
| Bending | stiffness k1·r² (two lateral wall strips at ±r), damping time 0.2 s | derived (hypothesis) |
| Muscles | all 358 atlas fibers (A1-A6, both sides); a fiber whose ends lie on two node bodies is a spatial tendon with a pulling actuator; activation → force with τ 35 ms | atlas + A1 attachment geometry; τ_E 35 ms from Sun 2022; force per fiber = scaled segment force (Sun 6.7 mN, L3) / fibers in segment |
| Ground contact | ellipsoid pads, capillary adhesion 10 µN per pad (water film) | Booth et al. eLife (L2/L3): contact through protopodia, total ground reaction force 1-7 µN, surface-tension adhesion; adhesion value is a hypothesis |
| Traction | direction-dependent viscous drag per node along its own axis: backward 0.05, forward 0.005, sideways 0.05 N·s/m, gated off when the node lifts; head nodes free sideways | backward : forward = 10 follows Sun 2022's assumption and L1 denticle polarity (rows 1 and 4 point forward, rows 2, 3, 5, 6 backward: Dilks & DiNardo 2010, via Saavedra et al. 2016). **No friction coefficient or anisotropy has been measured in any instar.** Magnitudes are hypotheses |

Inputs are fiber activations in [0, 1] only. There is no motion, heading or gait input. Ground drag and adhesion are fixed physical laws of the body–agar interface; they are implemented through MuJoCo actuator slots so the integrator treats them implicitly, and they take no neural input.

## Numerics

Node masses are micrograms while muscle forces are about 0.3 mN, so the body is overdamped: inertia plays no role at the 35 ms muscle and ~1 s crawl timescales. Two consequences:

1. **Units.** Micrograms fall below MuJoCo's numerical floor, so the model runs in mm, mg, s (force in nN); every public method converts to SI.
2. **Mass scaling.** Masses × S with gravity ÷ S (weight unchanged). A small parallel axial damping (0.01 N·s/m, τ ≈ 0.4 ms) removes kHz ringing of the SLS springs.

Convergence on a body-only test (posterior-to-anterior contraction wave over A6→A1, 1 Hz, 35% duty; a test signal, not part of the model), steady speed over 2-8 s:

| Ground law | S | dt 0.1 ms | dt 0.05 ms | dt 0.025 ms |
|---|---|---|---|---|
| Coulomb (regularised, scaled by contact force) | 1e4 | 19.1 µm/s | 22.4 | — |
| | 1e3 | — | 24.9 | 21.2 |
| | 1e2 | — | — | 36.9 |
| **Viscous, direction-dependent (adopted)** | 1e4 | 74.2 | 73.2 | — |
| | **1e3** | **45.7** | **45.8** | — |
| | 1e2 | — | 44.6 | — |

The Coulomb form did not converge (stick-slip). The viscous form converges in dt and agrees within 3% between S 1e2 and 1e3; at 1e4 inertia leaks in. Adopted: S 1e3, dt 0.1 ms, about 0.9 s wall time per simulated second (the XPBD body: 5-8 s).

Earlier dead ends, kept for the record: SI units (rejected by MuJoCo), unscaled masses (unstable within 0.3 ms), instantaneous activation steps (body launched), explicit friction forces (unstable), Coulomb drag with lagged coefficients (dt-dependent).

## What the body does

- At rest it stays put and ventral side down (roll < 1e-9 rad).
- Contracting all A3 fibers shortens A3 by 15% without bending; one side bends the body toward that side (left → tail swings left).
- The test wave moves the body forward at 46 µm/s with denticle anisotropy, and not at all with isotropic drag (0.0 µm/s; 1 : 2 gives −1.8). **In this body, propulsion comes entirely from the backward : forward drag difference.** Real larvae also fold and lift each protopodium off the ground during its swing phase (Booth et al.), which rigid segments cannot do.

## Limitations (v1)

- Rigid segments: transverse muscles (82 fibers, group T) have both ends on one rigid node and cannot act; hydrostatic coupling between segments, cuticle deformation and protopodium folding are absent.
- A segment's muscles bend the body only at the junction between their two attachment nodes, not along the segment.
- The atlas has no muscles in PSC, T1-T3, A7 and A8 yet, so those segments are passive.
- Geometry is still the XPBD v0 spec (0.90 mm, 13 µg). The behaviour references are L1 at 30 h after egg laying (Ol1mpiad: 1.29 mm); L1 grows from 0.6 to 1.3 mm (Schumann & Triphan 2020). No L1 width, height, cross-section shape, cuticle thickness, mass or friction has been measured; Booth et al. and Sun et al. are L2/L3.

## Next

1. Rescale geometry and mass to 30 h L1 (length 1.29 mm; width and mass by L3 → L1 isometry, marked as derived).
2. Add muscles for A7 (homology with A1-A6) and thoracic segments from the literature, or keep them passive and say so.
3. Body-only checks against L1 data (stride, wave period, speed in body lengths per second, bend distribution, head-sweep size), plus a random-input baseline.
4. Adapter into the neural loop, then the oracle-gate chemotaxis test as the body's acceptance test.

## Sources

- Sun X et al. 2022 BMC Biol 20:130, doi:10.1186/s12915-022-01336-w (SLS, force, mass, friction assumption; L3)
- Booth et al. eLife 2023/24 (protopodial contact, ground reaction force; L2/L3)
- Almeida-Carvalho MJ et al. 2017 J Exp Biol 220:2452 (L1 length, rolling)
- Schumann I, Triphan T 2020 Front Behav Neurosci (L1 length range)
- Saavedra P et al. 2016 Biol Open; Dilks SA, DiNardo S 2010 (L1 denticle rows and polarity)
- Heckscher ES, Lockery SR, Doe CQ 2012 J Neurosci 32:12460 (L1 segments lift when they contract; 200 µm channels)
- Kohsaka H 2023 Front Neural Circuits (review: crawling ventral side down, friction anisotropy proposed)
