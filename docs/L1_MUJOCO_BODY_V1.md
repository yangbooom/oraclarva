# L1 body v1 in MuJoCo (step 1: skeleton, muscles, ground, numerics)

Follows `L1_DERIVATIVE_ORN_CHEMOTAXIS_V0.md` ("Next" item 3). The XPBD body (`body3d.py`, `fiber_body.py`) stays as the reference body; nothing in the neural loop uses the MuJoCo body yet.

Why a new body: the XPBD body spec is 28 of 36 items hypothesis, its length (0.90 mm) does not match the L1 used for behaviour (1.29 mm), and it bends and anchors through shortcuts: a curvature target set from the left/right activation difference, and ground retention set from muscle activation. In MuJoCo the same fibers act as real tendons in newtons and the ground acts through contact.

Code: `src/oraclarva/mujoco_body.py` (`MujocoLarvaBody`, `MujocoBodyParameters`), tests `tests/test_mujoco_body.py`. Optional dependency `mujoco` (extra `body`).

## Structure

| Part | v1 choice | Basis |
|---|---|---|
| Nodes | 13 nodes (PSC, T1-T3, A1-A8 boundaries), each a rigid body with half of each adjacent segment's mass | `data/body/l1_body_v1_30h.json`: v0 segment fractions and width profile, rescaled to the 30 h L1 (below) |
| Size | length 1.29 mm, max width 260 µm, mass 55.6 µg | length observed (Almeida-Carvalho 2017, 30 ± 2 h AEL, the cohort behind our turn and bend references); width **derived** so the geometry mass equals Sun 2022's L3 mass scaled isometrically (1.14 mg × (1.29/3.53)³); no L1 width or mass has been measured |
| Joints | root: x, y, z slides + yaw + pitch; each later node: axial slide + yaw + pitch hinges | **No roll joint anywhere**: crawling is ventral side down in every source (Kohsaka 2023 review); rolling escape (Basin activation, Ol1mpiad 2017) is out of scope. A cylinder chain with a roll freedom rolls over, which ended an earlier MuJoCo attempt |
| Axial mechanics | standard linear solid per segment: k1 in parallel with (k2 in series with c); in compression all three × 0.3 (calibrated, step 2) | Sun et al. 2022 BMC Biol 20:130: k1 40.7, k2 58.3 mN/mm, c 2640 mN·s/mm per L3 segment (whole-body values × 11), scaled to L1 by length |
| Bending | stiffness k1·r² (two lateral wall strips at ±r), damping time 0.2 s | derived (hypothesis) |
| Muscles | all 358 atlas fibers (A1-A6, both sides); a fiber whose ends lie on two node bodies is a spatial tendon with a pulling actuator; activation → force with τ 35 ms | atlas + A1 attachment geometry; τ_E 35 ms from Sun 2022; force per fiber = scaled segment force (Sun 6.7 mN, L3) / fibers in segment |
| Ground contact | ellipsoid pads, capillary adhesion 10 µN per pad (water film) | Booth et al. eLife (L2/L3): contact through protopodia, total ground reaction force 1-7 µN, surface-tension adhesion; adhesion value is a hypothesis |
| Traction | direction-dependent viscous drag per node along its own axis: backward 0.05, forward 0.05/2.2 (v1; 0.005 in step 1), sideways 0.05 N·s/m, gated off when the node lifts; head nodes free sideways | backward : forward = 10 follows Sun 2022's assumption and L1 denticle polarity (rows 1 and 4 point forward, rows 2, 3, 5, 6 backward: Dilks & DiNardo 2010, via Saavedra et al. 2016). **No friction coefficient or anisotropy has been measured in any instar.** Magnitudes are hypotheses |

Inputs are fiber activations in [0, 1] only. There is no motion, heading or gait input. Ground drag and adhesion are fixed physical laws of the body–agar interface; they are implemented through MuJoCo actuator slots so the integrator treats them implicitly, and they take no neural input.

## Numerics

Node masses are micrograms while muscle forces are about 0.3 mN, so the body is overdamped: inertia plays no role at the 35 ms muscle and ~1 s crawl timescales. Two consequences:

1. **Units.** Micrograms fall below MuJoCo's numerical floor, so the model runs in mm, mg, s (force in nN); every public method converts to SI.
2. **Mass scaling.** Masses × S with gravity ÷ S (weight unchanged). A small parallel axial damping (0.01 N·s/m, τ ≈ 0.4 ms) removes kHz ringing of the SLS springs.

Convergence (first done on the 0.90 mm v0 geometry) on a body-only test (posterior-to-anterior contraction wave over A6→A1, 1 Hz, 35% duty; a test signal, not part of the model), steady speed over 2-8 s:

| Ground law | S | dt 0.1 ms | dt 0.05 ms | dt 0.025 ms |
|---|---|---|---|---|
| Coulomb (regularised, scaled by contact force) | 1e4 | 19.1 µm/s | 22.4 | — |
| | 1e3 | — | 24.9 | 21.2 |
| | 1e2 | — | — | 36.9 |
| **Viscous, direction-dependent (adopted)** | 1e4 | 74.2 | 73.2 | — |
| | **1e3** | **45.7** | **45.8** | — |
| | 1e2 | — | 44.6 | — |

The Coulomb form did not converge (stick-slip). The viscous form converges in dt and agrees within 3% between S 1e2 and 1e3; at 1e4 inertia leaks in. Adopted: S 1e3, dt 0.1 ms, about 0.9 s wall time per simulated second (the XPBD body: 5-8 s).

With the 30 h geometry (1.29 mm, 55.6 µg) the same test gives 66.7 µm/s at dt 0.1 and 0.05 ms, and 66.3 µm/s at S 1e2: converged.

Earlier dead ends, kept for the record: SI units (rejected by MuJoCo), unscaled masses (unstable within 0.3 ms), instantaneous activation steps (body launched), explicit friction forces (unstable), Coulomb drag with lagged coefficients (dt-dependent).

## What the body does

- At rest it stays put and ventral side down (roll < 1e-9 rad).
- Contracting all A3 fibers shortens A3 by 15% without bending; one side bends the body toward that side (left → tail swings left).
- The test wave moves the 0.90 mm body forward at 46 µm/s with denticle anisotropy, and not at all with isotropic drag (0.0 µm/s; 1 : 2 gives −1.8). The 30 h body: 66.7 µm/s anisotropic, 8.1 µm/s isotropic. **In this body, propulsion comes entirely from the backward : forward drag difference.** Real larvae also fold and lift each protopodium off the ground during its swing phase (Booth et al.), which rigid segments cannot do.

## Limitations (v1)

- Rigid segments: transverse muscles (82 fibers, group T) have both ends on one rigid node and cannot act; hydrostatic coupling between segments, cuticle deformation and protopodium folding are absent.
- A segment's muscles bend the body only at the junction between their two attachment nodes, not along the segment.
- The atlas has no muscles in PSC, T1-T3, A7 and A8 yet, so those segments are passive.
- Geometry: the 30 h length is measured, but width, height, segment fractions and mass are derived or hypothesis. The behaviour references are L1 at 30 h after egg laying (Ol1mpiad: 1.29 mm); L1 grows from 0.6 to 1.3 mm (Schumann & Triphan 2020). No L1 width, height, cross-section shape, cuticle thickness, mass or friction has been measured; Booth et al. and Sun et al. are L2/L3.

## Next

1. Done: geometry rescaled to the 30 h L1 (above).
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

## Step 2: compression stiffness calibrated on L1 kinematics (pre-registered)

Problem: with Sun's SLS the body shortens a segment by at most 15.6% with every fiber fully on for 1.7 s; L1 segments shorten by about 50% (Greaney et al. 2026, `data/validation/greaney_2026_l1_kinematics_v0.json`). Over a 1-2 s contraction the dashpot (τ = c/k2 ≈ 45 s) does not relax, so the effective stiffness is k1 + k2 and 6.7 mN gives about 19% even in Sun's L3 numbers. Sun et al. measured the SLS only in extension (about 0.04 mm per segment); compression could not be measured because larvae buckle, and they name extension/compression asymmetry and nonlinearity as likely errors. New parameter `compression_stiffness_scale` (s): when a segment is shorter than rest, k1, k2 and c are multiplied by s (relaxation time unchanged). s = 1 is Sun's symmetric assumption.

Rule, fixed before running:

- Test input (body only, not part of the model): every active fiber of A1-A6 on (activation 1) for duty × period, starting at the segment's onset phase; period 5.044 s, onsets and duties are the Greaney **calibration** medians per segment. 5 cycles; metrics from cycles 2-5.
- Amplitude per segment and cycle: (L_max − L_min) / L_max × 100.
- Grid s ∈ {1, 0.5, 0.4, 0.35, 0.3, 0.25, 0.2, 0.15}. Pick s minimising mean |model − calibration median| of A1-A6 amplitude.
- Held-out check (6 animals, not used for the pick): stride (body displacement per cycle, uncalibrated) inside the held-out p10-p90 band (129.8-159.7 µm), and A1-A6 amplitudes inside their held-out bands. Reported whether they pass or fail.

Result (`data/local/mujoco_body/calib_compression.json`, 4 cores):

| s | A1-A6 amplitude (%) | mean error vs calibration | stride (µm) |
|---|---|---|---|
| 1 (Sun) | 15.8-17.1 | 34.4 | 99 |
| 0.5 | 31.3-33.8 | 18.5 | 215 |
| 0.4 | 38.6-41.6 | 11.1 | 278 |
| 0.35 | 43.6-46.6 | 6.2 | 317 |
| **0.3** | **49.5-52.5** | **2.0** | **360** |
| 0.25 | 54.9-59.0 | 5.9 | 386 |
| 0.2 | 60.2-65.3 | 12.2 | 123 (joint range limit reached) |
| 0.15 | 64.9-71.0 | 18.0 | 153 (joint range limit reached) |

Pick: **s = 0.3**. Held-out check:

- Amplitude: A1 52.5, A2 49.5, A3 49.6, A4 49.6, A5 50.6, A6 49.5%, all inside the held-out p10-p90 bands. **Pass (6/6).**
- Stride: 360 µm vs 129.8-159.7 µm. **Fail (2.4× too long).**
- Shortening rate (my approximation, peak-to-trough over the time between them; not the authors' definition): 23-32 µm/s vs 48-86 µm/s. Not scored.

The stride failure points at the ground, not the segments: with backward drag 10× forward the body ratchets with almost no back-slip, so each contraction converts fully into forward motion. That ratio is Sun's assumption, never measured.

## Step 3: denticle drag ratio calibrated on L1 stride (pre-registered)

- Fixed: s = 0.3 and the step-2 test input; backward and sideways drag 0.05 N·s/m.
- Grid: backward : forward ratio r ∈ {10, 5, 3, 2, 1.5, 1.25} (forward = 0.05 / r).
- Pick r minimising |stride − calibration median 153.2 µm|.
- Held-out: stride inside 129.8-159.7 µm; A1-A6 amplitudes still inside their held-out bands. Reported whether they pass or fail. Crawl speed reported against the held-out band (25.7-38.2 µm/s) as a consequence (stride / period), not a separate test.

Result (`data/local/mujoco_body/calib_drag_ratio.json`):

| r (backward : forward) | stride (µm) | speed (µm/s) | A1-A6 amplitude (%) |
|---|---|---|---|
| 10 | 359.5 | 71.3 | 49.5-52.5 |
| 5 | 288.7 | 57.2 | 49.5-52.7 |
| 3 | 192.1 | 38.1 | 49.5-53.0 |
| **2** | **118.2** | **23.4** | 49.6-53.2 |
| 1.5 | 83.8 | 16.6 | 49.7-53.3 |
| 1.25 | 64.0 | 12.7 | 49.7-53.4 |

Pick by the rule: **r = 2** (|118.2 − 153.2| = 35.0 vs 38.9 for r = 3). Held-out check: stride 118.2 µm vs 129.8-159.7: **fail** (8% short). Amplitude: 5 of 6 inside; A1 53.2% vs p90 52.7%: **fail by 0.5 points**. The grid was too coarse: stride crosses the target between r = 2 and 3. Amplitude barely depends on r, so the A1 miss comes from s, not from the ground.

### Step 3b: finer drag-ratio grid (held-out reused, not independent)

Grid r ∈ {2.2, 2.4, 2.6, 2.8}, same rule (closest stride to the calibration median). Because the held-out animals were already looked at in step 3, the held-out comparison below is reported but is **not an independent test**.

Result (`data/local/mujoco_body/calib_drag_ratio_fine.json`):

| r | stride (µm) | speed (µm/s) |
|---|---|---|
| **2.2** | **145.7** | **28.9** |
| 2.4 | 173.1 | 34.3 |
| 2.6 | 172.4 | 34.2 |
| 2.8 | 185.5 | 36.8 |

Pick: **r = 2.2**. Held-out (reused, not independent): stride 145.7 µm inside 129.8-159.7; speed 28.9 µm/s inside 25.7-38.2; amplitude 5 of 6 inside (A1 53.1% vs p90 52.7%). Stride is not monotonic between 2.4 and 2.6, so the stride is sensitive to r at the ±10% level.

Control: with equal drag (r = 1) the same wave gives a stride of 57.8 µm. Contracting segments lift and unload, which makes some traction without any anisotropy (as in Booth et al.'s protopodium lift-off); the anisotropy gives the rest.

**v1 defaults: s = 0.3, r = 2.2.** Both are calibrated, not measured; they replace Sun's symmetric SLS and Sun's assumed ratio of 10.

Open issue: a 1 Hz, 35% duty test wave (outside the L1 range; L1 period is about 5 s) moves the soft-compression body further with equal drag (36 µm/s) than with r = 2.2 (11 µm/s). Outside the measured timing regime the body's propulsion has not been checked.

## Step 4: the brain drives the MuJoCo body

`AxialSteeringLarva` takes `parameters["body_engine"] = "mujoco"` (tools: `--body-engine mujoco`). The per-fiber activations the motor neurons produce go straight to the MuJoCo tendons (`MujocoSteeringBody`); the XPBD force projection, active curvature, ground retention from muscle activation and lateral-slip settling still run in the background but have no effect. Proprioception (`BodyStateSensoryTransducer`) reads the MuJoCo body.

### Motor coverage: 146 → 336 fibers

First brain-driven run (no odor, 30 s, seeds 100-101, cast body, same brain as `battery_v10`): 6 forward waves, but net speed 0.3 µm/s and no bending. Recording the activations showed why: the v0 motor map (`l1_neural_muscle_identity_v0`, 14 A03o-path motor neurons) reaches only 146 fibers, none of them in DL/VL/VO/VA. The XPBD body hid this because its force projection rescales whatever fibers are active.

`data/neuromuscular/l1_neural_muscle_identity_v1.json` (`tools/compile_l1_neural_muscle_identity.py --version v1`) maps every type Ib motor neuron in Zarin et al. 2019 Table 1:

- A1: the reconstructed CATMAID neurons, left and right (MEASURED_PUBLISHED; 56 mappings).
- A2-A6: one derived node per motor class and side (segmental homology; ANATOMY_DERIVED; 280 mappings).
- One motor neuron per fiber. Muscles listed under two Ib classes go to the v0 assignment, else the first class in Table 1 (M15, M16 → MN15/16; M22 → MN21/22; M23 → MN23/24).
- Unmapped: M12 (VL1, no Ib class in Table 1) and M25 (VT1, no attachment coordinates). Broad Is/II/III motor neurons are not mapped.
- 336 of 358 fibers. The new motor neurons join the existing reduced A27h forward pool exactly like the v0 ones (no new weights).

v0 stays the default for the XPBD body; the MuJoCo engine selects v1.

### What the brain-driven body does (no odor, 30 s, seeds 100-101)

| Body | motor map | net speed (µm/s) | bent ≥ 30° | head sweep |
|---|---|---|---|---|
| XPBD | v0 | 17.8 | 31% | 47° |
| MuJoCo | v0 | 0.3 | 0% | 0° |
| MuJoCo | v1, cast body | 19.7 | 0% | 0° |
| MuJoCo | v1, no cast body | 28.2 | 0% | 0° |

L1 crawl speed (Greaney held-out p10-p90): 25.7-38.2 µm/s. Segments shorten by 27-46% (L1: about 50%).

Two findings carry over to the next step:

1. **The neural wave does not propagate cleanly, in either body.** In 15 s (seed 100) A6 contracts three times; A5 and A4 join only once, and A1-A3 stay tonically active at 0.2-0.6 (steering and cast drive). The XPBD body crawled anyway because its shortcuts turn any activation into motion.
2. **The MuJoCo body cannot bend enough.** Full one-sided activation of A1-A3 turns the head by 11.5° (L1 head sweeps are about 50°). Bending stiffness is the untested hypothesis k1·r². Applying the calibrated compression ratio to the compressed wall gives 2s/(1+s) = 0.46 of that; full activation then reaches about 25-30°. The left-right activation difference the cast generator produces is also small (A1 0.34 vs 0.39 on average).

## Step 5: bending stiffness made consistent with the compression calibration

Bending stiffness is no longer a separate hypothesis: by default it is derived from the calibrated compression scale s. A bend stretches one wall (stiffness k1/2) and compresses the other (s·k1/2); with the neutral axis where the two wall forces balance, M/θ = 2s/(1+s)·k1·r² (= k1·r² when s = 1). With s = 0.3 that is 0.46·k1·r². No new free parameter; `bend_stiffness_scale` can still override it.

Brain-driven, no odor, 30 s, seeds 100-103, cast body:

| | turns/min | sweeps/turn | head sweep | turn angle | bent ≥ 30° | net speed (µm/s) |
|---|---|---|---|---|---|---|
| bend k1·r² (step 4) | 0 | — | 0° | — | 0% | 19.7 |
| **bend 0.46·k1·r²** | 2.0 | 1.0 | 21° | 26° | 0% | 21.1 |
| reference | 3.2-3.8 (L2) | about 1.5 (L1) | 53-57° (L2) | — | about 30% (L1) | 25.7-38.2 (L1) |

The body now turns, but head sweeps are less than half the L1/L2 size. The body's own limit is about 25-30° at full one-sided activation of A1-A3 (thoracic segments have no muscles in the atlas yet), and the left-right activation difference from the cast generator is small. Next: thoracic muscles (head sweeps in larvae involve T1-T3) and the neural side (a clean posterior-to-anterior wave; a larger left-right difference during casts).
