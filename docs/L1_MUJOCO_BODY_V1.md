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

## Step 6: why the brain-driven wave does not run (diagnosis), and a PDM-DN tonic-subtraction interneuron

### Diagnosis (seed 100, 15 s, no odor; diagnostic only)

Every axial-circuit spike was logged (`spike_diag.py`, scratch). Counts of A27h spikes per segment, A6 → A1:

| condition | A27h A6..A1 | A1-A3 drive from the steering circuit | SEZ-DN1 spikes | net speed (µm/s) |
|---|---|---|---|---|
| current setting | 2, 0, 0, 0, 3, 3 | tonic | 119 | 15.3 |
| SEZ-DN1 relay off | 8, 3, 3, 3, 3, 3 | tonic | 0 | 24.4 |
| brain steering current off | 5, 1, 1, 1, 3, 3 | tonic (cast neurons) | 119 | 19.3 |
| XPBD body, current setting | 5, 1, 1, 1, 3, 3 | tonic | 119 | 10.9 |

- The A27h chain itself works: with the stop relay off, three complete A6 → A1 waves run in 15 s (period ≈ 5 s, Greaney L1: 5.04 s).
- With PDM-DN input gain 12 (chosen for chemotaxis, `L1_DERIVATIVE_ORN_CHEMOTAXIS_V0.md` §8), PDM-DN rests at about 8.5-9.4 Hz. Coincident resting spikes fire SEZ-DN1 about 8 times per second, so it inhibits A27h in A6/A5 almost continuously and no wave gets past A6.
- The tonic A1-A3 activity is not part of a wave. It comes from the steering circuit: the cast neurons, gated by the same tonic PDM-DN activity, plus the steering-DN input.
- The XPBD body shows the same neural pattern; it moved because its shortcuts turn any activation into motion.

### Tonic subtraction (new, off by default)

A reduced, unidentified inhibitory interneuron integrates PDM-DN spikes over `tau` and inhibits SEZ-DN1 (`sez_dn1_tonic_tau_s`, `sez_dn1_tonic_fraction`) and, optionally, the cast neurons (`cast_generator.tonic_tau_s`, `tonic_fraction`). At steady state it cancels `fraction` × the mean PDM-DN synaptic drive, so these neurons follow rises in PDM-DN activity rather than its resting level. This is a feedforward high-pass made of neurons; nothing reads a rate or applies a rule. MODEL_ASSUMPTION: neither the interneuron nor its time constant is identified. CLI: `--pdm-tonic-tau-s`, `--pdm-tonic-fraction`, `--cast-tonic-fraction`.

Isolated checks (tests): with fraction 2, SEZ-DN1 fires 1/s instead of 7.8/s at a resting PDM-DN input of 17 spikes/s, and 9 times in the first second after the input rises to 60/s. With fraction ≥ 2 the cast neurons do not respond even to a rise to 100/s; fraction 1 keeps the rise response.

### Grid 1 (pre-registered, train seeds 0-3, no odor, 60 s): negative

Same fraction on SEZ-DN1 and the cast neurons. Rule (`tonic_grid/grid.sh`): turns 2.4-4.75 /min, net speed ≥ 20 µm/s, A27h:A4 ≥ 6 /min; pick the highest A27h:A4 rate.

| tau | fraction | turns /min | net speed (µm/s) | A27h:A4 /min | head sweep |
|---|---|---|---|---|---|
| off | — | 2.25 | 13.0 | 8.25 | 22° |
| 2 s | 2 / 3 / 5 | 0.5 / 0.75 / 0.75 | 13.5 / 13.2 / 13.3 | 11.5 / 11.5 / 11.75 | 22° |
| 5 s | 2 / 3 / 5 | 0.75 / 0.5 / 0.5 | 14.8 / 13.4 / 13.5 | 11.0 / 11.5 / 11.75 | 22° |

Nothing is eligible, so nothing is adopted. Mid-body waves now run at the L1 cycle rate (11.9 /min), but turning stops (the cast neurons are silenced, as the isolated check predicts) and speed stays low.

Why speed stays low (train seed 0, tau 2 s, fraction 2, 30 s): the wave travels A5 → A2 in order, but A6 and A1 stay contracted. Fraction of time with activation > 0.5:

| | A6 | A5 | A4 | A3 | A2 | A1 |
|---|---|---|---|---|---|---|
| model | 0.77 | 0.35 | 0.35 | 0.38 | 0.39 | 0.80 |
| Greaney L1 duty | 0.42 | 0.48 | 0.46 | 0.39 | 0.37 | 0.32 |

A27h:A6 fires about four times per wave (17 times in 20 s). Besides the intended start (A1 recovery → A27h:A6 after 0.6 s), the brain forward bridge (`dVNC_to_A8_A9` → A27h:A6) keeps re-exciting it. A1 is held by the steering circuit.

### Grid 2 (pre-registered, train seeds 0-3, no odor, 60 s): negative

SEZ-DN1 tonic subtraction fixed at tau 2 s, fraction 2. Grid: cast tonic fraction {0, 0.5, 1} × brain forward bridge current {2e-10, 1e-10, 0}. Same eligibility rule; pick the highest speed (`tonic_grid2/grid.sh`).

| forward bridge | cast fraction | turns /min | net speed (µm/s) | A27h:A4 /min | duty A6 / A1 |
|---|---|---|---|---|---|
| 2e-10 | 0 / 0.5 / 1 | 2.5 / 3.0 / 0.75 | 11.1 / 14.4 / 15.2 | 11.25 / 11.0 / 11.0 | — |
| 1e-10 | 0 / 0.5 / 1 | 2.25 / 2.75 / 1.0 | 13.1 / 12.0 / 16.0 | 9.75 / 8.75 / 8.75 | 0.34 / 0.25 (cast 0) |
| 0 | 0 / 0.5 / 1 | 2.25 / 2.75 / 1.0 | 13.2 / 12.0 / 16.2 | 9.75 / 8.75 / 8.75 | 0.34 / 0.25 (cast 0) |

Nothing reaches 20 µm/s; nothing is adopted. With cast fraction 0 the end segments are no longer held (duty A6 0.34, A1 0.25, near Greaney's 0.42 / 0.32), and yet speed stays at 13 µm/s. So the held end segments were not the main cause of the low speed.

### Body-only replay: the muscle activation kinetics limit the stride

Replaying the recorded brain activations on a fresh body gives the same 14-16 µm/s, whether as recorded, left-right averaged, or as the segment mean on every fiber. Fiber identity and left-right asymmetry are not the cause.

A wave with the Greaney calibration timing, passed through the axial circuit's first-order muscle activation (rise tau 0.6-0.78 s, fitted on the XPBD body), gives a 98.8 µm stride (19.6 µm/s) instead of 139.0 µm with an instant square wave. Segment shortening rates (A6-A3):

| drive | shortening rate (µm/s) | stride (µm) |
|---|---|---|
| square (the step 2-3 calibration input) | about 570 | 139.0 |
| rise tau × 1.0 | 31-37 | 98.8 |
| rise tau × 0.3 | 85-107 | 118.8 |
| Greaney L1 calibration median | 53-75 | 153.2 |

The square input used to calibrate the drag ratio shortens segments about 9× faster than L1 larvae, so r = 2.2 absorbed unrealistic kinetics, and the brain's rise taus belong to the XPBD body. Both are recalibrated together in step 7.

## Step 7: muscle activation kinetics and drag ratio recalibrated together (pre-registered)

`tools/calibrate_mujoco_muscle_kinetics.py` (rule in its docstring, fixed before running). Body only. Each segment is switched with the Greaney calibration median onset phase and duty cycle, and the switch passes through the axial circuit's first-order activation (per-segment rise tau × k; decay taus unchanged).

Shortening rate = 80% of the length drop / time from 10% to 90% of the drop. Greaney's author field is not defined further, so this is our approximation.

A. Pick k by the mean |ln(model / calibration median)| of the A6-A1 shortening rates, at r = 2.2:

| k | 0.3 | 0.4 | **0.5** | 0.6 | 0.7 | 0.8 | 1.0 |
|---|---|---|---|---|---|---|---|
| error | 0.51 | 0.24 | **0.05** | 0.13 | 0.25 | 0.35 | 0.51 |
| rates A6..A1 (µm/s) | 91-115 | 70-88 | **56-72** | 48-63 | 42-56 | 39-50 | 33-44 |
| stride (µm) | 118.8 | 115.2 | 113.2 | 111.1 | 106.9 | 104.9 | 98.8 |

B. With k = 0.5, pick r by |stride − 153.2 µm|:

| r | 2.2 | 2.6 | 3.0 | 3.5 | **4.0** | 5.0 |
|---|---|---|---|---|---|---|
| stride (µm) | 113.2 | 123.5 | 134.7 | 144.0 | **154.1** | 170.1 |
| speed (µm/s) | 22.5 | 24.5 | 26.7 | 28.5 | **30.6** | 33.7 |

Picks: **k = 0.5, r = 4.0**. Held-out (`data/local/mujoco_body/calib_kinetics.json`):

- Shortening rate, never used before (an independent check): **6 of 6 segments inside p10-p90** (A6 69.9, A5 61.5, A4 56.2, A3 61.5, A2 67.8, A1 72.1 µm/s).
- Amplitude: 6 of 6 inside (48.6-51.4%).
- Contraction duration (half-max): 5 of 6 inside; A1 1.46 s vs p10 1.50 s.
- Stride 154.1 µm inside 129.8-159.7 (reused, not independent).

**New defaults:** drag ratio 4.0 (`drag_forward_n_s_per_m = 0.05 / 4`). When the axial circuit drives the MuJoCo body, its muscle rise taus are × 0.5 (`MUSCLE_RISE_TAU_SCALE`). The step 3/3b ratio (2.2) is superseded: it was fitted under a square drive that shortens segments about 9× faster than L1 larvae.

## Step 8: brain-driven crawl on the recalibrated body (pre-registered grid 3)

Body after step 7. Grid (`tonic_grid3/grid.sh`): SEZ-DN1 tonic subtraction (tau 2 s, fraction 2) with cast fraction {0, 0.5, 1} × forward bridge {2e-10, 0}, plus "off" (the previous setting). No odor, 60 s, train seeds 0-3. Eligible: turns 2.4-4.75 /min, speed ≥ 20 µm/s, A27h:A4 ≥ 6 /min. Pick: eligible with speed closest to 31.8 µm/s.

| setting | turns /min | net speed (µm/s) | A27h:A4 /min | sweeps / turn | turn angle | duty A6 / A1 | eligible |
|---|---|---|---|---|---|---|---|
| off | 3.75 | 22.7 | 7.25 | 1.33 | 9.8° | 0.68 / 0.49 | yes |
| fw 2e-10, cast 0 | 3.5 | 22.0 | 10.75 | 1.14 | 19.9° | 0.81 / 0.49 | yes |
| **fw 2e-10, cast 0.5** | 3.75 | **23.5** | 11.0 | 1.0 | 14.8° | 0.82 / 0.80 | **pick** |
| fw 2e-10, cast 1 | 1.25 | 24.5 | 11.0 | 1.0 | 5.2° | 0.83 / 0.87 | no |
| fw 0, cast 0 | 3.25 | 23.3 | 10.0 | 1.38 | 16.1° | 0.39 / 0.49 | yes |
| fw 0, cast 0.5 | 3.0 | 19.6 | 9.75 | 1.0 | 9.9° | 0.38 / 0.79 | no |
| fw 0, cast 1 | 0.5 | 18.4 | 8.75 | 1.0 | 5.2° | 0.33 / 0.87 | no |

Head sweep about 22° and 0% of frames bent ≥ 30° in every setting.

The rule picks forward 2e-10 / cast 0.5 (23.5 µm/s). Its margin over forward 0 / cast 0 (23.3 µm/s) is within seed spread. The pick also keeps A6 and A1 contracted most of the time (duty 0.82 / 0.80, Greaney 0.42 / 0.32), whereas forward 0 / cast 0 is close to Greaney (0.39 / 0.49). The rule is kept as written. This is recorded as a weakness of the speed-only pick rule.

### Bend capacity with thoracic muscles (body-only probe)

New body option `thoracic_homolog_segments` (off by default) copies the A1 muscle pattern into thoracic segments. Bate & Rushton (1993) describe the T2-T3 patterns as variations on the abdominal one, while T1 differs more. These fibers are derived, not observed geometry.

Full left-side activation, 2 s, head-midpoint vs midpoint-tail angle:

| muscles active (left) | bend |
|---|---|
| A1-A3 (atlas scope) | 26.3° |
| T2-T3 (homology) + A1-A3 | 38.5° |
| T1-T3 (homology) + A1-A3 | 41.8° |
| L1 / L2 head sweeps | about 50° / 53-57° |

Thoracic muscles add about half again to the bend capacity. They still need motor neurons, which are not mapped yet (the Zarin 2019 Ib set covers A1 and its abdominal homologs). That is the next step.

### Held-out and shuffle control (seeds 100-109, no odor, 60 s)

`heldout_v1/run.sh`, fixed before running. Brain v7 (`joint_v7_orn`), body after step 7.

| | turns /min | net speed (µm/s) | A27h:A4 /min | sweeps / turn | head sweep | bent ≥ 30° | PDM-DN (Hz) |
|---|---|---|---|---|---|---|---|
| **pick, intact** | **3.0** | 22.4 | **11.1** | 1.1 | 22° | 0% | 7.9 |
| previous setting ("off"), intact | 4.0 | 22.4 | 7.6 | 1.07 | 23° | 0% | 7.9 |
| pick, shuffle 1 | 2.8 | 21.2 | 11.5 | 1.25 | 23° | 0% | 12.3 |
| pick, shuffle 2 | 2.6 | 22.6 | 10.6 | 1.04 | 22° | 0% | 14.4 |
| pick, shuffle 3 | 0.8 | 20.4 | 11.0 | 1.0 | 22° | 0% | 23.3 |
| paper band | 2.4-4.75 | 25.7-38.2 (L1) | 11.9 (L1 cycle rate) | about 1.5 (L1) | 53-57° (L2) | 22.5-37.5% (L1) | — |

- **Pass:** turn rate (3.0 /min). The wave rate is at the L1 cycle rate (11.1 vs 11.9 /min); the previous setting gave 7.6.
- **Fail:** speed 22.4 µm/s, 13% below the band. Recalibrating the kinetics (step 7) is what raised it from 13-15 µm/s; tonic subtraction mostly changed the wave rate.
- **Fail:** bending. Head sweeps stay at 22°, and no frame is bent ≥ 30°.
- **Not connectome-specific.** Shuffles 1-2 crawl the same way. Shuffle 3 (PDM-DN 23 Hz) turns rarely. The wave and its speed come from the reduced nerve-cord circuit and the body, not from the brain wiring. This matches the earlier crawl rows (scorecard: body-set).

Adopted as the MuJoCo-engine setting for the next steps (CLI): `--pdm-tonic-tau-s 2 --pdm-tonic-fraction 2 --cast-tonic-fraction 0.5`. The code defaults stay off, so the XPBD reference runs are unchanged.

## Next (updated)

1. **Bending** (largest gap). Add T2-T3 muscles by homology (capacity 26° → 38.5°) and their motor neurons. These are derived: the public snapshot has no thoracic motor neurons. Let the steering/cast circuit reach them (Berni 2015: turning is generated in the thoracic/anterior nerve cord). Then measure head sweep, bent fraction and turn angle against the papers.
2. Speed (22.4 vs 25.7 µm/s): check that A6 and A1 are not held during the wave (duty 0.79 / 0.86 vs Greaney 0.42 / 0.32).
3. Chemotaxis on this body (NI > 0.15, about 79% of turns toward the odor), with the oracle gate as the body acceptance test.

## Step 9: thoracic motor pool by homology (pre-registered): negative

`src/oraclarva/thoracic.py`; enabled with `--thoracic-homolog T2 T3` (MuJoCo body only).

- Each A1 Ib motor neuron gets a derived LIF homolog in T2 and in T3.
- Each homolog receives the same steering/cast premotor current as its A1 neuron and drives the A1 muscle pattern copied into its segment.
- Activation kinetics are A1's, and A1 crossed relaxation also relaxes the same thoracic side.
- Thoracic segments do not join the forward wave.
- All of this is derived: the public snapshot has no thoracic motor neurons.

Rule (`thoracic_v0/run.sh`; train seeds 0-3, no odor, 60 s): adopt if the median head sweep is ≥ 30°, turns are 2.4-4.75 /min and speed is ≥ 20 µm/s.

| | turns /min | net speed (µm/s) | head sweep | bent ≥ 30° | path (µm) |
|---|---|---|---|---|---|
| none | 3.75 | 23.5 | 21.9° | 0% | 2828 |
| T2-T3 | 7.25 | 20.9 | 27.9° | 4% | 5451 |

Not adopted: the sweep is below 30° and turns are out of band.

Diagnosis (train seed 0, 40 s, T2-T3 on; mean activation per side):

| brain steering current | T2 co-active (both > 0.3) | one-sided (\|L−R\| > 0.7) | \|bend\| p90 | max |
|---|---|---|---|---|
| 4e-10 | 62% | 30% | 32° | 36° |
| 0 | 6% | 18% | 24° | 36° |

- Full one-sided casts reach the body's capacity (36°, against 38.5° in the static probe). So the body limits the peak sweep.
- Most of the time, though, both sides are active together. This comes from tonic left and right steering-DN input. Co-activation stiffens and shortens the head instead of bending it, and the left side is on average more active (a handedness bias).

## Step 10: steering current × thoracic grid (stopped)

Pre-registered (`steer_thoracic/grid.sh`): brain steering current {0, 2e-10, 4e-10} × thoracic {none, T2-T3}. It was stopped before any configuration finished, because step 11 changed the body. The same grid is rerun on the new body as step 12.

## Step 11: bending stiffness, a lower-bound calibration (pre-registered)

`tools/calibrate_mujoco_bend.py` (rule in its docstring). Bending stiffness is the only unmeasured mechanical term. Muscle force and compression stiffness are fixed by the L1 axial calibration, and the derived 0.46·k1·r² caps a full one-sided A1-A3 contraction at 26°.

L1 larvae are bent ≥ 30° in about 30% of frames (Almeida-Carvalho 2017), and first head sweeps are 53-57° (L2, Lahiri 2011). A capacity of 26° is incompatible with both.

Full left activation for 2 s; head-midpoint vs midpoint-tail angle:

| bend scale (× k1·r²) | 0.46 | 0.3 | 0.2 | 0.15 | **0.1** | 0.07 | 0.05 |
|---|---|---|---|---|---|---|---|
| A1-A3 | 26.4° | 36.4° | 46.6° | 53.5° | **62.0°** | 68.1° | 72.8° |
| T2-A3 (homolog) | 38.6° | 53.0° | 67.6° | 77.3° | 89.3° | 98.0° | 104.8° |

Rule: the largest scale with A1-A3 capacity ≥ 57°. Pick: **0.1**. This is a lower bound: the data show the body must bend at least this far, not exactly how stiff it is.

Straight-crawl check (step 7 drive): shortening rates and amplitudes are unchanged (A6-A1 69-72 / 48-51%). Stride rises from 154.1 to 168.2 µm, above the held-out p90 (159.7). Pitch (dorsoventral) bending uses the same wall model, and softer pitch changes traction.

### Step 11b: drag ratio recalibrated at bend scale 0.1 (pre-registered)

Same rule as step 7B (stride closest to the calibration median 153.2 µm):

| r | 3.0 | 3.25 | **3.5** | 3.75 | 4.0 |
|---|---|---|---|---|---|
| stride (µm) | 142.0 | 150.1 | **156.0** | 164.9 | 168.2 |

Pick: **r = 3.5**. Shortening rates are unchanged, so held-out rates stay 6/6. Stride 156.0 µm is inside the held-out band (reused, not independent).

**New defaults:** `bend_stiffness_scale = 0.1`, drag ratio 3.5.

## Step 12: steering current × thoracic on the step-11 body (pre-registered)

`steer_thoracic_b01/grid.sh`. No odor, 60 s, train seeds 0-3. Eligible: turns 2.4-4.75 /min, speed ≥ 20 µm/s, A27h:A4 ≥ 6 /min. Pick: median head sweep closest to 55°; a tie (< 2°) goes to no thoracic, then to the higher steering current.

| steering | thoracic | turns /min | speed (µm/s) | sweeps / turn | head sweep | turn angle | bent ≥ 30° | eligible |
|---|---|---|---|---|---|---|---|---|
| 0 | none | 4.5 | 23.9 | 2.0 | 49.7° | 12.4° | 18% | yes |
| 0 | T2-T3 | 5.0 | 20.4 | 2.1 | 70.5° | 17.6° | 29% | no |
| **2e-10** | **none** | 4.75 | 22.7 | 2.21 | **51.2°** | 12.4° | **22%** | **pick** |
| 2e-10 | T2-T3 | 4.5 | 22.3 | 1.94 | 75.1° | 17.2° | 31% | yes |
| 4e-10 | none | 5.75 | 20.3 | 2.35 | 39.2° | 14.7° | 23% | no |
| 4e-10 | T2-T3 | 2.25 | 19.9 | 7.11 | 46.6° | 6.9° | 40% | no |

With the step-11 body, head sweeps (about 50°) and bent frames (18-22%) come close to the paper values for the first time. Before step 11 they were 22° and 0%.

- **Pick:** steering 2e-10 without thoracic muscles. 0 / none is within the 2° tie and loses on the tie rule.
- **Thoracic homologs not adopted:** with the softer body they overshoot (70-75° sweeps).
- **Remaining gaps on train seeds:**
  - sweeps per turn are about 2 (L1 about 1.5);
  - turn angles are small (12°);
  - speed is 22.7 µm/s.

### Step 12 held-out (seeds 100-109, no odor, 60 s) and shuffle control

`heldout_v2/run.sh`. Intact v7 brain vs the three block-shuffled fits:

| brain | turns /min | head sweep | bent ≥ 30° | sweeps / turn | turn angle | run (s) | net speed (µm/s) | A27h:A4 /min |
|---|---|---|---|---|---|---|---|---|
| **intact** | **4.4 ✓** | **54.5° ✓** | **24% ✓** | 2.23 | 15.8° | 4.2 | 18.8 ✗ | 10.8 |
| shuffle 1 | 4.5 ✓ | 35.9° ✗ | 21% ✗ | 3.98 | 22.0° | 2.5 | 23.4 ✗ | 11.5 |
| shuffle 2 | 3.5 ✓ | 40.0° ✗ | 26% ✓ | 5.69 | 20.5° | 2.3 | 20.9 ✗ | 10.7 |
| shuffle 3 | 8.3 ✗ | 30.9° ✗ | 10% ✗ | 2.47 | 10.3° | 2.9 | 20.8 ✗ | 11.2 |
| paper | 2.4-4.75 | 53-57° (L2) | 22.5-37.5% (L1) | ~1.5 (L1) | | | 25.7-38.2 (L1) | |

**Movement specificity:** for the first time, the intact connectome shows movement the shuffles do not. Only the intact brain meets all three bend measures (turn rate, head sweep, bent fraction). No shuffle reaches the L2 head-sweep band, and the shuffles cast more often per turn and run for shorter periods.

**Crawling is not specific:** all four brains produce the forward wave at the same rate (A27h:A4 about 11 /min).

**Net speed fails:** 18.8 µm/s is below the L1 crawl band. Net speed is displacement over 60 s, so it includes turning time. Waves at 12 /min times the calibrated stride of 156 µm give about 31 µm/s on straight runs. From step 13 on, the 1 s centroid path speed (`speed_1s`) is reported as well. It is not a run-only speed.

## Step 13: chemotaxis on the step-12 body (pre-registered, `chemo_b01/run.sh`)

The NI metric was amended before any run. NI now uses the centroid path sampled every 1 s (`navigation_index_1s`). The 50 ms path of the MuJoCo body is about 3× longer than the 1 s path because of within-cycle oscillation, which would deflate NI against the 0.15 bar.

### 13a: oracle gate K 300, body acceptance (diagnostic): FAIL

The oracle gate replaces the PDM-DN gate signal with an ideal odor-decrease signal (`tools/diagnose_oracle_gate.py`).

| start bearing | NI (1 s) | NI (50 ms) | turns /min | turns improving bearing | turn angle | head sweep | speed (1 s) |
|---|---|---|---|---|---|---|---|
| 0° | 0.506 | 0.381 | 3.38 | 44% | 11.1° | 51.9° | 33.9 |
| 90° | 0.280 | 0.209 | 2.12 | 71% | 18.8° | 50.1° | 34.6 |
| 180° | -0.359 | -0.325 | 2.38 | 53% | 12.7° | 48.6° | 33.5 |
| 270° | -0.243 | -0.221 | 2.00 | 38% | 11.9° | 52.5° | 29.3 |

Mean NI is 0.046, below the 0.15 bar. With this body, even an ideal gate signal cannot steer the larva: it keeps roughly its start heading. Two things improved: speed on the 1 s path is 29-35 µm/s, inside the L1 band, and head sweeps are 49-53°.

### Why turns don't reorient (diagnostics, train seed 0, no odor)

- **Bend then release:** body only, one-sided A1-A3 bend held, then released. The heading change fully reverses on release (head +44° and trunk −18° while bent, both back to about 0° after release). Viscous ground drag is time-reversible, so bending and unbending without crawling cannot reorient the body.
- **Bend held while crawling:** body only, step-7 L1 wave on all segments.

  | bend timing | heading change |
  |---|---|
  | held 5 s during the wave | −67° |
  | held 10 s during the wave | −82° |
  | released before the wave | −30° |

  When the anterior is still bent as the wave arrives, the body follows the head.

- **Free head nodes are needed:** with `free_lateral_head_nodes = 0` the body does not reorient (about 0° in every condition), so the existing setting (2) stays. Raising the lateral drag 4-10× does not change brain-run turn angles.
- **Brain runs:** the wave is blocked during casts (SEZ-DN1). The bend decays, or the restarted wave straightens it, before the wave reaches A1-A3. Sweeps also alternate sides (2 sweeps per turn), and the alternation partly cancels.

**Next:** step 14 covers the cast-to-run handover (neuron parameters that set how long casts and waves overlap).

### 13b: brain PDM-DN chemotaxis (train seeds 0-3): FAIL

| start bearing | NI (1 s) | turns /min | turns improving bearing | turn angle | speed (1 s) | PDM-DN falling / rising |
|---|---|---|---|---|---|---|
| 0° | 0.192 | 2.62 | 38% | 23.6° | 38.6 | 6.52 / 4.38 Hz |
| 90° | 0.169 | 3.88 | 45% | 15.9° | 39.3 | 6.46 / 4.44 Hz |
| 180° | -0.415 | 3.88 | 48% | 13.3° | 39.1 | 7.60 / 5.95 Hz |
| 270° | 0.077 | 3.00 | 46% | 13.2° | 37.3 | 6.49 / 4.73 Hz |

- **NI fails.** Mean NI (1 s) is 0.006, below the 0.15 bar. Held-out seeds and shuffles were not run, as pre-registered.
- **The brain does tell odor falling from rising:** PDM-DN fires about 2 Hz more when the odor falls than when it rises.
- **Turns don't use that signal:**
  - Turns toward the odor are 38-48% of turns. L1 larvae reach 79%, and about 50% would be chance.
  - Turns do not reorient the body (median turn angle 13-24°).
- **Movement stays inside the paper bands in this assay:**
  - Speed on the 1 s path is 37-39 µm/s, at the top of the L1 band.
  - Turn rate is 2.6-3.9 /min.

## Step 14: cast-to-run handover, oracle screen (pre-registered, `handover/grid.sh`)

The SEZ-DN1 relay current sets how strongly casts block the forward wave. The cast tonic fraction sets how long cast neurons keep firing. Screen: oracle gate K 300, start bearings 90°/270°, train seeds 0-1, 120 s. Mean NI (1 s):

| SEZ-DN1 relay | cast tonic 0.5 | cast tonic 0.25 |
|---|---|---|
| 9e-10 (step 12) | -0.014 | -0.107 |
| 6e-10 | 0.133 | 0.147 |
| 3e-10 | 0.045 | **0.246** (pick) |

**14b:** the same screen with brain steering current 0 (SEZ 9e-10, cast 0.5) gives -0.053. The ORN-driven left/right steering-DN path is not the main reason the oracle fails.

A weaker SEZ-DN1 relay lets the wave keep running during casts, so the larva crawls while the head is still bent. That fits the body-only probe. The screen is small: the pick scores 0.42 at 270° and 0.07 at 90°. The pick goes to the full oracle confirmation (`handover/confirm.sh`: 4 bearings × 4 seeds, pass if NI > 0.15).

## Step 15: head touch on the MuJoCo body (pre-registered, `touch_v1/run.sh`): FAIL

`tools/run_brain_touch_mujoco.py`, held-out seeds 100-109, intact v7. Touch at 12 s for 0.5 s through two routes: the brain's touch_II_III input, and the body's anterior touch → MDN. Readout is the body centroid along the body axis, over whole wave periods.

| condition | backup (< -20 µm in 5 s) | forward resumes | median 0-5 s | median 5-15 s |
|---|---|---|---|---|
| spontaneous | 1/10 | 1/10 | +71 µm | +136 µm |
| head touch | **1/10** (criterion ≥ 5) | 1/10 | +28 µm | +55 µm |
| head touch, MDN lesion | 0/10 | 0/10 | +55 µm | +177 µm |

**Neurally the reflex works:** touch → MDN (2 spikes) → A18b and the backward-wave interneurons fire in every segment (2 waves), and forward waves drop from 6 to 2 (A27h:A1). The body slows down but does not back up. The shuffle runs were stopped: they cannot change an intact failure.

**Cause (body only):** the step-7 L1 wave played in reverse order moves the calibrated body **forward**, +108 µm per cycle against +151 for the forward wave. With isotropic drag the same reversed wave moves it backward (−38 µm).

The directional drag acts as a ratchet: it turns any length oscillation into forward motion, whatever direction the wave travels. Real larvae back up with the same muscles. Booth et al. 2023 (eLife RP87746) show that a segment's protopodium leaves the substrate while the segment shortens (swing) and is planted while it extends (stance). Traction depends on which segments are in contact, not only on the direction of motion.

The XPBD body hid this, because its anchoring was activation-driven, which is a shortcut.

## Step 16: protopodium swing traction (pre-registered, `tools/calibrate_mujoco_swing.py`): NEGATIVE (no effect)

| f (swing traction) | r 1: forward / backward (µm per cycle) | r 2 | r 3.5 |
|---|---|---|---|
| 1 (off), 0.3, 0.1, 0.03 | +49 to +51 / −37 to −38 | +103 / +43 | +151 / +108 |

Results are identical for every f, so the gate never acts.

**Why:** a contracting segment already pitches up off the substrate, and its node's contact gate is already 0. With one segment fully contracted, only the head and tail nodes keep ground drag. The MuJoCo body has a "swing" of its own: L1 segments are "picked up off the substrate, moved forward, and placed back" (Heckscher et al. 2012, L1, Fig. 2). The forward bias therefore comes from the directional drag on the stance nodes.

The rule picks f = 1, r = 1: the only eligible configs are r = 1, and they tie on stride. That pick has a forward stride of 56 µm, a third of L1, so it is not adopted. The option stays in the code, off by default.

### L1 backward-crawling reference (Heckscher et al. 2012, J Neurosci 32:12460; first instar, 200 µm agarose channels)

| | forward | reverse |
|---|---|---|
| speed range (µm/s) | 39.5-126.5 (n = 14) | 21.2-88.0 (n = 17) |
| speed mean ± SD (µm/s) | 88.7 ± 28.8 | 62.3 ± 21.3 |
| stride period (s) | 0.6-2.1 | 1.2-3.3 |

Each larva crawled faster forward than in reverse. Reverse speed is about 0.70× forward with a longer stride period, so reverse strides are not shorter than forward ones.

### Pilot (not a selection): traction magnitude

| drag scale | ratio | forward (µm per cycle) | backward (µm per cycle) |
|---|---|---|---|
| ×3 | 1 | +49 | −38 |
| ×3 | 1.5 | +60 | −30 |
| ×10 | 1 | +105 | +2 |
| ×10 | 1.5 | +91 | −20 |

The relation is not monotonic. The ground law was calibrated on one number, the forward stride, and that leaves it underdetermined.

**Plan (step 17): a multi-target traction calibration, pre-registered before it runs.** Free parameters: drag magnitude, forward:backward ratio, lateral drag. Targets:

1. forward stride: Greaney L1, 153 µm;
2. reverse wave moves the body backward, with |reverse stride| / forward stride ≈ 0.7-1.2 (Heckscher L1);
3. reorientation: a held bend while crawling turns the body (step 13 probe);
4. A1-A6 shortening rates stay inside the held-out bands.

### Step 14 confirmation (full oracle, SEZ 3e-10 / cast tonic 0.25): FAIL

| start bearing | NI (1 s) | turn rate heading up / down (/min) | turns improving bearing | turn angle | sweeps / turn | speed (1 s) |
|---|---|---|---|---|---|---|
| 0° | 0.202 | 3.00 / 5.23 | 58% | 22.2° | 4.1 | 47.0 |
| 90° | -0.182 | 5.02 / 2.99 | 39% | 17.6° | 4.3 | 41.9 |
| 180° | -0.225 | 1.08 / 4.91 | 61% | 14.6° | 4.0 | 39.5 |
| 270° | 0.051 | 1.67 / 1.56 | 50% | 15.6° | 3.7 | 38.7 |

Mean NI is -0.04, so the screen's 0.246 was sampling noise. Step 14 is negative, and the step-12 setting stays.

- **The oracle still modulates turn rate:** turns happen 3-5× more often when the larva heads down the gradient (0° and 180° starts).
- **Turns still don't reorient** (15-22°).
- **Movement drifts out of the paper bands with the weaker relay:** sweeps per turn rise to about 4, and speed to 39-47 µm/s.

Reorientation remains the bottleneck, and it depends on the ground law (step 17).

## Step 17: multi-target traction calibration (pre-registered, `tools/calibrate_mujoco_traction.py`): NEGATIVE for this ground law

The grid is 3 drag magnitudes × 4 forward:backward ratios × 2 pitch stiffnesses, 24 configs. The full table is in `data/local/mujoco_body/calib_traction.json`. Selected rows:

| m | r | pitch | forward (µm per cycle) | reversed wave | reverse / forward | held-bend turn |
|---|---|---|---|---|---|---|
| 1 | 1 | 0.1 | 50.4 | **−38.0** | 0.75 ✓ | −49° ✓ |
| 3 | 1 | 0.1 | 49.2 | **−38.1** | 0.77 ✓ | −91° ✓ |
| 3 | 1.5 | 0.1 | 59.7 | −30.0 | 0.50 | −67° |
| 10 | 2 | 0.1 | 85.5 | −20.7 | 0.24 | −83° |
| 1 | 3.5 | 0.1 (current) | 150.6 | +107.8 ✗ | — | −21° |
| 3 | 3.5 | 0.46 | 130.5 | +103.8 ✗ | — | −46° |

Only r = 1 meets T2 (reversed wave backward, ratio 0.7-1.2) and T3 (turn ≥ 30°). The rule picks m 1 / r 1 / pitch 0.1. Its shortening rates stay inside the held-out bands (6/6), and bend capacity is 62°.

**Not adopted:** its forward stride is 50 µm, a third of L1's 153 µm. The pre-registration set no tolerance on T1. That was an oversight, and the pick is reported as found rather than adopted. The current law stays.

**Why the law can't meet T1 and T2 together:** Greaney L1 segments shorten by about 61 µm per contraction (rest length × amplitude, T3-A7: 47-64 µm). The L1 stride is 153 µm, about 2.5×. Peristalsis without slip moves the body one segment shortening per wave, and r = 1 sits right at that limit (50 µm). The extra 1.5× must come from one of two places:

- **Forward sliding:** low forward drag lets the extending anterior slide forward. This is the current r = 3.5. The same asymmetry makes any wave, including a backward one, drive forward motion.
- **The visceral piston:** Heckscher et al. 2012 (L1) split each stride into a piston phase and a wave phase. In the piston phase "the head, tail, and gut translocate" while "most abdominal segments remain planted". In the wave phase "the head and tail anchor while a body wall wave moves each abdominal segment". The body has no gut and no head/tail anchoring structures (mouth hooks, posterior processes), so it cannot produce a piston phase.

L1 larvae crawl forward with 2.5× strides and also back up (reverse speed 0.70× forward). A purely velocity-direction ground law cannot do both.

**Next (step 18), to design before any calibration:**

- the piston phase: a visceral mass coupled to the body wall, and head/tail anchoring with its timing;
- traction whose polarity depends on the segment's own state. Booth et al. 2023 describe the protopodium heel-toe pattern, and the larval stage of that study still has to be checked against L1.

Literature first (Heckscher 2012 Fig. 2-3, Booth 2023), then a pre-registered body-only test against all of T1-T3.

### Step 18 design notes: Heckscher et al. 2012 (L1), stride phases and anchoring

Quotes are from the text. Displacement values appear only in figures (Fig. 2C, 3C, 4A).

**Piston phase (0-25% of the stride):**

- "rapid movement of the head, gut, tail and centroid in the direction of the crawl".
- "both the visceral piston and wave phase began as the tail moved forwards", with "shortening of tail musculature".
- Gut speed correlates with tail speed (r = 0.67) and anticorrelates with A4 speed (r = −0.39). Gut speed peaks at 0-25% of the stride, A4 speed at 50-75%.

**Head anchor:** "contraction of external head muscles move the mouth hooks to a more anterior location where they act as a point of anchorage". The head motion "was not merely passive".

**Wave phase:** "the head and tail anchor while a body wall wave moves each abdominal segment". Each segment is "picked up", moved and replaced. The tail anchor mechanism is not described.

**Reverse crawling:**

- The wave runs from head to tail.
- "if the adjacent posterior segment was anchored to the substrate, shortening of A4 would move segment A3 toward the tail. This is what occurs during a reverse crawl."
- Both phases are seen in reverse crawls: gut-tail r = 0.56, gut-A4 r = −0.41.
- Muscle order differs between directions. Forward: V-D latency 0.05 s, V-L 0.85 s. Reverse: V, then D, then L (V-D 0.35 s, V-L 0.51 s).
- Intersegmental phase lag: 12% of the stride forward, 10% in reverse.

**What the model lacks:**

1. A gut (visceral mass) that moves relative to the body wall.
2. Mouth-hook anchoring driven by head muscles. The snapshot covers A1-A6 body-wall motor neurons only; mouth hooks are driven from the SEZ.
3. Direction-specific anchoring, so that whichever segment is next to the moving one is planted.

Item 3 points to traction from contact state (lifted vs planted) rather than from velocity direction. The step-16 lift already exists, so the remaining piece is lower friction anisotropy plus a stride source: the piston, or the head/tail anchors. A body-only feasibility test comes first: does a gut mass plus isotropic drag reach 153 µm forward and back up?

## Step 18 pilots (not selections): the motor pattern decides direction, not the ground law

1. **Hydrostatic coupling** (`hydrostatic_scale`, off by default): a volume-deficit pressure that pushes every segment to extend. It **shortens** the stride: at r = 1, forward/backward is +25/−8 µm (scale 0.3) and +6/−7 µm (scale 3). Total-length conservation opposes the contraction itself, while real segments widen when they shorten. Dropped.

2. **Strong isotropic grip** (drag ×30-100): the simulation becomes unstable at ×100, pitch 0.46. Results swing with pitch stiffness: at pitch 0.1 the reversed wave goes forward, at pitch 0.46 it goes backward. Which nodes touch the ground decides the outcome.

3. **Direction-specific dorsal/ventral timing** (Heckscher 2012, L1: D lags V by 0.05 s forward and 0.35 s in reverse; the L group is absent in this body):

   | drive | current body (r 3.5) | r 1 |
   |---|---|---|
   | forward wave, D +0.05 s | **+171.8 µm per cycle** | +85.7 |
   | reverse wave, D +0.35 s | **−40.5** (backward) | −114.8 |
   | reverse wave, D +0.05 s | +122.6 (forward) | −21.3 |

   With the L1 group timing, the current body crawls forward at about the L1 stride (153 µm) and also backs up. The ground law is not the blocker: muscle-group timing sets which segments lift and grip. The reverse/forward ratio is 0.24 at r 3.5 (L1 about 0.7-1.2), so traction still needs checking, but now under the right drive.

4. **What the neural model sends:** brain-driven run, seed 100, head touch at 8 s. The dorsal and ventral group activations of A3 and A5 are identical at every sample, in forward and backward waves alike. The axial motor layer moves a whole segment as one unit, so it cannot produce the lags L1 larvae use.

**Revised step 18:** give the axial motor layer group-specific timing through the connectome. Zarin et al. 2019 describe premotor neurons with different targets among motor-neuron groups and the resulting recruitment order in forward and backward crawling. The step-15 touch battery is then rerun, and body-only tests use the Heckscher timing from here on.

## Step 19 plan: the A1 premotor-to-motor microcircuit from the L1 EM snapshot

**What the snapshot holds** (`data/local/.../compiled/l1em_connectome_v0.json`; source sets Zarin, Mark et al. 2019, Fushiki 2016, Heckscher 2015, Zwart 2016):

- 79 body-wall motor neurons in a1/a2, including LT1-4 (MN21-24), LO1, VA1-3, the U/RP families and aCC.
- 205 presynaptic partners making 7,080 synapses onto them. The largest are A31k, A26f, A27h, A03a1/a3/a5, A01c1, A18j, A27l, A19l and A18b.

**Raw wiring already separates the directions:**

- A27h_a1l (forward premotor) → mostly ventral motor neurons: VO4-6 (14 synapses), RP5, MN28, VL1, VO4/5, RP1, RP3.
- A18b_a1l (backward premotor) → mostly dorsal motor neurons: aCC/DA1 (11 + 3), RP2/DA2 (7), U2/DO2 (6 + 6), U1/DO1, MN19.

**Plan, pre-registered before it is built:**

1. **Network:** a LIF model (Shiu canonical parameters, transmitter signs from the compiled data) of the A1 premotor set plus the motor neurons.
2. **Drive:** the forward direction is driven through A27h_a1 and the backward direction through A18b_a1. Each receives the spike trains of the existing reduced chain (A27h / A18b nodes), so the segment wave stays as it is and only the within-segment timing comes from the connectome.
3. **Prediction (no fitting):** motor-neuron group onset lags against Heckscher 2012 (L1). Forward: D lags V by 0.05 s, L by 0.85 s. Reverse: D by 0.35 s, L by 0.51 s. The criterion is the sign and order of the lags in each direction.
4. **Controls:** three degree-preserving shuffles of the premotor → motor neuron edges.
5. **If the timing matches:** the microcircuit replaces the segment-uniform A27h/A18b → motor neuron synapses. A1 wiring is copied to A2-A6 by homology, as Zarin 2019 assume. Then the touch battery (step 15) and the oracle chemotaxis test (step 13a) are rerun.

**Body:** LT muscles (MN21-24 targets) are not in the force atlas. They are needed for Heckscher's L group, so they are a follow-up item.

## Step 19 result: the A1 wiring alone does not predict the reverse muscle order (negative)

`tools/a1_microcircuit_timing.py`, pre-registered in its docstring. Network: 62 a1 motor neurons plus their 207 presynaptic partners from the L1 EM snapshot, Shiu LIF. 54 of the premotor signs are unknown and are sampled per seed. Drive: A27h_a1 (forward) or A18b_a1 (backward). Seeds 100-109.

- **v1 (Shiu weights): inconclusive.** Two driven premotors do not recruit the motor neurons. Group rates are 0.6-2 Hz, at background level.
- **v2 (global gain g picked blind to the groups):** g = 16, the first gain at which the pooled motor-neuron rate is ≥ 20 Hz under both drives.

| network | forward D − V onset | backward D − V onset | (a) fwd V first | (b) bwd V first | (c) lag larger bwd |
|---|---|---|---|---|---|
| intact | +1.5 ms | **−76 ms (D first)** | yes | **no** | no |
| null 1 | −43.5 | +9.5 | no | yes | yes |
| null 2 | −45.5 | −31.3 | no | no | yes |
| null 3 | −31.0 | −24.0 | no | no | yes |

Heckscher 2012 (L1) shows V → D → L in both directions. The intact wiring puts V before D in forward waves only; every null puts D first in forward waves. Under A18b drive the wiring recruits dorsal motor neurons first, which matches the raw count (A18b_a1 → aCC, RP2, U1, U2). The test is limited in three ways:

- only one premotor type is driven per direction;
- a fifth of the signs are unknown;
- the LIF latencies are in milliseconds, not the hundreds of milliseconds seen in larvae.

**Result:** the wiring does not supply the reverse order, so the connectome replacement in plan item 5 is dropped.

**Step 19b:** the L1 group timing goes into the reduced axial motor layer as literature-derived synaptic delays. Premotor → dorsal motor-neuron synapses (targets all DL/DO, 10 motor neurons per side per segment) get +0.05 s in forward and +0.35 s in backward waves (Heckscher 2012). The parameters are `forward_dorsal_motor_delay_s` and `backward_dorsal_motor_delay_s`, 0 by default, set with `--axial-param`. These are synaptic delays inside the neural layer, not rules on the body. The existing transverse-group delays act only on LT/DT/SBM motor neurons, whose muscles the MuJoCo body does not model. That is why dorsal and ventral muscles were co-active in step 18.

The step-15 touch battery is rerun with these delays (`touch_v2/run.sh`, same criteria).

**Step 19b implementation note.** Adding the delay to dorsal excitation alone silences dorsal muscles in backward waves. The 0.35 s excitation arrives while the Canon-A18g relaxation inhibition (0.30 s) is active. The delay therefore shifts the dorsal motor neurons' whole input: A27h and GDL in forward waves, A18b, Ifb-Bwd and Canon in backward waves. Onset moves and the contraction window stays the same. `tests/test_axial.py` checks dorsal onset 0.35 s after ventral in backward waves, and no gap with the default settings. The first `touch_v2` launch was stopped before any result appeared, and the amendment is recorded in `run.sh`.

**Pilot (not a selection): axial circuit alone, no brain.** One run per condition. Anterior touch at 1 s gives MDN → two A18b backward waves. Centroid displacement along the body axis at 12 s: dorsal delays off, **+114 µm** (forward, the old ratchet); dorsal delays on, **−52 µm** (backed up). With the delays on, the centroid first moves forward (+56 µm at 3 s) and then reverses.

## Step 19b result: touch battery with L1 group timing, intact FAIL (`touch_v2`)

| condition | backups (< −20 µm in 5 s) | forward resumes | median 0-5 s (µm) | median 5-15 s (µm) |
|---|---|---|---|---|
| spontaneous | 1/10 | 0/10 | +59.7 | +124.8 |
| head touch | **1/10** | 1/10 | +28.8 | +37.9 |
| head touch, MDN lesion | 1/10 | 0/10 | +45.6 | +87.2 |

- Forward crawling survives: the pre-touch 5 s median is +97.6 µm (step 15: +125.1).
- Touch fires MDN twice (two backward waves) and halves the forward travel in the next 5 s, but the body does not back up past the −20 µm threshold.
- The backup criterion fails (1/10 against ≥ 5/10), so the shuffles were stopped after shuffle 1 had started. Specificity is only tested when the intact model passes.

**Why:** at the current ground law, a backward wave with the L1 timing moves the body −40 µm, while a forward wave moves it +172 µm. Two backward waves cannot outweigh the forward wave that is already under way when the touch arrives.

**Next (step 20):** recalibrate traction with the group timing as the drive. Step 17 used co-active D/V and nothing passed. The step-18 pilot at r = 1 gave +86 forward and −115 backward, so a passing setting looks reachable.

## Step 20 result: traction under L1 group timing, NEGATIVE (`tools/calibrate_mujoco_traction_dv.py`)

Forward / backward stride in µm per cycle, with the reverse/forward ratio in brackets. Pitch is 0.1. **Bold** marks settings that pass T2 (ratio 0.7-1.2); no setting reaches T1 at the same time.

| m \ r | 1 | 1.25 | 1.5 | 2 | 2.5 | 3.5 |
|---|---|---|---|---|---|---|
| 0.5 | 59/−157 (2.67) | 76/−137 (1.80) | 94/−119 (1.26) | **126/−91 (0.72)** | 149/−69 (0.46) | 181/+21 |
| 1 | 86/−115 (1.34) | **104/−98 (0.95)** | **119/−91 (0.76)** | 138/−75 (0.55) | 151/−61 (0.41) | 172/−41 (0.24) |
| 2 | **105/−120 (1.15)** | **114/−111 (0.97)** | **124/−101 (0.81)** | 140/−80 (0.57) | 156/−63 (0.41) | 179/−31 (0.17) |
| 3 | **111/−101 (0.91)** | 121/−78 (0.65) | 127/−68 (0.54) | 140/−74 (0.53) | 155/−58 (0.37) | 173/−37 (0.21) |

- **Turns:** a held left A1-A3 bend turns the body by −18 to −76°. T3 passes in 21 of 24 settings; it fails only at m 0.5, r ≥ 2.
- **Trade-off:** the forward:backward drag ratio sets both strides at once. Every setting with forward stride in the L1 band (≥ 140 µm) has ratio ≤ 0.57. Every setting with a ratio of 0.7-1.2 has forward stride 104-126 µm, 18-32% below the L1 median.
- **What closes the gap:** a mechanism that adds stride in forward crawling only. Heckscher 2012 (L1) names one: mouth-hook anchoring by head muscles in the forward piston phase. It is neural, driven from the SEZ, and the body has no such mechanism.

**Step 21 plan:** literature and snapshot first. Find which L1 neurons drive the mouth hooks during forward crawling, and whether the snapshot holds them. Only then build a neurally driven head anchor and pre-register its test.

### Step 21, snapshot check: mouth-hook motor neurons

- **Present:** mouth-hook elevator (MHE-A/B/C) and depressor (MHD-A/B/C) motor neurons on both sides, maxillary nerve, Miroschnikow et al. 2018.
- **Inputs barely reconstructed:** the 12 motor neurons receive 64 synapses from 22 partners in total. The largest partners are "Premotor for PaN + MN" (14), a thoracic local interneuron, T19v_t1 and SEZ-IN-A04. Only 9 of those synapses come from neurons in the brain LIF model.
- **Consequence:** the snapshot cannot supply a connectome-driven mouth-hook rhythm. A mouth-hook anchor has to be a derived, documented coupling, in the same class as the thoracic homologs of PR #59.

**Design for pre-registration (not run yet):**
1. **Effector:** a head-node anchor. MHD (depressor) activation raises the head node's resistance to backward sliding, so the hooks are engaged.
2. **Drive:** a derived synapse from the anterior-most forward premotor (A27h:A1) to MHD, so the hooks engage when the forward wave reaches the head. This matches Heckscher 2012: the head anchors while the next wave runs.
3. **Direction specificity:** backward waves (MDN → A18b) have no MHD drive, so reverse crawling is unchanged.
4. **Test:** the step-20 targets, with ground settings restricted to the T2-passing set. The rule is fixed before running.

## Step 21 result: mouth-hook anchor + ground, ELIGIBLE (`tools/calibrate_mujoco_mouth_hook.py`)

The pre-registered rule picks **m 2, r 1.5, anchor scale 3, window W2**: forward +142.4 µm per cycle (T1 band 140-179.5), backward −101.3 (ratio 0.71), held-bend turn −67°. Three settings were eligible, all at m 2, r 1.5, window W2.

- **Margins:** forward and the ratio both sit close to the lower edges of their bands.
- **Rejected alternative:** m 0.5, r 1.25, scale 30, W1 reaches forward 153.5 and ratio 0.89, but it fails T3 (turn −25°).
- **Instability:** at m 2, window W1 is numerically unstable (forward −300 µm, head slip > 600 µm per cycle). The picked W2 setting is stable (head slip 67 µm).

**Neural drive (step 21b):** `motor:SEZ:MHD` is an LIF neuron in the axial circuit, enabled when `mouth_hook_motor_current_a` > 0. Its synapses from A27h of A4-A2 are derived. Each MHD spike re-excites the hook channel, which then decays over one intersegmental delay (0.59 s). The hooks engage while a forward wave passes A4 → A2 and release near A1, which reproduces window W2. MDN/A18b backward waves do not reach MHD. A test checks that MHD fires in forward waves only.

**Brain-free check (not a selection, 12 s):**
- anterior touch: two backward waves, **−142 µm**, MHD silent;
- posterior touch: two forward waves, +176 µm with the hook off, **+199 µm** with it on.

The brain-driven touch battery runs on this body as `touch_v3/run.sh`, with the step-15 criteria unchanged.

## Step 21b result: touch battery on body v1.1 (`touch_v3`), FAIL, and a body defect

| condition | backups | forward resumes | median 0-5 s (µm) |
|---|---|---|---|
| spontaneous | 3/10 | 1/10 | +20.1 |
| head touch | **5/10** | 3/10 | **−29.6** |
| head touch, MDN lesion | 4/10 | 2/10 | −2.8 |

- Head-touch backups pass for the first time (step 15: 1/10, touch_v2: 1/10). The spontaneous criterion (≤ 2/10), the lesion criterion (≤ 2/10) and the resumption criterion (≥ 5/10) fail.
- Some displacements are implausible: −895 µm and −797 µm in 5 s, against a body length of about 1.3 mm.
- Shuffle 1 "backs up" 9/10 with a median of −342 µm.

**Defect:** I traced seed 104 (head touch) at half the MuJoCo timestep and got the same events, so they are not integration error.

- At 14.5 s only the head and tail nodes touch the ground, and the mid-body arches about 90 µm above rest. The body then slides across the substrate at > 1 mm/s for about 1 s.
- The cause is in the body model. The MuJoCo `adhesion` actuators (1e-5 N per pad) pull only while a pad is in contact. A small arch therefore removes both adhesion and ground drag from the mid-body nodes.
- Under the body-only calibration drive, the median number of nodes in contact is 2 of 13 (≤ 2 for 71-74% of the time), and the highest node rises 50-110 µm above rest. Every traction calibration from step 11 to step 21 ran on a body gripping at its ends.

The touch_v3 shuffles and the queued oracle run (`chemo_v11`) were stopped, because results on this body cannot be interpreted.

**Fix (body v1.2, step 22):** the water-film bridge keeps pulling a node down while it is within 20 µm of its rest height (`adhesion_n_per_node`, `adhesion_capture_m`). The force is fixed at 1e-5 N, the existing per-pad value and close to surface tension × wetted perimeter (1.4e-5 N).

Pilot at the step-21 pick (not a selection):

| | v1.1 | v1.2 (adhesion 1e-5 N) | v1.2 (adhesion 3e-5 N) |
|---|---|---|---|
| median nodes in contact | 2 | 10 | 12 |
| forward (µm per cycle) | +142 | +118 | +75 |
| backward (µm per cycle) | −101 | −29 | −24 |
| held-bend turn | −67° | +7° | +7° |

The ground law is recalibrated on the grounded body, with grounding as a fourth target (T4). The grid and rules are pre-registered in `tools/calibrate_mujoco_v12.py`.

## Step 22 result: body v1.2 (grounded) calibration, NEGATIVE (`tools/calibrate_mujoco_v12.py`)

Adhesion within the 20 µm capture range keeps the body grounded in forward runs: median 10 nodes in contact, lift 2.7 µm. No setting passes:

- **T3 fails everywhere.** A held left A1-A3 bend changes the heading by +3 to +15°, the wrong direction and well under 30°.
- **T4 fails in every backward run.** The median is 7 contacts and the body lifts about 50 µm.
- **T1 and T2 still trade off.** Forward 140-180 µm comes only at r 3.5, where reversed waves move the body forward. A ratio of 0.7-1.2 comes only at r 1, where forward is 77-101 µm.
- **Swing traction and the mouth hook change little.** f 0.1-1 moves the forward stride by ≤ 5 µm. Hook scale 10 adds about 10 µm.

**Pilots after the grid (not selections; m 1, r 1, f 1, no hook):**

1. **Lateral drag** 1, 3, 10, 30 × base: turn +6.3, +5.5, +3.7, +2.7°; forward unchanged at +81 µm.
2. **Source of the backward lift:** with the reverse dorsal lag at 0.35 s the body lifts 51 µm (7 contacts) and moves −65 µm. With the lag at 0 it stays grounded (lift 1 µm, 11 contacts) and moves −52.5 µm. In steps 18-21, part of the backing up came from this arch.
3. **Bend capacity on the grounded body:** a one-sided A1-A3 contraction reaches 60° after 2 s (lifted body: 62°). The bend forms, but crawling while bent does not reorient the body. Over 4 cycles a forward stride of about 80-150 µm covers less than half of the 1.3 mm body, so the mid-to-tail heading cannot change much. The −67° turns on the lifted body most likely came from sliding on two contact points.

**Conclusion:** the ground-law family used since step 7, direction-gated viscous drag, has failed on a physically grounded body for stride, backing up and reorientation together. Several earlier positives (steps 18-21) were produced by the lift-off defect. Another grid over this family is not justified.

**Step 23:** literature first. Take the ground-contact law, and the turning and backing-up readouts, from published larval body models (Loveless et al. 2019; Sun et al. 2022; Pehlevan et al. 2016) and from L1 kinematics. Pre-register a test only after that.

## Step 23: literature ground law (review) and the symmetric stick-slip body

**Review of published larval body models** (sources and quotes in the session notes; the main points are below).

- **Loveless, Lagogiannis & Webb 2019 (PLoS Comput Biol):** a planar chain with Coulomb friction. It is the only published model that crawls both forward and backward, and it does so with one roughly symmetric law: "If friction is too strongly anisotropic, then locomotion can only occur in one direction regardless of the direction of wave propagation." Net forward force comes from having few segments moving at once.
- **Sun et al. 2022 (BMC Biol):** stick-slip friction, F_f = 0.05 mN per L3 segment and µ_bf = 10. "Crawling speed did not change even when µ_bf equalled 1": asymmetry is worth about 10% of speed. The model is forward-only.
- **Pehlevan, Paoletti & Mahadevan 2016 (eLife):** symmetric friction that vanishes on contracting segments, which are "lifted off the ground". The predecessor model (Paoletti & Mahadevan 2014, asymmetry 10) moved forward only.
- **Booth et al. 2023 (eLife):** protopodia leave the substrate in swing. Vertical forces are 1-7 µN per protopodium (L2), and a water film adheres the animal to the substrate.

**What this means for the model:**

- Steps 7-22 used direction-dependent viscous drag, the law that the literature says locks locomotion into one direction.
- Symmetric linear drag gives no net motion, so the law needs stick (rate-independent friction) or contact switching.

**Stick force scale:** Sun's friction-to-muscle-force ratio (0.05 / 6.7 mN) × this body's 0.91 mN gives 6.8 µN per node. That agrees with Booth's 1-7 µN.

**Pilots (not selections; symmetric r = 1, stick coefficient 1 N s/m, adhesion 1e-5 N):**

| stick force | forward (µm per cycle) | backward, reverse dorsal lag 0.35 s | backward, no lag | backward, lag 0.05 s |
|---|---|---|---|---|
| 2 µN | +148 (f 1), +166 (f 0.1) | −38 / −41 (arched ~50 µm) | −149 / −158 (grounded) | −85 / −104 |
| 7 µN | +147 / +155 | −18 / −16 (arched) | −100 / −143 (grounded) | −32 / −97 |
| 20 µN | +127 / +128 | −14 / −12 (arched) | | |

Under a symmetric law the L1 stride band and backing up both come from wave direction alone, as Loveless found. Heckscher's 0.35 s reverse V → D lag arches the grounded body. This points to the body's dorsoventral muscle geometry, which is untested. The lag is therefore a factor in the step-23 grid, not dropped. Pre-registered in `tools/calibrate_mujoco_v13.py`.

## Step 23 result: body v1.3, PASS (`tools/calibrate_mujoco_v13.py`)

Eight settings are eligible. All of them have swing traction 0.1 and no dorsal lag.

- **Pick (pre-registered rule):** stick force 7 µN (the literature-anchored value), r 1 (symmetric), swing traction 0.1, no dorsal lag.
- **Forward:** +157.0 µm per cycle (Greaney L1 median 153.2).
- **Backward:** −143.1 µm (reverse/forward ratio 0.91).
- **Grounding:** median 11 nodes in contact and lift ≤ 1 µm, in both directions.
- **Held-bend turn:** +9.8° (reported, not a criterion).

**The Heckscher reverse lag:** every setting with the 0.35 s reverse lag fails T2. Backward is −14 to −42 µm because the body arches about 50 µm. The model can match the L1 reverse stride, or it can match the L1 reverse muscle timing, but not both. The likely cause is the body's dorsoventral muscle geometry (pitch moment arms), which has never been checked against data. This is recorded as open. The step-19b delays stay in the code but are off.

**Brain-driven touch battery on body v1.3:** `touch_v4/run.sh`, step-15 criteria unchanged.

## Step 23b result: touch battery on body v1.3 (`touch_v4`), FAIL

| condition | backups | forward resumes | median 0-5 s (µm) | median 5-15 s (µm) | slides > 500 µm/s |
|---|---|---|---|---|---|
| spontaneous | 1/10 | 1/10 | +32.7 | +83.9 | 0 |
| head touch | **0/10** | 0/10 | +13.7 | **−12.9** | 0 |
| head touch, MDN lesion | 2/10 | 1/10 | +33.9 | +60.1 | 0 |

- **The body defect is gone.** Every run's maximum centroid speed is ≤ 180 µm/s.
- **Touch changes the motion, but too late and too little.** The 5-15 s displacement turns negative (−12.9 µm, against +83.9 spontaneous), but no run crosses −20 µm in the first 5 s.
- **Brain-driven forward crawling is slow.** The pre-touch median is 29.6 µm per 5 s; the body-only drive gives +157 per 5 s cycle.
- **Brain-free on this body** (axial chain only, not a selection): anterior touch moves −57 µm by 4 s and −164 µm by 12 s; posterior touch moves +300 µm in 15 s.

**Seed 100 trace (head touch):**

- **Neural events:** MDN and Pair1 fire at 12.0 s and 14.1 s, and each A18b backward wave reaches A6 about 3 s later. No forward wave restarts before 24 s, so forward resumption fails.
- **Body over the same window:** the centroid moves +28 µm forward while the two backward waves run.

**Diagnosis:**

1. **Waves collide.** A forward wave had started 0.13 s before the touch (A27h:A6 at 11.87 s). Pair1 stops its later segments, but the posterior segments were already contracting when the reverse wave started at A1.
2. **Non-wave activity moves the body.** Between 10 and 12 s, before the touch, the body moved 40 µm backward. Casts (one side of A1-A3 held at 0.8-1.0 for about 4 s from 15 s) and tonic anterior activity also move it. The symmetric ground does not convert this activity into forward motion, as the old asymmetric drag did. The brain loop's casting therefore now decides net displacement, in either direction.

**Next:**

1. The oracle chemotaxis test on body v1.3 (`chemo_v13`, pre-registered) runs now. It is the functional test of casting and turning on this body.
2. Touch: analyse all seeds for the phase of the ongoing forward wave at touch time. The L1 literature says a head touch during crawling stops the forward wave and reverses (Kernan / Titlow), so a fixed 0-5 s readout favours touches that arrive between waves. Any change to the readout is pre-registered first.

## Step 24 (exploratory, not a selection): why touch_v4 failed

Ten runs logged spikes and trajectories: seeds 100-104, spontaneous and head touch at 12 s, 30 s each. These runs were accidentally made **without the cast body**, so there was no casting.

- **Without casting, the brain-driven crawl has L1 timing.**
  - The brain sends A27h:A6 bursts at about 1 Hz. One in four or five starts a wave that propagates, at 0.6 s per segment, so a wave takes ~2.8 s from A6 to A1.
  - Complete waves come every 5-7 s. Greaney's L1 cycle median is 5.0 s.
  - Displacement is about +100 µm per 5 s.
  - The slow brain-driven crawl in touch_v4 (+30 µm per 5 s) therefore comes from casting, not from the wave.
- **The reverse response is late.**
  - MDN fires twice in every head-touch run. The second spike comes ~2.1 s after the first, through recovery:A6 → MDN.
  - Displacement from 12 to 17 s is −5 to +15 µm. From 17 to 27 s it is −55 to −69 µm in four of five seeds.
  - The first backward wave collides with a forward wave already in flight. Forward waves had started 0.1-1.9 s before the touch, so the net displacement is about 0. The second backward wave moves the body back.
  - The 5 s readout from step 15 is one L1 cycle, so it cannot see this. That is the basis for touch_v5, which uses windows two cycles long and is pre-registered as an amendment.
- **Forward waves do not restart.**
  - After a head touch, A27h:A6 stays silent for 18 s or more in all five seeds, although its brain input continues (it is even higher).
  - The cause is the Pair1 gate: a fitted τ of 4 s at 4 nA, re-triggered by the second MDN spike. At gate e^-2 its inhibition is still above the bridge drive.
  - This is the next neural target: the Pair1 duration is fitted, not measured.

**touch_v5 amendment, written before any run:**

- **Change:** Pair1 τ is set to 2 s.
- **Why:** 2 s was selected earlier under a pre-registered rule on train seeds (`docs/L1_NERVE_CORD_TOUCH_ORN_REST_M4_V0.md`). It was wired only into `run_brain_body_crawl.py`, so every MuJoCo touch run through touch_v4 used the 4 s default by omission. This applies the existing selection; it is not a new fit.

## Step 24 result: oracle chemotaxis on body v1.3 (`chemo_v13`), FAIL

Mean NI = −0.018; the pass threshold is > 0.15.

| bearing | NI |
|---|---|
| 0° | +0.43 |
| 90° | −0.04 |
| 180° | −0.48 |
| 270° | +0.01 |

The larvae keep their starting heading, so the oracle casting does not reorient this body.

**Diagnosis:** step 23 made the ground symmetric fore-aft. It also, unasked, made lateral stick equal to axial stick. In the published Loveless model code (`janeloveless/mechanics-of-exploration`, `neuromech/model.py`), friction magnitude depends on the angle between the velocity and the body axis, so lateral and axial friction differ. That code also anchors the end nodes with high friction (100 against 5).

**Step 25** (`tools/calibrate_mujoco_v14.py`, pre-registered): lateral stick scale {1-32} × 7 µN on body v1.3. The criteria are T1, T2 and T4 kept, plus T3 turn ≥ 30°. The pick is the smallest eligible scale. If one is eligible, the oracle chemotaxis test runs next on it.

## Step 25 result: lateral stick strength, NEGATIVE (`tools/calibrate_mujoco_v14.py`)

- **Turn is flat:** 9.8-10.8° at every lateral cap scale from 1 to 32. Forward and backward are unchanged at +157 / −143.
- **Exploratory probes:**
  - A lateral stick coefficient of 1-100 N s/m gives 9.8-11.3°.
  - Giving the head nodes lateral friction (`free_lateral_head_nodes` 0) gives 5°.
- **Trace of the held bend:** the head swings about 35°, and the tail counter-rotates about 15°. On release the bend relaxes back about the middle, with every node in stance.
- **Why friction alone cannot do it:** a chain on a symmetric substrate changes heading only if the friction distribution differs between bending and unbending.
- **Step 26:** in L1 the head sweeps while peristalsis pauses (Lahiri 2011). Crawling then resumes with the mouth hooks as an anchor (Heckscher 2012). The new mouth-hook lateral anchor is tested with a cast-then-crawl turn readout (`tools/calibrate_mujoco_v15.py`, pre-registered).

## Step 26 result: mouth-hook anchor plus cast-then-crawl, NEGATIVE (`tools/calibrate_mujoco_v15.py`)

| hook scale | run heading after the cast | forward / backward |
|---|---|---|
| 0 | 13.4° | 157 / −143 |
| 3-100 | 14.7-14.8° | unchanged |

**Exploratory probes, all on the cast-then-crawl turn; none is a selection:**

| change | turn |
|---|---|
| bend stiffness 0.03 | 17-18° |
| bend stiffness 0.01 | −2 to +6° |
| bend damping τ 2 s | 15-17° |
| full lateral traction during swing (new `swing_lateral_traction_fraction`) | 15-16° |
| lateral friction at the head nodes | 4-6° |
| lateral friction ×5 (coefficient and cap) | 6° |
| lateral friction ×30 (coefficient and cap) | −4 to +2° |

**Trace with the hook off:**

- The 2 s cast reaches +34° at head and thorax, +10° mid-body and −5° at the tail.
- Over three crawl cycles the head swings back to +15° while the tail comes round to +13°. The body settles near the mean of its bent shape and does not follow the head.
- More lateral friction lowers the turn, because it shrinks the cast itself.

**Brain-driven oracle runs (chemo_v13):** head sweeps reach 40-60°, yet heading changes per turn are 0-7°.

**Conclusion:** turning on this body is limited by how a bent body converts into a new heading, not by any one friction value. This needs the same literature-first approach as step 23: how published larval models and data produce reorientation after a head sweep.

## Step 27: turning literature review and body capacity for an L1 turn

### Review: how a head sweep becomes a heading

**Lahiri et al. 2011** (PLoS One; L2 imaging, L1/L2 behaviour)
- Head sweeps are "centered on the A1 segment". T3-A3 bend.
- For sweeps under 90° the bend "gradually propagates posteriorly, starting from the initial bend at T3-A3", about 2 more segments per wave.
- After 3-4 waves "the entire larva has made its way around the bend".
- For larger bends the first wave starts near the bend.

**Berni 2015** (Curr Biol, L1)
- Thoracic segments generate the turning asymmetry (T2-A2).
- The asymmetry "is propagated posteriorly through a descending pathway as the movement progresses".

**Luo et al. 2010** (J Neurosci, L1)
- "The final orientation of the head at the end of the turning event corresponds to the direction of the subsequent run."
- About 1.5 head sweeps per turn.

**Published 2D models**
- **Davies 2015 and Wystrach 2016:** kinematic. Body alignment to the head is imposed; Wystrach "does not capture the straightening of the body bend".
- **Loveless 2019:** angle-dependent Coulomb friction with passive bends. Turns are chaotic exploration, not steering.
- **Pehlevan 2016 and Sun 2022:** 1D.

**Consequence:** in L1 the bend is held and handed back along the body by successive waves. Our body and brain release it when crawling resumes. That is the step 24-26 failure.

### Step 27 test

`tools/calibrate_mujoco_turn_v16.py`, pre-registered, body-only. It tests whether body v1.3 turns when driven by the Lahiri pattern:
- a 2 s cast;
- then a 3-segment left bend window that moves posteriorly at k {1, 2, 3} segments per cycle, at amplitude {0.5, 1}.

**Targets**
- Run heading ≥ 30°.
- Within 15° of the cast head angle (Luo 2010).
- Stride ≥ 0.5 × 157 µm.

Making the brain produce this pattern is a later step. The asymmetry would be gated posteriorly by each wave (Berni's descending pathway).

### Step 27 result: NEGATIVE, but the handoff helps

| bend handed back at k segments per cycle, amplitude a | run heading (cast head 35.1°) | stride |
|---|---|---|
| k 1, a 0.5 | **23.3°** (T5 passes: within 15° of the head) | 100 |
| k 1, a 1.0 | −9.4° | 44 |
| k 2, a 0.5 | 19.6° | 124 |
| k 2, a 1.0 | 13.6° | 95 |
| k 3, a 0.5 | 15.4° | 138 |
| k 3, a 1.0 | 16.0° | 124 |

No setting reaches 30°.

- **The handoff raises the turn.** The best setting turns 23° against 13-15° with the bend released (step 26). It converts 66% of the cast.
- **The cast itself is small.** The 2 s body-only cast reaches only 35°. Brain-driven sweeps reach 40-60°.
- **Open:**
  1. **Thoracic segments.** They are passive in this body; Berni 2015 puts the turning asymmetry in T2-A2.
  2. **Cast size.** The cast amplitude is capped by bend stiffness 0.1, a step-11 upper bound.
  3. **Readout.** The 30° absolute threshold is tested against a 35° cast; T5 (follow the head) is the physical criterion.

## Step 24b result: touch_v5 (two-cycle windows, Pair1 τ 2 s), FAIL

| condition | backups (< −20 µm at +10 s) | forward resumes | median at +10 s | median +10 to +25 s |
|---|---|---|---|---|
| spontaneous | 1/10 | 1/10 | +93.2 | +73.8 |
| head touch | **3/10** | 3/10 | **+4.3** | +105.3 |
| head touch, MDN lesion | 1/10 | 0/10 | +41.3 | +54.1 |

**What passes and what fails:**
- **Fails:** the backup criterion (≥ 5/10). As pre-registered, the shuffles were not run.
- **Passes:** spontaneous ≤ 2/10 and lesion ≤ 2/10.
- **Forward resumes:** in every run that backed up, forward crawling resumed (3/3). With Pair1 τ 2 s the forward wave restarts, and the median over +10 to +25 s is +105 µm.

**The touch effect is large but mostly a stop, not a reversal.**
- Median displacement at +10 s is +4 µm against +93 µm spontaneous.
- MDN is needed: with the lesion the median is +41 µm.
- Per-seed values at +10 s: +42, −1, +35, −46, +2, −25, +18, −45, +7, +16 µm.

**Interpretation.** On this body the brain-driven reverse response is a halt of about one cycle with a small net backward step. The collision of an in-flight forward wave with the backward wave (step 24) cancels most of it. In L1 a head touch during crawling stops the forward wave and reverses. Whether the forward wave in flight is aborted, and how fast, is the next touch question. A candidate is direct cross-inhibition between the backward and forward premotor chains. Kohsaka et al. 2019 (Ifb-Fwd and Ifb-Bwd) is the source to check; it has not been checked yet.

## Step 28 result: thoracic segments in the turn, NEGATIVE, with the first large turns

Straight strides with the thorax on, no cast:

| thorax in the wave | forward | backward |
|---|---|---|
| off | +157.0 | −104.3 |
| on | +145.6 | −84.3 (ratio 0.58) |

The backward runs use an 8-segment reversed timing, so they are not comparable with step 23.

Cast-then-crawl turns; the cast head angle is 76.6° in every run:

| thorax in the wave, k, a | run heading | stride | criteria met |
|---|---|---|---|
| off, k 1, a 0.5 | −2.2° | 93 | T6 |
| off, k 1, a 1.0 | −27.5° | 52 | none |
| off, k 2, a 0.5 | 25.9° | 109 | T6 |
| off, k 2, a 1.0 | 12.0° | 60 | none |
| on, k 1, a 0.5 | 91.5° | 42 | T3, T5 |
| on, k 1, a 1.0 | 128.1° | −23 | T3 |
| **on, k 2, a 0.5** | **45.0°** | **79** | **T3, T6** (T5 fails: 31.6° from the cast head) |
| on, k 2, a 1.0 | 38.8° | 41 | T3 |

**What changed:**
- **Thoracic muscles double the cast.** It reaches 76.6°, against 35° without them; L1/L2 sweeps are above 40° (Lahiri 2011).
- **The thorax must take part in the wave for the body to follow the head.** With the thorax in the wave, turns reach 39-128°. Without it, turns are ≤ 26°.

**T5 was mis-specified.**
- **The literature:** Luo 2010 relates the run to "the final orientation of the head at the end of the turning event".
- **What was tested:** the comparison used the head angle at the end of the cast instead.
- **Step 29** keeps the thorax in the wave and redefines T5 against the head orientation when the bend window leaves A6. The handoff rate and amplitude are refined.

**Open:** backward crawling with thoracic waves is weaker (ratio 0.58). It needs its own check.

## Step 29 result: PASS. Body v1.3 with thoracic waves turns like an L1 larva (`tools/calibrate_mujoco_turn_v18.py`)

The cast head angle is 76.6° in every run.

| k (segments per cycle), a | end-of-turn head | run heading | stride | criteria |
|---|---|---|---|---|
| 1.5, 0.25 | 37.8° | 37.2° | 124 | ELIGIBLE |
| 1.5, 0.50 | 51.4° | 49.9° | 78 | T3, T5 (stride 0.4 µm short) |
| 1.5, 0.75 | 52.9° | 51.0° | 62 | T3, T5 |
| 2.0, 0.25 | 29.6° | 29.3° | 133 | T5, T6 |
| **2.0, 0.50** | **42.9°** | **42.1°** | **92** | **ELIGIBLE, the pick** |
| 2.0, 0.75 | 42.0° | 40.8° | 74 | T3, T5 |
| 2.5, 0.25 | 28.0° | 27.1° | 138 | T5, T6 |
| 2.5, 0.50 | 40.4° | 38.7° | 99 | ELIGIBLE |
| 2.5, 0.75 | 44.2° | 42.1° | 74 | T3, T5 |

**Findings:**

- **The pick matches Lahiri's handoff rate.** The rule picks k = 2, Lahiri's ~2 segments per wave. It turns 42° and keeps 58% of the straight stride.
- **The run follows the end-of-turn head in all nine settings**, within 2.7°. This is Luo 2010's observation, here produced by the body mechanics, not imposed.
- **Amplitude trades turn size against speed.** A larger handoff amplitude a gives a larger turn and a shorter stride.

**What the brain needs, in body terms:**
1. Thoracic segments T2 and T3 must take part in the cast and in the forward wave.
2. The cast asymmetry must not be released when crawling resumes. It has to be handed back about 2 segments per wave.

Berni 2015 calls this a "descending pathway". The neurons are not identified, so it will be a reduced circuit gated by the wave.

**Open items:**
- **Backward crawling with thoracic waves** is weaker (ratio 0.58). T2 is not met with the thorax on; this needs its own step.
- **The thoracic wave timing** is extrapolated from A1, not measured.

## Step 30 (in progress): the brain produces the L1 turn pattern

Everything below is implemented and off by default. Nothing here is a selection.

**Thoracic forward wave** (`thoracic.py`, `--thoracic-forward-wave`)
- A relay copies each premotor:A27h:A1 spike into a derived premotor chain A1 → T3 → T2, with one intersegmental delay per link.
- Each thoracic premotor neuron excites its segment's derived motor neurons at the axial motor current.
- Brain-free posterior-touch probe: thoracic motor neurons fire every wave (560 spikes, 5 waves in 25 s), and crawling is intact at +365 µm in 25 s.

**Turn-hold register** (`turn_hold.py`, `--turn-hold-current-a`, `--turn-hold-fraction`, `--turn-hold-shift`)
- One hold gate per hemisegment (T2-A6). It is reduced and unidentified, like the Pair1 and GVLI gates: Berni 2015's "descending pathway".
- A cast-neuron spike sets the cast window (T2-A2) on its side and clears the other side.
- Each forward-wave premotor spike makes its segment take the gates of the segment 2 places anterior. There is at most one handoff per segment per second, so bursts are ignored.
- Gates add current to their hemisegment's motor neurons, with causal origins for the trace check: cast spike → gate → motor neuron.
- Because a motor-neuron event drives activation to one target, the amplitude is graded by recruitment: a fraction of the hemisegment's motor neurons, evenly spread across muscle groups. An unstratified first half was 8/12 dorsal.
- Unit tests: `tests/test_turn_hold.py`.

**Brain-free probes** (cast set at t = 0, posterior-touch waves)

| setting | head after the cast | head at 24 s | displacement |
|---|---|---|---|
| fraction 1.0 | 46° | −2° | −142 µm |
| fraction 0.5, stratified | 30° | +3° | −27 µm |
| fraction 0.5, dorsal-biased | 35° | −27° (wrong way) | negative |

- **Every hold setting moves the body backward.**
- **The hold, not the thoracic wave, is the cause.** The same probe without the hold crawls +365 µm, and the forward-wave counts are identical.
- **Suspected cause: the swing gate.** It gates traction by centreline compression, so it reads a one-sided held contraction as swing. The held segments lose their anchoring for whole cycles.

**Body-only vs neural (step 29 vs these probes):**

| | step 29, body-only | these probes, neural |
|---|---|---|
| cast and crawl | separated: 2 s cast, then crawl | overlapping |
| handoff | continuous | in jumps, one per wave |
| held fibers | all at 0.5 | half at 1.0 |

**Next:**
1. A pre-registered neural cast-then-crawl calibration that matches step 29's timing.
2. A swing gate that ignores one-sided compression: lateral asymmetry is a bend, not a swing.
3. Then the oracle chemotaxis test.

**Swing-gate hypothesis ruled out (probe).** With swing gating off, the hold probe still moves backward (fraction 0.5: −166 µm in 24 s, head 28° → 3°), while the same probe without the hold crawls +272 µm. Something else in the neural hold reverses crawling. Next probe: run the step-29 body-only drive with the neural features added one at a time (discrete handoff at wave passage, half recruitment at full activation, cast overlapping the first wave) to isolate it.

**Probe: cause of the hold-induced backward drift found.**

- **Replay confirms it is the activation pattern.** Replaying the recorded neural fiber activations into a bare body reproduces the drift (−27.5 µm). The cause is the pattern, not the loop.
- **Symmetrizing removes the drift, but the wave is still weak.** Making every segment's left side equal to its right gives only +49.5 µm. Without the hold the run crawls +365 µm, so the wave itself is altered.
- **The A1 → T3 → T2 part of the wave falls out of order.** The cause:
  - At hold onset (0.017 s) the A2 shortening sensor fires, then adapts (fraction 3.35, τ 4 s).
  - When the wave reaches A2 at 3.0 s, the sensor stays silent. A27h:A1 then waits 2.6 s instead of 0.6 s.
  - The anterior segments end up contracting half a cycle out of phase with the posterior push.
- **Two fixes tried, neither enough. Both are kept, off by default:**
  1. A bilateral-min shortening sensor (`shortening_sensor_bilateral_min`).
  2. Side-resolved wall-length channels in the transducer.

  At hold onset both walls shorten a little, because a one-sided contraction also shortens the segment, and the rate-sensitive sensor still fires and adapts.
- **Not yet tested:** in L1 the cast happens while the wave is paused, so the sensor adapts during the cast either way. A held bend should not keep a sensor adapted into the next wave. Candidates:
  - a sensor that reads only bilateral shortening above the held level;
  - casting whose onset rates stay below the shortening-rate threshold.

  Step 30 continues from here.

**Probe: cause found and removed.**

- **Diagnosis.** The shortening sensor is effectively binary: strain threshold 1e-8, rate threshold 0, any shortening gives drive 1. It is gated by the segment's mean motor tension.
- **What went wrong.** A one-sided hold keeps that tension gate open. Numerical shortening noise (|rate| < 0.05/s) then fires the sensor at hold onset. It adapts and is silent when the wave arrives.
- **Fix.** Under `shortening_sensor_bilateral_min`, the tension gate also takes the smaller side's mean. A bend opens neither the shortening gate nor the recovery gate; a wave contracts both sides and opens both.
- **Result** (brain-free probe; hold 3e-10 A, fraction 0.5, cast set at t = 0):
  - The wave order is restored: A3 → A2 → A1 every cycle, the same timing as without the hold.
  - Head 50° after the cast, 28° at 24 s. Mid-body heading 25.5°, so the body follows the head.
  - +142 µm forward in 24 s.
- **Without the hold** this setting crawls +333 µm, unchanged.

This is the first neural turn in which the run follows the head.

**Next:** a pre-registered neural turn calibration (hold fraction × current) on train seeds, then the oracle chemotaxis test.

## Step 30b (pre-registered): neural turn calibration

Pre-registered in `tools/calibrate_neural_turn_v19.py` (docstring) before any run.
- **Setup:** brain-free; posterior-touch forward waves; a left cast spike goes into the turn-hold register at t = 0.
- **Grid:** hold current {2, 3, 5}e-10 A × recruitment fraction {0.25, 0.5, 0.75} × shift {1, 2}.
- **Targets:**
  - T3: run heading ≥ 30°.
  - T5: |run heading − head angle at 15 s| ≤ 15° (Luo 2010).
  - T6: net displacement ≥ 0.5 × the no-hold control.
  - T7: A27h:A1 spike count within ±1 of the control.
- **Pick:** shift 2, then fraction closest to 0.5, then the smallest current.
- **Diagnostic:** a right-cast mirror run for the pick.

### Step 30b result: PASS

| shift | fraction | head at 15 s | run heading | net displacement | eligible |
|---|---|---|---|---|---|
| 2 | 0.25 | 23–26° | 19–22° | 305–336 µm | no (T3) |
| 2 | 0.5 | 35.7° | 30.5° | 292 µm | yes |
| 2 | 0.75 | 43.4° | 37.0° | 294 µm | yes |
| 1 | 0.25 | 35–36° | 78–79° | 294–310 µm | no (T5) |
| 1 | 0.5 | 53–54° | 110–111° | 289–295 µm | no (T5) |
| 1 | 0.75 | 65° | 128° | 314 µm | no (T5) |

- **Control:** 357.6 µm forward, 4 A27h:A1 spikes. Every setting kept 4 spikes (T7).
- **Hold current has no effect** across 2–5e-10 A: the MNs are all-or-none, so amplitude is set only by recruitment.
- **Shift 1** keeps the bend in the anterior body for twice as many waves. The run overshoots the head angle (Lahiri's ~2 segments per wave is the one that matches).
- **Pick:** shift 2, fraction 0.5, 2e-10 A. Run heading 30.5°, head angle at 15 s 35.7°, net displacement 292 µm.
- **Right-cast mirror** (diagnostic): run −35.0°, head −40.1°, so the turn is symmetric to within 5°.
- **Comparison with step 29** (body-only): 42° there. The neural turn reaches 72% of it, through the same mechanism (thorax in the wave, bend handed back about 2 segments per wave).

**Next (step 30c):** the oracle chemotaxis test chemo_v14. It is chemo_v13 (FAIL) plus the neural turn at this pick, with the same assay and pass rule (NI > 0.15, train seeds 0–3).

**Probe: backward crawling with the neural thoracic wave.**
- **Setup:** brain-free; anterior touch at 2 s; step 30 settings with no hold.
- **Response:** MDN fires 2 spikes, giving 2 backward waves (A18b A6 and A1, 2 spikes each). There are no thoracic MN spikes: the relay reads only forward-wave A27h:A1 spikes.
- **Distance:** −164 µm in 2 waves, about −82 µm per wave. The forward control does about +72–90 µm per wave (357.6 µm in 4–5 waves).
- **Reverse/forward ratio per wave is therefore about 1.** The 0.58 ratio in step 29 came from the body-only drive, which put the thorax into backward waves. The neural model does not, so no separate backward step is needed.

## Step 30 audit against the hard rule (spec §2: neuron-based, never rule-based)

Each new step-30 component, checked against the forbidden list:

| component | verdict | reason |
|---|---|---|
| side-resolved contraction channels; bilateral-min shortening/tension gate | allowed | Sensory transducer: geometry → drive. It contains no behaviour choice. |
| thoracic forward wave (relay:A27h:A1 → premotor:A27h:T3 → T2 → thoracic MNs) | allowed, derived | LIF neurons and synapses. The A27h:A1 → relay link is a cross-network synapse, delivered as a suprathreshold current, like the brain→VNC bridges. Connectivity is derived (homolog of the abdominal chain), not measured. |
| `TurnHoldRegister` (`turn_hold.py`) | **fails §2** | It is a Python state machine in the motor path: cast spike → set/clear gates; wave spike → copy gates from 2 segments anterior, with an `if` refractory check; the gates add current to MNs. A LIF network does not compute any of this. |

**Consequences**

- **Interpreting step 30b and chemo_v14.** They show that this body, with the thorax in the wave and the bend handed back about 2 segments per wave, can turn. That says nothing about neurons producing the turn. The register is a **placeholder** (MODEL_HYPOTHESIS, rule-like) and cannot support a claim that the turn is neuron-produced or a brain-chemotaxis claim.
- **Not used further.** No downstream claim is built on it. It stays in the code, off by default, as a reference implementation of the target computation.

**Replacement path (step 31)**

1. **LIF hold circuit**, derived and MODEL_HYPOTHESIS but neuron-based:
   - A persistent hold neuron H(s, side) per hemisegment T2–A6, with self-excitation (bistable), projecting to a muscle-group-stratified fraction of the segment's MNs.
   - cast:side excites H(window, side) and inhibits H(window, other side).
   - Handoff by coincidence. A conjunction interneuron C(s, side) gets subthreshold input from H(s−2, side) and from premotor:A27h:s, and fires only when both arrive together. Premotor:A27h:s also inhibits H(s, ·) fast, which resets it; C(s, side) sets it again.
   - This reproduces the register with no Python branch. It will be checked against the step 30b readouts.
2. **Connectome search** for a measured substrate: asymmetric intersegmental premotor connections (ipsilateral, anterior → posterior, between neighbouring segments' lateral premotor classes) that could carry a lateral bias along with the wave. Berni 2015's "descending pathway" is unidentified. A measured candidate would replace the derived circuit.

**Chemo_v14 stays a diagnostic.** It tests the oracle gate together with the placeholder turn.

## Step 30c result (chemo_v14): FAIL, diagnostic

Oracle gate, body v1.3 plus the placeholder neural turn (step 30b pick).
Mean NI (1 s path) is **−0.002** (pass > 0.15). chemo_v13 was −0.023.

| | chemo_v13 | chemo_v14 |
|---|---|---|
| \|turn\| median / p90 | 2.5° / 6.6° | **10.2° / 31.7°** |
| turns per minute | 1.6–2.6 | 0.75–1.5 |
| speed (1 s path) | 17–18 µm/s | 23–28 µm/s |
| NI at bearing 0° / 180° | 0.55 / −0.61 | 0.26 / −0.20 |
| fraction of turns improving bearing, at 90° / 270° | 0.39 / 0.46 | **0.33 / 0.38** |

- **The turns now change heading.** The larva no longer just keeps its start bearing.
- **But direction is not selected:** at 90° and 270° the turns improve the bearing less often than chance.
- **Next diagnostic:** the register latches the side of the *last* cast-neuron spike. Check, per turn, whether that is the side the head was bent towards when casting stopped (the accepted sweep). In the oracle loop, casting ends when the odor rises.
- **For the LIF hold circuit (step 31):** the same question decides which input should set the hold. Candidates are the cast neuron that was last active, or the bend side at cast offset (a proprioceptive input).

## Step 31: turn hold as a LIF circuit (`hold_circuit.py`, `--turn-hold-model lif`)

It is the same computation as the register, built from LIF neurons and synapses only. No Python branch decides the hold. It is derived (MODEL_HYPOTHESIS): no measured substrate is known.

**Neurons**
- **Hold neuron** per hemisegment: persistent firing through delayed self-excitation, one spike per 10 ms (refractory 9 ms).
- **Relays:** cast and forward-wave relays (cross-network synapses).
- **Coincidence neuron** `and:s:side`: subthreshold input from `hold:(s−2):side` and from `in:wave:s`.

**Wiring**
- The wave relay inhibits `hold:s:*` (reset, 5e-9 A) and sets it again through the coincidence neuron 100 ms later.
- The cast relay sets the window on its side and inhibits the window on the other side.
- Hold spikes drive the stratified 50% MN fraction through a synaptic current trace, with mean current equal to `hold_current_a`.

**Constants set by unit tests** (`tests/test_hold_circuit.py`; reset × set-delay sweep, first setting passing all five):
1. Cast sets its side and clears the other.
2. The hold persists for 5 s without input.
3. One wave moves T2–A2 to A1–A4.
4. A premotor burst within the wave changes nothing.
5. Waves without a cast leave the circuit silent.

**Equivalence with the register** (step 30b setup and pick, brain-free; a replication, not a new selection):

| | LIF circuit | register |
|---|---|---|
| left cast: run heading | 30.6° | 30.5° |
| left cast: head angle at 15 s | 35.7° | 35.7° |
| left cast: net displacement | 292 µm | 292 µm |
| right cast: run heading | −35.1° | −35.0° |

The step-30b result therefore holds for a neuron-based implementation, and the register is retired to a reference. The chemotaxis direction-selection problem (step 30c) is unchanged: the hold mechanism does not select direction.

**Direction diagnostic, first pass** (seed 0, bearing 90°, 60 s, LIF hold; 4 cast episodes):
- **Cast neurons fire on both sides about equally** within an episode (L6/R5, L4/R3, L5/R5, L4/R2).
- **At cast end the head was bent towards the down-gradient side in 4 of 4 episodes.** The last cast spike matched the up-gradient side in 2 of 4.
- **Side conventions check out.** The left odor sensor lies on the CCW side of the heading, and left fibers bend the head CCW (+37.7°). This is not a sign inversion.
- **Working hypothesis (not yet tested):** casting stops on dC/dt > 0. That happens while the head is *moving* towards the up-gradient side but still *bent* towards the other side, so the end-of-cast posture is the wrong one to latch.
- A larger diagnostic (2 seeds × 90°/270° × 120 s) is running.

## Step 32 (pre-registered): touch confirmation with the step-30 flags (touch_v6)

**Regression check touch_v5r** (exploratory; seeds 100–109; configuration as touch_v5 plus the step-30 flags, no turn hold):

| | touch_v5 | touch_v5r |
|---|---|---|
| head-touch backups | 3/10 | 8/10 |
| forward resumes | 3/10 | 6/10 |
| spontaneous backups | 1/10 | 1/10 |
| MDN-lesion backups | 1/10 | 1/10 |
| median displacement 0–10 s after touch | +4 µm | −60 µm |
| pre-touch forward speed | 29.6 µm / 5 s | 76.8 µm / 5 s |

- This meets all four touch_v5 criteria. It was not pre-registered and the seeds have been seen, so it does not count as a pass.

**touch_v6 confirmation** (pre-registered in the run script before any run):
- **Configuration:** exactly the touch_v5r no-hold configuration, on fresh seeds 110–119.
- **Criteria:** touch_v5's.
- **Shuffle controls:** fits 1–3, run whatever the outcome.

## Step 33: why chemo_v13/v14 fail — the steering path, not the body (diagnostic)

**Episode diagnostic** (LIF hold; oracle K 300; seed 0, bearings 90° and 270°, 120 s; 33 cast episodes):
- **Early casts go to the down-gradient side.** At 90° they are left-dominated (up-gradient on the right); at 270° right-dominated (up-gradient on the left). The side flips with the bearing, so this is systematic.
- **The hold therefore latches the down-gradient side.** The last cast spike matched the up-gradient side in 17 of 33 episodes.
- **Both hold windows were sometimes on at once** (L4/R4). That is secondary: it waits until direction is solved.
- **Seed 1 (90°: 22 episodes; 270°: 23) does not mirror.** Casts are right-dominated at both bearings: the last cast side matched up-gradient in 16/22 at 90° (up-gradient on the right) but only 10/23 at 270°. That is a seed-specific side bias.
- **Over 4 runs** the last cast side matched the up-gradient side in 43 of 78 episodes (55%), close to chance.
- So the casting side follows a bias in the brain's left/right steering drive (seed 0's flips with the bearing; seed 1's does not), not the gradient.

**Sign checks**
- **Body:** the left odor sensor is on the CCW side, and left fibers bend the head CCW. Correct.
- **Brain** (static odor, step +0.05 on one side after 1 s; seeds 0–1; steering-DN spikes over 2 s):

| odor raised on | seed 0 | seed 1 |
|---|---|---|
| left | L 470 / R 175 | L 257 / R 229 |
| right | L 83 / R 173 | L 137 / R 512 |
| neither | L 97 / R 68 | L 95 / R 117 |

- Ipsilateral steering DNs rise, as expected. No sign inversion.

**Explanation already in the record** (`docs/L1_DERIVATIVE_ORN_CHEMOTAXIS_V0.md`, section 8):
- The oracle gate navigated (NI +0.24) only with the slow ORN (6000 Hz, τ 2 s).
- With the fast derivative ORN (48000 Hz, τ 1 s), oracle + brain steering gave NI −0.17. The left/right path then reports d(C_L − C_R)/dt, which flips sign with each sweep direction and drives turns down-gradient.
- chemo_v13 and v14 used the fast ORN. **Their failure is this known steering-path problem. It does not test body v1.3 or the turn.**
- It also fits the episodes: casting is triggered by odor falling, so cast spikes fall in the down-gradient sweep, and the derivative steering input pushes that same side.

**Diagnostic chemo_v14d:** chemo_v14 with the slow ORN, LIF hold, train seeds 0–1, 4 bearings.
- If it navigates, the body and the neural turn are adequate, and the open problem is the brain's left/right steering signal under derivative ORNs.

**touch_v5r with the turn hold on** (exploratory; register model, 2e-10 A, fraction 0.5, shift 2; seeds 100–109):

| condition | backups | forward resumes |
|---|---|---|
| head touch | 9/10 | 5/10 |
| spontaneous | 1/10 | — |
| MDN lesion | 2/10 | — |

- The touch response survives the hold: every touch_v5 criterion is still met.
- Spontaneous displacement over 0–10 s is lower (median 32 vs 95 µm), because the hold slows straight crawling when a cast sets it.

### Step 32 result: touch_v6 intact PASS

Fresh seeds 110–119 (new connectome sign realizations), body v1.3 with the step-30 flags, no turn hold.

| condition | backups | forward resumes | median displacement 0–10 s | then 10–25 s |
|---|---|---|---|---|
| head touch | **9/10** (≥ 5) | **7/10** (≥ 5) | −81.5 µm | +130.2 µm |
| spontaneous | **0/10** (≤ 2) | — | +86.1 µm | +110.7 µm |
| MDN lesion | **1/10** (≤ 2) | — | +73.5 µm | +121.6 µm |

- **All four criteria are met.** Axial MDN fires 2 spikes per touch and none without touch. There are no slides.
- **This is the first pre-registered pass of the L1 touch response on the MuJoCo body.** The larva backs up, then resumes forward crawling, and the response depends on MDN (Carreira-Rosario 2018).
- The shuffle controls (fits 1–3) are running.

### Step 33 diagnostic result: slow ORN (chemo_v14d)

chemo_v14 with the slow ORN (6000 Hz, τ 2 s), LIF hold, train seeds 0–1, 4 bearings.

| bearing | NI (1 s path) | turns improving bearing | \|turn\| median | turns per minute |
|---|---|---|---|---|
| 0° | 0.26 | 0.38 | 3.2° | 2.00 |
| 90° | **0.17** | **0.67** | 11.8° | 2.25 |
| 180° | −0.24 | 0.50 | 11.5° | 1.50 |
| 270° | **0.25** | **0.64** | 6.9° | 2.75 |
| mean | **0.109** (chemo_v14: −0.002) | | | |

**Reading:**
- **What changed the result.** The oracle replaces the gate, so swapping the ORN changes only the left/right steering-DN input onto the same-side cast neurons. The direction gain at 90° and 270° therefore comes from the slow-ORN bilateral signal: NI goes from −0.07/0.00 to 0.17/0.25, and the fraction of turns improving bearing from 0.33/0.38 to 0.67/0.64. Under the fast ORN that signal reports d(C_L − C_R)/dt and removes direction.
- **What it shows about the body.** The body and the LIF turn can carry a direction once something chooses it. They do not choose it themselves: acceptance alone has not been shown to select direction.
- **Based on 2 seeds.** The mean 0.109 is not an estimate of the 4-seed pass statistic.
- **180° gets no turnaround:** turns are about 12°, against 30.5° in calibration. The L1 target is 79% of turns toward the gradient (Almeida-Carvalho 2017).

**Next (step 34), diagnostics before any design:**
1. **Score latch signals per episode**, against the up-gradient side, under the slow ORN:
   - (a) the side of the last cast spike;
   - (b) the side the head is moving towards when the gate drops;
   - (c) the side the head is bent towards when the gate drops.
2. **Acceptance-only control:** steering-DN input off. Does casting start at all, and is direction selected?
3. **Both hold windows on at episode end:** how often, and are those turns smaller?

Literature constraint for any redesign: L1 larvae choose the turn from head-sweep acceptance (temporal sampling); bilateral input improves accuracy but is not required (Louis et al. 2008; Gomez-Marin & Louis 2014).

### Step 34a: one side held at a time (LIF hold fix)

**The problem.** In the 4 brain-driven diagnostic runs, both sides' hold windows were on at **37 of 78** episode ends. A hold on both sides cancels the bend. The cause: brain-driven casts fire both cast neurons within milliseconds. A set and a reset arriving close together left both chains alive, or neither.

**The fix** (all LIF):
- Mutual inhibition between `hold:s:left` and `hold:s:right` (3e-9 A).
- External sets (cast relay, coincidence neuron) at 2e-8 A, so a set overrides a recent reset's hyperpolarization.

**Choice.** Grid over reset × set × mutual inhibition on 80 random alternating cast sequences, gaps 1–300 ms. The chosen point gives both sides held in **0/80**, exactly one side in 76/80, the last side held in 68/80, and passes the other unit tests.

**Tests.** The new property test passes: never both sides; exactly one in ≥ 36 of 40.

**Step 30b readouts again (brain-free):**

| | after the fix | before |
|---|---|---|
| left cast: run heading | 33.8° | 30.6° |
| left cast: head angle at 15 s | 38.9° | — |
| left cast: net displacement | 309 µm | — |
| right cast: run heading | −31.1° | −35.1° |

The step 30b criteria still hold.

### Step 34 diagnostic 1: which signal at cast end points up-gradient (slow ORN)

Oracle K 300, slow ORN, LIF hold with one side held at a time; seeds 0–1 × 90°/270° × 120 s; 58 cast episodes. Run NI: 0.27, 0.38, 0.13, 0.23.

| signal at the end of casting | matches the up-gradient side |
|---|---|
| (a) side of the last cast spike | 37/58 (64%) |
| (b) side the head is moving towards | 37/58 (64%) |
| (c) side the head is bent towards | 13/58 (22%) |
| side **opposite** the bend (convex, stretched side) | **45/58 (78%)**; per run 7/11, 6/8, 19/22, 13/17 |

**Reading**
- **Where the head is when casting stops.** It is usually bent towards the down-gradient side and swinging back. Odor starts rising on the return sweep, and that is what ends the cast.
- **What the current hold latches.** It is set by cast spikes (64%), and the head then relaxes from the down-side bend. The run heading therefore takes up only part of the chosen direction.
- **The best signal is the convex side of the bend at cast end** (78%). This is close to the L1 target of 79% of turns towards the odor (Almeida-Carvalho 2017).
- **A possible neural basis:** side-resolved stretch receptors (dbd) of the anterior segments, read when the gate drops. This is to be checked against the literature before any design.
- **On the "both sides" counts** (29/58): they count *different* segments. A new cast window on one side coexists with an older hold that is still being handed back on the other side. This is not the same-segment both-on bug.

### Step 32 shuffle controls (touch_v6, fresh seeds 110–119)

| connectome | head-touch backups | forward resumes | spontaneous backups | pre-touch forward (µm / 5 s) |
|---|---|---|---|---|
| intact | 9/10 | 7/10 | **0/10** | 71.5 |
| shuffle 1 | 5/10 | 3/10 | 1/10 | 29.4 |
| shuffle 2 | 8/10 | 7/10 | **4/10** | 44.3 |
| shuffle 3 | 5/10 | 2/10 | 1/10 | 30.0 |

- The backup itself runs largely through the nerve-cord route (anterior touch → MDN), which does not depend on the brain. Shuffles therefore keep partial backups.
- What the intact brain adds: faster crawling (2.4× shuffle 1 and 1.6× shuffle 2), and no spontaneous reversals (0/10, against 1/10 and 4/10).
- **None of the three shuffles meets all four touch_v5 criteria.** Shuffles 1 and 3 fail forward resumption (3/10, 2/10). Shuffle 2 fails the spontaneous false-positive bound (4/10). Only the intact connectome passes all four (step 32).

### Step 34 diagnostics 2–3: the blocker is the ORN conflict, not the latch

**Convex side under the fast ORN** (the same score on the step-33 episodes: 4 runs, 78 episodes):
- The convex side matches up-gradient in **19/78 (24%)**: the head is bent *towards* up-gradient at cast end in 76%. Under the slow ORN it was the reverse (convex side 78%).
- So the end-of-cast posture reflects which side the bilateral steering path picked. It is not an acceptance-timing signal of its own.
- **The convex-side latch is shelved.** It was also chosen after seeing the data, as the fourth candidate.

**Acceptance-only control** (slow ORN, oracle gate, steering current 0 and cast-steering input 0; seeds 0–1 × 90°/270°):
- **No cast episode in any run.** NI is 0.0 in all four; that fits straight crawling at perpendicular bearings, though displacement was not logged.
- The oracle gate alone never brings the cast neurons to threshold. Estimate: net gate trace about 3 × 1.2e-11 A ≈ 40 pA, against about 150 pA needed. This matches the earlier brain-gate record (L1_DERIVATIVE_ORN_CHEMOTAXIS section 8, diagnostic A).

**Structural finding**
- **In every chemo run so far, the steering-DN input started the casts; the gate only permitted them.** The bilateral path therefore owns both cast initiation and direction.
- The ORN demands conflict:
  - the gate (PDM-DN) needs the fast derivative ORN to detect a sweep;
  - the steering path needs the slow level-like ORN, or it reports d(C_L − C_R)/dt and steers down-gradient.

**Next (step 35):** resolve the conflict in a way consistent with L1, where acceptance chooses direction and bilateral input only refines it. Candidates:
1. **Gate-driven cast initiation** (a pre-registered calibration of gate coupling / tonic fraction onto the cast neurons), so casts start on odor decrease without steering-DN input, then measure direction with steering-DN input as a weak bias.
2. **Separate ORN channels:** fast for the PDM-DN path, slow for the steering path. Is there anatomical support (different ORN classes or projection neurons per pathway)? This needs a literature and connectome check first.

## Step 35 (pre-registered): gate-driven cast initiation, direction by acceptance

Pre-registered in `tools/calibrate_cast_gate_v20.py` (docstring) before any run.
- **Setup:** oracle gate K 300; chemo_v14 body with the LIF hold; steering current 0.
- **Grid:** gate current {2.4, 3.6, 4.8, 6.0}e-11 A × steering-DN → cast bias {0, 3e-11} A.
- **Runs** (60 s): no odor (seed 0); 90° and 270° (seeds 0–1).
- **Targets:**
  - T1: no-odor turn rate between 2.4 and 4.75 per minute.
  - T2: mean NI > 0.15.
  - T3: at least 60% of turns improve bearing.
- **Pick:** smallest bias (acceptance alone first), then smallest gate. The pick then goes to the full oracle assay.
- **Smoke test** (4 s, not a result): at 3.6e-11 A the gate alone fires the cast neurons (16 left / 16 right). At 1.2e-11 A it did not.

**Literature check for candidate 2 (separate fast and slow ORN channels): not supported so far.**
- Schulze et al. 2015 (eLife): larval OSN activity mostly represents the rate of change of odor concentration, and larvae turn less when their OSNs are highly active. This is one OSN type with derivative-like dynamics; no slow channel for steering is described.
- Differences in adaptation between receptor types are reported in adults (IR OSNs barely adapt) but not for the larval Or repertoire.
- So the larval bilateral comparison also runs on a derivative-like signal, and direction must come mostly from sweep acceptance. That is candidate 1, now running. Candidate 2 stays shelved.

### Step 35 result: negative (no setting eligible)

| gate g | bias b | no-odor turns per minute (T1: 2.4–4.75) | NI (T2 > 0.15) | turns improving bearing (T3 ≥ 0.6) |
|---|---|---|---|---|
| 2.4e-11 | 0 | 3.0 | 0.003 | 0.33 (3 turns) |
| 2.4e-11 | 3e-11 | 2.0 | 0.235 | 1.00 (7) |
| **3.6e-11** | **0** | **4.0** | 0.091 | **0.90 (10)** |
| 3.6e-11 | 3e-11 | 0.0 | 0.072 | 1.00 (1) |
| 4.8e-11 | 0 | 6.0 | 0.074 | 0.69 (13) |
| 4.8e-11 | 3e-11 | 2.0 | 0.085 | — (0) |
| 6.0e-11 | 0 | 4.0 | 0.004 | 0.08 (12) |
| 6.0e-11 | 3e-11 | 0.0 | 0.106 | — (0) |

**Reading** (exploratory; checked against the per-run rows):

- **The "9/10" is not evidence for acceptance.** It is the best of 8 cells, chosen after the fact. Its 10 turns come from 4 runs (2/2, 1/2, 5/5, 1/1). Along g at b = 0 the improving fraction is not monotonic: 1/3, 9/10, 9/13, 1/12.
- **The b = 0 casts produce no sweeps.** In every b = 0 run, cast:left and cast:right fire exactly the same number of spikes (13/13 … 503/503). With identical drive and no noise, the half-center fires both sides in lockstep instead of alternating, so its turns are not sweep acceptance.
- **The bias b does not stabilize the run.** At g ≥ 3.6e-11 it gives perpetual casting: 400–1100 cast spikes per side, a 1 s path about 3× longer (2900–4200 µm), and no runs for the turn segmenter to split.
- **(2.4e-11, 3e-11) is as good a candidate:** NI 0.20–0.30 in every gradient run and 7/7 turns improving. It missed T1 at 2.0 vs 2.4 turns per minute, from one 60 s run, which T1 cannot resolve.

**Next:**
1. Break the cast generator's left/right symmetry with independent background input to each cast neuron. Tonic background drive is allowed by spec §2. Only then can sweeps alternate when no bilateral input is present.
2. Then a pre-registered replication (step 35c) on unseen seeds 2–3, 120 s:
   - primary readout: fraction of turns improving bearing, with a fixed threshold and minimum turn count;
   - no-odor turn rate from at least 3 runs;
   - log the \|turn\| distribution, since turn size limits 180° starts.

## Step 35c (pre-registered): acceptance with alternating cast neurons

Pre-registered in `tools/calibrate_cast_gate_v21.py` (docstring) before any run.

**New mechanism.** Independent Poisson background input to each cast neuron: option `cast_generator.background_hz` / `background_current_a`, seeded per run, off by default. This is tonic background drive, which spec §2 allows. The level, 200 Hz × 5e-11 A, was fixed from a 20 s smoke test on seed 0:
- without gate: no casts;
- with gate 3.6e-11: unequal left/right spikes (102/111);
- 500 Hz cast with no gate at all, so it was rejected.

**Cells** (g, b): (2.4e-11, 0), (3.6e-11, 0), (4.8e-11, 0), (2.4e-11, 3e-11).

**Runs.** Unseen seeds: gradient runs on seeds 2–3 × 90°/270° × 120 s; no-odor runs on seeds 2, 3, 4 × 60 s.

**Primary readout:** fraction of turns improving bearing, pooled over the 4 gradient runs. A cell passes if:
- at least 0.70 of turns improve bearing, over at least 20 turns; and
- the mean no-odor turn rate is between 2.4 and 4.75 per minute.

A single pass is weak (four cells, binomial p ≈ 0.06 each) and goes to confirmation on further unseen seeds before any adoption.

**Secondary (reported, not judged):** NI, |turn| median and p90, sweeps per turn, cast spikes per side.

**Plumbing:** the navigation and touch tools now pass the run seed into `make_larva`, which seeds the background.

### Step 35c result: FAIL as pre-registered (too few turns); direction is chosen correctly

| gate g | bias b | turns improving bearing | no-odor turns per minute (3 runs) | NI | \|turn\| median / p90 |
|---|---|---|---|---|---|
| 2.4e-11 | 0 | 5/6 | 2.67 | 0.120 | 34° / 63° |
| 3.6e-11 | 0 | 8/8 | 4.67 | 0.122 | 23° / 55° |
| 4.8e-11 | 0 | 2/2 | 2.33 | 0.059 | 65° / 71° |
| 2.4e-11 | 3e-11 | 8/13 | 2.33 | 0.154 | 24° / 55° |

No cell reaches 20 gradient turns, so none passes; step 35d (confirmation) does not run.

**Reading** (checked against the per-run rows):
- **A purely temporal signal lateralizes casting** (oracle only). With b = 0, steering current 0, and no lateral input anywhere, the dominant cast side flips with bearing in every gradient run:
  - 12/12 at b = 0 and 4/4 at b = 3e-11: left-dominant at 90°, right-dominant at 270° (e.g. 1378/863 vs 666/947);
  - the same noise seed gives opposite dominance at the two bearings, and step 35 without noise had exactly left = right, so nothing lateral leaks in;
  - the turn signs follow (15/16 towards up-gradient, pooled after a failed test, so supporting only).
  - Whether this is accept/reject of single sweeps or a continuously biased oscillator is **not yet known**. A bout has 15–50 sweeps, and some runs cast for most of the 120 s.
- **Turn size is not comparable.** The 23–34° median is net heading change over a 15–50-sweep bout, not one L1 turn. No-odor events are mostly under 15°, and many are about 0°. So the no-odor "turn rate" also counts near-null events.
- **The failure is cast termination.** In gradient runs the larva casts for very long:
  - 15–50 head sweeps per turn, against 1–3 in L1;
  - 700–3000 cast spikes per side, against 100–470 without odor.
  - So there are only 0–4 turns per 120 s run, and NI stays about 0.12.
  - Odor rising on an up-gradient sweep does not end the cast quickly enough.
- **Metric artifact.** In no-odor runs the "turns improving" count is meaningless. The reference direction is 0° and the larva starts at 180°, so every turn "improves". It was never used as a criterion. In gradient runs the start is at ±90°, which is symmetric, and the turn signs confirm the reading.

**Next (step 36):** why the cast does not end. Candidates:
- the gate trace τ (0.5 s) holds the gate up across the accepting sweep;
- loop gain: the sweeps' own dC/dt keeps re-exciting the gate;
- cast adaptation is too slow;
- the hold set by each cast keeps re-bending.

Diagnose with one traced run of (3.6e-11, 0), seed 2, at 90°, 270° and no odor: gate, tonic and cast traces over time, plus a run with no hold. Then pre-register, with:
- the run as the unit (laterality, sign of net heading change);
- a termination readout (sweeps per bout, fraction of time casting);
- a minimum heading change for an event to count as a turn;
- direction judged together with termination, since timing changes could flip the side, as happened with the convex side.

### Step 36 diagnostic: traced runs of the step-35c cell (g 3.6e-11, b 0, seed 2)

Logged every 10 ms: gate and tonic traces, cast spikes, hold, and body nodes. Runs at 90°, 270°, no odor, and 90° with no hold.

**1. The "15–50 sweeps per turn" was an artifact of the turn segmenter.**
- Real cast bouts (cast spikes with gaps under 1 s) last about 2 s with 0–3 sweeps, which is L1-like.
- They come about every 4 s: 28–33 bouts in 120 s.
- With the segmenter's 2 s gap, neighbouring bouts merge into one long "turn".
- So the step 35c turn counts and sweeps per turn do not measure bouts.

**2. Sign corrected (my first version had it backwards).** Bouts turn the body **away** from up-gradient, and the gaps between bouts bring it back plus about 1.5°. At 90°, negative heading change is towards the gradient: the net is −42° and the bearing goes 90° → 48°.

| run | bouts | heading change within bouts | between bouts | net |
|---|---|---|---|---|
| 90° | 28 | +324° (away) | −366° (back) | −42° (towards) |
| 270° | 33 | −394° (away) | +415° (back) | +21° (towards) |
| 90°, no hold | 26 | +238° | −305° | −67° |
| no odor | 8 | −54° | +1° | −54° |

Per bout, scored against the up-gradient side (bouts with unequal spike counts):

| signal | 90° | 270° | 90°, no hold |
|---|---|---|---|
| dominant cast side | 9/27 | 12/32 | 8/25 |
| side of the last cast spike | **19/27** | **25/32** | **19/25** |
| held side 0.75 s after the bout | 20/27 | 22/32 | — |
| head (nodes 0→4) turn during the bout | 7/27 | 5/32 | 6/25 |

So:
- casting goes mostly to the **rejected, down-gradient** side: the gate stays up while the head sweeps down-gradient;
- the last spike, the accepting sweep, is on the up side 75% of the time;
- at bout end the head is still turned down-gradient (as in step 34's convex-side finding).
- **A latch on bout dominance would steer down-gradient.** The last spike side or the post-bout hold already carries the outcome at about 70–75%.

**3. The LIF hold does not latch a side.**
- Both sides are held 73% of the time (different segments).
- The dominant held side switches 114–128 times in 120 s, about once per second: every alternating cast spike re-sets the hold.
- Without the hold the result is about the same (net −67° vs −42°).
- In step 30b, a single cast spike gave a 30° run heading. In chemotaxis, the many spikes per bout on both sides cancel.

**4. Bout onset is clock-like, not odor-triggered.**
- Inter-onset intervals: median 4.2 s at 90° (IQR 3.9–4.8) and 3.8 s at 270°, even at bearing 10–20°.
- dC/dt < 0 in the 0.5 s before onset: 15/28 and 17/33, about chance.
- Net gate: about 1.4 before onset (odor rising during the run), about 3.4 at onset. That is roughly the baseline net (oracle baseline about 12.7 Hz → gate about 6.35 − 0.5 × 6.35 ≈ 3.2), against a threshold of about 4.2.
- With tonic fraction 0.5, the resting net drive sits just below threshold. Background noise then fires a bout whenever odor stops rising, and adaptation (τ 1 s) paces the bouts at about 4 s: about 14–16 bouts per minute, 3–6× the L1 band.
- With no odor, bouts are sporadic (8 in 60 s, onsets 0/8 preceded by a decrease).
- The no-odor "turn rates" of steps 35 and 35c came from the segmenter that merges bouts. They are **invalid as bout rates**.

Scope: all of this is one seed and one cell (g 3.6e-11, b 0).

**Reading:** casting is paced by a near-threshold oscillator, not triggered by odor decrease. The accepting sweep comes last, but the next bout arrives about 2 s later and overwrites it.

The upstream lever is the resting net drive. A tonic fraction near 1 cancels the steady gate, so only an odor decrease can reach threshold. With fewer bouts, the existing hold, which already holds the up side about 70% of the time after a bout, has time to act. Test before any latch redesign.

## Step 36 (pre-registered): cancel the resting gate drive (tonic fraction 1.0)

Pre-registered in `tools/calibrate_cast_tonic_v23.py` (docstring) before any test run.

**Bracketing pilot** (no odor, seed 2, not a test seed; 60 s each):

| f | g | "bouts" per minute | median bout duration | cast spikes (L/R) |
|---|---|---|---|---|
| 0.75 | 3.6e-11 | 19.6 | 0.61 s | 97/94 |
| 0.75 | 4.8e-11 | 16.4 | 1.93 s | 171/182 |
| 0.75 | 6.0e-11 | 13.1 | 2.92 s | 270/253 |
| 1.0 | 3.6e-11 | 8.7 | 0.07 s | 15/19 |
| 1.0 | 4.8e-11 | 15.3 | 0.19 s | 40/37 |
| 1.0 | 6.0e-11 | 16.4 | 0.41 s | 62/69 |

At f 0.5 (step 36 trace) there were 518 spikes per 60 s.
- f 0.75 still casts at rest.
- At f 1.0 the "bouts" are mostly 1–3 spike noise blips, so a bout now needs at least 10 spikes.
- An open-loop crossing predictor from the no-odor trace failed: it gave 17.5 bouts per minute at f 0.5 against the observed 7.6. It was not used.

**Test.**
- Cells: control (f 0.5, g 3.6e-11) and f 1.0 × g {3.6, 4.8, 6.0}e-11.
- Unseen seeds: gradient runs on seeds 4–5 × 90°/270° × 120 s; no-odor runs on seeds 4–6 × 60 s.
- Pass requires all of:
  - NI > 0.15, and above the control's NI;
  - late |bearing| (median over the last 30 s) below the control's in at least 3 of 4 paired runs;
  - no-odor bout rate at most 4.75 per minute.
- Mechanism readouts (reported):
  - fraction of onsets preceded by an odor decrease;
  - persistence (heading change from one onset to the next);
  - last-spike side;
  - blips.

### Step 36 side check: the brain's own PDM-DN gate (`brain_gate_v1`, exploratory)

Same setup as the step-35c cell (g 3.6e-11, b 0, steering current 0, LIF hold, cast background), but the brain's PDM-DN drives the gate instead of the oracle. Seed 2, 120 s per run.

| start | cast spikes L/R | NI (1 s path) | PDM-DN Hz: mean / odor falling / odor rising |
|---|---|---|---|
| 90° | 447 / 477 | 0.173 | 4.53 / 5.38 / 3.51 |
| 270° | 410 / 381 | 0.239 | 4.17 / 4.89 / 3.29 |
| no odor | 909 / 869 | — | 8.67 / — / — |

**Reading** (one seed per bearing; NI from single runs is noisy: the oracle runs ranged 0.03–0.17):
- **The brain gate carries a derivative signal:** PDM-DN fires 1.5× faster on odor falling than rising.
- **It is not calibrated like the oracle.**
  - Its absolute rate drops with odor presence (8.7 Hz without odor, about 4.3 Hz in the gradient), so the larva casts **more** with no odor (1778 spikes, against about 800 in the gradient).
  - Its rate is a third of the oracle's 12.7 Hz baseline, so g = 3.6e-11 is not the oracle-equivalent drive.
- **Cast laterality is weak** (52/48) and has the opposite sign to the oracle (whose dominant side was the rejected one, about 60/40). Since the bout's last spike, not dominance, carries the decision, this neither confirms nor refutes transfer.
- **NI 0.17 / 0.24 is not worse than the oracle cell** (0.06–0.12 on the same seed), with no lateral input anywhere. This needs replication before it means anything.
- **Implication for step 36:** a tonic fraction tuned on the oracle baseline will not transfer as-is. The brain's PDM-DN has its own baseline (odor-presence dependent), so the subtraction must be set against the brain's rate. The tonic trace adapts to whatever the rate is (τ 2 s), so f 1.0 may transfer better than a fixed offset would.

### Step 36 result: FAIL (no cell passes); f 1.0 at g 3.6e-11 misses only on NI

| cell | no-odor bouts per minute (blips per run) | gradient bouts per minute | NI | late \|bearing\| (s4 90°, s4 270°, s5 90°, s5 270°) | beats control | persistence per run (°) | onsets after a decrease |
|---|---|---|---|---|---|---|---|
| control f 0.5, g 3.6e-11 | 5.45 (0.7) | 13.2 | 0.042 | 95, 94, 9, 22 | — | −2.7, −0.5, 7.3, 1.7 | 51/101 |
| **f 1.0, g 3.6e-11** | **0.0 (11)** | **3.5** | **0.122** | 70, 21, 15, 11 | **3/4** | **1.4, 9.4, 9.2, 6.6** | 15/27 |
| f 1.0, g 4.8e-11 | 1.1 (15) | 8.4 | 0.064 | 95, 96, 12, 11 | 2/4 | −2.2, −0.6, −0.8, 4.9 | 39/64 |
| f 1.0, g 6.0e-11 | 3.3 (16) | 9.8 | 0.077 | 10, 97, 10, 38 | 1/4 | 4.2, −1.8, 2.5, 3.6 | 45/75 |

**Reading** (seeds 4–6, unseen; not a pass):
- **f 1.0, g 3.6e-11 fails only on N** (0.122 vs 0.15). It passes the other three criteria (beats control 3/4, B 0 ≤ 4.75, N > control 0.042).
  - Its bouts become odor-dependent: 3.5 per minute in the gradient vs 0 without odor, in the L1 range for the gradient.
  - Persistence is positive in all 4 runs (median 6.6–9.4° in three), against −2.7 to +7.3 in the control. So fewer bouts lets each decision stick.
- **The same cell at higher g is worse:** bouts return to 8–10 per minute. Persistence is about 0 at g 4.8e-11 and small but positive at 6.0e-11 (4.2, −1.8, 2.5, 3.6). That sparse bouts are the lever is a **hypothesis**, from four runs per cell. Outcomes are bimodal by seed, so per-run results matter more than means.
- **Onsets are still not clearly odor-triggered:** 50–60% are preceded by dC/dt < 0 in every cell.
- **What f 1.0 actually does** (drive = g × (gate − f × tonic × τ_gate/τ_tonic)): at f = 1 the mean drive is zero for **any** constant gate rate, not only the resting one. A steady down-gradient run is also cancelled within about 2 s. So f 1.0 makes the gate a detector of **changes in dC/dt on a ~2 s scale**, not of odor decrease. At 90°/270°, lateral head wobble along the gradient may supply those changes; at 180° it would not. Untested: no 180° run yet.
- **With no odor at f 1.0 the larva hardly casts** (0 bouts and 9–13 blips per run, against about 3 turns per minute in L1 at rest). Each blip spike still sets the hold, since a single cast spike sets it.
- **Seed matters a lot:** seed 4 at 90° stays at about 90° in 3 of 4 cells, and seed 5 aligns in every cell.
- **The remaining gap is gain per decision.** About 7° per bout at about 3.5 bouts per minute, from a perpendicular start, gives only about 25° per minute of reorientation. L1 turns are 30–60°.

### Step 36 follow-ups: 180° check, hold and body mechanics (f 1.0, g 3.6e-11, seed 4; exploratory)

**180° and 0° starts** (120 s):
- **180°:** bouts per 30 s window 1, 2, 3, 3 (about 4.5 per minute); late |bearing| 166°; NI −0.08.
- **0°:** about 3 bouts per minute; stays aligned (late |bearing| 14°).
- So f 1.0 still starts bouts at 180°. Changes in dC/dt from striding are enough. But the larva does not turn away from 180°, so the gain per decision is the failure, not initiation.

**Hold switches are caused by bouts, not by noise blips:**

| run | hold side switches | during bouts | at blips | hold on |
|---|---|---|---|---|
| 90° | 26 | 26 | 0 | 100% of the time |
| 180° | 42 | 32 | 7 | 100% of the time |

My hypothesis that blips reset the hold was **wrong**.

**Between bouts the body turns towards the held side; bouts undo it.** Not yet credited to the hold: at f 0.5 the no-hold run showed the same return between bouts. A no-hold run at f 1.0 is pending.
- In the 90° run the held side after every bout is right (up-gradient), and in all 11 gaps the body turns right: −5° to −72°, sum −229°.
- The bend at bout end is towards the rejected side, by +23° to +48° in 8 of 11 bouts. The casts swing the body back. A late bearing of about 70° was seen in the step-36 run of the same seed; the traced run differs, see the reproducibility check.
- At 180° the held side alternates (no up side to pick), and the gap turns follow the held side in 9/13.

**Casting moves the whole body.**
- Tail speed in 0.1 s windows: 51–52 µm/s during bouts, against 27–38 µm/s outside (f 1.0).
- Caveat: speed over 0.1 s mixes stride pulses with lateral swing. The same measure at f 0.5 showed no difference (44.9 vs 45.6 µm/s). The along/across split of bout displacement is still to do.
- Heading is taken from nodes 4→8, which may sit in segments the hold bends. Track direction per gap would be cleaner.
- In L1, peristalsis pauses during a cast and the head sweeps over a nearly stationary body. Here casts may reorient the body towards the rejected side; this is a hypothesis.
- The SEZ-DN1 stop path receives the gate spikes (3.0 Hz in bouts vs 0.9 Hz outside, 60 s trace). Whether it stops waves is not measured: the A27h:A1 counter recorded 1 spike in 60 s and is not a wave counter here.

**Reading:** the decision chain now works (gate → lateralized bouts → hold on the up side → turning in the gaps). The bottleneck is mechanical: casts rotate the whole body towards the rejected side. Next: does crawling stop during casts in the model? Measure wave initiation (A27h at the wave origin) in bouts vs gaps. Then ask whether the cast bend should be confined to the head and thorax, as in L1 head casts.

**Brain-gate check at f 1.0** (`brain_gate_v2`, seed 4, exploratory):

| start | NI | cast spikes (L/R) | forward waves in 120 s |
|---|---|---|---|
| 90° | 0.026 | 51/68 | 7 |
| 180° | 0.091 | 98/103 | 7 |
| 270° | 0.181 | 76/69 | 15 |
| no odor | — | 74/71 | 23 |

- With no odor, casting no longer exceeds the gradient runs (145 spikes, against 119–201).
- Forward waves under the brain gate: 24 per 120 s at f 0.5 (`brain_gate_v1`) and **7–15 per 120 s in the gradient at f 1.0**. About 0.06–0.2 Hz, well below L1 peristalsis. MDN fired 10–15 times in each gradient run at f 1.0, against 0 at f 0.5.
- An oracle wave count and a same-seed reproducibility check are running.

### Step 36 follow-ups 2: reproducibility, the oracle's stop relay, and crawl rate

**Same seed, different runs, because of Python's hash seed.**
- The same oracle job (f 1.0, seed 4, 90°, 60 s) in two fresh processes gave 3 vs 2 waves and net 49 vs 75 µm.
- With PYTHONHASHSEED fixed, two 8 s runs were bit-identical; a different hash seed gave a different run.
- Iteration order over a set of strings reaches the dynamics somewhere; the site is not yet found.
- **Fix:** `src/oraclarva/determinism.py` `pin_hash_seed()` re-execs simulation tools with PYTHONHASHSEED=0. Worker processes inherit it.
- **Consequence:** all earlier runs carried an uncontrolled random factor on top of the seed. The paired control in step 36 was therefore paired by seed only, not by realization.
- **Structural check (oracle, f 1.0, seed 4, 90°; hash seeds 0 vs 1; logged every 1 ms):**
  - neuron label order is identical;
  - all spike counts and body node positions are identical up to t = 2.594 s;
  - the first difference is one spike in `field_sensory:right`; body positions then differ by about 3e-11 m, growing to about 1e-7 m within 0.5 s.
  - So it is **summation-order noise**: a floating-point difference that tips one spike across threshold. The wiring and recruitment order are not hash-dependent. Pinning the hash seed is sufficient, and the hash seed acts as one more noise realization.

**The stop relay matters, but the oracle is not the cause.** (Corrected: my first version blamed the oracle's 12.7 Hz rate for over-driving SEZ-DN1.)
- f 1.0, seed 4, 90°, 30 s, hash seed 0: SEZ-DN1 on gives **1 wave** (net 101 µm); SEZ-DN1 off gives **6 waves** (net 239 µm).
- SEZ-DN1 fires at about the same rate under both gates. Waves per 60 s:

| run | waves per 60 s | SEZ-DN1 rate |
|---|---|---|
| oracle, f 1.0, seed 4, 90° | 2–3 | 1.5–1.6 Hz |
| brain gate, f 1.0, seed 4, 90° | 3.5 | 1.1 Hz |
| brain gate, seed 2 (all), or seed 4 no odor | 11.5–12 | 1.6–1.8 Hz |

- Two separate problems:
  1. **A ceiling of about one wave per 5 s** even in the best runs (23–24 waves per 120 s, with A6 spikes 90–475). This looks limited by the wave cycle, not by initiation.
  2. **Gradient runs on seed 4 fall below that ceiling.** Candidates: MDN (10–15 spikes in the seed-4 gradient runs, 0 elsewhere), SEZ-DN1 firing outside bouts, and the always-on hold.

**Crawling itself is several times too slow.**

| measure | L1 literature | model |
|---|---|---|
| crawl speed | about 45–120 µm/s (cited in arXiv 2003.12845) | touch_v6 pre-touch: about 13 µm/s (65 µm per 5 s) |
| wave rate | 0.5–1.5 waves/s (modeling assumption, same source) | at most about 0.2 per s |

The model crawls 3–9× slower than L1 larvae. Primary source to check: Heckscher et al. 2012 (J Neurosci; PMC3711835), the first-instar stride metrics. Real larvae also run between turns. Here, at under 0.2 waves/s, a 2 s cast bout is about as long as several strides, so casting dominates movement. This sits upstream of the chemotaxis gain problem and is a scorecard item in its own right.

**Plan revision:**
1. ~~Hash-seed check~~: done, summation-order noise only (see above).
2. Build the fixed scorecard (stride period, speed in body lengths per second, touch_v6, 30b turn) and re-baseline it with the pinned seed.
3. Take the crawl target from primary sources (Heckscher 2012), normalized by body length: the 45–120 µm/s figure assumes a 1 mm larva, and the model is 0.5 mm.
4. Diagnose the wave-cycle ceiling (A6→A1 transit, inter-wave gap) in a brain-free run.
5. Then return to chemotaxis gain.

## Scorecard v1: crawl targets from the primary source (fixed 2026-12-08, before any crawl change)

Source: Heckscher, Lockery & Doe 2012, J Neurosci 32:12460 (PMC3711835). First-instar bright-field crawls, newly hatched larvae under 1000 µm. Quoted verbatim; the 2013 correction (PMC3866499) is not yet checked.

| item | L1 target | model now | status |
|---|---|---|---|
| S1 forward stride period | Heckscher 0.6–2.1 s; Greaney 3.75–6.12 s | 5.07 s (brain-free) | Heckscher FAIL / Greaney PASS (see correction) |
| S2 forward speed | Heckscher 39.5–126.5 µm/s; Greaney about 30 µm/s (≈ 0.03 BL/s) | 13–16 µm/s ≈ 0.026–0.033 BL/s | Heckscher FAIL / Greaney PASS (see correction) |
| S3 reverse speed | 21.2–88.0 µm/s (62.3 ± 21.3), slower than forward | touch_v6 backups: to be measured | — |
| S4 touch response | touch_v6 criteria | intact PASS (step 32); re-baseline with the hash seed pinned | PASS* |
| S5 turn | 30b criteria (run heading ≥ 30°) | PASS (30b); re-baseline pinned | PASS* |
| S6 chemotaxis | NI > 0.15 over 4 bearings × seeds | FAIL (steps 35–36) | FAIL |

- **Normalization:** the paper gives no body length, so BL/s uses an assumed 0.6–1.0 mm. The model body is 0.5 mm, so S2 is judged in BL/s: target at least 0.04 BL/s, which is 20 µm/s for this body. The stride period S1 is length-independent and is the primary crawl item.
- **Scorecard rule:** every model change is re-scored on all items; a regression in a PASS item blocks the change. Items marked * are re-baselined with PYTHONHASHSEED pinned before the next change.

**Next:** a brain-free crawl diagnostic (the 30b control body). Measure A6→A1 transit, the gap between waves, and what sets the period of about 5 s. Then a pre-registered change to bring S1 into 0.6–2.1 s without breaking S4 or S5.

### Scorecard v1 correction: the model matches its calibration dataset; the two L1 datasets disagree

Brain-free crawl (30b control body, posterior touch, 20 s, hash seed 0):
- A1 waves every **5.07 s**; A6→A1 transit 3.24 s (`intersegmental_delay_s` 0.59 s per segment); speed 16.3 µm/s, i.e. a stride of about 83 µm.

| | Greaney L1 calibration (12 animals; `l1_repeat_crawl_v0.json`) | model (0.5 mm body) | Heckscher 2012 L1 |
|---|---|---|---|
| cycle period | 3.75–6.12 s (median 5.04) | 5.07 s ✓ | 0.6–2.1 s ✗ |
| stride | 140–179 µm (median 153), about 15% of a ~1 mm body | about 83 µm. The '17% of body length ✓' used a 0.5 mm body; the MuJoCo body is 1.29 mm (node length), so it is about 6.4% — **about half of Greaney ✗** (correction, step 40 prep 7) | not given |
| A6–A1 wave speed | 1.47–2.12 segment intervals/s | 5 / 3.24 ≈ 1.54 ✓ | — |
| speed | about 30 µm/s ≈ 0.03 BL/s | 16 µm/s ≈ 0.033 BL/s ✓ | 39.5–126.5 µm/s |

**Correction.** "The model crawls 3–9× slower than L1" was overstated. Normalized by body length, the model matches the dataset it was calibrated to. It fails Heckscher 2012, whose period is about 3× shorter. The two first-instar datasets differ in preparation:
- Greaney: jGC7f larvae about 24 h old and about 1 mm, in water-saturated agarose channels. The authors note that confinement can alter coordination.
- Heckscher: newly hatched larvae under 1000 µm, in 200 × 200 µm channels.

Neither is free-surface crawling as in chemotaxis assays.

**Scorecard S1/S2:** report both references; the model passes Greaney and fails Heckscher. Changing the wave timing would break the calibration fit, and it should only be done for a free-crawling L1 target from a chemotaxis-type preparation. That needs a primary source: L1 crawl speed and stride frequency on agar plates, e.g. the chemotaxis papers' run speed.

**Priority revised again:** crawl rate is a documented dataset conflict, not a confirmed defect. Back to chemotaxis gain, with:
- SEZ-DN1 stopping waves at 0.9–1.6 Hz outside bouts;
- MDN firing in the seed-4 gradient runs.
Both cut the number of strides, and are on the list to check.

### Step 36 follow-up 3: brain gate, stop relay and MDN (seed 4, 90°, 60 s, hash seed pinned; diagnostic)

| setting | forward waves | brain MDN | NI | net / up-gradient displacement |
|---|---|---|---|---|
| default (f 1.0, g 3.6e-11) | 12 | 0 | 0.25 | 364 / 362 µm |
| SEZ-DN1 off | 4 | 7 | 0.075 | 123 / 122 µm |
| MDN drive off | identical to default (MDN never fired) | 0 | 0.25 | 364 / 362 µm |

- The default and MDN-off rows are identical through the pool, which confirms determinism.
- Caveats (one run each):
  - net ≈ up-gradient displacement from a 90° start could be an arc through up-gradient, not alignment;
  - 12 waves × about 83 µm should cover about 1000 µm, not 364 µm;
  - the earlier unpinned 120 s run of the same seed scored 0.026, with 14 MDN spikes;
  - under the oracle, switching SEZ-DN1 off went the other way (6 vs 1 waves).
- **Not evidence that the brain-gate model navigates.** That is step 37.

## Step 37 (pre-registered): brain-gate chemotaxis assay of the step-36 cell

Script: `chemo_v15b/run.sh` (pre-registration in its header, committed before the run).

**Setup.**
- Brain PDM-DN gate (no oracle); chemo_v14 body with the LIF hold; steering current 0, b 0, g 3.6e-11, f 1.0, cast background 200 Hz × 5e-11 A; hash seed pinned.
- Intact: 4 bearings × seeds 0–3 × 120 s.
- Gate-off control (gate current 0): 4 bearings × seeds 0–1.

**Criteria.**
- **H1 (legacy):** mean NI over the 16 intact runs > 0.15.
- **P1:** intact NI > gate-off NI in at least 5 of the 6 non-0° pairs.
- **L1:** late |bearing| < 45° in at least 9 of the 12 non-0° intact runs.
- **Paired pass** = P1 and L1. Both H1 and the paired result are reported.

**A pass licenses only the next checks:** fresh held-out seeds, the shuffle control, and touch_v6 re-scored with these cast settings.

New row fields in `run_brain_chemotaxis.py`: `bearing_every_5s_deg`, `late_abs_bearing_deg`, `late_track_bearing_deg`, `net_heading_change_deg`, `brain_mdn_per_30s`.

### Step 37 result: FAIL (H1 0.074, P1 PASS 5/6, L1 FAIL 3/12)

Brain-gate model, f 1.0, g 3.6e-11; scored by `tools/score_chemo_v15b.py`.

- **Mean NI by bearing:** 0°: 0.133, 90°: 0.089, 180°: 0.026, 270°: 0.048.
- **Gate-off pairs crawl straight:** NI 0.83 / 0.79 at 0°, −0.87 at 180°, 0 at 90°/270°.
- From 180°, 1 of 4 intact runs turned around (seed 0: late |bearing| 27°); seed 2 reached 98°, and seeds 1 and 3 stayed near 165°.

**Reading:**
1. **NI ceiling corrected:** a straight crawler scores about 0.8 at 0°, not about 0.26. The earlier "ceiling" was casting.
2. **Casting scrambles the path:**
   - gate-off: net about 1800–2140 µm per 120 s, with a 1 s path of about 2100–2500 µm;
   - intact: net 217–936 µm, with a 1 s path of 3300–5000 µm;
   - this holds at 0° too: aligned runs (late |bearing| 7–37°) score only NI 0.10–0.18.
3. **Casting is not modulated by heading direction:** cast spikes are 132–271 per run at 0° and 184–267 at 180°. L1 larvae suppress turning when heading up-gradient. At f 1.0 a steady up run and a steady down run both cancel, as the advisor predicted. The brain's PDM-DN does carry the difference (about 1.8–2.5 Hz rising vs about 4.2 Hz falling, brain_gate_v2), but the tonic subtraction removes it.
4. **MDN is not involved:** axial MDN 0 in every run; brain MDN 600–1000 spikes per run stay below the relay's threshold.
5. Forward waves are 20–24 per 120 s in every run, intact and gate-off: the ceiling of about 0.2 Hz.

**Next (step 38):** no tonic subtraction (f 0). Place the cast threshold between the brain's up-run and down-run PDM-DN rates via the gate current, so that turning is suppressed going up and raised going down. First a pilot on train seed 0 at 0° vs 180°, readout cast spikes up vs down; then pre-register the four-bearing assay.

Open problem: each cast bout throws the body around. Even at 0°, net displacement falls to about 1/3 of gate-off.

### Step 38 pilot (train seed 0, 60 s, brain gate, f 0; in continuously casting runs)

| g | cast spikes 0° / 180° / no odor | net µm 0° / 180° / no odor | PDM-DN Hz 0° / 180° / no odor |
|---|---|---|---|
| 6e-11 | 1880 / 2080 / 3615 | 113 / 99 / 113 | 4.80 / 5.20 / 8.75 |
| 9e-11 | 2471 / 3394 / 5294 | 110 / 132 / 78 | 4.15 / 5.43 / 8.75 |
| 1.3e-10 | 3817 / 4590 / 7312 | 60 / 166 / 242 | 4.50 / 5.14 / 8.75 |

**Reading (corrected against the gate-off straight crawls of step 37):**
- Without tonic subtraction every cell casts almost continuously and barely moves (g ≥ 6e-11 is too strong).
- **The brain does encode run direction.** PDM-DN means in the gate-off straight runs (seeds 0–1):
  - up-gradient (0°): 4.96 / 5.98 Hz;
  - perpendicular (90°/270°): 8.80–9.45 Hz;
  - down-gradient (180°): 8.50 / 9.49 Hz.
  - Steadily rising odor suppresses PDM-DN by about 40%. Falling or flat odor sits near 9 Hz.
- In the casting pilot runs the larva's own sweeps buried that difference (4.8 vs 5.2 Hz). My first reading ("barely encodes run direction"; "small for a physical reason") was wrong.
- The "no odor" condition (`bearings none`) is a **uniform field at the start concentration**, not zero odor. Its 8.75 Hz is the no-change level, not an odor-presence effect.
- **The L1 logic fits the brain's signal:** suppress casting while odor rises (about 5–6 Hz), cast otherwise (about 9 Hz).
  - With f 0, a cast threshold near 7.5 Hz needs g ≈ 150 pA / (7.5 × 0.5) ≈ 4e-11.
  - Next pilot: f 0, g {3.0, 3.6, 4.2}e-11, at 0°/90°/180°.

### Step 38 pilot b (f 0, g 3.0–4.2e-11, train seed 0, 60 s): casting still not suppressed going up

| g | cast spikes 0° / 90° / 180° | NI 0° / 90° / 180° |
|---|---|---|
| 3.0e-11 | 859 / 727 / 799 | 0.033 / 0.195 / −0.064 |
| 3.6e-11 | 992 / 820 / 1153 | 0.065 / 0.185 / 0.094 |
| 4.2e-11 | 1189 / 1026 / 1463 | 0.028 / 0.132 / −0.014 |

PDM-DN in these runs: 4.1–5.5 Hz.

### Open-loop PDM-DN transfer function (`tools/probe_pdm_transfer.py`; brain only, seeds 0–3, 30 s per condition)

The brain and ORN transducers are those of the chemo_v14 flags. Both sides get the same concentration (a straight run), adapted at c0 = 0.5. The gate trace is PDM-DN spikes per ms, leaky with τ 0.5 s; the threshold proxy is 150 pA; crossings are counted with a 0.5 s refractory.

| dC/dt (per s) | PDM-DN (Hz) | gate p50 / p90 / p99 | crossings/min, g 1.0 / 1.1 / 1.2 / 3.0e-11 |
|---|---|---|---|
| −1e-2 (sweep scale) | 8.40 | 8.3 / 11.3 / 13.8 | 5.0 / 11.5 / 17.5 / 20 (above threshold 94% of the time) |
| −1.6e-3 (down run) | 8.44 | 8.3 / 11.5 / 14.1 | 7.5 / 14.0 / 24.0 / 22 (93%) |
| 0 (flat) | 8.44 | 8.3 / 11.4 / 14.3 | 4.5 / 10.0 / 18.5 / 20.5 (95%) |
| +1.6e-3 (up run, 16 µm/s × 100/m) | **3.93** | 3.9 / 6.0 / 8.4 | **0 / 0 / 0** / 46.5 (25%) |
| +1e-2 (sweep scale) | 0.92 | 0.8 / 2.0 / 6.2 | 0 / 0 / 0 / 0.5 |

**Reading:**
- **The brain's PDM-DN is a one-sided rising-odor detector.** Flat and falling are identical (about 8.4 Hz). Rising at run speed suppresses it by 55%, and at sweep speed by 89%.
- **This is the L1 signal:** turning is suppressed while climbing. The brain cannot tell down from flat, but L1 behavior is dominated by that suppression too.
- **Every gate current tried since step 35 put the threshold below the flat mean,** so the cast generator saw a sustained supra-threshold drive and cast continuously (paced only by adaptation). The original chemo_v14 setting (g 1.2e-11, f 0.5) subtracted half the drive and never crossed.
- **At g ≈ 1.0e-11 with f 0** the threshold sits in the tail of the flat-odor fluctuations, giving about 4.5–7.5 crossings per minute at flat or falling odor (L1: a few turns per minute) and **0 while climbing**. Turns become discrete, odor-modulated events.
- Caveat: the proxy ignores the cast neurons' background noise and adaptation. The closed-loop rate will differ, so a pilot is needed.

**Next:** closed-loop pilot with f 0, g {0.9, 1.0, 1.1}e-11, brain gate, train seed 0, at 0°/90°/180°. Then a pre-registered four-bearing assay on fresh seeds: seeds 0–3 are spent for this line of work.

### Step 38 pilot c (f 0, g 0.9–1.1e-11, train seed 0, 60 s): casting becomes discrete

| g | cast spikes 0° / 90° / 180° | NI 0° / 90° / 180° | late \|bearing\| 0° / 90° / 180° |
|---|---|---|---|
| 0.9e-11 | 30 / 53 / 76 | 0.44 / 0.20 / 0.07 | 10° / 43° / 128° |
| 1.0e-11 | 90 / 85 / 116 | 0.07 / 0.23 / −0.11 | 7° / 52° / 149° |
| 1.1e-11 | 125 / 125 / 95 | 0.05 / 0.18 / −0.06 | 17° / 27° / 165° |

- Casting falls from 800–7000 spikes to 30–125 spikes per 60 s.
- At 0.9e-11 it is suppressed going up (30 vs 76 at 180°), and the 0° NI is the best yet (0.44).
- One seed per cell; noisy.

## Step 39 (pre-registered): brain-gate chemotaxis with the threshold in the flat-fluctuation tail

Script: `chemo_v16/run.sh` (pre-registration in its header, committed before the run).

**Setup.**
- f 0, g ∈ {0.9e-11, 1.0e-11}, both pre-registered.
- Otherwise as chemo_v15b; hash seed pinned.
- **Fresh seeds 120–123:** 4 bearings × 120 s per g.
- Gate-off pairs on seeds 120–121.

**Criteria per g:**
- H1: mean NI > 0.15;
- P1: NI above the gate-off pair in at least 5 of 6 non-0° pairs;
- L1: late |bearing| < 45° in at least 9 of 12 non-0° runs.
- **PASS = H1 and P1 and L1.**
- Two cells are tested. A pass in one cell goes to confirmation seeds first.

**Also reported:** cast spikes at 0° vs 180°.

**A pass licenses only** confirmation seeds, the shuffle control and the touch re-score.

**Scoring:** `tools/score_chemo_v15b.py <dir> <intact json>`.

### Step 39 result: FAIL in both cells; better than step 37 on every criterion

| | g 0.9e-11 | g 1.0e-11 | step 37 |
|---|---|---|---|
| H1 mean NI (need > 0.15) | 0.120 ✗ | 0.135 ✗ | 0.074 |
| P1 intact > gate-off (need ≥ 5/6) | 6/6 ✓ | 6/6 ✓ | 5/6 |
| L1 late \|bearing\| < 45° (need ≥ 9/12) | 6/12 ✗ | 5/12 ✗ | 3/12 |
| NI 0° / 90° / 180° / 270° | 0.157 / 0.166 / 0.020 / 0.139 | 0.170 / 0.120 / 0.072 / 0.179 | 0.133 / 0.089 / 0.026 / 0.048 |
| cast spikes per run, 0° vs 180° (mean) | 111 vs 152 | 146 vs 214 | 132–271 vs 184–267 |

Gate-off pairs: NI 0.88 / 0.91 at 0°, net 1740–2170 µm per 120 s, never bent over 30°.

**What works:**
- **Turn direction (90° and 270° only; from 180° any heading change improves |bearing|, so those turns carry no information):** 15/20 turns improve bearing at g 0.9e-11, 17/24 at 1.0e-11.
- **Casting is now discrete** (30–300 cast spikes per run, vs thousands per minute before step 38). It is weakly suppressed going up: 1.4× fewer cast spikes at 0° than at 180°.
- **From 90° and 270°:** 6 of 8 runs at g 0.9e-11 end within 45° of the gradient.

**What fails:**
1. **From 180° no run turns around** (late |bearing| 71–131° in all 8 runs). Seed 120 at g 0.9e-11 rotates steadily, about 73° in 120 s. Turns are small (median |Δheading| 15–22°) and rare (about 1 per minute).
2. **Low NI even when aligned:** at 0° the late |bearing| is 3–30°, yet NI is only 0.10–0.30 and net displacement is 570–890 µm, against about 1950 µm gate-off.
3. **The body is bent over 30° for 43–65% of every gate-on run.** That includes runs with only about 30 cast spikes in 120 s (seed 121). Gate-off: 0%. Forward waves are unchanged (19–24). The 1 s path grows from about 2200 to 3000–6000 µm. The waves still run, but a bent body converts them into arcs and side-sway.

**Hypothesis, not yet measured (from the hold design, `src/oraclarva/hold_circuit.py`):** the LIF turn hold is a shift register.
- A cast sets a held bend. Each forward wave passes the bend back 2 segments. Nothing else clears it; it ends only when it leaves the tail, after about 11/2 ≈ 5–6 waves.
- At the model's wave period of about 5 s (Greaney calibration), one cast leaves the body bent for about 25–30 s.
- At 1–3 casts per minute, the body is bent about half the time.

The 5–6 waves and 25–30 s come from the docstring and arithmetic, not from a measurement.

**Tension with the hypothesis:** a one-sided bend held for 25–30 s should turn the larva a lot. Yet:
- turns are small (median 7–22°);
- the 0° runs end within 3–30° of the gradient;
- the 180° run turned only about 73° in 120 s;
- bent fraction barely tracks cast count (about 30 cast spikes gives 0.43, 123 gives 0.51).

So the bend may flip sides at wave or sweep rate, as side-sway, rather than being held on one side. Check: a re-run of seed 121 at 0° that logs the signed bend, the held segments per side and the cast spikes (episode durations and sides).

The step-36 follow-ups on the hold looked at whether blips reset it, not at how long it persists. The hold's persistence is counted in waves (Lahiri 2011: the bend is handed back with the wave). It was set for a faster crawl, so at this crawl rate it turns every cast into a long arc.

**Diagnostic run (prepared before the result):** `chemo_v16_holdoff/run.sh 0.9e-11`, the same model with the turn-hold current at 0, on seeds 120–121 × 4 bearings. It is compared run by run with the step-39 rows. **Predictions, written before the result:**
- **Readouts that tell the two cases apart:** bent fraction, `net_um` and NI at 0°.
- **If the hold is the cost:** at 0° the bent fraction falls well below 0.4, and net displacement and NI rise towards gate-off (about 1950 µm, NI about 0.9).
- **If the cast itself is the cost:** bent fraction stays at 0.4 or higher and 0° NI stays at 0.3 or lower.
- **Not diagnostic:** NI and L1 at 90°, 180° and 270° will probably fall without the hold, since the hold turns casts into heading change.
- **Validity check:** the rows must differ from step 39, and the hold current in the output parameters must read 0.

**Separate problem:** no turnaround from 180°. At about 1 turn per minute and about 20° per turn, even a perfect fix of the hold cannot reach 135° in 120 s.

**Seed hygiene:** seeds 120–123 are now seen. Tune any hold or cast change on train seeds (0–6), and pre-register the next test on fresh seeds. Any hold change must stay neuron-based and triggers the touch re-score.

### Step 39 diagnostics: the hold amplifies single cast spikes into S-shaped bends

**Hold-off run** (`chemo_v16_holdoff`, g 0.9e-11, turn-hold current 0; confirmed in the output parameters and the rows differ):

| seed, bearing | hold off: NI / net µm / bent / late \|b\| / cast | hold on (step 39) |
|---|---|---|---|
| 120, 0° | 0.310 / 1409 / 0.24 / 20° / 94 | 0.128 / 744 / 0.51 / 24° / 123 |
| 121, 0° | 0.457 / 1542 / 0.17 / 17° / 34 | 0.214 / 712 / 0.43 / 15° / 30 |
| 120, 90° | −0.038 / 392 / 0.48 / 96° / 169 | 0.208 / 981 / 0.48 / 8° / 140 |
| 121, 90° | 0.042 / 1321 / 0.35 / 80° / 44 | 0.164 / 525 / 0.64 / 14° / 35 |
| 120, 180° | −0.077 / 418 / 0.52 / 172° / 193 | 0.001 / 446 / 0.65 / 131° / 165 |
| 121, 180° | −0.126 / 800 / 0.41 / 132° / 64 | −0.035 / 388 / 0.63 / 128° / 76 |
| 120, 270° | 0.243 / 1310 / 0.36 / 29° / 134 | 0.184 / 904 / 0.50 / 21° / 111 |
| 121, 270° | −0.035 / 1185 / 0.36 / 93° / 45 | 0.236 / 723 / 0.46 / 13° / 24 |

**Against the pre-written predictions:**
- **At 0°, the hold-is-the-cost case holds in part (2 seeds):** bent fraction falls from 0.43–0.51 to 0.17–0.24. Hold-off recovers 55–67% of the net-displacement gap to gate-off (about 1400–1540 µm), but only about 25–35% of the NI gap (0.31–0.46).
- **Not all of it:** gate-off reaches about 1950 µm and NI about 0.9. The casts and their own bends cost the rest.
- **At 90° and 270°, steering collapses without the hold:** late |bearing| is 80–96° in 3 of 4 runs, against 8–21° with it. The hold is both the steering effector and the main cost.

**Episode structure** (re-run of seed 121 at 0°, hold on, which reproduces the step-39 row exactly; logged every 50 ms):
- **Short episodes:** 20 episodes over 30°; median 2.2 s, p90 5.8 s, longest 8.3 s.
- **Sides alternate,** and the register often holds both sides at once in different segments (e.g. 1 left and 7 right segments held). The body is S-shaped, not held on one side for 25–30 s. The pre-run hypothesis was wrong in that detail.
- **Cast activity is tiny:** 30 spikes in 120 s, arriving as isolated 1–2 spike events every few seconds. Each one sets the hold through the suprathreshold cast relay (`RELAY_A`), and the register carries it back for several waves.
- **The bend reaches 50–75°** with 4–8 held segments.

**Reading:**
- **The blips are gate-driven signal, not noise:** gate-off runs share the cast background and have 0 cast spikes, and within every seed cast spikes are 1.2–2.5× higher at 180° than at 0°. The hold turns each isolated cast spike into a held bend lasting several waves, and the resulting S-shapes are what the bent fraction counts.
- **Steering still works through it:** blips are more frequent heading down, so the bends carry a net bias, and late |bearing| at 90°/270° is good with the hold on. The price is the 0° efficiency.
- **Burst-only hold relay, rejected before building:** at this gate setting almost every cast event is 1–2 spikes, so a burst-only relay would behave like the hold-off run (steering lost).

### Per-individual PDM-DN baseline (step 39 rows and open-loop probe; no new model runs)

Seeds are individuals: `BrainContext.network(seed)` draws a fresh realization of the connectome's unknown signs (`sample_signs(seed)`). Cast spikes, NI and failure track the seed more than the bearing:

| seed | open-loop PDM-DN flat / up-run (Hz) | closed-loop PDM-DN mean, g 0.9e-11 | cast spikes per run (0/90/180/270°) | runs failing L1 or 0° NI < 0.1 |
|---|---|---|---|---|
| 121 | 6.7 / 2.1 | 3.2–4.5 | 30 / 35 / 76 / 24 | 180° only |
| 122 | 7.5 / 3.2 | 4.0–4.7 | 58 / 52 / 80 / 56 | 180° only |
| 120 | 8.8 / 4.5 | 5.3–5.5 | 123 / 140 / 165 / 111 | 180° only |
| 123 | 9.8 / 6.2 | 6.4–7.0 | 232 / 254 / 285 / 286 | 0° (NI 0.095), 90°, 180°, 270° |

Open loop, train seeds 0–3: flat 7.0–9.5 Hz.

**Reading:**
- The spread between individuals in flat-odor PDM-DN (6.7–9.8 Hz) is as large as the direction signal: seed 123 going up-gradient (6.2 Hz) is about where seed 121 sits at flat odor (6.7 Hz).
- A fixed cast threshold (f 0) cannot sit in the flat-fluctuation tail for every individual. It is too high for low-baseline seeds and too low for high-baseline ones (seed 123 casts 4× more than seed 121 at every bearing).
- Seeds 120–122 at g 0.9e-11 pass L1 in all 6 runs at 90° and 270°. The step-39 failures come from 180° (no turnaround) and from seed 123.

**Candidate lever:** an adaptive threshold. A slow tonic subtraction (f about 1, τ tens of seconds: the existing interneuron with a longer time constant, `--cast-tonic-tau-s`) cancels each individual's baseline while keeping changes within a run on the scale of seconds. Step 37 failed with f 1 because τ was 2 s, which also cancels the direction signal of sustained runs. Open questions: the start transient (the trace starts at 0), and how much a sustained up-run is adapted away.

### Step 39 diagnostics 2: how steering works, and the bound on L1

Two more logged re-runs (hold on, g 0.9e-11, logged every 50 ms):
- **Seed 121, 90°:** NI 0.164, bent 0.64. 18 cast bouts of 1–5 spikes. The hold is right-dominant 66% of the time and left-dominant 26%. That persistent bias carries the heading from 90° to 10–20°: steering is a held bias, not discrete turns.
- **Seed 123, 0°:** NI 0.095. 43 bouts of up to 27 spikes. The hold is balanced (42% / 47%), bend episodes are short (median 0.75 s), and heading stays within ±23° while the body thrashes.
- In both runs some segment is held 99% of the time.

**Bound on the step-39 criteria (from the rows):**
- Even if seed 123 behaved like seeds 120–122, mean NI would be about 0.15 and L1 at most 8/12, because every 180° run fails.
- A pass needs 180° turnarounds, and the oracle gate did not produce one either (step-36 follow-up, seed 4: late |bearing| 166°, with casts swinging the body towards the rejected side).
- So L1 is bounded by the body's turning mechanics, not by the gate. A per-individual adaptive threshold (slow tonic subtraction with an adapted start, `--cast-tonic-tau-s` and `--cast-tonic-init-gate`, both added) may still reduce seed-123-type thrashing. It goes to an offline brain-only probe first, not to body runs.

**Re-ordered plan:**
1. **Turn mechanics (blocks L1):** back to the step-36 open item. In L1 the head sweeps over a nearly stationary body, peristalsis pauses during a cast (Lahiri 2011), and the body then follows the accepted head direction. Here the casts move the whole body, and the hold keeps it S-shaped.
   - First a measurement with the oracle gate on train seeds: is crawling stopped during casts, where does the cast bend sit along the body, and how much heading change per accepted cast?
   - Then a pre-registered body change, scored first on the oracle (turnaround from 180°), then on the brain gate.
2. **Adaptive threshold:** the offline probe (tonic-subtracted crossings per seed: flat, sustained up-run after 2–3 τ, start transient) before any body run.

### Adaptive-threshold offline probe (`probe_pdm_transfer.py --tonic-taus`, train seeds 0–3, brain only)

**Protocol:**
- f 1. The tonic trace starts at 8.4 gate units (the train-seed flat mean) and integrates through the 10 s pre-roll at c0.
- 90 s at constant dC/dt.
- Readout: upward crossings of 150 pA by g·(gate − tonic), per minute, over the last 30 s (first 10 s in brackets where it matters).

| τ, g | flat (seeds 0/1/2/3) | down-run −1.6e-3 /s | up-run +1.6e-3 /s |
|---|---|---|---|
| 10 s, 2.5e-11 | 6 / 12 / 6 / 12 | 10 / 6 / 6 / 4 | 0 / 0 / 0 / 0 |
| 30 s, 2.5e-11 | 6 / 16 / 4 / 12 | 10 / 6 / 8 / 4 | 0 / 0 / 0 / 0 |
| 30 s, 3.0e-11 | 10 / 26 / 10 / 14 | 16 / 12 / 16 / 6 | 2 / 2 / 2 / 0 |
| 60 s, 2.5e-11 | 6 / 20 / 4 / 12 | 10 / 12 / 8 / 4 | 0 / 0 / 0 / 0 |

**Reading:**
- **Going up stays suppressed after 2–3 τ:** at g ≤ 2.5e-11 there are 0 crossings in every seed at τ 10–60 s. The up-run is still well below the adapted mean (excess −0.35 to −2.6 gate units).
- **Flat and down-run look alike:** PDM-DN is a one-sided rising detector (flat ≈ falling), so adapting to the flat level also adapts to a down-run. Casting is then set by "not improving", which is the L1 rule (turn rate is raised unless odor rises).
- **The spread between individuals is not removed:** about 4–16 crossings per minute at flat (seed 1 high, seeds 0 and 2 low). Mean subtraction cancels the baseline, not the size of the fluctuations; p99 excess is 4.7–8.2 gate units.
- **Start transient:** τ 10 s converges within the pre-roll. At τ 60 s seed 1 still carries +0.86 units of mis-initialization after 100 s.
- Candidate for the brain-gate assay once turn mechanics work: τ 10–30 s, g about 2.5e-11, adapted start. Not yet tested in closed loop, where body sway pulls the PDM-DN mean down.

## Step 40 prep: turn mechanics under the oracle gate (train seeds, diagnostic)

**Setup:**
- Oracle gate K 300, f 1.0, g 3.6e-11, cast background, LIF hold (the step-36 cell).
- Seeds 4 and 5 from 180°, and seed 4 from 90°; 120 s each.
- Logged every 50 ms: cast spikes, A27h spikes per segment, held segments, all 13 body nodes.
- Bouts = cast events at least 10 spikes long, with gaps of 1 s or less.

| run | NI | net µm | late \|b\| | bouts | time in bouts | A1 wave arrivals per min, in bouts vs outside (misleading; see finding 1) | net heading change (mid→tail axis) |
|---|---|---|---|---|---|---|---|
| seed 4, 180° | 0.002 | 278 | 149° | 15 | 19% | 10.8 vs 4.9 | −32° |
| seed 5, 180° | 0.027 | 803 | 100° | 14 | 17% | 23.4 vs 9.6 | −90° |
| seed 4, 90° | −0.030 | 158 | 91° | 14 | 20% | 0 vs 3.8 (6 waves in 120 s) | 0° |

**Mean |joint angle| head→tail** (seed 4, 180°):
- in bouts: 0.1, 0.1, 6.6, 6.7, 5.6, 5.8, 5.9, 11.2, 4.7, 3.9, 0.9;
- outside bouts: 0.1, 0.1, 11.5, 11.8, 11.9, 11.3, 9.7, 9.1, 5.9, 4.0, 0.9.

The other runs look the same.

**Findings (corrected after re-analysis; the first draft counted wave arrivals at A1, which mark waves that started about 3 s before):**
1. **Crawling runs independently of casting.** Wave onsets at the origin (A5) come at the same rate in bouts as overall: 5.4 vs 6.0, 11.6 vs 12.0 and 2.4 vs 3.5 per minute. Crawling neither pauses nor speeds up during a cast. In L1, peristalsis stops while the head sweeps (Lahiri 2011).
   - The oracle runs make only 6–24 waves per 120 s, against 19–24 under the brain gate in step 39. The oracle also drives SEZ-DN1, which may suppress wave initiation; the step-36 stop-relay entry applies.
   - The run that made the fewest waves (seed 4, 90°: 7 onsets) turned 0° net.
2. **The head joints never bend.** Joints at nodes 1–2 stay at 0.1°, while every other joint moves.
   - The body does have passive yaw hinges at nodes 1–11 (`mujoco_body.py`), so the front is not rigid by construction.
   - Nothing drives it: cast output goes to A1–A3 only (`steering_segments`, `l1_axial_steering_v1.json`), and thoracic homolog muscles exist only in T2–T3 (`--thoracic-homolog T2 T3`).
   - The cast bend and the held bend therefore sit at joints 3–8. L1 casts are anterior bends of the head and thorax.
3. **Casts rotate the body, and the gaps undo it.** Heading here is the rear axis (nodes 9→12), which the hold does not bend:

   | run | summed in bouts | summed in gaps | net |
   |---|---|---|---|
   | seed 4, 180° | −60° | +43° | −17° |
   | seed 5, 180° | −118° | +13° | −91° |
   | seed 4, 90° | −117° | +105° | −1° |

   The mid→tail axis, which the hold bends, had hidden this. Centroid track direction over 10 s windows swings by up to ±180°: the larva wanders without progressing.
4. **The body is more bent between bouts than during them** (the hold's S-shapes).

**Reading:** each cast rotates the body, and the following gap largely reverses it. This is the step-36 observation "casts swing to the rejected side, the hold turns back", now measured on an axis the hold does not bend. The candidate changes are:
- **(a)** pause waves during casts;
- **(b)** an anterior cast bend, which would need T1 and thoracic steering drive, a body/neural change that triggers re-scoring of crawl and touch.

Neither is chosen yet. Next: the isolated cast-then-crawl assay (step 26 / 30b tools). Script one calibrated 1.65 s sweep with the hold on and off, and read where the bend forms, its peak angle, and the heading after each following wave, against the 30° calibration. Change one thing at a time.

### Step 40 prep 2: isolated sweep assay (brain-free; diagnostic)

**Setup:**
- Harness and body as `calibrate_neural_turn_v19.py`, with the LIF hold at the step-30b pick (2e-10 A, fraction 0.5, shift 2).
- Posterior touch at 2 s starts forward waves; 30 s runs.
- The cast neuron is driven by 3e-10 A for the given time (231 spikes in 1.65 s).
- Heading is the rear axis at the end, which the hold does not bend; run heading is the centroid direction over 20–30 s.

| run | cast spikes L/R | head peak vs body | head at sweep end | rear axis at end | run heading 20–30 s | net µm | A27h:A1 |
|---|---|---|---|---|---|---|---|
| control | 0/0 | 0° | – | 0° | 0° | 403 | 5 |
| left 1.65 s at 0.5 s, hold | 231/0 | 85° | 82° | 28° | 29° | 310 | 5 |
| same, no hold | 231/0 | 85° | 82° | 7° | 8° | 313 | 5 |
| left 0.3 s, hold | 57/0 | 84° | 30° | 34° | 34° | 338 | 5 |
| left 1.65 s then right 1.65 s, hold | 231/229 | 82° | −76° | 30° | 14° | 48 | 1 |
| left 1.65 s at 10 s (while crawling), hold | 231/0 | 86° | 81° | 20° | 53° | 324 | 5 |
| same, no hold | 231/0 | 86° | 81° | 3° | 3° | 373 | 5 |

Joint angles at the sweep peak: 0, 0.1, −22.7, −22.1, −21.9, −21.6, −21.2, 2.4, … The bend is spread evenly over joints 3–7, and the two front joints stay straight.

**Findings:**
1. **The body does not follow the head.** A full sweep reaches 85°, about the size of an L1 head swing (well over 45°; Luo 2010), but the body turns only 20–34° with the hold and 3–8° without it.
   - The turn is the same after a 0.3 s sweep as after a 1.65 s sweep, but both sweeps peak at about 85°. 57 spikes already produce the full bend (the cast body's muscle state latches), and the "head 30°" at the end of the short drive was a bend still growing. So this does not yet show that the turn ignores sweep size: a dose-response is running.
   - In L1 the run direction follows the head angle at acceptance (Luo 2010; Lahiri 2011).
2. **The step-30b calibration missed this.** It used a single register spike with no real sweep, and its T5 compared the run with the head angle at 15 s, which is itself the held bend. Its 30° target was met by the hold alone.
3. **One run with opposite sweeps had only 1 wave in 30 s** (control 5), with net displacement 48 µm. This is confounded: the right sweep (2.15–3.8 s) overlapped the touch at 2.0 s that starts the waves. Hold state was not logged, so "the left side was kept" is not shown. Step-39 runs with alternating casts made 19–24 waves, so a general stall is unlikely. Controls are running.
4. **The cast bend is a C-bend of joints 3–7 (T2 to about A3), with a straight head.** It is not an anterior head sweep.

**Reading (provisional):**
- A full sweep turns the body by only 20–34°.
- Turn size is already a hold parameter: the step-30b grid reached 37° at fraction 0.75 and 78–128° at shift 1. Those settings were rejected by a T5 that compared the run with the held bend; they should be re-scored with a real sweep before any new circuit.
- Candidates for step 40, one at a time, scored first in this isolated assay:
- **(i)** make the hold graded by sweep amplitude, i.e. hold recruitment set by the cast neuron's activity in the last bout, so the body follows the accepted head angle;
- **(ii)** find and fix the stall after opposite sweeps;
- **(iii)** pause waves during casts, deferred until (i) and (ii) are settled.

### Step 40 prep 3: the cast effector is all-or-none; no crawl stall

**Dose-response** (brain-free, no posterior touch, hold off; brief suprathreshold pulses into cast:left at 0.5 s):

| pulses (cast spikes) | head peak (time) | head angle at 1, 2, 3, 4, 8, 12 s | time over 30° |
|---|---|---|---|
| 1 (4) | 82.5° (2.3 s) | 62, 82, 42, 30, 21, 15 | 3.1 s |
| 2 (6) | 82.5° | 62, 82, 43, 30, 22, 15 | 3.1 s |
| 5 (13) | 82.6° | 62, 82, 44, 30, 21, 15 | 3.05 s |
| 15 (36) | 82.8° | 62, 82, 49, 30, 22, 16 | 3.2 s |
| 57 (120) | 83.5° | 62, 82, 72, 30, 22, 16 | 3.45 s |
| 2 (6), hold on | 82.6° | 62, 82, 76, 74, 69, 67 | 11.3 s |

**Where it saturates** (trace of the 1-pulse run):
- 4 cast spikes → 7 relay (`field_sensory:left`) spikes → 8 spikes in each steering premotor (A1–A3) → 4 spikes in each of 48 motor neurons. All of this happens by 0.7 s, and no neuron fires after that.
- The bend keeps growing to 82° at 2.3 s (muscle activation rise τ about 0.6 s), then relaxes over about 10 s.
- The joint bending damping τ is 0.2 s, so the slow tail is most likely lateral ground drag: a bent body that is not propelled cannot straighten without sliding sideways.
- So the brain-gate blips of 1–5 spikes in step 39 each produced a full 82° head swing. That is the source of the bent fraction even with the hold off (0.17–0.24). With the hold on, the bend is kept at about 70° (S-shapes).

**Stall controls** (50 s, hold on, posterior touch at 2 s; control 9 waves, net 582 µm):

| run | waves (A27h:A1) | net µm | rear axis at end |
|---|---|---|---|
| left then right, both before the touch | 10 | 396 | −14° |
| left then left, before the touch | 9 | 484 | +33° |
| left at 10 s | 9 | 524 | +12° |
| left then right at 10 s | 9 | 519 | −25° |

There is no stall. The 1-wave run in prep 2 was an artifact of the sweep overlapping the touch onset. The last side wins (left then right turns right).

**Reading:**
- The decision is graded by the PDM-DN gate (how many cast spikes), but the effector throws that away: any cast event gives the same full head swing, held for seconds.
- In L1, head sweeps differ in size and accepted sweeps are often small (Lahiri 2011: sweep sizes vary; Luo 2010).
- Turn size per decision (12–33° here, from the hold) is not the main limit by itself. The main limit is that every blip, correct or not, costs a full swing.

**Step 40 candidate (effector):** a graded cast effector. Head-swing size should scale with the cast bout's spike count, via motor-neuron recruitment that grows with relay activity (as the hold's recruitment fraction does), not one relay burst that recruits all 48 MNs.
- Pass criteria to be set before building, in this assay: 1–2 spikes give a small bend (e.g. under 20°), a 1.65 s bout gives 52–57° (the calibrated sweep), and step-30b turn and crawl targets still hold.
- A crawl and touch re-score follows any change.

### Step 40 prep 4: exact dose-response from 1 cast spike (brain-free, no touch)

**Method:** pulses of 2e-9 A into cast:left every 20 ms, from 0.5 s; one pulse gives exactly 1 cast spike. MN = steering motor-neuron spikes, A1–A3 left. Head = head vs body angle.

| cast spikes | relay | premotor | MN spikes | head peak | head at 2, 4, 6, 8, 10, 12 s | time over 30° |
|---|---|---|---|---|---|---|
| 1 | 2 | 9 | 48 | 82.4° | 82, 30, 25, 21, 18, 15 | 3.05 s |
| 3 | 7 | 30 | 192 | 82.6° | 82, 30, 26, 21, 18, 15 | 3.0 s |
| 6 | 13 | 57 | 312 | 82.7° | 82, 30, 26, 22, 18, 16 | 3.05 s |
| 16 | 33 | 147 | 624 | 83.2° | 82, 30, 26, 22, 19, 16 | 3.3 s |
| 61 | 123 | 552 | 2040 | 85.1° | 82, 55, 28, 24, 20, 17 | 4.45 s |
| 1, hold on | 2 | 9 | 4752 | 82.5° | 82, 74, 72, 70, 68, 67 | 11.3 s |
| 61, hold on | 123 | 552 | 6900 | 85.1° | 82, 78, 74, 72, 70, 68 | 11.3 s |
| hold register spike only (no effector) | 0 | 0 | 4704 | 58.9° | 47, 52, 55, 57, 58, 59 | 11.0 s |

**Reading:**
1. **One cast spike gives a full swing.** One spike in each of the 48 steering MNs saturates the bend (82°). Further spikes raise MN spikes 40-fold and the bend by 3°. The saturation is at the muscle or body. The only grading lever left is recruitment (how many MNs fire), which the hold already uses: step-30b fraction 0.25, 0.5 and 0.75 gave heads of 23–26°, 36° and 43°.
2. **The hold is also all-or-none per spike.** One register spike holds 59° at rest (fraction 0.5; without waves the bend is never shifted out). With the effector it holds 67–74°. A graded effector alone would therefore not stop blips from causing large held bends.
3. **The capacity reference** (53–57°, L2 first head sweeps, Lahiri 2011; used since step 11) is exceeded by a single spike. The L1 scorecard target for posture is bent ≥ 30° in 22.5–37.5% of frames (Almeida-Carvalho 2017). Step 39 gave 43–65%, gate-off 0%.

**Step 40 direction (to pre-register before building):** grade both the cast effector and the hold by cast activity, through recruitment (size principle: steering premotor and hold neurons split into levels with staggered thresholds, each driving a share of the MNs). A blip then recruits a small share and a sustained bout recruits all. Pass criteria are curves in this assay with the hold on: head bend and turn against cast spike count, from 1 to about 60. Then a gate re-pilot on train seeds, since steering at g 0.9e-11 relied on blips setting full holds.

## Step 40a (pre-registered 2026-12-09, before building): graded cast effector by recruitment

**Change (neuron-based, spec §2):**
- Each steering premotor (A1–A3, per side) is split into K = 4 levels: `premotor:steering:<seg>:<side>` is level 0, and `…:L1` to `…:L3` are levels 1–3.
- Each level drives a disjoint quarter of that hemisegment's steering MNs (sorted order), with the same motor current as now.
- The relay (`field_sensory:<side>`) excites level k with weight w0 · r^k, where w0 = `premotor_current_a` = 2.4e-9 A (unchanged).
- Level 0 fires on one relay spike. Higher levels need relay spikes close together (temporal summation within τ_m 20 ms), so they fire only in sustained bouts (a size-principle recruitment).
- K = 1 is the current model, and stays the default.

**Calibration (isolated assay, brain-free, hold OFF, no touch; `dose3`-style pulses):**
- Grid: r ∈ {0.10, 0.15, 0.20, 0.30}.
- Doses: 1, 3, 6, 16 and 61 cast spikes (20 ms apart, as prep 4).

**Targets:**
- E1: 1 cast spike gives a head peak ≤ 30°.
- E2: 61 spikes (a 1.2 s bout) give a head peak ≥ 53° (L2 first head sweep, Lahiri 2011).
- E3: head peak does not decrease with dose.
- E4: the posterior-touch crawl control (no casts, 50 s) keeps its wave count (9) and net displacement within 5%. Trivial, since the change is silent without cast activity, but checked.

**Pick:** the largest r that meets E1–E4 (the smallest change from now). None eligible → negative; report which target fails.

**Not adopted on its own:** the hold stays all-or-none per spike (one register spike holds 59°). Step 40b grades the hold the same way, with its own pre-registration. Then a gate re-pilot on train seeds (0–6), then a pre-registered chemotaxis assay on fresh seeds, then crawl and touch re-scores.

### Step 40a result: negative (E1 fails in every cell)

| cell | head peak at 1 / 3 / 6 / 16 / 61 cast spikes | crawl waves / net µm | E1 | E2 | E3 | E4 |
|---|---|---|---|---|---|---|
| K 1 (current) | 82.4 / 82.6 / 82.7 / 83.3 / 85.1 | 9 / 582 | ✗ | ✓ | ✓ | ✓ |
| K 4, r 0.10 | 37.8 / 38.0 / 38.1 / 38.7 / 41.2 | 9 / 582 | ✗ | ✗ | ✓ | ✓ |
| K 4, r 0.15 | 37.8 / 59.3 / 59.3 / 59.3 / 59.3 | 9 / 582 | ✗ | ✓ | ✓ | ✓ |
| K 4, r 0.20 | 37.8 / 64.4 / 64.6 / 65.3 / 67.3 | 9 / 582 | ✗ | ✓ | ✓ | ✓ |
| K 4, r 0.30 | 37.8 / 64.5 / 64.6 / 65.3 / 67.6 | 9 / 582 | ✗ | ✓ | ✓ | ✓ |

No pick.

**Reading:**
1. **Bend vs recruitment is steeply nonlinear:** a quarter of the steering MNs (level 0 alone) bends the head 38°, and all of them bend it 82°. With K 4, a single spike still swings the head 38°.
2. **The grading follows firing rate, not bout length.** Higher levels need relay spikes within about τ_m (20 ms) of each other. At r ≥ 0.15, 3 cast spikes 20 ms apart already recruit nearly all levels; at r 0.10 no dose recruits beyond level 0. So the effector reads the instantaneous cast rate (the relay bursts about 2 spikes per cast spike), not how many spikes the bout has.
3. **The crawl is unchanged (E4)** in every cell, as expected.

**What a graded effector would need (not tested):**
- finer shares (K 8 or more) for E1;
- an integrator with a slow time constant (about the 1–1.5 s bout) between the relay and the levels, so that recruitment grows with bout length.

The current LIF network has a single 5 ms excitatory synaptic τ. A slow integrator would be a new neuron type (e.g. a self-exciting accumulator with leak), which is a larger hypothesis. Both go to a new pre-registration if pursued.

### Step 40 prep 5: the body's turning ceiling is below the L1 criterion

**Isolated assay** (brain-free; posterior touch at 2 s; about 20 waves per 105 s, i.e. one wave per 5.25 s):
- One cast spike on the left every 10 s (about every 2 waves) from 5 s, effector plus LIF hold, so every decision is correct and on the same side.
- Rear-axis rotation (nodes 9→12; the hold does not bend this axis).

| hold fraction | shift | rotation at 30 / 60 / 100 s (repeated) | net µm | one cast only: rotation at 45 s |
|---|---|---|---|---|
| 0.25 | 1 | 23 / 70 / 114° (120° at 105 s) | 586 | 27° |
| 0.25 | 2 | 16 / 45 / 75° | 794 | 13° |
| 0.5 | 1 | 16 / 56 / 93° | 417 | 35° |
| 0.5 | 2 (current) | 16 / 48 / 85° | 599 | 16° |
| 0.75 | 1 | 5 / 31 / 65° | 348 | 38° |
| 0.75 | 2 | 5 / 29 / 56° | 483 | 18° |
| no hold | – | 7 / 13 / 14° | 1185 | – |

**Decision consistency in the oracle runs** (held side after each cast event):
- seed 4 at 180°: same as the previous event 20/30;
- seed 5 at 180°: 11/27;
- seed 4 at 90°: 20/25, mostly right, yet the net rotation was 0°.

**Reading:**
- **At this one cadence, the body turns too slowly for L1.** With a perfect same-side decision every 2 waves, the best tested setting turns 114° in 100 s and the current one 85°. L1 from 180° needs about 135° by about 100 s (late |bearing| is the median over the last 30 s).
- **This is not yet a ceiling:**
  - the best cell is at the corner of the grid (lowest fraction, lowest shift);
  - repeats are sub-additive (one cast settles at 16°, ten give 85–95°);
  - each cast first swings the rear 2–6° the wrong way;
  - oracle seed 5 turned 91° in 120 s with only 11/27 same-side decisions, so this assay does not capture all of the closed-loop turning.

  A scan of cadence (every wave, 2, 4 waves), fraction 0.125, and register-only vs cast spike follows.
- **Rotation comes only through crawling:** about 5° per wave at the current setting, 6° at best. The rate is set by degrees per wave × waves per second.
- **Smaller held bends turn more** (fraction 0.25 > 0.5 > 0.75 when repeated): a strongly bent body converts waves into rotation poorly. Shift 1, where the bend stays anterior longer, turns more than shift 2.
- **The single-cast turn at the current setting is 16°,** not the 30° of step 30b. That was the centroid run heading over 15–25 s; here it is the rear axis at 45 s.

**Levers, all affecting other scorecard items:**
1. **Wave rate.** The model's 5.25 s wave period matches the Greaney calibration, but Heckscher 2012 L1 has a 0.6–2.1 s period. If rotation per wave were unchanged, Heckscher's rate would rotate 2.5–9× faster. That is untested: muscle rise τ is 0.6 s, so faster waves may not give the same rotation per wave.
2. **Degrees per wave:** hold fraction and shift (the step-30b grid). Shift 1 conflicts with Lahiri's 2 segments per wave.
3. **Turning without waves.** In L1, a large head cast reorients the anterior body while peristalsis pauses, and the body follows on the next waves (Lahiri 2011). Here a cast does not rotate the rear: rear-axis change after one cast is about 0° without crawling (dose runs).

**Criterion and calibration:**
- **The L1 bar stays as pre-registered** (step 39 remains FAIL). A sourced bar (L1 degrees per turn, turnaround time) would be written before any new run and reported alongside the old one.
- **Step 30b needs reconciling.** Its 30.5° turn was a centroid direction at 15–25 s, with the bend still in the body, from a register spike alone. Here one cast settles at 16° on the rear axis. If 16° stands, step 30b's T3 (≥ 30°) pass needs re-marking.
- **The gap is angle per turn, not turn rate:** the 10 s cadence is 6 decisions/min, above the L1 band of 2.4–4.75 turns/min.

### Step 40 prep 6: turning-ceiling scan (brackets the maximum)

Same assay as prep 5: rear-axis rotation at 100 s, one same-side event per period, 20 waves per 105 s.

| setting | cast every wave (5.25 s) | cast every 10 s | cast every 21 s | hold-register spike only, every 10 s |
|---|---|---|---|---|
| fraction 0.125, shift 1 | 55° | 71° | 45° | 51° |
| fraction 0.25, shift 1 | 62° | 114° | 93° | 121° |
| fraction 0.5, shift 2 (current) | 37° | 85° | 86° | 85° |

**Reading:**
- **The maximum is bracketed.** Fraction 0.25 with shift 1 at one event per 2 waves gives 114–121° at 100 s. A smaller fraction (0.125) is worse, and so are faster (every wave) and slower (every 4 waves) cadences. No hold setting in reach clears 135° by 100 s with margin, and closed-loop decisions are same-side only 11–20 of about 27.
- **Casting every wave is worse than every 2 waves** (37–62° against 85–114°): a cast during the next wave undoes part of the turn.
- **Hold-register spikes alone turn as much as casts** (121° vs 114°, 85° vs 85°). The cast's own head swing adds nothing to the turn: the turn comes from the hold carried back by waves.
- **Turning is about 1°/s.** Gomez-Marin, Stephens and Louis 2011 (Nat Commun 2:441) define a larval turn as reorientation faster than 12°/s, the crossover in the reorientation-speed distribution; the stage is still to check. The model's rear axis never reaches that rate. A larval turn is a fast reorientation by a head cast that the body follows. The model turns only by slow drift, wave by wave.

**Conclusion (per the decision rule written before this scan):** no in-model hold setting clears the 120 s L1 bar. Passing needs either:
- **(a)** a faster crawl rhythm (the Greaney vs Heckscher conflict), or
- **(b)** turning without waves: a cast that reorients the body itself (head and anterior body sweep, then the body follows within a stride), as larval turns at > 12°/s require.

That choice rests on a paper, not on more runs:
- L1 free-crawl stride period on agar;
- L1 turn angle and reorientation speed;
- how the posterior body follows an accepted cast.

Step 39 stays FAIL against the pre-registered bar.

### Literature: how the body follows a head sweep (Lahiri et al. 2011, PLoS ONE 6:e23180; second instar, agar)

Quoted from the article text:
- **Head sweeps:** a sweep is flagged when the body bend exceeds 40°. Sweeps are split into small (< 90°) and large (> 90°). A sweep's onset "occurs after the end of the previous peristalsis cycle".
- **Small sweeps:** the region of asymmetric contraction moves posteriorly about 2 segments per wave, and "after 3–4 peristalsis wave[s], the entire larva has made its way around the bend".
- **Large sweeps:** "after 4–6 peristalsis cycles, the entire larva makes its way around the original pivot point".
- **Per wave:** each wave gives about 0.13 body lengths of forward displacement.
- **Not reported in the text:** run speed, stride period, turn angle statistics, and reorientation speed.

**Against the model:**
- **The mechanism is the same:** the bend is handed back about 2 segments per wave, as in the hold with shift 2.
- **The outcome is not.** In the larva the whole body comes around the bend, so the heading change is about the accepted head angle (≥ 40°, often > 90°), completed within 3–6 waves.
- **In the model,** an 82° head swing leaves 13–18° of rear-axis rotation (prep 5, single cast), nearly independent of hold fraction (0.25 / 0.5 / 0.75 → 13 / 16 / 18°). The bend is lost while it is handed back.
- **Arithmetic:** if each accepted sweep turned the body by its head angle, two decisions of about 80° would turn a larva around from 180° in about 40 s at the model's current wave rate. The wave rate is not the binding limit; the loss of the bend is.

**Next diagnostic:** after one cast with the hold on, log the joint angles at every wave, to see where the bend is lost. Candidates:
- the head straightens when the cast effector releases (about 3 s), while the hold covers only T2–A2;
- unilateral hold contraction is overridden by the bilateral wave contraction;
- the held bend is too small to begin with (fraction 0.5 holds 59° at rest).

**Diagnostic: shorter intersegmental delay** (`--axial-param intersegmental_delay_s` 0.3 or 0.2, against 0.59; isolated assay; not a model change, crawl and touch not re-scored):
- **The wave count is unchanged** (21 per 105 s). The interval between waves is set elsewhere (recovery and pair-1 gate), not by the transit delay.
- **No-cast net displacement triples** (3700 / 3300 µm, against about 1185 µm).
- **The rotation ceiling is not raised:** 129° (0.3 s) and 101° (0.2 s) at 105 s with fraction 0.25, shift 1, cast every 10 s; 95° and 88° at 0.5 / shift 2.
- **Correction:** turning is faster early but not at the end. At fraction 0.5 / shift 2, delay 0.3 s gives 39° at 30 s against 16°, but the total plateaus near 95°. Shift 1 barely changes.
  - The larger stride (net ×3) is the likely reason; see the stride-vs-shift check.
  - The plateau is unexplained.

### Step 40 prep 7: where the bend is lost (one cast at 5 s, then crawling; logged every 0.25 s)

| time (A1 waves) | head direction (world), hold on | rear direction, hold on | sum of joint angles | head direction, hold off |
|---|---|---|---|---|
| 6.5 s (cast peak) | +58° | −6° | −63° | +58° |
| 10.3 s (wave 2) | +32° | −2° | −37° | +16° |
| 15.3 s (wave 3) | +22° | +1° | −27° | +8° |
| 20.3 s (wave 4) | +20° | +13° | −8° | +6° |
| 25 s onwards | +16–17° | +16° | 0 | +6° |

- **The register hands back about 2 segments per wave:** T2–A2 → A1–A2 → A3–A4 → A5–A6 → none. The joints follow it (full trace below), but the bend shrinks at the first hand-over.
- **But the head direction does not stay.** It returns from +58° to +16° while the rear rotates only from −6° to +16°. The bend straightens mostly by the head swinging back, not by the body coming around it.
- **In the larva the accepted head direction is the pivot,** and "the entire larva has made its way around the bend" (Lahiri 2011). Without the hold the head returns to +6°.
- **This repeats the step-26 trace** ("the head swings back … the body settles near the mean of its bent shape"). The hold has reduced the loss, not removed it.

**Candidate cause, the body's ground interaction (not the circuit):**
- drag is isotropic in this body (forward = backward = lateral = 1.0 N·s/m);
- the two head nodes have no lateral friction (`free_lateral_head_nodes` 2);
- the mouth-hook anchor is off.

Following one's own track (a pivot) needs lateral resistance well above axial resistance, which is the role of the denticle belts. Step 26 found that more lateral friction shrank the cast itself, but that was before the hold existed.

**Diagnostic running:** lateral drag ×1 / ×3 / ×10 × free head nodes 2 / 0, hold on, one cast. Readout: head-direction retention and final rotation.

**Diagnostic result: ground friction does not keep the head direction, with the hold on either.** One cast with hold 0.5 / shift 2. Values are head / rear world direction:

| lateral drag | free head nodes | 6.5 s | 20 s | 60 s |
|---|---|---|---|---|
| 1 | 2 | +58 / −6° | +20 / +13° | +17 / +17° |
| 3 | 2 | +58 / −4° | +20 / +12° | +17 / +17° |
| 10 | 2 | +58 / −4° | +20 / +12° | +17 / +17° |
| 1 | 0 | +27 / −10° | +15 / +4° | +10 / +10° |
| 10 | 0 | +26 / −10° | +20 / +2° | +18 / +12° |

- **Raising the drag coefficient changes nothing.** BODY caps all ground force at the stick force (`ground_stick_force_n` 7 µN, lateral scale 1), so above the cap the coefficient is irrelevant. Step 25 already scanned that cap ×1–32: the turn stayed flat.
- **Pinning the head laterally** halves the cast (+27° against +58°) and ends at 10–18°: no better.
- **This repeats steps 13, 25 and 26 with the hold in place:** a chain on a uniform substrate changes heading only if the friction differs between bending and unbending (step 25). Here every node is in stance while the anterior straightens: T2/T3 straighten from −20° to 0° within about 2 s of the cast, before the next wave, because the hold covers A1–A2 at that point. The body therefore relaxes about its middle.

**What is left: the timing of unbending, not friction magnitude.** In the larva, the anterior is anchored (mouth hooks, Heckscher 2012) while the posterior moves, so straightening carries the rear round to the head. In the model:
- straightening happens mostly between waves, with no anchor;
- the mouth-hook channel is driven only during the wave's head phase.

Untested candidates:
1. the hold covers T2–T3 until the next wave, so the anterior does not straighten before an anchor exists;
2. the anchor (mouth-hook lateral scale, step 26) is coupled to the post-cast resumption of the wave, so the anterior's straightening happens against a pinned head.

Both need care with spec §2 (neuron-driven).

**Full joint trace, hold on.** Joints are numbered 1–11 from the head; the bend is negative:

| time | wave | head / rear direction | bend location (joints) | joint sum |
|---|---|---|---|---|
| 7.0 s | 1 | +55 / −6° | 5–7 at −21° each | −62° |
| 9.5 s | 1 | +40 / −7° | 5–6 at −19° | −43° |
| 11.0 s | 2, hand-over | +22 / 0° | 8 at −11° | −13° |
| 12.0–13.0 s | 2 | +25 / −4° | 7–8 at −16° | −30° |
| 15.5–17.0 s | 3 | +19 / −4° | 9–10 at −16° | −30° |
| 18–20 s | 3, released | +21 / +13° | none | −8° → 0 |

- **The loss is not T2/T3 straightening.** That happens at 7 s with the head barely moving (+58 → +55°).
- **The loss is at the first hand-over.** The cast leaves a bend of about −62° over three joints; the register carries about −30° (two joints at −16°). The excess, about 30°, relaxes in place between 7.5 and 11 s, mostly by the head swinging back (+55 → +22°) while the rear stays near 0°.
- **The held −30° is then carried back faithfully** through two more hand-overs, and on release the rear comes round (−4 → +14°) while the head stays (+19 → +20°). In this last step the body does follow the head.
- **Correction (see the node-position log):** this is not a capacity cap. The same fraction 0.5 carries about 43° at shift 1. The first hand-over loss and the backward drag of the bend are one event: at shift 2 the bend is moved back faster than the body crawls through it.

**Stride vs shift:**
- Lahiri's 0.13 body lengths per wave is about 1.6 of 12 segments, which matches a shift of 2 segments per wave.
- In this assay the net is about 1185 µm per 20 waves without the hold (about 59 µm per wave) and about 30 µm per wave with it, i.e. about 0.4–0.8 segments per wave. The register moves the bend back 2.5–5× faster than the body crawls through it.
- This fits shift 1 keeping twice the single-cast turn, and the shorter delay (larger stride) turning faster early at shift 2.
- A node-position log (bend apex in world coordinates per wave) is next to confirm.

**Node-position log: does the bend stay put in the world?** One cast at 5 s, 30 s run. Body length is 1290 µm along the nodes (108 µm per segment). Stride is head-node displacement per wave after the first.

| hold | stride per wave (waves 3–5) | bend apex in world, 7 → 18 s | head direction at 11 / 17 / 24 s | rear at 24 s |
|---|---|---|---|---|
| 0.5, shift 2 | 0.45–0.70 segment | moves back about 300 µm (2.8 segments) | +22 / +19 / +17° | +15° |
| 0.75, shift 2 | 0.47–0.86 | moves back about 280 µm | +20 / +22 / +19° | +16° |
| 0.5, shift 1 | 0.68–0.71 | about 0.9 segment back per wave (between-wave apex x 393 → 462 → 553 → 658 µm at 10/15/19/24 s) | +29 / +43 / +44° | +9° |
| 0.75, shift 1 | 0.63–0.86 | similar | +28 / +53 / +53° | +2° |
| none | 0.41–0.73 | released by 9 s | +13 / +7 / +6° | +6° |

- **Shift 2 drags the bend backward through the ground.** The register moves it 2 segments per wave while the body advances 0.5–0.9 segment, so the apex travels about 2.8 segments back in the world and the head direction is lost (+55 → +20°).
- **Shift 1 is closer to the stride but not matched:** about 0.9 segment back per wave, against about 1.4 at shift 2. The 'apex wandering' in an earlier draft was the argmax jumping to a transient three joints back during each wave.
- **Head direction kept at 24 s only says the bend is still in the body** (apex at joint 7, rear +2 to +9°). The settled rear rotation after the bend exits is what counts; a 90 s run follows.
- Stride per wave is measured here as head-node displacement, which includes head swing (wave 2 reads 3 segments). The centroid or tail at a fixed wave phase is better.
- **The model's stride is short.** It is 0.04–0.07 body lengths per wave against Lahiri's 0.13 (L2), so the larva's 2-segment hand-back per wave, finishing a turn in 3–6 waves, is not available here. The L1 stride per wave is the number to source (Heckscher 2012 or Gomez-Marin 2011; the user was asked for the text).

**Reading:** retention works when the hand-back speed equals the stride. The two consistent fixes are:
1. a hand-back matched to the model's own stride (shift 1, or a shift every 2 waves), which keeps the turn but completes it slowly;
2. a stride raised to the L1 value with shift 2 kept. That is a crawl change, re-scored against crawl data.

Which one depends on the sourced L1 stride.

**Correction to scorecard v1 (stride and speed), found while measuring turning:**
- The MuJoCo body is 1.29 mm along its nodes (line 5 of this doc: "the L1 used for behaviour (1.29 mm)"), not the 0.5 mm used in the scorecard normalization.
- In the brain-free crawl the stride is about 83 µm per wave (6.4% of body length) and the speed is 16 µm/s (0.013 BL/s). Greaney L1 is 153 µm (about 15%) and about 0.03 BL/s.
- **The model therefore under-crawls its calibration dataset by about 2×** in stride and speed. Only the period (5.07 s) matches.
- The body-only test wave reaches about +151–157 µm per cycle (steps 17 and 25), so the shortfall is in the neural drive of the full crawl, not in the ground law.
- The turn assay strides even less (about 59 µm per wave without hold, about 30 with it).

This item changes S1/S2 from "matches Greaney" to "stride and speed about half of Greaney". It is also the most likely reason a turn cannot be completed. Turn retention needs the bend to be handed back at the stride, and Lahiri's 2 segments per wave assumes a larval stride of about 15% of body length.

### Literature read from user-supplied PDFs (local `data/articles/`, git-ignored)

**Heckscher, Lockery & Doe 2012** (J Neurosci 32:12460, "Characterization of Drosophila larval crawling…")
- **Animals:** first instar, "newly hatched larvae <1000 µm in average length", in 200 × 200 µm agarose channels, imaged at 4 Hz.
- **Forward:** stride period "ranged from 0.6 to 2.1 s"; speed "39.5–126.5 µm/s [n = 14]", 88.7 ± 28.8 µm/s; intersegmental phase lag "12 ± 0.2% of the stride cycle/segment".
- **Reverse:** period 1.2–3.3 s; speed 21.2–88.0 µm/s.
- **Stride length** is defined as the centroid's net displacement per stride, but no value is reported. Speed × period gives about 90–120 µm, roughly 10–13% of a sub-mm larva.
- **Speed regulation:** speed is regulated mainly by stride period: speed vs period has slope −71, R² 0.87.
- **Anchors:** "the head and tail anchor while a body wall wave moves each abdominal segment", and the mouth hooks plant "into the substrate".
- **Wave order:** each stride starts with a visceral-piston phase (head, gut and tail together, 0–25% of the cycle), then a posterior-to-anterior wave.
- **Turning is not studied** (channels).

**Gomez-Marin, Stephens & Louis 2011** (Nat Commun 2:441): **third instar** foraging larvae, so not an L1 benchmark.
- **Turns:** a turn is |dα/dt| > 12° s⁻¹ lasting ≥ 1 s; a head cast is a peak with |θ| > 37°.
- **Casts per turn** fall off exponentially; > 3 is rare.
- **Before a turn,** forward locomotion is reduced for 1–3 s.
- **"Because the body follows the head during forward peristalsis, the last head cast determines the direction of the turn."**
- **Turn decisions:**
  - 81.6% of turns start down-gradient (|β| > 90°);
  - 73.9% reorient toward higher concentration;
  - about 70% are preceded by a first cast toward high.
- **Not reported:** turn-angle statistics, run speed and stride.

**Wystrach, Lagogiannis & Webb 2016** (eLife 5:e15504): reanalyses the Gomez-Marin **third-instar** tracks.
- Peristalsis is about 1.1 Hz; lateral oscillation is about 0.3 Hz and "seems decoupled from the peristalsis motion".
- "The simultaneous forward peristalsis motion bring[s] the posterior part of the body towards the axis of the anterior part."
- The model is a kinematic point agent, so it says nothing about body mechanics.

**What converges for L1:**
- **Stride per wave is about 10–15% of body length:** Heckscher L1 about 10–13% (derived), Greaney L1 153 µm about 15%, Lahiri L2 0.13.
- **The body follows the head through forward peristalsis** (all three turning papers).

The model's stride is 6.4% in the free crawl and about 2–5% in the turn assay. The stride, not the gate, the hold or the friction law, is the sourced defect that blocks turn completion. **The L1 turn-angle distribution and turnaround time remain unsourced** (both turning papers are L3), so the step-39 L1 bar stays our own bar.

### Step 40 prep 8: matching hand-back to stride completes the turn (single cast, 90 s, node log)

Stride is centroid displacement between successive wave onsets, in segments (108 µm); 12 segments = 1290 µm.

| condition | stride per wave | cast peak (head) | head / rear at 30 s | settled rotation (head = rear) | bend gone by |
|---|---|---|---|---|---|
| delay 0.59, hold 0.5 shift 2 (current) | 0.4–0.7 | +58° | — | 16–17° (prep 7) | 19 s |
| delay 0.59, hold 0.5 shift 1 | 0.42–0.74 | +55° | +40 / +22° | **36–37°** | 37 s |
| delay 0.59, hold 0.75 shift 1 | 0.43–0.84 | +56° | +46 / +24° | **40–41°** | 38 s |
| delay 0.3, hold 0.5 shift 2 | 1.5–1.9 (12–15% BL) | +89° | +41 / +41° | **42–45°** | 23 s (3–4 waves) |
| delay 0.3, hold 0.75 shift 2 | 1.5–1.9 | +91° | +40 / +40° | **42–44°** | 23 s |
| delay 0.3, no hold | 1.5–1.8 | +83° | +3 / +3° | 3° | 8 s |

- **When the hand-back matches the stride, the body comes round the bend** and keeps 36–45° of one cast, against 16° now.
- **Both routes work:**
  - **Shift 1 at the current stride:** 37–41°, but slowly; the bend needs about 6 waves (32 s) to leave.
  - **Shift 2 at a stride of about 1.5 segments per wave:** 42–45° within 3–4 waves (about 18 s after the cast).
- **Correction (retention fraction, not 'completes'):** the cast is larger at delay 0.3 (+89° against +58°), and the head first falls from +89° to +48° in the first wave before the rear comes up to it. Retention of the cast angle is about 50% at delay 0.3 / shift 2, about 67% at shift 1 and about 28% at the current setting. Single-cast numbers are from one cast phase (5.00 s, wave 1 at A1); other phases are running.
- **The second route resembles the L1/L2 picture:**
  - **Stride:** 12–15% of body length per wave, the sourced 10–15% (Heckscher L1 derived, Greaney L1, Lahiri L2).
  - **Turn completion:** "the entire larva has made its way around the bend" in 3–6 waves (Lahiri 2011), as here at 3–4 waves.
  - **Body following the head:** after the first wave the head-to-rear difference closes by the rear rotating to the head (+41 / +41°).
- **Without the hold the bend is lost at any stride** (3°). The hold is necessary, and the stride makes it sufficient.

**Caveat: `intersegmental_delay_s` 0.3 is a diagnostic proxy, not a candidate.**
- **It breaks the wave timing.** At the model's 5 s period it gives a 6% phase lag per segment, against Heckscher's 12 ± 0.2%, and an A6–A1 wave speed of about 3.3 segment intervals/s, against Greaney's 1.47–2.12.
- **The real defect is the stride at the correct timing:** 83 µm in the free crawl against about 153 µm (Greaney), with the body-only test wave reaching about 151–157 µm.

Next, before any pre-registration: find why the neural crawl strides half as far as the body-only test wave at the same body, e.g. by comparing segment contraction amplitude, duty and the number of segments moving at once (Heckscher: up to three).

**Repeated casts at the matched stride** (prep 5 assay, same-side cast every 20 or 25 s, i.e. 3 or 2.4 per minute, inside the L1 turn-rate band):

| condition | rotation at 30 / 60 / 100 s | at 105 s |
|---|---|---|
| delay 0.3, hold 0.5 shift 2, every 20 s | 40 / 100 / 149° | 162° |
| delay 0.3, hold 0.5 shift 2, every 25 s | 41 / 85 / 142° | 142° |
| delay 0.3, hold 0.75 shift 2, every 20 s | 41 / 65 / 87° | 104° |
| delay 0.59, hold 0.5 shift 1, every 20 s | 16 / 62 / 104° | 116° |
| delay 0.59, hold 0.5 shift 1, every 25 s | 22 / 51 / 100° | 110° |
| (prep 5) current, every 10 s | 16 / 48 / 85° | 95° |

- **At the matched stride, perfect decisions at 2.4–3 casts per minute clear 135° by 100 s** (142–149°), but with a margin of only about 10°. Closed-loop decisions were same-side only 11–20 of about 27, so L1 would still likely fail on this alone.
- **Casting every 10 s plateaued** (95°) because each bend needs about 18 s to leave.
- Shift 1 at the current stride stays below the bar (100–104°). Fraction 0.75 is worse than 0.5.

### Why the neural crawl strides half as far as the calibration wave

Body-only decomposition (forward µm per cycle; same body parameters as BODY; open-loop replays start from rest):

| drive | µm per cycle |
|---|---|
| step-23 test wave: Greaney onsets and duty, A6–A1, square target, rise τ × 0.5 | 157 (reproduced on current code) |
| same, rise τ × 1.0 (sensitivity only) | 130 |
| same, rise τ × 1.5 | 109 |
| neural crawl's recorded fiber activations, re-shaped as square + rise × 0.5 | 106 |
| same, re-shaped with rise × 1.0 | 82 |
| neural activations exactly as recorded | 73 |
| neural activations thresholded to 0/1 (instant rise) | 140 |
| closed loop (brain-free crawl, 10–30 s) | 53 |

*(An earlier reading here, 'rise τ mismatch and late A6→A4 timing', is refuted below: the rise ×0.5 is applied to the neural drive, and with the calibrated waveform the neural timing gives 149 µm.)*

**Correction: the 'timing' row was mostly a missing muscle.** The segment-mean replay (106 µm per cycle) drove every live fiber of a segment. The exact replay (73) left 16 live fibers at zero: **M12 / VL1 in every segment T2–A6 is never driven by the neural model.**
- **Exact replay with VL1 driven like its neighbour VL2: 104 µm per cycle**, +42%, which recovers the whole gap.
- The re-filtered rows (106 / 82) threshold an already-risen activation and filter it again, so they are not a clean timing test.

**Why VL1 is undriven.** `l1_neural_muscle_identity_v1` maps Ib motor neurons only: "M12 (VL1) has no Ib class in Table 1 … unmapped".
- Zarin 2019 Table 1 lists VL1's inputs as MN12 (type III, peptidergic) and **MNISNb/d-Is (type Is, glutamatergic)**, which also targets VL2–VL4 and VO1/2/4/5.
- The Is neuron (RP5, `MNISNb/d-Is RP5_a1l/r`) is reconstructed in the L1 EM motor map, as is the dorsal Is neuron (RP2).
- So the model omits the type-Is innervation, and for VL1, a large ventral longitudinal muscle, that means no excitation at all.

**Still to settle before pre-registering:**
- **The replay is validated.** An open-loop replay of the recorded fiber activations from t = 0 reproduces the closed-loop centroid wave by wave (120.8 / 75.0 / 54.3 / 48.3 / 45.8 µm, against 120.1 / 74.9 / 54.4 / 48.3 / 45.9 µm).
- **The decay is a start-up transient, not adaptation.** The drive is identical from wave 2 on: onsets 0.6 s apart, duty 1.7–2.1 s, peak 0.97. The body starts stretched from rest and settles to about 46 µm per wave by wave 4.
  - The step-23 test wave also starts from rest, but holds about 165 µm per cycle over 8 cycles (125.6, then 168.5 → 164.0) with similar body shortening (head–tail 1156 → 1112 µm).
  - So the steady neural stride is about 46 µm against the test wave's 165.
- **VL1 driven (replay from 0): 136 / 112 / 93 / 88 / 86 µm per wave.** The steady stride nearly doubles (46 → 86) but stays about half of the test wave. The rest of the gap, which differs between the neural drive and the test wave (thorax, per-segment timing, fiber set), is still to locate.
- **Rise × 0.5 is not a mismatch (resolved).** `steering.py` applies `MUSCLE_RISE_TAU_SCALE` = 0.5 to the neural drive on the MuJoCo body (step 7). The 'rise τ × 1.0 / × 1.5' test-wave rows above are sensitivity only, not the neural τ.
- **142–149° is an upper bound from a proxy.** Delay 0.3 also enlarges the cast (89° against 58°) and gives a stride of 160–200 µm, at or above Greaney's 140–179 µm.

**Candidate step 41 (connectome-grounded, spec §2-compatible):** add the type-Is motor neurons (RP5 ventral, RP2 dorsal) to the neural-muscle identity, driven by the same premotor pattern as their segment's Ib neurons, until per-neuron EM inputs are wired. Minimal form: RP5 → VL1 only. Pre-register with:
- crawl stride (Greaney 140–179 µm);
- unchanged period;
- touch_v8 re-score;
- single-cast retention and the repeated-cast assay (reported).

**Stride decomposition, completed.** Replay from t = 0 of the recorded neural fiber activations; steady stride is wave 4–5, in µm per wave.

| replay | steady stride |
|---|---|
| neural, exact | 46 |
| + VL1 driven (= VL2) | 86 |
| + VL1, thorax (T2/T3) off | 101 |
| + VL1, waveform re-shaped to the calibrated first-order kinetics (neural on/off times, rise τ × 0.5, decay τ) | 136 |
| + VL1, re-shaped, thorax off | 149 |
| step-23 test wave (Greaney timing, A6–A1) | 165 |

**The neural timing is fine:** with the calibrated waveform the neural on/off times give 149 µm, near the test wave. The gap is three factors:
1. **VL1 undriven:** ×1.9. Fix with the type-Is motor neuron RP5 (connectome).
2. **Activation waveform:** ×1.5–1.6. The event-driven muscle activation rises fast to about 0.4 and then creeps to 0.97 over about 2 s. The body was calibrated with first-order kinetics (rise τ × 0.5 ≈ 0.33–0.39 s) that reach about 0.9 within about 0.8 s. The event model (`muscle_event_excitation` 1500, excitation τ 0.25 s, motor-neuron spike rate) does not reproduce the kinetics the body was fitted with.
3. **Thorax in the wave:** ×1.1–1.2, as step 28 found (157 → 146).

Factors 1 and 2 together bring the neural stride from about 46 to about 136 µm (149 µm with the thorax also off; Greaney 140–179). The scorecard's stride should be the steady 46 µm, not 83 µm (that figure included the start-up waves). Whether factor 2 is real — i.e. whether the neural crawl's segment shortening is outside the step-7 Greaney bands — is still to check. They are both drive-side and connectome- or kinetics-grounded, with no body change.

**Plan, step 41 (to pre-register):**
- **41a.** Type-Is motor neurons drive their Table 1 targets, at minimum RP5 → VL1.
- **41b.** Event-driven muscle activation matched to the calibrated first-order kinetics. Check the motor-neuron spike rate and per-event excitation against the step-7 kinetics fit (Greaney shortening rates), not against stride.

Readouts:
- crawl stride and speed (Greaney band, per body length);
- period;
- segment shortening rates (step 7 held-out bands);
- touch_v8;
- single-cast retention and the repeated-cast assay (reported).

**Segment kinetics against Greaney held-out bands** (replays on the current body; metrics from waves 3–5, step-7 definitions):

| drive | stride per wave | contraction amplitude A6–A1 | shortening rate | half-max duration |
|---|---|---|---|---|
| Greaney held-out band | 140–179 (calibration) | 39–54% | 48–86 µm/s | 1.50–2.65 s |
| step-23 test wave (rise × 0.5) | 165–168 | 33–39% ✗ | 22–47 ✗ | 1.24–2.09 (3/6 inside) |
| neural, exact | 46 | 30–35% ✗ | 21–28 ✗ | 1.41–1.72 ✗ |
| neural + VL1 | 87 | 31–37% ✗ | 23–29 ✗ | 1.41–1.71 ✗ |
| neural + VL1 + calibrated waveform | 135 | 33–38% ✗ | 28–41 ✗ | 1.31–1.80 (1/6) |

- **No drive meets the step-7 segment bands on the current body.** The test wave that passed step 23 (stride) gives about 35% contraction against about 50%, at half the shortening rate. The step-7 kinetics pass was on the earlier body (v1.0, viscous ground, before the step 22–23 grounding). The bands were never re-checked after the body changed.
- **So 41b (waveform) has no data basis.** Neither waveform reproduces Greaney's segment kinetics, so there is no target to fit the waveform to; it was selected on stride alone. Dropped from step 41.
- **The body's segment contraction (about 35%) is below L1 (about 50%):** a body item, to be recorded for the scorecard. The stride bar is absolute: Greaney's segments are 113–124 µm and the model's 108 µm, so the 140–179 µm band applies directly.

**Step 41 is narrowed to 41a:** type-Is motor neurons (RP5 → VL1 and its other Table 1 targets), connectome-grounded.
- Expected stride from the replay: about 87 µm per wave against 46, still below Greaney. That is reported, not a pass bar.
- A closed-loop diagnostic (VL1 copied from VL2 via the activation hook) runs first, to see period, cast and hold behaviour with VL1.

**RP5's inputs in the L1 EM connectome** (`data/local/.../l1em_connectome_v0.json`, A1 left):
- **76 input contacts.** Top inputs: A06l (14), A02e (12), A03a5 (7), A27h (7), A03a6 (7), A03EGB (4), …
- **Input-vector cosine similarity to other A1-left motor neurons:**

  | neuron | similarity |
  |---|---|
  | MN12-III | 0.89 |
  | MN30 RP4 | 0.71 |
  | MN6/7 RP3 | 0.63 |
  | MN14 RP1 | 0.47 |
  | all others | ≤ 0.19 |
  | MN13 (VL2) | **0.01** |

- **So the replay's 'VL1 = VL2' copy is a poor proxy for RP5's drive.** The connectome-grounded choices, best first:
  1. wire RP5 from its own premotor inputs where those neurons are modelled;
  2. failing that, give it the drive of the most similar Ib neuron (MN30 RP4 or MN6/7 RP3), marked MODEL_ASSUMPTION.
- The +42% stride from driving VL1 is an estimate under the VL2-timing proxy. Ventral MNs in one segment share the segment's wave timing in this model, so the timing error is probably small, but the gain is unknown.

**Cast phase.** One cast at 6.3 / 7.6 / 8.9 s, i.e. at different points of the wave cycle; prep 8 used 5.0 s. Settled rotation (head = rear) and its retention relative to the cast peak:

| condition | cast peak | settled rotation | retention |
|---|---|---|---|
| delay 0.59, shift 2 (current) | +91 / +90 / +76° | 30 / 31 / 14° | 18–34% |
| delay 0.59, shift 1 | +91 / +90 / +76° | 47 / 47 / 34° | 45–52% |
| delay 0.3, shift 2 (stride proxy) | +91 / +81 / +72° | 45 / 45 / 27° | 38–56% |
| (prep 8, cast at 5.0 s) current / shift 1 / delay 0.3 | +58 / +55 / +89° | 16 / 37 / 44° | 28 / 67 / 50% |

- **The cast peak depends on phase:** 58–91°. At 5.0 s the wave was at A1 and the cast was smaller.
- **Across phases, shift 1 at the current stride keeps as much as the stride proxy at shift 2** (34–47° against 27–45°). The current setting keeps 14–31°.
- So **the single-cast turn depends on hand-back vs stride, not on the stride per se.** Matching the shift to the current stride works as well as raising the stride. The repeated-cast ceiling still differs, though: shift 1 bends need about 6 waves to leave, and its 20 s-cadence ceiling was 104° against 149°.

## Step 41 pre-registration: type-Is motor neuron RP5 drives VL1 (written 2026-12-09, before any code or run)

**Change.** A new neural-muscle identity **v2** = v1 + every muscle that has no Ib class but has a type-Is class in Zarin 2019 Table 1. In practice that is M12 / VL1 ← `MNISNb/d-Is` (RP5).
- **A1:** the reconstructed RP5 neurons (skids 14044614 left, 14199565 right; MEASURED_PUBLISHED).
- **A2–A6:** derived nodes (segmental homology; ANATOMY_DERIVED).
- **T2/T3:** follow through the existing thoracic homology.
- RP5 receives the same segmental premotor drive as every other motor neuron in this reduced circuit (A27h forward, A18b backward). That is the model's existing abstraction; RP5's actual EM inputs are recorded above (MODEL_ASSUMPTION).
- **Nothing else changes.** Selected by `--neural-muscle-identity v2`; v1 stays the default until adoption.

**Tests on the step-39 / touch_v6 body, hash seed pinned:**
1. **C1, crawl stride:** brain-free crawl (posterior touch, 30 s), steady stride (waves 4–5). PASS if it is ≥ 1.3 × v1 on the same run. Replay predicts about 87 µm against 46.
2. **C2, period:** A4 onset interval within Greaney 3.75–6.12 s.
3. **C3, grounding:** median contacts ≥ 8 and lift p95 ≤ 30 µm.
4. **C4, touch:** touch_v6 protocol (seeds 110–119, 40 s, touch_v5 criteria) with v2. PASS if no regression of touch_v6's PASS, i.e. its criteria still pass.

**Adopt rule.** C1–C4 all PASS → v2 becomes the MuJoCo default.

**Reported, not judged:**
- backward stride;
- segment contraction amplitude against Greaney;
- single-cast retention (shift 1/2, 3 phases) and the repeated-cast assay;
- cast peak and resting hold bend;
- step 23's T1 / T2 / T4 under the neural drive (forward, backward, grounding).

**Shuffle control:** per finished step, the touch shuffles (fit_1–3) with v2.

### Step 41 result, part 1: crawl C1–C3 PASS (`tools/calibrate_is_motor_v41.py`, hash seed 0)

| | v1 (Ib only) | v2 (+ RP5 → VL1) |
|---|---|---|
| strides per wave (µm) | 119.9 / 75.1 / 54.4 / 48.3 / 45.9 | 136.0 / 113.9 / 93.7 / 87.3 / 86.2 |
| **steady stride (waves 4–5)** | 47.1 | **86.8 (× 1.84; C1 ≥ 1.3 × PASS)** |
| period (A4 onsets) | 5.02 s | **5.02 s (C2 PASS)** |
| contacts median / lift p95 | 12 / 0.0 µm | **11 / 0.5 µm (C3 PASS)** |
| VL1 activation peak | 0 | 0.97 |

- **The closed loop matches the replay prediction** (86.8 µm against 87).
- **The stride is still below Greaney** (140–179 µm). The scorecard's S stride item stays FAIL, now at about 55–60% of the band's lower edge instead of about 30%.
- The per-segment amplitude readout in this tool is invalid: it uses A4 onsets for every segment. Ignore it; the replay table above is the valid kinetics check.

**C4 (touch, `touch_v9` = touch_v6 protocol + `--neural-muscle-identity v2`) is running.** Criteria, from touch_v5:
- head-touch backups ≥ 5/10;
- forward resumes ≥ 5/10;
- spontaneous backups ≤ 2/10;
- MDN-lesion backups ≤ 2/10.

touch_v6 scored 9 / 7 / 0 / 1.

**Reported, step 41: single-cast retention with v2** (hold 0.5; cast at 6.3 / 7.6 / 8.9 s; settled rotation):

| | v1 | v2 |
|---|---|---|
| shift 2 | 30 / 31 / 14° | 33 / 30 / 13° (retention 16–35%) |
| shift 1 | 47 / 47 / 34° | 51 / 48 / 36° (retention 46–55%) |

- **v2 barely changes the turn.** The stride rises from about 0.45 to about 0.8 segment per wave, still well below shift 2's 2 segments per wave.
- **At v2's stride, shift 1 is about matched** (0.8 against 1 segment per wave). It keeps about half the cast angle, close to the stride-proxy result (27–45°).
- **The turn lever remains the hand-back rate**, now with a sourced justification: hand-back should equal stride.
  - Lahiri's "about 2 segments per wave" goes with a larval stride of about 1.6 segments; the model's stride is about 0.8.
  - So the model-consistent hand-back is about 1 segment per wave until the stride reaches the Greaney band.

### Step 30b reconciliation (30° then vs 16° now)

- **The two measures differ.** Step 30b's 'run heading' was the centroid trajectory direction over 15–25 s after a register spike, with the bend still in the body. Its T5 compared that with the head angle at 15 s.
- **Both are transient readouts.** With the bend still in the body, the centroid path curves, so the 'run heading' runs ahead of the body. That is why shift 1 'overshot' (110° run against a 53° head) and was excluded by T5.
- **Settled measure** (rear axis after the bend has left; head = rear; 60–90 s; three cast phases; prep 8 and step 41):

  | | shift 2 / 0.5 (the 30b pick) | shift 1 / 0.5 |
  |---|---|---|
  | settled rotation | 13–33° (v1 14–31°) | 34–51° |
  | settled head − rear | 0° | 0° (no overshoot) |
  | T3 (≥ 30°) | met in 2/3 phases | met in 3/3 phases |

- **So step 30b's T3 PASS for the pick is not robust under a settled measure, and its exclusion of shift 1 by T5 was an artefact of the transient readout.**
- Lahiri's "about 2 segments per wave" does match the larva, whose stride is about 1.6 segments per wave. The model strides about 0.8 segment (v2), so shift 1 is the model-consistent hand-back.
- Step 30b's status is re-marked as **PASS under a transient measure; not robust under the settled measure.** Step 42 re-selects with the settled measure, pre-registered.

## Step 42 pre-registration: turn re-calibration with the settled measure (written 2026-12-09, before any run)

**Setup:**
- brain-free, step-39 body, LIF hold;
- identity v2 if step 41 adopts it (otherwise v1);
- one left cast spike at 6.3 / 7.6 / 8.9 s (three wave phases);
- 75 s run; readouts from 60–75 s (rear axis, nodes 9 → 12);
- hash seed 0.

**Grid:** shift {1, 2} × fraction {0.25, 0.5, 0.75}, at the hold current 2e-10 A.

**Targets:**
1. **T3′:** settled rear-axis rotation ≥ 30° in all three phases.
2. **T5′:** |head − rear direction| ≤ 15° at 60–75 s (the body has come round).
3. **T6:** net displacement over 75 s ≥ 0.5 × the no-hold control.
4. **T7:** A27h:A1 wave count within ±1 of the control.

**Pick:** among eligible settings, fraction closest to 0.5, then the shift closest to the measured stride in segments per wave (no-hold control, waves 4–5), then the larger minimum rotation.

**Reported, not selected on:**
- the repeated-cast assay (same side every 20 s, 105 s) for the pick;
- right-cast mirror.

**If adopted:** touch is re-scored (touch_v6 protocol), then the chemotaxis test on fresh seeds (step 39's pre-registered criteria, unchanged).

### Step 41 result, part 2: touch C4 PASS → v2 adopted

touch_v9 (touch_v6 protocol, seeds 110–119, identity v2):

| condition | backups | forward resumes | displacement 0–5 s | then 5–15 s |
|---|---|---|---|---|
| head touch | **8/10** (≥ 5) | **6/10** (≥ 5) | −73.6 µm | +153.1 µm |
| spontaneous | **0/10** (≤ 2) | — | +126.9 µm | +128.3 µm |
| MDN lesion | **1/10** (≤ 2) | — | +67.2 µm | +163.8 µm |

- **All four criteria are met** (touch_v6: 9 / 7 / 0 / 1). MDN fires 2 spikes per touch and there are no slides.
- Pre-touch forward displacement rises from 71.5 to 93.3 µm per 5 s, consistent with the longer stride.
- **C1–C4 all PASS, so per the pre-registered rule identity v2 becomes the MuJoCo default** (`steering.py`).
- The touch shuffles (fits 1–3, v2) are running as the step's control.

**Step 41 shuffle controls** (touch_v9, v2, seeds 110–119; touch shuffles are MDN-lesion-free, so the criteria checked are head-touch backups, forward resumes and spontaneous backups):

| connectome | head-touch backups | forward resumes | spontaneous backups | pre-touch forward (µm / 5 s) |
|---|---|---|---|---|
| intact | 8/10 | 6/10 | **0/10** | 93.3 |
| shuffle 1 | 5/10 | **4/10** ✗ | 1/10 | 26.2 |
| shuffle 2 | 7/10 | 6/10 | **3/10** ✗ | 66.3 |
| shuffle 3 | **4/10** ✗ | **3/10** ✗ | 2/10 | 51.8 |

- **No shuffle meets all touch_v5 criteria; the intact connectome does.** The pattern is the same as touch_v6: the backup is partly nerve-cord driven, while the intact brain adds faster crawling (1.4–3.6× the shuffles) and no spontaneous reversals.
- **Step 41 is complete:** C1–C4 PASS, the shuffle control behaves as before, and v2 is the default.

### Scorecard S3 (reverse crawl), first measurement (touch_v9 intact, v2, 8 backup runs)

- **Each touch-evoked backup is 2 backward waves** (A18b:A1 and A18b:A6 fire twice in every run). Displacement over 0–5 s is −36 to −160 µm (median −101), i.e. about 18–80 µm per backward wave.
- **Mean reverse speed over 0–5 s:** 7–32 µm/s (median 20). This is a lower bound, because the backup ends before 5 s in some runs. The peak-speed readout (55–261 µm/s) is a transient of head swing and back-slip and is not a crawl speed.
- **Heckscher 2012 L1 reverse:** 21.2–88.0 µm/s (62.3 ± 21.3), with stride period 1.2–3.3 s and reverse slower than forward.
- **S3: below or at the lower edge of the band (lower bound), so FAIL / unresolved.** A proper reading needs backward-wave timing (period) and per-wave stride from a time series. The reverse/forward ratio cannot be judged: forward is 18.7 µm/s pre-touch, so reverse ≈ forward here, whereas L1 reverse ≈ 0.7 × forward.

### Step 42 result: shift 1 eligible, shift 2 not; pick = fraction 0.5, shift 1 (`tools/calibrate_turn_settled_v42.py`, identity v2)

No-hold control: net 1049 µm in 75 s, 14 waves, stride 0.8 segment per wave (waves 4–5).

| shift / fraction | settled rotation at cast 6.3 / 7.6 / 8.9 s | head − rear | T3′ | eligible |
|---|---|---|---|---|
| 1 / 0.25 | 44.5 / 40.7 / 31.0° | ≤ 0.5° | ✓ | yes |
| **1 / 0.5** | **50.5 / 48.2 / 35.7°** | ≤ 0.5° | ✓ | **yes (pick)** |
| 1 / 0.75 | 47.9 / 47.0 / 37.7° | ≤ 0.5° | ✓ | yes |
| 2 / 0.25 | 27.2 / 22.5 / 10.4° | ≤ 0.4° | ✗ | no |
| 2 / 0.5 (the old pick) | 32.8 / 29.8 / 12.7° | ≤ 0.5° | ✗ | no |
| 2 / 0.75 | 31.5 / 29.8 / 16.3° | ≤ 0.4° | ✗ | no |

- **Every setting met T5′, T6 and T7:**
  - T5′: the body fully comes round (head − rear ≤ 0.5°);
  - T6: net 809–1088 µm against 525 µm needed;
  - T7: 14 waves in every run.
- **T3′ separates the shifts:** shift 2 fails at the late cast phase (10–16°).
- **Pick by the rule:** fraction 0.5, shift 1, which is also the shift closest to the 0.8-segment stride. One cast keeps 36–51° of a 78–94° head sweep (retention 46–54%).
- The control's stride declines after wave 9 (from about 86 to 48–59 µm). It is reported here, not yet explained.

## Step 43 pre-registration: chemotaxis with identity v2 and the step-42 turn (written 2026-12-09, before any run)

Script: `chemo_v17/run.sh`.

**Setup:**
- exactly step 39's chemo_v16 BODY, with `--turn-hold-shift 1` (fraction 0.5 unchanged; identity v2 is now the default);
- g ∈ {0.9e-11, 1.0e-11};
- **fresh seeds 124–127:** 4 bearings × 120 s per g;
- gate-off pairs on seeds 124–125;
- hash seed pinned.

**Criteria per g, unchanged from step 39:**
- H1: mean NI > 0.15;
- P1: NI above the gate-off pair in at least 5 of 6 non-0° pairs;
- L1: late |bearing| < 45° in at least 9 of 12 non-0° runs.
- **PASS = H1 and P1 and L1.** A pass in one cell goes to confirmation seeds first.

**Also reported:**
- NI by bearing;
- cast spikes at 0° vs 180°;
- the repeated-cast assay for the pick.

**Order:** touch is re-scored on this body afterwards (touch_v10, chemo body with shift 1, touch_v6 protocol), because two runs at once would exceed the CPU budget. The order does not affect either result.

**Reported, step 43: repeated-cast assay for the step-42 pick** (v2, fraction 0.5, shift 1; same-side cast every 20 or 25 s; isolated, perfect decisions):

| cadence | rotation at 30 / 60 / 100 s | at 105 s | net µm |
|---|---|---|---|
| every 20 s | 15 / 53 / 71° | 80° | 529 |
| every 25 s | 24 / 43 / 71° | 80° | 744 |
| (v1, shift 1, every 20 s, prep) | 16 / 62 / 104° | 116° | 555 |

- **Even with perfect same-side decisions, the pick turns only about 71° by 100 s,** below the about 135° the L1 criterion needs from 180°. It is lower than v1 at shift 1 (104°). The cause is not yet known; candidates are the late-run stride decline and overlapping bends (a shift-1 bend takes about 6 waves to leave).
- **Prediction for step 43:** L1 likely fails on the 180° runs. The isolated assay has under-represented closed-loop turning before (seed 5 turned 91° with 11/27 consistent decisions), so the result decides.

### Step 43 diagnostic: the late stride decline is body creep, not the neurons

**The observation (brain-free 75 s crawl):**
- v1 stride is 70 → 47 µm over waves 1–4, then flat at about 44 µm.
- v2 stride is 72 → 93 µm, stays at 81–93 µm through wave 9, then falls to 48–59 µm.
- **C1 measured only waves 4–5**, so its 87 µm is the early v2 stride, not a steady state.

**Neural drive is constant.** Per 5 s window, the peak activation of A4 VL1, VL3 and DA1 is 0.968 in every window from 5 to 75 s, and the A4 contraction peak is also 0.968.

**The body creeps shorter:**
- Maximum body length per 5 s window falls steadily: 1290 → 1191 → 1137 → 1104 (25–30 s) → 1080 (40–45 s) → 1047 µm (70–75 s), about 1.5 µm/s.
- Minimum body length falls in parallel: 1098 → 999 µm.
- v1 creeps at the same rate (1121 vs v2 1113 µm at 20–25 s).
- Centroid advance per 5 s in v2 falls with it: 138 → 86 → 58 → 46 µm.

**Mechanism (candidate):**
- The segment's standard linear solid (Sun et al.) has a Maxwell arm with τ = c/k2 ≈ 45 s.
- Repeated contractions slowly relax that arm in compression, so the resting length the segment returns to drifts shorter.
- Sun et al. measured the solid in extension only, and name the asymmetry between extension and compression as a likely error (see "Problem" above).
- Real L1 larvae do not shorten by about 20% over a minute of crawling. The creep is a body-model defect, not a behaviour.

**Consequences:**
- **Scorecard S2:** v2's steady stride is about 50 µm late in a run, not 87. S2 stays FAIL, and the 87 µm is marked as early-run only.
- **Step 42:** its stride-matched shift was computed from waves 4–5, i.e. 0.8 segment per wave. The late-run stride is about 0.45 segment per wave, which is closer to shift 1 than to shift 2, so the pick stands. Step 42 is not rescored.
- **The repeated-cast deficit** (71° vs 104° in v1) occurs in the creeping part of the run; the link is not yet tested.
- **Step 43 is unaffected** as a test: it runs this body as it is, with its criteria unchanged.

**Next (after step 43, to be pre-registered separately):** make the body length stationary. Candidates are the compression-side relaxation and a restoring term, constrained by Greaney's L1 segment kinematics.

**Creep test (diagnostic only, not an adoption):** the same 75 s brain-free v2 crawl, but with `c_n_s_per_m = 1e9`, so the Maxwell arm never relaxes.

| | wave strides 1–13 (µm) | net in 75 s |
|---|---|---|
| default (c = 973, τ ≈ 45 s) | 72, 93, 89, 86, 86, 93, 84, 81, 59, 58, 55, 51, 48 | 1049 µm |
| c = 1e9 (no relaxation) | 72, 95, 90, 88, 85, 94, 85, 88, 86, 85, 86, 86, 85 | 1261 µm |

- **The decline disappears** when the Maxwell arm cannot relax: the stride holds at 85–88 µm through all 13 waves.
- **The early waves are unchanged** (72–95 µm in both runs), because τ ≈ 45 s is far longer than a 5 s wave, so the arm is already effectively rigid within a wave.
- **So the late decline is the SLS Maxwell arm relaxing under cyclic compression.**
- **Fix candidates for the body step after step 43** (to be pre-registered there; Greaney L1 kinematics as the bar):
  - no Maxwell relaxation while a segment is compressed;
  - a larger c;
  - a slow restoring term that leaves per-wave contraction free (the hydrostatic term was dropped because it opposes contraction itself).

**Correction (step 41 adoption):** the claim "full test suite passes" in commit d193884 was not verified. The suite's exit code was hidden by a pipe into `tail`, and `test_mujoco_engine_uses_v1_map_and_mujoco_proprioception` still expected the 336 v1 mappings. The test is now `..._uses_v2_map_...` and expects 348. With that change the full suite passes (pytest exit 0, checked directly).

### Step 43 result: FAIL in both cells; worse than step 39 on H1

| | g 0.9e-11 | g 1.0e-11 | step 39 (0.9 / 1.0) |
|---|---|---|---|
| H1 mean NI (need > 0.15) | 0.091 ✗ | 0.090 ✗ | 0.120 / 0.135 |
| P1 intact > gate-off (need ≥ 5/6) | 5/6 ✓ | 5/6 ✓ | 6/6 / 6/6 |
| L1 late \|bearing\| < 45° (need ≥ 9/12) | 4/12 ✗ | 6/12 ✗ | 6/12 / 5/12 |
| NI 0° / 90° / 180° / 270° | 0.145 / 0.072 / 0.059 / 0.088 | 0.104 / 0.108 / 0.050 / 0.098 | 0.157 / 0.166 / 0.020 / 0.139 (0.9) |
| 180° runs reaching late \|b\| < 45° | 0/4 | 1/4 (seed 124, 40°) | — |
| cast spikes per run, 0° vs 180° | 74 vs 109 | 122 vs 150 | 111 vs 152 / 146 vs 214 |

Gate-off pairs: NI 0.80 / 0.85 at 0°, never turning.

**Reading:**
- **Step 43 does not rescue chemotaxis.** Shift 1 + v2 does not raise the 180° rate (0/4 and 1/4 runs turn around). H1 is lower than step 39's, but on different seeds and with two factors changed (identity v1 → v2, shift 2 → 1), so the drop is not attributable to either. A paired run of the old body on seeds 124–127 would need an explicit `--neural-muscle-identity v1`: every older `run.sh` now silently runs v2, the default since d193884.
- **The NI loss is broad, not only at 180°:** 0° NI is 0.10–0.15 against a gate-off 0.80–0.85, while late |bearing| at 0° is mostly 9–32°. That a stronger retained turn costs more heading per cast is a hypothesis, not tested here. The 0° decomposition below separates the candidates.
- **Turn suppression going up the gradient is still weak:** 180° runs carry only 1.2–1.5× the cast spikes of 0° runs.
- **Seed 126** drives MDN about 3× the other seeds (550–1160 spikes per 30 s) in every bearing and both cells. This is a per-seed brain state; it is noted here, not excluded.
- **Step 39 stays FAIL and step 43 is FAIL.** Per the pre-registration, nothing is adopted. Shift 1 remains only the step-42 brain-free pick.

- **Touch_v10 is not run:** nothing was adopted, so the touch re-score that step 43's pre-registration scheduled "afterwards" no longer applies.

### Step 43 diagnostic: 0° runs decomposed (existing chemo_v16 and chemo_v17 JSON; no new runs)

0° is the best-case bearing, but its NI (0.05–0.30) bounds H1. Per run, against the gate-off pairs:

| | up-gradient displacement in 120 s | 1 s path / net | forward waves | up-gradient per wave | bent > 30° | mean \|bearing\| |
|---|---|---|---|---|---|---|
| gate off (4 runs) | 1937–2218 µm | 1.1–1.3 | 23–24 | 81–97 µm | 0% | 0° |
| step 39, intact (8 runs) | 490–793 µm | 3.3–10.5 | 21–24 | 20–35 µm | 34–51% | 8–22° |
| step 43, intact (8 runs) | 257–1215 µm | 4.2–14.1 | 17–24 | 11–53 µm | 39–62% | 11–25° |

**Reading:**
- **Heading is not the problem at 0°:** the mean |bearing| stays at 8–25°.
- **The wave count is not the problem either:** intact runs make 17–24 waves, against 23–24 with the gate off.
- **The loss is in what each wave buys:** each wave gains about 1/3 of the gate-off advance up the gradient, and the path is 3–10× the net. Both come from casting, because the body is bent over 30° for 34–62% of the time **while already heading up-gradient**.
- The two factors multiply out to the observed NI: about 0.33 × (1.2 / 3–10) × 0.85 ≈ 0.03–0.11 (observed 0.05–0.30).
- **The binding lever for H1 is the cast rate going up-gradient,** i.e. turn suppression while the odour rises. Real L1/L3 larvae suppress turning up-gradient (Gomez-Marin 2011: 81.6% of turns start down-gradient). Here, 180° runs carry only 1.2–1.5× the cast spikes of 0° runs.
- **Turn mechanics (steps 40–43) cannot raise H1.** That line is closed for chemotaxis. Shift and fraction variants are not run again for H1.

## Step 44 prep: where do the up-gradient casts come from? (diagnostics, no model change)

**1. Gate-off runs carry the direction signal; casting erases it.** PDM-DN mean (Hz), from the existing JSON:

| | 0° | 180° |
|---|---|---|
| gate off, straight crawl (seeds 120, 121, 124, 125) | 3.5–5.7 | 6.4–9.0 |
| intact, g 0.9e-11 (step 43, seeds 124–127) | 4.2–5.4 | 4.6–5.4 |

- Gate-off runs have 0 cast spikes, so the background noise alone never casts.
- At 180°, casting pulls PDM-DN down: a sweep that rises suppresses it to about 0.9 Hz.
- At 0°, intact PDM-DN sits at its up-run level, yet the larva casts 74–122 spikes per run.

**2. Brain-only replays rule out the stop-go stride and the head's retreat** (`probe_pdm_transfer` setup, train seeds 0–3, 60 s, no cast noise; upward crossings per minute at g 0.9 / 1.0e-11):

| input | PDM-DN (Hz) | crossings/min, g 0.9 | g 1.0 |
|---|---|---|---|
| flat | 7.1–9.7 | 0 / 8 / 1 / 0 | 2 / 12 / 5 / 1 |
| smooth climb at the closed-loop speed (6e-4 /s) | 6.1–7.3 | 0 / 1 / 0 / 0 | 0 / 4 / 0 / 0 |
| stop-go climb, same mean (rising in 25% of each 5 s) | 6.1–7.4 | 0 / 2 / 0 / 0 | 0 / 3 / 0 / 0 |
| real head trace up (v2 crawl, retreats about 11 µm per wave) | 4.8–6.1 | 1 / 1 / 1 / 0 | 2 / 2 / 1 / 0 |
| same trace without retreats (running max) | 4.8–6.2 | 0 / 0 / 1 / 0 | 0 / 0 / 1 / 0 |
| real head trace down | 7.3–9.4 | 0 / 3 / 0 / 1 | 3 / 10 / 1 / 1 |

- **The model head retreats in every wave:** about 11 µm per 85 µm stride, and it is moving backwards 42% of the time. Heckscher 2012 (L1) has the head anchored during the wave phase, so this is a body artefact. But removing it changes the open-loop crossings by at most 1 per minute, so it is not the source of the up-gradient casts.
- **Brain-only crossings going up are 0–2 per minute,** against tens of cast bouts per minute in the closed loop (step 39 seed 123: 43 bouts in 120 s).
- The excess must come from what the replay lacks: the cast neurons' background noise or a cascade of casts triggering casts through the head sweep. Next is a closed-loop log at 0° (seed 124, g 0.9e-11, 60 s, every 10 ms), with background noise on and off.

**3. The closed-loop log names the source: the cast neurons' background noise.** Seed 124 at 0°, g 0.9e-11, step-39 body with v2 identity, 60 s, logged every 10 ms:

| cast background | NI | cast spikes | bent > 30° |
|---|---|---|---|
| 200 Hz × 5e-11 A (steps 35–43) | 0.094 | 48 (14 bouts) | 59% |
| 0 | **0.909** | **0** | 0% |

- **With noise, a cast starts at gate values of 5.8–12.7 units** (median at a spike 9.7). Without noise the threshold would sit at 16.7 units (150 pA / g).
- So the noise supplies 25–65% of the threshold, and the effective threshold falls inside the up-run range: the gate trace here has median 5.4 and p90 8.8.
- The flat and down level (about 8.3 units) then sits near or above it most of the time. That fits the weak 0°/180° contrast (1.2–1.5× cast spikes).
- **The noise was added in step 35 to break left/right lockstep,** so it cannot simply be removed. The step-44 lever is the noise level, together with g.
- **Pilot (train seeds 0–1, not a test):** background {0, 50, 100} Hz at g 0.9e-11, bearings 0/90/180, 60 s (`bg_pilot_v44/run.sh`). Readouts are the cast bouts at 0° vs 180°, and steering at 90°.

**4. Pilot a (train seeds 0–1, background excitatory-only, g 0.9e-11, 60 s; `bg_pilot_v44`):**

| background | 0° casts, seed 0 / 1 | 90° late \|b\| | 180° late \|b\| |
|---|---|---|---|
| 0 Hz | 0 / 0 | 90 / 90° (no bend; cast spikes L = R, lockstep) | 180 / 180° |
| 50 Hz | 0 / 12 | 82 / 57° | 156 / 142° |
| 100 Hz | 0 / 17 | 35 / 76° | 174 / 165° |

- **Without noise the cast neurons fire in lockstep:** the left and right counts are identical, nothing bends and there is no steering (as in step 35).
- **Lower excitatory noise spares only seed 0;** seed 1, with the higher PDM-DN baseline, still casts at 0°.

**5. Zero-mean background (`--cast-background-balanced`, new, default off):**
- An independent inhibitory Poisson stream at the same rate, with the same charge per event (the amplitude is scaled by τ_exc/τ_inh).
- Circuit alone, g 0.9e-11, 200 Hz × 5e-11 A, 20 s, cast spikes at a given PDM-DN gate rate:

| gate input (Hz, about the closed-loop level) | excitatory-only | balanced | no noise |
|---|---|---|---|
| 10 (climbing) | 13 | **0** | 0 |
| 17 (flat) | 62 | 9 | 0 |
| 25 | 146 (2 lockstep) | 47 (0 lockstep) | 12 (all lockstep) |
| 35 | 270 | 149 (0 lockstep) | 110 (all lockstep) |

- **The balanced background keeps the climbing level silent and breaks the lockstep.** The unit test is `test_balanced_background_keeps_climbing_silent_and_breaks_lockstep`.
- **Pilot b (train seeds 0–1, not a test):** balanced at g {0.9, 1.0, 1.1}e-11, bearings 0/90/180, 60 s (`bg_pilot_v44b`).

**6. Pilot b (train seeds 0–1, balanced background 200 Hz × 5e-11 A, 60 s; `bg_pilot_v44b`; not a test):**

| g | 0° NI1s (seed 0 / 1) | 90° late \|b\| | 180° late \|b\| | cast spikes, 0° vs 180° |
|---|---|---|---|---|
| 0.9e-11 | 0.744 / 0.328 | 48.7 / 98.9° | 166.0 / 140.0° | 3 / 12 vs 12 / 16 |
| 1.0e-11 | 0.591 / 0.608 | 23.8 / 28.6° | 150.3 / 134.0° | 3 / 12 vs 30 / 40 |
| 1.1e-11 | 0.427 / 0.260 | 74.8 / 78.7° | 141.8 / 172.1° | 20 / 26 vs 42 / 52 |

- **At g 1.0e-11:** 0° NI is about 0.6 (step 43: 0.10–0.15). Both 90° runs steer to below 30°, and casting is 3–10× higher at 180° than at 0° (step 43: 1.2–1.5×).
- **180° still does not turn around** (late |b| 134–166°), which is the known turn-mechanics bound on L1.

## Step 44 (pre-registered 2026-12-09, before any run of chemo_v18): chemotaxis with a zero-mean cast background

Script: `chemo_v18/run.sh`.

**Setup:**
- Exactly step 39's chemo_v16 BODY (LIF hold, shift 2, fraction 0.5), with identity v2 (now the default) and `--cast-background-balanced` (200 Hz × 5e-11 A, zero mean).
- g ∈ {0.9e-11, 1.0e-11}, both from the pilot.
- **Fresh seeds 128–131:** 4 bearings × 120 s per g.
- Gate-off pairs on seeds 128–129, with the balanced background. Hash seed pinned.

**Criteria per g, unchanged from step 39:**
- H1: mean NI > 0.15;
- P1: NI above the gate-off pair in at least 5 of 6 non-0° pairs;
- L1: late |bearing| < 45° in at least 9 of 12 non-0° runs.
- **PASS = H1 and P1 and L1.** A pass in one cell goes to confirmation seeds first.

**Also reported:**
- NI by bearing;
- cast spikes at 0° vs 180°;
- the fraction bent at 0°.

**Expected from the pilot (a prediction, not a bar):** H1 and P1 likely pass. L1 is borderline: 90° and 270° pass, 180° does not turn around, so at most about 8–9 of 12.

**A pass licenses** confirmation seeds, then the shuffle control and the touch re-score (touch with `--cast-background-balanced`), then adoption.

### Body-creep candidate check: `compression_relaxation=False`, 120 s brain-free v2 crawl (diagnostic, not an adoption)

Body length (head–tail, µm) and centroid advance per 10 s window:

| window | default: length min–max | default: advance | relaxation off in compression: length min–max | relaxation off: advance |
|---|---|---|---|---|
| 0–10 s | 1040–1290 | 214 | 1048–1290 | 213 |
| 10–20 s | 1071–1137 | 189 | 1094–1158 | 185 |
| 30–40 s | 1042–1095 | 169 | 1099–1149 | 172 |
| 50–60 s | 1016–1069 | 116 | 1099–1149 | 171 |
| 70–80 s | 999–1047 | 46 (run ends at 75 s) | 1099–1150 | 170 |
| 110–120 s | — | — | 1098–1149 | 172 |

- **With relaxation off in compression, body length is stationary from 20 s to 120 s:** min 1098–1099 µm and max 1149–1150 µm in every window. That is no creep, and no drift in the other direction.
- **The advance holds at 170–174 µm per 10 s,** i.e. about 86 µm per wave, through 120 s.
- **The body still settles about 11–15% shorter than rest in the first 20 s** (1290 → about 1100–1150 µm). This is the k1 equilibrium under the mean crawl load, and it is reported, not yet judged against L1 data.
- **The candidate for the body step after step 44 is `compression_relaxation=False`.**
  - The bar, to be pre-registered there: min and max length stationary within ±2% between 20–40 s and 100–120 s;
  - the stride stays in its early-run range;
  - touch (touch_v6 criteria) and step 42's T3′ are re-scored on the new body.

## Step 45 (pre-registered 2026-12-09, before any run of body_creep_v45 or touch_v10): no Maxwell relaxation in compression

**Change tested:** `compression_relaxation=False`. The SLS Maxwell arm does not relax while a segment is shorter than rest.
- Sun et al. measured relaxation in extension only.
- The step-43 diagnostic showed that relaxation in compression makes the body creep about 20% shorter in 75 s.
- Adoption would make this the `MujocoBodyParameters` default.

**Criteria** (brain-free, step-39 body, identity v2; `body_creep_v45/run.sh`, `tools/check_body_creep_v45.py`):
- **B1, stationarity:** the mean min and mean max body length over 100–120 s are each within ±2% of 20–40 s, in a 120 s crawl.
- **B2, stride kept:**
  - early stride (waves 4–5) is at least 0.9× the current default's;
  - late stride (last 5 complete waves) is at least 0.9× its own early stride.
- **B3, touch:** touch_v10 = touch_v9 plus the change, same seeds 110–119. touch_v5 criteria:
  - head-touch backups at least 5/10;
  - resumes at least 5/10;
  - spontaneous backups at most 2/10;
  - MDN-lesion backups at most 2/10.
  - Shuffle fits 1–3 are run regardless.
- **Reported, not a bar:** B4, step 42's settled rotation for the cells 0.5/1 and 0.5/2 on the new body (`--cells 0.5:1 0.5:2`). The step-42 pick is not re-made, because step 42 was not adopted.

**Adopt if B1, B2 and B3 all pass.**

**Order:** after step 44 finishes, so the CPU budget holds.

### Step 44 result: FAIL in both cells

| | g 0.9e-11 | g 1.0e-11 | step 39 (0.9 / 1.0) |
|---|---|---|---|
| H1 mean NI (> 0.15) | 0.142 ✗ | 0.133 ✗ | 0.120 / 0.135 |
| P1 (≥ 5/6) | 6/6 ✓ | 5/6 ✓ | 6/6 / 6/6 |
| L1 (≥ 9/12) | **0/12** ✗ | **2/12** ✗ | 6/12 / 5/12 |
| NI 0° / 90° / 180° / 270° | 0.497 / 0.074 / −0.092 / 0.089 | 0.346 / 0.099 / −0.119 / 0.205 | |
| cast spikes per run, 0° vs 180° (mean) | 8 vs 12 | 13 vs 28 | 111 vs 152 / 146 vs 214 |

**Conclusion:**
- The zero-mean background removes casting going up the gradient: 0° NI is 0.35–0.50, against 0.10–0.17 before.
- But casting becomes too rare (1–49 spikes per run) to steer: L1 falls to 0–2/12.
- Casting at 180° is still only 1.5–2× casting at 0°. The pilot's 3–10× on train seeds 0–1 did not hold on fresh seeds.
- **The cast hazard needs a larger contrast between climbing and not climbing,** not just a lower overall rate. That points back to the per-individual PDM-DN baseline, and to the adaptive threshold that was probed offline before step 40.
- Nothing is adopted. Step 45 (body creep) runs next, as pre-registered.

### Step 45 result, part 1 (B1, B2, B4)

| | default | compression_relaxation=False |
|---|---|---|
| B1 length change, 20–40 s → 100–120 s (min / max) | −7.9% / −7.8% | **−0.02% / −0.06%** ✓ |
| B2 stride early (waves 4–5) / late (last 5) | 87.2 / 44.3 µm | **88.1 / 86.9 µm** ✓ |
| waves in 120 s | 23 | 23 |
| B4 settled rotation, shift 1 / 0.5 (3 phases) | 50.5 / 48.2 / 35.7° (step 42) | 54.8 / 52.3 / 39.9° |
| B4 settled rotation, shift 2 / 0.5 | 32.8 / 29.8 / 12.7° | 33.8 / 31.2 / 13.7° |

**B1 and B2 pass.** B4 changes little (+1 to +4°). B3, touch_v10, is running.

### Step 45 result, part 2: B3 PASS → adopted

touch_v10 (seeds 110–119): head-touch backups **8/10**, resumes **7/10**, spontaneous **0/10**, MDN lesion **1/10** (touch_v9: 8 / 6 / 0 / 1). Pre-touch forward 94.6 µm per 5 s.
- **B1–B3 all pass, so `compression_relaxation=False` is now the `MujocoBodyParameters` default.**
- The full suite passes (pytest exit 0, checked directly).
- The touch shuffle controls are running.

**Step 45 shuffle controls (touch_v10):**

| | backups | resumes | spontaneous | pre-touch µm / 5 s |
|---|---|---|---|---|
| intact | 8 | 7 | 0 | 94.6 |
| shuffle 1 | 5 | 5 | **3** ✗ | 22.9 |
| shuffle 2 | 8 | 7 | **3** ✗ | 62.3 |
| shuffle 3 | **3** ✗ | **2** ✗ | 2 | 45.0 |

None of the shuffles meets all the touch criteria; the intact connectome does. **Step 45 is complete.**

## Step 46 pilot: adaptive threshold + balanced background (train seeds 0–1, 60 s, not a test)

Settings: tonic f 1, τ 20 s, init gate 8.4, balanced background.

| g | 0° NI (s0 / s1) | 90° late \|b\| | 180° late \|b\| | cast spikes, 0° / 90° / 180° |
|---|---|---|---|---|
| 2.0e-11 | 0.557 / 0.708 | 100 / 112° | 169 / 145° | 14, 7 / 7, 18 / 6, 29 |
| 2.5e-11 | 0.693 / 0.477 | 144 / 80° | 137 / 166° | 14, 22 / 20, 49 / 20, 66 |
| 3.0e-11 | 0.183 / 0.286 | 109 / 72° | 177 / 111° | 21, 37 / 51, 58 / 40, 94 |

**Conclusion:**
- 0° stays good at g 2.0–2.5e-11.
- **At 90°, all six runs end up turning away or not steering** (late |b| 72–144°, NI −0.40 to +0.26). The adaptive threshold sets how often the larva casts, but not to which side.
- **The side of a cast is the missing piece,** not the cast rate. Not pre-registered.

**Step 46 pilot caveats and checks (no new runs):**
- **Two things changed at once.** This pilot is the first chemotaxis run on the step-45 body (no creep). The 90° loss is therefore not attributable to the adaptive threshold alone.
- **Reproducing older runs** now also needs `--mujoco-param compression_relaxation=1`, on top of `--neural-muscle-identity v1`.
- **Turn direction at 90°/270°**, read from `turns[].bearing_improved`:

| run set | turns | improved |
|---|---|---|
| step 39 (chemo_v16) | 20 / 24 | 75% / 71% |
| step 43 (chemo_v17) | 11 / 14 | 82% / 79% |
| step 44 (chemo_v18) | 16 / 19 | 69% / 74% |
| step 46 pilot | 2–4 per cell | 0–33% (too few to judge) |

- **Step 44's L1 loss is rate and retention, not side:** its turns still go the right way 69–74% of the time, but they are few and small.
- **Why the side needs bouts:** since step 35, the cast direction comes from temporal acceptance within a bout. Sweeps keep alternating while the odour falls, and the gate closes on the sweep that rises. Isolated 1–2-spike events, the aim of steps 44 and 46, leave nothing to accept.
- **The L1 cap:** almost no 180° run turns around (1 of 8 in step 43, none under the oracle), which caps L1 at about 8/12. Four-bearing fresh-seed assays are held until train seeds show 180° turnarounds.
- **Next:** the repeated-cast ceiling on the step-45 body, shift 1 and shift 2. The v2 gap (71° vs v1's 104°) was attributed to creep, which is now gone, but this was never tested.

**Repeated-cast ceiling on the step-45 body** (brain-free; same-side cast every 20 s; fraction 0.5):

| shift | rotation at 30 / 60 / 100 s | at 105 s | net |
|---|---|---|---|
| 1 | 15 / 72 / **137°** | **149°** | 767 µm |
| 2 | 7 / 37 / 64° | 67° | 1403 µm |
| (shift 1, creeping body, step 43) | 15 / 53 / 71° | 80° | 529 µm |

**Conclusion:**
- **The creep caused the v2 deficit.** Without creep, shift 1 reaches the about 135° the L1 criterion needs from 180°. Shift 2 does not.
- **The turn-mechanics cap on L1 is lifted for shift 1** (upper bound: isolated assay, perfect decisions).
- **Next:** a closed-loop check on train seeds 0–1 (120 s, bearings 0/90/180, shift 1, step-45 body), with two gate settings (step-39 excitatory background, and balanced), g 1.0e-11. Not a test.

### Step 47 pilot (train seeds 0–1, 120 s; step-45 body, shift 1, g 1.0e-11; not a test)

| background | 0° NI | 90° late \|b\| | 180° late \|b\| | cast spikes per run |
|---|---|---|---|---|
| excitatory (step 39) | 0.141 / 0.090 | 36 / 6° | 100 / 130° | 127–362 |
| **balanced** | 0.356 / 0.301 | **21 / 5°** | **43 / 59°** | 17–65 |

With the balanced background, all 6 runs have NI 0.17–0.42, and both 180° runs turn around.

## Step 47 (pre-registered 2026-12-10, before any run of chemo_v19)

**Setup:**
- step-39 BODY with `--turn-hold-shift 1` and `--cast-background-balanced`, g 1.0e-11 (a single cell);
- the step-45 body and identity v2, both defaults;
- **fresh seeds 132–135:** 4 bearings × 120 s;
- gate-off pairs on seeds 132–133; hash seed pinned.

**Criteria, unchanged from step 39:**
- H1: mean NI > 0.15;
- P1: NI above the gate-off pair in at least 5 of 6 non-0° pairs;
- L1: late |bearing| < 45° in at least 9 of 12 non-0° runs.
- **PASS = H1 and P1 and L1.**

**A pass licenses** confirmation seeds, the shuffle control and the touch re-score with these flags, then adoption.

### Step 47 result: FAIL (L1 7/12); H1 passes for the first time

| | step 47 | step 39 (best g) | step 44 (best g) |
|---|---|---|---|
| H1 mean NI (> 0.15) | **0.227 ✓** | 0.135 | 0.142 |
| P1 (≥ 5/6) | **6/6 ✓** | 6/6 | 6/6 |
| L1 (≥ 9/12) | 7/12 ✗ | 6/12 | 2/12 |
| NI 0° / 90° / 180° / 270° | 0.229 / 0.257 / 0.225 / 0.198 | 0.157 / 0.166 / 0.020 / 0.139 | |
| 180° runs: late \|b\| | 49 / 60 / 60 / 22° | mostly > 115° | |
| cast spikes per run, 0° vs 180° (mean) | 62 vs 46 | 111 vs 152 | |

**Conclusion:**
- **Every 180° run now turns substantially** (late |b| 22–60°, NI 0.15–0.28), where before almost none did.
- **H1 and P1 pass. L1 misses by 2 runs.** Five runs end at 48–63°, just outside the 45° bar.
- **There is no up/down cast contrast:** 0° runs cast as much as 180° runs. Steering works through the side of the casts, not their rate, and 0° NI (0.03–0.56) still loses to casting.
- **Step 39's FAIL stands, and step 47 is FAIL by the pre-registered rule. Nothing is adopted.**

### Step 48 pilot a: adaptive threshold on the step-47 setup (train seeds 0–1, 120 s; not a test)

| g (f 1, τ 20 s) | 0° NI | 90° late \|b\| | 180° late \|b\| | cast spikes per run |
|---|---|---|---|---|
| 2.0e-11 | 0.300 / 0.130 | 33 / 45° | 126 / 50° | 16–36 |
| 2.5e-11 | 0.278 / 0.169 | 39 / 47° | 11 / 123° | 52–143 |
| (balanced only, step-47 pilot) | 0.356 / 0.301 | 21 / 5° | 43 / 59° | 17–65 |

**No gain over balanced alone:** 0° is not better, and one 180° run per cell fails to turn. Dropped.

**Next pilot (b):** a weak bilateral bias from the steering DNs onto the cast neurons (`--cast-steering-input-a` {3e-11, 1e-10}; 0 in steps 39–47). It is tested on the step-47 setup, so that each cast leans to the up-gradient side.

### Step 48 pilot b: steering-DN bias onto the cast neurons (train seeds 0–1, 120 s; not a test)

| b | 0° NI | 90° late \|b\| | 180° late \|b\| | cast spikes per run |
|---|---|---|---|---|
| 3e-11 | 0.316 / 0.154 | 4 / 6° | 93 / 76° | 30–97 |
| 1e-10 | 0.129 / 0.067 | 91 / 55° | 69 / 140° | 314–695 |
| 0 (step-47 pilot) | 0.356 / 0.301 | 21 / 5° | 43 / 59° | 17–65 |

**The bias does not help.**
- At 3e-11 it sharpens 90° but loses the 180° turnarounds.
- At 1e-10 the steering-DN drive itself starts casts (314–695 spikes) and navigation collapses.
- Dropped. The step-47 configuration (b 0) stays the best.

### Step 49 pilot: hold fraction on the step-47 setup (train seeds 4–7, bearings 90/180, 120 s; not a test)

| fraction | 90° late \|b\| (seeds 4–7) | 180° late \|b\| | < 45° | mean NI | cast spikes per run |
|---|---|---|---|---|---|
| 0.25 | 164 / 15 / 9 / 18 | 157 / 60 / 138 / 100 | 3/8 | 0.074 | 8–122 |
| 0.5 (step 47) | 145 / 106 / 41 / 13 | 67 / 18 / 42 / 130 | 4/8 | 0.108 | 8–122 |
| 0.75 | 127 / 14 / 10 / 7 | 91 / 9 / 170 / 95 | 4/8 | 0.180 | 8–92 |

**Conclusion:**
- **The hold fraction is not the lever:** every fraction gives 3–4 of 8.
- **The seed decides more than the fraction does.** Seed 4 casts only 8–13 times per run and fails at 90° in every cell. Cast counts span 8–122 by seed.
- **The per-individual PDM-DN baseline (sign realizations) again sets the cast rate.** With the balanced background, low-baseline seeds cast too rarely to steer.
- Step 47's 7/12 on seeds 132–135 is therefore partly a property of those seeds.
- **Next lever:** the per-individual cast rate. Tonic subtraction (step 48a) cancels the mean but did not help. A gain on the cast drive that scales with the individual's PDM-DN level is untested.

### Step 50 prep: what limits L1 on the step-47 setup (existing runs)

- **Pooled step-47 configuration, non-0° runs** (turn_pilot_v47 balanced, chemo_v19, frac_pilot f 0.5):
  - 90°/270°: 10/14 runs end under 45°;
  - 180°: 4/10;
  - **expected L1 ≈ 7.3/12.** Step 47's 7/12 is what this configuration scores. Step 49's per-seed counts included 0° runs.
- **180° is near the ceiling:** `late_abs_bearing_deg` is the median over 90–120 s, and the perfect-decision assay reaches 116° at 90 s and 137° at 100 s. A 180° start therefore ends around 45° even with perfect turning.
- **Direction contrast is the same across individuals; the level is not.** Falling − rising PDM-DN is 2.2–3.1 Hz for every seed. But seeds 4 and 132 sit low (falling 5.4 Hz) and cast 9–12 times per run, against seed 7 (8.0 Hz) at 92.
  - An individual offset (subtractive), not a gain, equalises the drive.
  - The earlier subtractive pilots (46, 48a) started the tonic trace at 8.4 gate units, while closed-loop means are 4.2–6.9, so they over-subtracted for about 40 s.
  - **48a and 48b are relabelled "no gain seen, underpowered"** (one run per seed and bearing).
- **A divisive gain-normalisation edit was benched and reverted** without being committed: on burst input it inverted the order (13.6 Hz baseline: 44 → 4 casts).
- **Pilot (not a test):** subtractive threshold f 1, τ 20 s, init 5.5 (the closed-loop median), g 1.6e-11. That keeps the median seed's excess threshold (about 9.5 gate units). Seeds 0, 1, 4–7 at 90° and 180°, compared with the same seeds' step-47 runs.
- **Bar for a fresh-seed test:** pooled train-seed rates of about 90% at 90°/270° and about 55% at 180°.

### Step 50 pilot: subtractive offset (f 1, τ 20 s, init 5.5, g 1.6e-11; train seeds 0, 1, 4–7; 90°/180°; not a test)

| | 90° < 45° | 180° < 45° | seed 4 casts (90° / 180°) |
|---|---|---|---|
| offset | 1/6 | 2/6 | 4 / 3 |
| step-47 setup, same seeds | 4/6 | 3/6 | 11 / 8 |

**The offset is worse.**
- It does not equalise: the low-baseline seed casts even less.
- Several runs turn away (NI −0.13 to −0.60).
- Removing the mean also removes the level difference that carries "not climbing" in a sustained run.

**Cast gating on the step-47 setup has reached a plateau** (expected L1 about 7/12). Five gating variants in steps 44–50 did not lift it.

**Plan revision:** the 180° condition is time-capped by the turn speed, which scales with stride. The model's stride (about 87 µm) is about half of Greaney's L1 stride (140–179 µm), and segment contraction is about 35% against about 50%. The next step is therefore the crawl itself (scorecard S2). It is a primary-data target, and it also speeds up turning.

## Step 51: crawl stride (2026-12-15)

### Corrections to the bottleneck list (measurements, no model change)

- **Segment contraction is in band; the old 31–37% is not reproduced.** 120 s brain-free crawl on the current defaults: A6–A1 46–50% (20–50 s and 90–120 s identical), period 5.02 s, stride 86–88 µm. The step-7 test wave gives 47–54% on every body from step 7 to now (`tools/diagnose_segment_contraction_v51.py`, one change at a time). The amplitude formula, applied to Greaney's own length traces, reproduces the authors' `cnAmpNorm` medians within 1 point. The script behind the old 33–39% is not in the repo, so its error is unknown.
- So the reason for dropping 41b ("no drive meets the segment bands") was wrong. Its conclusion still holds for another reason: the calibrated square-like waveform re-extends segments too fast (20–80% re-extension 0.1–0.5 s; Greaney 0.50–0.65 s), so it buys stride against the data.

### Where the stride is lost: back-slip, set by wave timing

| | Greaney (12 calibration animals) | model |
|---|---|---|
| summed shortening T3–A7, max | 196 µm | 186 µm |
| backward travel of segment boundaries per cycle | 5.5 µm | 56 µm (A2–A5 nodes up to 86) |
| stride | 153 µm | 87 µm |
| half-max contraction duration A6–A1 | 1.65 / 1.71 / 1.58 / 1.39 / 1.28 / 1.17 s | 2.12 / 2.15 / 2.17 / 2.00 / 1.91 / 1.73 s |

Body-only replays of the recorded drive, one change each:

| change | stride (µm) | verdict |
|---|---|---|
| ground: drag, stick, swing, strain gate, adhesion (9 cells) | 25–98, slip ≥ 50 | rejected (bar set before the scan: slip halved) |
| same on a data-matched drive (12 cells) | 98–131 | ground is not the limit; lever closed |
| contraction held 0.2–0.6 s longer | 86 → 54 | rejected |
| contraction shortened (excitation 1500 → 150, matches Greaney durations) | 97, slip 24 | better kinematics, not enough stride |
| wave 0.9× / 0.8× the lag | 120 / 139 at excitation 150; 183 at 1500 and 0.8× | **the effective lever** |
| thorax at Greaney T3 lag and amplitude | 109–130 | helps, not enough |
| A7 muscles by homology | +10 to +28 | outside the atlas scope, parked |

The thoracic part of one wave overlaps the A6–A5 part of the next, and both push the middle of the body backward.

### Step 51 selection rule (written 2026-12-15, before the runs it governs)

- **One change:** `forward_intersegmental_delay_s`, the forward chain and thoracic relay only. The backward chain keeps 0.59 s.
- **Pick, blind to stride:** from {0.59, 0.56, 0.53, 0.50, 0.47, 0.44}, the value whose closed-loop A6–A1 wave speed is closest to the Greaney calibration median, 1.68 segments/s.
- **Disclosure:** strides at a shared delay of 0.59, 0.53, 0.47 and 0.41 (87, 120, 171, 186 µm) had been seen before this rule was written. The independent test is the brain-driven crawl on fresh seeds.
- **Known weakness:** Greaney's lags differ by segment (0.35 / 0.57 / 0.80 / 0.64 / 0.59 s from A6 to A1). One shared delay can match their sum, not each one.

### Step 51 selection: 0.44 s picked by the rule, then rejected under brain drive

Brain-free scan (50 s, cycles after 20 s; amplitudes 45–51% in every cell):

| forward delay (s) | 0.59 | 0.56 | 0.53 | 0.50 | 0.47 | 0.44 |
|---|---|---|---|---|---|---|
| A6–A1 wave speed (seg/s) | 1.56 | 1.53 | 1.51 | 1.49 | 1.71 | **1.69** |
| A6→A5 lag (s); other links = delay + 0.05–0.08 | 0.64 | 0.77 | 0.94 | 1.10 | 0.78 | 0.94 |
| stride (µm) | 87 | 101 | 118 | 130 | 169 | 176 |

The rule picks 0.44 s. The pick does not hold up:

- The A6–A1 speed is set partly by the A6→A5 gap. A5 waits for the A6 shortening sensor to recover from adaptation (τ 4 s, which fixes the 5.0 s period), so the gap grows as the delay shrinks.
- Under brain drive A6 fires 4–6 times per wave and the gap has no meaning. From A5 to A1 the speed is then 2.0 seg/s, against about 1.53 in Greaney (sum of the four median lags).
- With casts off the brain-driven stride is 201–213 µm, above the band.

### Brain-driven crawl (`tools/run_brain_crawl.py`, step-47 setup, uniform field)

The stride in the scorecard so far (87 µm) was brain-free. Under the brain it is lower, and the cause is casting:

| setup (delay 0.44 s, 60 s) | seeds | stride, median of runs (µm) |
|---|---|---|
| step-47 setup | 0–5 | 92 |
| forward bridge 1e-10 / 0 | 0–5 | 93 / 99; waves stall, A6 contraction recovers to 47% |
| casts off | 0, 3, 5 | **210** |
| casts and SEZ-DN1 off | 0, 3, 5 | 204 |

- Rejected cause (bar set before the run: stride over 100 at bridge 0): tonic A6 drive. It does hold A6 short (contraction 35%).
- Cause: casts. The setup casts in 9–20 bouts per minute in a uniform field; L1 larvae turn 2.4–4.75 times per minute.
- Casts off, by delay (seeds 0 and 5): 0.59 s 116 µm at 1.55 seg/s; **0.55 s 147 µm at 1.67**; 0.50 s 176 µm at 1.8–1.9.

The first cycle readout (A6 to A6) rejected most waves because of the extra A6 spikes. Cycles now run A5 to A5. No test had been run with the old one.

### Casts cost stride through the turn hold (train seeds, 60 s, uniform field, delay 0.55 s; pilots, not tests)

| cast background / gate (A) | cast bouts per min | stride, median (µm) | seeds in band |
|---|---|---|---|
| 5e-11 / 1.0e-11 (step 47) | 7–14 | 74 | 0/6 |
| 3.5e-11 / 1.0e-11 | 2–10 | 100 | 0/6 |
| 5e-11 / 0.7e-11 | 0–6 | 122 | 2/6 |
| 3.5e-11 / 0.7e-11 | 0 in five seeds, 4 in one | 145 | 5/6 |

- Every run without a cast strides 144–164 µm (7 of 7).
- Rejected (bar set before the run: 120 µm or more at 5 bouts per min or fewer): cast rate alone. Seeds with 2–6 bouts per min still stride 98–113 µm.
- With shift 1 the held bend needs about 8 waves to leave the body, so one cast costs stride for about 40 s.

Hold settings on the seeds that cast (0, 1, 2, 5; gate 0.7e-11):

| hold fraction / shift | stride, median (µm) | net heading change, seeds 0 / 1 / 2 / 5 |
|---|---|---|
| 0.5 / 1 | 109 | −28 / 74 / −77 / 64° |
| 0.5 / 2 | 116 | −31 / 62 / −71 / 36° |
| **0.25 / 1** | **135** | −27 / 73 / −75 / 57° |
| no hold | 146 | −9 / 36 / −15 / 2° |

**Half the hold strength keeps the turn and returns most of the stride.** Step 49 saw no L1 gain from 0.25; it was judged on L1 only.

**Next pilot.** Hold 0.25, shift 1. Gate 0.8e-11 or 0.7e-11, picked on cast bouts per minute (L1 turns: 2.4–4.75). Forward delay 0.53 s. **The delay is calibrated on stride inside the measured wave-speed band (p10–p90 1.47–2.12 seg/s), so an in-band stride is a fit, not a prediction.** Fresh seeds test only that it holds across individuals and over 120 s.

### One setup for crawl, touch and chemotaxis (train seeds; pilots, not tests)

Candidate = step-47 setup with hold fraction 0.25, gate 0.8e-11 and a shorter forward delay.

**Gate** (delay 0.53 s, seeds 0–5, 120 s), picked on cast bouts per minute (L1 2.4–4.75): 0.8e-11 gives 4.0 (picked), 0.7e-11 gives 2.0. The stride was better at 0.7e-11 (144 against 138 µm) and was not used for the pick.

**Delay** (gate 0.8e-11, seeds 0–5, 120 s). Rule, written before the 0.51 and 0.50 runs: longest delay with median stride ≥ 145 µm, every run ≤ 179.5 µm, contraction medians in band.

| delay (s) | stride, median (µm) | runs in stride band | A6 contraction, median | A5–A1 contraction, medians |
|---|---|---|---|---|
| 0.53 | 137.6 | 3/6 | 40.4% | 43–49% |
| 0.51 | 143.4 | 3/6 | 40.1% | 43–48% |
| 0.50 | 146.0 | 4/6 | 39.0% | 43–49% |

0.50 s is the pick, but A6 sits on the 39% floor. That is about an even chance on fresh seeds, so no test was registered at this point.

**Chemotaxis** (delay 0.53 s, seeds 0, 1, 4–7, 120 s). Bar set before the run: mean NI at least 0.15, and no fewer L1 passes than the step-47 setup on the same seeds.

| | step-47 setup | candidate |
|---|---|---|
| L1 on the 12 shared runs (90° and 180°) | 7/12 | **6/12** |
| mean NI, same runs | 0.163 | 0.121 |
| net speed, median (µm/s) | 7.6 | 17.2 |

- **Rejected: "longer strides make up for fewer casts".** 6 against 7 is within chance; there is no sign of improvement.
- Over all 24 runs the mean NI is 0.296 (above the H1 bar of 0.15) and L1 is 8/18 (the bar is 75%). 180° starts pass 2/6.

**Touch** (delay 0.53 s, seeds 0–5, 40 s). The chemotaxis setup had been using the 4 s default for `pair1_gate_tau_s`; the touch setup uses the earlier-selected 2 s.

| | backups | resumes | spontaneous | MDN lesion |
|---|---|---|---|---|
| default 4 s | 5/6 | 2/6 | 0/6 | 0/6 |
| **2 s** | 5/6 | **4/6** | 0/6 | not run |

The spontaneous runs are identical in both, so this setting does not change the crawl. The one-setup candidate uses 2 s from here on.

### Brain drive onto A6: contraction and stride trade off (delay 0.50 s, seeds 0–5, 120 s)

Bar set before the run: A6 contraction median at least 41%, median stride at least 145 µm, every run ≤ 179.5 µm, at least 12 complete cycles in every run.

| forward bridge (A) | A6 spikes per cycle | A6 contraction | stride, median (µm) | runs in stride band | runs with all segments in band |
|---|---|---|---|---|---|
| 2e-10 | 4–6 | 39.0% | 146.0 | 4/6 | 3/6 |
| 1.5e-10 | 1.7–2.5 | 43.6% | 130.8 | 1/6 | 6/6 |
| 1.25e-10 | 1.1–1.6 | 43.7% | 112.9 | 0/6 | 6/6 |

- **Supported:** the bridge re-fires A6 and holds it short. With fewer spikes A6 contracts 44%.
- **The bar is missed on stride.** Stride falls on cycles without a cast too (median over runs 151 → 132 → 122 µm). The extra A6 firing therefore adds stride. A likely reason, not tested: a held tail resists back-slip.
- At 1.25e-10 one run has only 9 complete cycles.
- The chemotaxis and touch pilots above used 2e-10 and delay 0.53 s. They do not cover a setup with a weaker bridge.

### Last pilot of step 51: weaker bridge with a shorter delay (bridge 1.5e-10, seeds 0–5, 120 s)

Rule, written before the run: longest delay with median stride ≥ 145 µm, every run ≤ 179.5 µm, every contraction median ≥ 41%, wave speed inside Greaney p10–p90 (1.47–2.12 seg/s), at least 12 complete cycles in every run. A fresh-seed test also needed at least 5/6 runs in the stride band (added before the result was seen).

| delay (s) | stride, median (µm) | runs in stride band | A6 / lowest other contraction median | wave speed (seg/s) | fewest cycles in a run |
|---|---|---|---|---|---|
| 0.47 | 151.3 | 4/6 | 43.6% / 42.1% | 1.84–2.00 | **5** (seed 1) |
| 0.45 | 147.9 | 3/6 | 43.7% / 42.2% | 1.92–2.01 | 13 |

- **No pick, no crawl test.** 0.47 s fails on seed 1's cycles and on 4/6. 0.45 s has one run at 180.3 µm and 3/6 in band.
- 0.47 s is the best crawl so far: period, stride and contraction medians are all in band, and all six runs have every segment in the contraction band. (The 0.51 s cell with the 2e-10 bridge also had all medians in band, but only 3/6 runs on contraction.)
- **It is a fit with a known cost.** The wave runs at 1.84–2.00 seg/s against about 1.53 in Greaney. By link lag alone (Greaney 0.57–0.80 s; the model adds 0.05–0.08 s to the delay) the delay belongs near 0.55–0.59 s. The same objection was used above to drop 0.44 s. The short delay stands in for something missing, and back-slip is the suspect.
- Seed 1 casts most (63 cast spikes, 6.5 bouts per min) and is the outlier in every cell, at 97–127 µm.

### Touch on the last candidate, and back-slip under brain drive

**Touch** (bridge 1.5e-10, delay 0.47 s, Pair1 τ 2 s, seeds 0–5, 40 s): backups 5/6, resumes **2/6**, spontaneous 0/6, MDN lesion 0/6. With bridge 2e-10 and delay 0.53 s it was 4/6 resumes. Both settings changed, so the cause is not isolated. **No tested setup meets crawl and touch together.**

**Back-slip** had only been measured brain-free. Same measure under brain drive (mean over nodes 3–10, cycles without a cast; delay 0.50 s, seeds 3 and 4, 60 s):

| forward bridge (A) | seed | straight cycles | stride (µm) | boundary back-slip per cycle (µm) |
|---|---|---|---|---|
| 2e-10 | 3 / 4 | 9 / 7 | 161 / 171 | 23 / 23 |
| 1.5e-10 | 3 / 4 | 5 / 7 | 160 / 88 | 21 / **56** |
| 1.25e-10 | 3 / 4 | 0 / 6 | — / 80 | — / **58** |

- Back-slip is above Greaney's 5.5 µm in every run, and the two runs that lost their stride have the most. The diagnosis carries over to brain drive.
- It does not settle whether extra A6 firing resists back-slip: seed 4 fits; seed 3 does not at 1.5e-10 and completes no cycle at 1.25e-10.
- The centre of the body moves back only 2–5 µm per straight cycle, so the centre is not a usable back-slip measure. `run_brain_crawl.py --save-traces` now stores all nodes.

## Step 52 first look: shorter muscle excitation (2026-12-15, train seeds 3 and 4, 60 s; not a test)

One spike sets the excitation to `muscle_event_excitation`, which then decays. The default 1500 holds contractions longer than Greaney; 150 matched the measured durations brain-free. Delay 0.57 s, which is inside the measured link lags; bridge 2e-10, hold 0.25, gate 0.8e-11, Pair1 τ 2 s. Cycles without a cast.

Hypothesis: shorter contractions cut back-slip under brain drive. Falsified if it is not lower than at 1500 in both seeds.

| excitation | stride, seed 3 / 4 (µm) | boundary back-slip per cycle (µm) | A6 contraction |
|---|---|---|---|
| 1500 (default) | 122 / 137 | 35 / 28 | 30 / 42% |
| 300 | 111 / 114 | 24 / 26 | 41 / 44% |
| 150 | 100 / 101 | 22 / 23 | 42 / 45% |

- **Back-slip falls in both seeds, but stride falls more.** Contraction duration is not the lever for the stride gap.
- A6 contraction recovers without weakening the brain bridge, so the value may still be worth having for its own readout (contraction duration).
- Two seeds and 60 s: enough to drop it as a stride lever, not to adopt it.

## Step 53 — Tail traction, 2026-12-23

Training seeds 0–5, 120 s uniform field, step 51 integrated candidate with delay 0.57 s in both arms. Local crawl_v53/run.sh and pilot.py multiply node 12 axial damping for backward motion after the stick cap by 1 or 10. This scales the effective force limit too. Contact and swing gating remain active. This is a sensitivity probe, neither rigid fixation nor an A7 model.

Pre-run rule required positive paired median stride gain and reduced paired median boundary slip. tools/analyze_brain_slip.py projects 10 ms samples onto each accepted A5 cycle's centroid displacement and averages cumulative backward travel over nodes 3–10 and cycles. This differs from a single whole-run axis.

| seed | stride x1 / x10 µm | boundary slip x1 / x10 µm |
|---|---|---|
| 0 | 110.6 / 115.7 | 37.25 / 37.67 |
| 1 | 92.8 / 95.1 | 53.64 / 58.29 |
| 2 | 116.0 / 119.0 | 36.50 / 35.35 |
| 3 | 111.5 / 127.8 | 33.18 / 31.22 |
| 4 | 116.9 / 106.3 | 38.29 / 42.63 |
| 5 | 110.4 / 106.2 | 36.08 / 40.98 |

Reject. Paired median changes were +2.65 µm stride and +2.39 µm boundary slip despite median tail slip falling from 14.42 to 9.54 µm. Both arms passed period and contraction in 6/6 and stride in 0/6. No fresh seeds used. Next inspect phase relationships in saved traces before changing mechanics.

SHA-256 x1.json f0567c8d18919d299a1522ebbff55ba736d1f2507f2c21744419b8452f28c857
SHA-256 x10.json ee940afe217251d80dc246faca5b792c918ae0c1ad3a5bafa0aa58d4dd8ad8f4

## Step 54 — End motion and passive coupling

Step 53 x1 straight cycles: median of within-seed median retreat peaked around nodes 6/7 (47.0/47.1 µm vs tail 8.6). During the circular quarter-cycle with greatest tail advance, head/tail advance was 21.1/49.5 µm and median absolute boundary displacement was 27.5 µm. Head's own best quarter reached 135.4 µm. These exploratory windows wrap the same cycle, so they cannot establish anatomical piston timing.

Brain-free feasibility probe (crawl_v54/probe.py, 35 s, after 10 s, delay 0.57 s). A fixed MuJoCo tendon summed all 12 slide coordinates with unit weights. Passive damping penalizes rate of change of total axial length, without resisting static compression. Reject unless stride reaches 140–179 µm with lower slip and 39–54% contraction.

| damping N s/m | 0 | .001 | .003 | .01 | .03 | .1 |
|---|---|---|---|---|---|---|
| stride µm | 101.4 | 101.0 | 100.1 | 101.1 | 102.5 | 95.8 |
| slip µm | 51.3 | 51.5 | 51.8 | 51.1 | 50.0 | 52.8 |

Rejected. No brain-connected trial. SHA-256 probe.json 34426ea2259527349a02bbd58a7c828f013cda289da7d1c43434a28ba4f685dc

Three steps stalled. Advisor review identified a separate missing mechanism: transverse activation may survive neural mapping while same-node attachments prevent mechanical work. Check A2–A5 timing first. Only test local transverse-to-axial coupling if each segment has higher mean activation during extension than shortening. Require improved stride, lower central slip and preserved contraction before a brain-connected pilot.

## Step 55 — Transverse timing

Brain-free 27 s, after 9 s, delay 0.57 s. Mean T input across both sides (14 atlas identities per segment, missing keys counted as zero), classified by length change exceeding ±1 µm over a centered 50 ms window. Mean extension/shortening activation A2 0.406/0.417, A3 0.423/0.446, A4 0.404/0.428, A5 0.410/0.442. The proposed preferential recovery drive fails in all four. No mechanical change. This does not rule out a role in co-contraction. Local crawl_v55/timing.py.

## Step 56 — Thoracic overlap and ablation

In step 53 x1 straight cycles, classify each 10 ms interval by T2 or T3 and A5 or A6 being below their respective cycle midranges. Mean retreat rate across nodes 6–7 was higher during overlap in all six training seeds (median rates 14.99 vs 5.88 µm/s). Overlap accounted for 24% of time and 42% of retreat. The median interaction contrast (both − anterior only − posterior only + neither) was −1.47 µm/s. Concentration does not imply synergy.

Brain-free 35 s diagnostic after 10 s at delay 0.57 s. Silence thoracic fiber drive, preserve neural circuits. Control, T2 off, T3 off, both off gave stride 101.4, 103.8, 98.8, 134.2 µm and slip 51.3, 50.9, 50.1, 33.4 µm. No lesion met 140–179 µm. No selection. Local crawl_v56/ablate.json SHA-256 bef208064e4c4498fe9acad1ea0ab9d79e8363e5fe16d344fa4b0d42e3e88e11.

## Step 57 — A7 is distinct from tail friction

Offline only, replay 4 complete cycles of recorded brain-free muscle inputs. Add A1-derived geometry to A7. With no A7 input, simultaneous A6 copy, and A6 copy advanced by 368 ms (median calibration animal A7 adjacent onset phase difference × its period), stride was 101.4, 104.2, 129.0 µm and slip 51.3, 50.8, 35.0 µm. The advanced copy uses future recorded samples and cannot be used in a live causal model. A kinematic lead is not a measured motor delay. Insufficient even in this diagnostic. No adoption. crawl_v57/result.json SHA-256 760f030e87427c19073a5b74eb7b1ea573e373bf0379af0c6463563c1ccd6b86.

## Step 58 — Separating the sign draw from noise

The crawl runner now accepts --sign-seed. Without it the run seed still sets both. A sign override affects BrainContext.network only. Background spikes, sensory transducers and cast noise retain the run seed. The runner records the background and PDM input options. Existing cycle readouts are preserved. full_motion projects every 1 ms centroid increment onto the preceding tail-to-midpoint axis, including time before the first accepted interval and after the last. Coverage is accepted A5 interval time divided by total time. Rejection reason priority is missing, repeated, then out of order.

Training diagnostic, not selection. Step 53 x1 vs fixed sign 0, same noise seeds, 120 s uniform field. Pre-run null: none of seeds 1–5 changes stride by ≥10 µm. Seed 0 reproduced all old run fields and every saved trace array exactly. Four of five changed by ≥10 µm. Values below use the same 10 ms archived sampling for signed speed in both arms, omitting unsaved endpoint fractions. The 1 ms speed on fixed sign runs differed by <0.02 µm/s.

| noise | stride paired / fixed µm | signed speed paired / fixed µm/s | accepted time paired / fixed s |
|---|---|---|---|
| 0 | 110.6 / 110.6 | 10.42 / 10.42 | 60.94 / 60.94 |
| 1 | 92.8 / 107.4 | 11.75 / 11.55 | 95.60 / 85.66 |
| 2 | 116.0 / 112.9 | 11.43 / 13.52 | 102.40 / 113.47 |
| 3 | 111.5 / 99.2 | 14.60 / 11.95 | 113.72 / 110.82 |
| 4 | 116.9 / 96.9 | 15.96 / 7.59 | 109.45 / 100.34 |
| 5 | 110.4 / 91.4 | 13.57 / 7.25 | 95.59 / 76.68 |

With sign 0, stride still spans 91.4–112.9 µm. Neither arm meets the stride gate. Step 51 p7_d0.47 seed 1 has 30.05 s accepted, one missing, four repeated and four misordered intervals; signed speed 4.20 µm/s vs 18.65–23.89 in the other runs. Coverage and signed motion are diagnostic additions, not replacement criteria. Local crawl_v58/fixed0.json SHA-256 9cd2976afe5af51fbaffa00315d0ab35fb9df4b9a4039d22ae8d38f141feb98c.

### Crossed brain-only diagnostic

Uniform field at 0.5, the same transducers, background, gain and fitted network as fixed0. Run all 6 × 6 combinations of sign and noise seeds 0–5 for 120 s. Measure the sum of spikes delivered after the one-step bridge lag. In a balanced grid, divide the variance of row means and column means by the variance across all cells. The remainder is the interaction in this deterministic grid, with no independent replication. The pre-run hypothesis was a larger sign than noise main effect on A6 counts.

| projection | sign % | noise % | interaction % |
|---|---|---|---|
| A6 | 68.6 | 24.9 | 6.5 |
| MDN | 97.0 | 1.5 | 1.4 |
| PDM-DN | 94.9 | 3.8 | 1.3 |
| left | 96.8 | 2.7 | 0.5 |
| right | 98.6 | 1.1 | 0.3 |

The A6 count hypothesis holds on this grid only. Variance of pooled counts is not variance of movement. Local crawl_v58/counts.npy SHA-256 f2474ae59f3f00032ba4c32754356ffb2164ae58fc290ae9ced4ec10b58924c7.

## Step 59 — Which descending channels carry the stride difference?

Offline diagnostic only. In a uniform field the receptor input is constant at both sides irrespective of pose. Replay step 58's five recorded bridge spike counts per ms, keeping the original one-step delay, local sensory feedback and run-specific cast noise. Starting from fixed sign 0, replace only the A6 input by the matching noise seed's original diagonal (sign = noise) input. Before running, require exact seed 0 trace reproduction and a residual sum of absolute stride errors below half the original error across seeds 1–5 to support A6 as the main explanation. No force injection, new seeds or parameter changes.

Seed 0 reproduced every array. Strides 110.6, 118.3, 110.1, 93.8, 107.5, 106.4 µm. Error sum fell from 69.0 to 62.5 µm (9.4% reduction). Reject sufficiency. Cast bouts/min unchanged from fixed0 in all seeds. Local crawl_v59/a6.json SHA-256 ca364abad2c47e2107837461343fa8415ba119f918fde56aee3526f090e94f5b.

Repeat the same prespecified rule for PDM-DN, swapping its common spike stream to SEZ-DN1 and the cast gate together. Seed 0 reproduced exactly. Stride 110.6, 92.7, 107.7, 107.4, 108.7, 83.1 µm. Error 48.0 µm (30.4% reduction). Cast bouts/min match the diagonal in all six runs, yet stride still differs by 27.3 µm on seed 5. Reject PDM alone as sufficient. This does not separate the two PDM targets or prove that cast timing matches. Local crawl_v59/pdm.json SHA-256 2a84169304ba55d59d134726369ca3000440f68cafd631aabe2f3294f27b78bf.

Follow-up array check: all six saved cast timestamp arrays match the diagonal exactly at 1 ms resolution (20, 63, 19, 7, 4, 12 events). Side identity is not encoded in these arrays. A5 counts differ in all five non-control pairs. Seed 5 changes from 20 to 16 A5 spikes despite identical cast times.

## Step 60 — Matched cast phase and the calibration traces

Audit correction: the original local step 59 PDM script accidentally compared the A6 file in its final seed-0 check. Corrected the file reference and independently checked the PDM and fixed0 seed-0 arrays, including key sets. They match exactly.

For each cast bout onset (>2 s gap), compare the step 53 x1 and step 59 PDM runs at that timestamp. Phase proxy is elapsed time since the preceding A5 spike divided by 5 s, only if within 5 s in both arms. Compare circular phase distance with absolute difference of signed travel over the next 5 s, using 10 ms samples. Pooled Spearman rho 0.319 (22 paired events across noncontrol seeds). Only seeds 1 and 3 yield estimable within-seed correlations with at least three pairs. Seed 2 has constant phase difference, seed 4 no eligible pair and seed 5 two. Inconclusive: repeated events cannot substitute for independent seeds. On seed 5 the first A5 occurs at 10.391 vs 35.217 s; the first cast is at 25.494 s. Differences predate that cast.

### What the measured boundaries do

Source hash verified against tools/extract_greaney_2026_l1_kinematics.py. Calibration animals only (12), consecutive complete forward waves whose start separation equals the annotated period, 50 ms frames. Negate adjustedBoundaryPosn for forward-positive motion. For simulated straight A5 cycles, sample every fifth saved frame and project onto cycle displacement. Compare T3–A7 boundaries. Median over cycles then animals/seeds. Endpoints and measurement methods still differ; no claim of exact equivalence.

| µm per cycle | net advance | gross forward | backward |
|---|---|---|---|
| calibration | 153.39 | 158.09 | 5.41 |
| x1 | 110.90 | 139.72 | 31.53 |
| fixed0 | 107.09 | 137.29 | 28.92 |
| PDM replay | 107.96 | 138.50 | 32.17 |

Separate medians need not add. Gross forward deficit 18.37 µm is below half the 42.49 µm net deficit in x1. Both directions matter. In A6 shortening (length rate magnitude >0.1 cycle-maximum lengths/s), calibration anterior/posterior mean signed speeds were +35.7/+79.6 µm/s vs −12.5/+19.5 in x1. The anterior margin retreats while the posterior advances too slowly. This argues for testing posterior geometry.

A1–A6 width at minimum vs maximum length had median ratio 0.84 (below 1 in 12/12 animals), versus 1.43 expected for circular fixed-volume segments. Within each cycle, smaller width ranked the fastest quarter of anterior boundary frames with median AUC 0.99 vs 0.96 for shorter length, higher in all 12 animals. This is contemporaneous association. After binning by normalized length (0.025) and signed rate (0.05/s), wider segments had lower absolute support-boundary speed in 11/12 animals pooled over branches. Residual correlation was weak (median −0.09) and changed direction between shortening (−0.18, anterior boundary) and extension (+0.07, posterior). Boundaries checked via length-rate identity. Width is projected geometry, not a measurement of height or adhesion. No friction change. Local diagnostics in crawl_v60/{phase,kin,width,phase_width,support,anchors}.py.

## Step 61 — Segment geometry at fixed total length

Offline 2 × 2 sensitivity check. Rerun each step 57 arm with T3–A7 rest lengths set to the 12 calibration animal medians and preserve 1.29 mm by scaling PSC, T1, T2, A8 proportionally. The latter lengths are assumptions. This also changes derived masses and attachments, so it cannot isolate a single segment. Pre-run screen: stride 140–179 µm, A1–A6 contractions 39–54%, lower slip than matched geometry control.

| A7 input | original stride / slip µm | calibrated stride / slip µm |
|---|---|---|
| none | 101.39 / 51.33 | 110.73 / 45.60 |
| recorded A6 advanced 368 ms | 128.96 / 34.98 | 148.53 / 22.52 |

Both original arms exactly reproduced step 57. Only the advanced replay clears the body screen, with 45.8–48.5% A1–A6 amplitudes. Four recorded cycles, no live causal inference. This uses future recorded samples and is excluded from adoption. Local crawl_v61/result.json SHA-256 8dee14cbd09557841666099d09b11c286db14859a324d5f95b2ea75ffb61b061.

## Step 62 — Live causal feasibility, no brain

Use the same posterior motor activation stream at A7 immediately and A6 after a fixed 368 ms history, versus simultaneous activation. This experimental filter uses only present/past values. The lead comes from kinematics, not a measured synapse. Geometry is A1-derived at A7. The first filter was applied at the actuator, leaving the A6 tension proxy undelayed. Repeat upstream so the tension gate and muscle receive the same delayed A6 activation. At 1 ms resolution, 35 s brain-free runs scored after 10 s, forward link delay unchanged at 0.57 s. Require 140–179 µm, 3.75–6.12 s, 39–54% A1–A6 and lower slip.

| geometry | simultaneous stride / slip µm | aligned 368 ms stride / slip µm | period s | contraction % |
|---|---|---|---|---|
| original | 104.8 / 50.6 | 147.3 / 30.1 | 5.12 | 45.8–50.7 |
| calibration | 126.1 / 36.6 | 160.5 / 21.4 | 5.11 | 45.8–48.4 |

The earlier unaligned results were 146.7 and 160.4 µm. Both aligned arms qualify for further diagnosis. This is a feasibility probe: no independently reconstructed A7 motor pool, no A7 sensory channel, no delayed provenance metadata, no evidence yet that the same scheme supports reverse. Wave speed here uses A6 premotor timing, not physical A6 onset. No adoption or fresh seeds.

Local crawl_v62 SHA-256 result.json d86a58ae2c0e64da286ad36f23b3da6f07e5ac960c46e61a4293204c24fb71ad and aligned.json a08568109029a4a1d587368369b39e588b4cbea168e3e4bd0602f7d7fc23f935.

## Step 63 — Brain-connected posterior homology pilot

Uniform field, 120 s each, training signs/noise 0–5, paired. Step 58 setup with step 62 calibrated segment lengths and aligned tension. Only A6 latency differs. Preregistered local pilot screen in crawl_v63/pilot.py: 5/6 stride medians 140–179 µm, all A1–A6 medians 41–54%, all periods 3.75–6.12 s. No adoption.

| seed | stride simultaneous / delayed µm | signed speed µm/s | accepted time % | slip µm |
|---|---|---|---|---|
| 0 | 114.1 / 139.5 | 13.24 / 12.84 | 64.0 / 59.5 | 34.8 / 26.2 |
| 1 | 100.4 / 112.0 | 7.03 / 18.10 | 41.9 / 84.8 | 64.2 / 46.5 |
| 2 | 126.5 / 146.4 | 13.58 / 16.73 | 85.3 / 86.4 | 31.6 / 35.9 |
| 3 | 125.0 / 148.5 | 16.26 / 21.57 | 94.8 / 94.0 | 28.1 / 23.7 |
| 4 | 136.7 / 149.4 | 18.47 / 20.71 | 91.2 / 94.2 | 30.9 / 22.5 |
| 5 | 110.9 / 142.1 | 12.08 / 19.34 | 72.0 / 80.5 | 35.7 / 22.8 |

The delayed arm raises median stride 119.55 → 144.25 µm, median signed speed 13.41 → 18.72 µm/s, median coverage 78.7 → 85.6%, and reduces median slip 33.21 → 24.94 µm. Period 5.01–5.11 s and contraction 41.1–48.3% pass; stride 4/6 fails. Seed 0 misses by 0.5 µm and seed 1 by 28 µm. Straight-only stride passes 5/6 but does not replace the registered result. Seed 1 has 16 cast cycles in 20 accepted cycles, median 102.0 µm vs 136.3 µm on the other four. Seed 0 has 13 accepted cycles and first accepted interval starts at 31.7 s.

Independent physical timing diagnostic: cross-correlate full A7 and A6 lengths at 50 ms resolution, lags ±1.5 s without wrap. Peak at 0 s in all simultaneous runs and A7 leading by 0.35 s in all delayed runs, within calibration animal range 0.25–0.60 s. Not a measured neural latency. This prototype duplicates A6 activations on homologous A7 fibers and delays A6 regardless of direction. It is not a reconstructed posterior circuit and does not establish backward locomotion.

Local crawl_v63 SHA-256 lag0.json 3b1286f0c8de204d95aaa4b6e25d69a7d199248bc3916d4444eb6eb7015d5bcc, lag368.json 237fe7919f82a15175b2885967ebc9159b065e7d257b8358c90c266d613758bb.

## Step 64 — Static widths

For each calibration animal take median measured width when segment length is within 5% of its reference, then median across animals, T3–A7. Widths 206.9, 227.7, 238.1, 239.7, 230.0, 229.3, 229.8, 222.5 µm. Keep the same height-to-width ratio, which also changes mass and attachment geometry. Both controls exactly reproduced step 62. At 368 ms the static-width arm reduces stride 160.5 → 154.7 µm and increases slip 21.4 → 26.6 µm. Simultaneous stride 126.1 → 119.2 µm. Reject as a stride improvement. Projected width is not a measurement of the vertical radius. Local crawl_v64/result.json SHA-256 8310182773b6d3a4e9a825b26e00eb2a9fd5a0f920796bb212092b1f39ddd41d.

## Step 65 — Separate A7 motor pool

Hypothesis: copying A6 activations carries held asymmetry too far posteriorly. Duplicate the A6 motor neurons and their incoming axial synapses into a separate LIF pool, with the same muscle kinetics and segmental relaxation. No direct turn-hold or steering input to those duplicates. Keep the same geometry and effective A6 latency as step 63. This is derived homology, not identified A7 wiring. The brain-free screen exactly reproduces all reported step 62 calibrated metrics for both 0 and 368 ms.

The 120 s uniform-field pilot compared to step 63 delayed, training seeds 0–5: maximum absolute terminal joint turn measured from planar node coordinates falls from 15.1–16.2° to 1.3–1.5°. Strides 138.8, 100.7, 141.3, 156.9, 153.9, 142.6 µm. Median signed speed 18.82 µm/s, coverage 85.8%, slip 25.10 µm. All seed periods 5.01–5.12 s and contractions 41.6–48.1% pass, but only 4/6 strides. Reject the posterior bend explanation as sufficient. No further A7 gain/signal tuning or fresh seeds.

Local crawl_v65 SHA-256 result.json 9a2df23cdedd551fb7bd58b9f8b243f37f94ccb14f0a274e95fc3671e775bfa9, lag368.json 6f01975d328bf51b4308c664ab982a61cd733614e68db9d18c07bf1edb662d4e.

## Step 66 — Signed progress around casts

Step 63 delayed arm, 10 ms samples, projection onto the preceding rear axis. For diagnosis only, allocate the difference from 140 µm per 5.1 s across accepted A5 intervals and the rest (including start and end). Reject a shared explanation by excluded intervals: accepted time accounts for 35% of the deficit on seed 0 but 73% on seed 1. The step 65 comparison gives 45% and 62%. Seed 0 had two repeated and three misordered intervals in step 63, seed 1 one misordered interval. Neither had a missing A4–A1 spike within a rejected A5 interval.

Use the union of 2.5 s after each cast bout onset (>2 s gap), with post taking precedence over overlapping pre windows. Centroid signed speeds before → after are 14.9 → −11.6 and 21.0 → 4.8 µm/s on seeds 0 and 1. Post-onset head/tail speeds are −76.4/+23.7 and −48.8/+27.4 µm/s. Exact planar decomposition of each segment displacement uses mean length times direction change plus mean direction times length change. Orientation accounts for more than half of the head vs tail deficit in 5/6 seeds (4/6 in step 65). This includes normal geometric shortening of projected reach during turning and cannot by itself establish frictional slip.

Step 63 fractions above 30° body bend: 46.7%, 42.8%, 40.2%, 20.8%, 21.5%, 24.2%. Median 32.2%, peak bend median 86°. Local diagnostics crawl_v66/events.py and project.py.

## Step 67 — Recheck yaw stiffness against the active cast span

The step 11 capacity rule used A1–A3 only. Today's cast recruits T2, T3 and A1–A3. Repeat that 2 s full unilateral body-only probe with step 63 geometry and mechanics, pitch fixed at 0.1. Yaw scales 0.46, 0.30, 0.20, 0.15, 0.10 give 36.2°, 48.7°, 61.3°, 69.2°, 78.5°. The largest scale reaching 57° is 0.20. Straight brain-free check unchanged (160.5 µm, 5.11 s, 21.4 µm slip).

Step 63 paired 120 s brain pilot with yaw scale 0.20 alone: 133.8, 82.1, 106.5, 151.7, 152.7, 142.3 µm. Only 3/6 pass and A6 contraction minimum falls to 40.1% on seed 1. Bent fraction median falls from 32.2% to 10.7%, despite a 62.2° median peak. Reject. Local crawl_v67/lag368.json SHA-256 91e515b1c733172b98d3125ae8b1274ced300fe0b0016f1e3feaf82db25ad616.

Replan after stalled pilots: stop adjusting posterior mechanics and yaw. Audit which part of proprioception measures the modeled body directly. The new posterior_calibration helper reconstructs all step 63 segment fractions exactly and leaves default models unchanged.

## Step 68 — Does bilateral proprioception explain the missed stride?

The side-resolved body transducer offsets a smoothed planar tangent by node clearance. On this MuJoCo body clearance is half-height, 90% of half-width. In archived step 63 planar samples, changing only that distance alters the bilateral-minimum shortening fraction by 2.25–3.61 percentage points at each seed's 95th percentile. The sign of shortening changes in 1.21–1.84% of segment samples. This is a pose comparison, not a neural spike calculation.

For the live diagnostic, sample both wall points with actual node rotations and half-widths. Confirmed equality to bilateral_surface_position_m within 1e-15 m at rest and 0.5, 1, 2 s into a unilateral probe. Brain-free forward stride, period and slip remain 160.5 µm, 5.11 s and 21.4 µm. No tuning of sensor thresholds.

Against step 63 on the same 120 s training runs, strides 136.2, 97.2, 140.5, 149.0, 149.3, 140.2 µm. Periods 5.01–5.12 s, contractions 41.2–48.3%. Median signed speed 18.43 µm/s, accepted time 85.5%, bent fraction 31.3%. Rejected intervals 7 → 7 total. Seed 0 improves from 5 to 4 rejected intervals but seed 1 worsens from 1 to 2. Reject as sufficient (4/6). Native rigid surface points are a different sensor model, not validated receptor locations; no default change. Local crawl_v68/lag368.json SHA-256 79a85da3e23fae313740de2c910a57dd723e2bf8d98f8ebb7de426a314aeec91.

### Step 69 — thoracic premotor fan-out

Hypothesis: repeated premotor inputs per multi-fiber motor neuron materially amplify thoracic contraction. Reject as a major isolated mechanism if removing duplicate contacts changes the peak absolute activation by less than 0.01 and the integrated activation by less than 1% under one A1 pulse over 5 s. Preserve all muscle targets. Compare the step 63 configuration in isolation before any closed-loop trial.

### Step 70 — motor overlap diagnostic, registered before replay

Replay unchanged step 63 lag368 training seeds 0–5. Require exact equality of every saved trajectory and spike array. Hypothesis: in valid cycles containing casts, the weaker side's mean activation in the first second after each A1–A3 A27h event is suppressed by at least 10% versus straight cycles (median across cycles, average across segments) in at least five seeds. Otherwise reject this as a general explanation. Also report side-averaged motor spike count and relaxation over those windows. No new test seeds.

Step 69 results. One pulse produced 116 vs 100 motor spikes. Maximum simultaneous activation difference 0.01116 exceeded the 0.01 cutoff, so the joint rejection criterion was not met. Peak-height difference was only 0.000077, integrated absolute difference 0.0817% of baseline. Brain-free 35 s comparison at lag368 gave 160.5 → 160.7 µm, 5.11 → 5.12 s, slip unchanged at 21.4 µm. Small isolated effect, no inference about cast interactions. Retain original wiring for step 70 replay. Local crawl_v69/{pulse.py,body.py,unique.json}.

Step 70 results. All arrays in all six archived step 63 trajectory files reproduced exactly, including cast and A27h timestamps. Straight/cast valid counts 9/4, 4/16, 11/8, 17/3, 18/2, 14/4. Weaker-side reductions (%) 0, 13.733, 0.330, 0, 1.120, 6.382. Only 1/6 met 10%, reject general suppression. Median motor spikes per side averaged across segments (straight → cast) 115→66.58, 115.83→119.25, 114.33→115.83, 56.67→85, 55→71.33, 85→105.75. Mean relaxation rate medians (s^-1) 0→0, 0.00003→0.78519, 0→0.21697, 0→0, 0→0.03724, 0→0.35349.

Exploratory: 57/73 valid intervals without a new cast spike still received positive additional motor current somewhere in A1–A3. Pooled approximate mean stride at 10 ms resolution 142.4 vs 161.2 µm without current. This mixes seeds and multiple input sources and cannot establish causation. Next separate residual drive from ongoing cast input using the LIF circuit and existing timestamps, keeping all valid cycles in the gate. Local crawl_v70/{trace,read,carry}.py.

### Step 71 — residual current attribution

Hypothesis: the LIF hold trace accounts for over 90% of A1–A3 additional charge during valid no-new-cast cycles in each seed, and within-seed median stride is lower with residual current in at least five seeds. Reject each claim independently if its threshold fails. Use nonnegative current bounds and the known hold decay first. Count seeds without both conditions as insufficient evidence.

Step 71 results. Six recruited sources per channel, each receiving at most one 0.4 nA hold impulse per ms with 5 ms decay, bound the sum at 13.24 nA. A single steering level per channel supplies 60/45/42 nA at A1/A2/A3. Subtracting these pulses leaves all samples within bounds (1e-4 nA tolerance). Hold fraction of no-new-cast charge 99.85% in seed 0 and 100% elsewhere. Median estimated strides without → with hold 151.09→147.14, 163.32→146.73, 163.69→141.77, 156.60→136.79 µm in seeds 2–5. Seeds 0 and 1 lacked unexposed cycles. Only 4/6 informative, second claim not established. Local crawl_v71/attribute.py.

### Step 72 — identity invariance

The same 25 motor target sets exist on each side in every segment, yet ordering by source identifier recruits different muscles on T2/T3/A1 left vs right (1,13,20,26,3,8 vs 14,2,26,3,5,8). A2–A6 all use the same six motor classes on both sides. Hypothesis: this arbitrary difference reduces stride during bending. Copy only the existing A2 class selection by exact target tuple across all segments. No changes to fraction, currents, timing or synapses. With no hold input the change is inert. Reject as sufficient unless at least 5/6 training strides reach 140–179 µm with all periods 3.75–6.12 s and contractions 41–54%. Record signed speed and coverage.

Step 72 results. Training strides 131.9, 106.1, 137.1, 147.7, 148.8, 135.0 µm. All six decreased. Periods 5.01–5.11 s, contraction 41.4–48.2%, median signed speed 16.16 µm/s, valid time 86.27%. Reject (2/6). The matched classes innervate eight fibers instead of six in each affected hemisegment, so this comparison cannot attribute the loss to symmetry alone. No adoption or additional hold tuning. Local crawl_v72/lag368.json SHA-256 4e4fac80bd1d6e7087d5fa86cee2abcb2de1d5a09044c0da6e991454017987b2.

### Step 73 — actuator work

Hypothesis: in cast-containing valid cycles the median fraction of absolute active tendon work absorbed during lengthening increases by at least 5 percentage points over no-new-cast cycles in T2–A3 in at least five seeds. Reject otherwise. Integrate force × tendon velocity at every physics substep, excluding ground actuators. Require exact replay of step 63 arrays. Work in pJ (nN × mm), with active shortening positive. Also report absolute work and net work.

Step 73. All six replays matched saved arrays exactly. Across 414 actuators, anterior absorbed fraction changed by −2.016, −4.836, −3.197, −3.984, −2.519, −2.038 percentage points. Reject (0/6). Median net anterior work rose from 0.28–7.55 nJ to 14.07–23.44 nJ across seeds. These are internal work estimates, not useful propulsive work. In seed 0, 13.18% of absolute work cancels within the same fiber and millisecond. Local crawl_v73/{work,read}.py.

### Step 74 — numerical convergence

Hypothesis: a timestep-sensitive velocity reversal exaggerates absolute tendon work. Compare unchanged brain-free step 62 lag368 at 100 and 50 µs over 35 s. Require a reduction of ≥5 percentage points in within-ms cancellation to support the hypothesis. Flag stride changes >5% and compare period, amplitude and slip. Keep the 1 ms neural step.

Step 74. At 100 → 50 µs within-ms cancellation fell 6.99 → 3.23% (3.76 points, below the 5-point threshold). Absolute work 2204.87 → 2100.55 nJ, net 95.40 → 95.61 nJ. Stride 160.5 → 160.8 µm, period 5.11 s both, contractions 45.8–48.4% both, slip 21.4 → 19.7 µm. Reject the specified effect size. This checks straight brain-free motion only and does not establish convergence during turns. Local crawl_v74/{refine.py,100.json,50.json}. No timestep change.

### Step 75 — joint work decomposition

Hypothesis: yaw accounts for more than half the increase in anterior signed muscle work in cast cycles in ≥5/6 seeds. Compare differences of within-seed means for additivity, with positive total increase required. Reject otherwise. Project muscle forces through the sparse MuJoCo tendon moment matrix onto pre-integration slide, yaw and pitch velocities. Require matched step 63 trajectories and step 73 anterior signed work to within 0.01 pJ per ms. No ground actuators.

Step 75. All trajectory arrays identical, maximum per-ms discrepancy below 0.000004 pJ. Cast minus noncast cycle means (nJ) by seed 0–5: slide −2.07, +9.40, +4.15, +3.11, +2.69, −9.82. Yaw +14.00, +18.76, +15.40, +12.10, +9.44, +5.42. Pitch −0.075, −0.102, −0.014, −0.052, −0.001, −0.020. 5/6 meet the registered criterion. Seed 5 mean net change −4.42 nJ despite higher median. Yaw is the dominant extra work term, without evidence that reducing it would recover propulsion. Local crawl_v75/{joint,read}.py.

### Step 76 — short fiber excursion

Replan after three diagnostic stages and advisor review. Test whether ≥50% of excess positive anterior yaw work occurs below each fiber's minimum length over a 35 s brain-free straight crawl in ≥5/6 seeds. Use mean positive work per valid cycle with vs without casts, require positive denominator, and sum positive work per fiber per physics step. Reject otherwise. This is a mechanical reference, not a physiological threshold. No gain changes. Check signed yaw against step 75.

Step 76. Brain-free stride 160.5 µm, minimum tendon lengths 16.08–62.47 µm across 414 fibers. Exact step 63 trace replay, maximum signed yaw discrepancy <3e−14 pJ per ms. Excess positive anterior yaw work 14.01, 41.39, 40.13, 25.41, 17.83, 14.38 nJ per cycle. Fraction below straight minima 19.54%, 8.96%, 9.33%, 14.40%, 3.48%, 11.94%. Reject (0/6). No force-length change. Local crawl_v76/{minimum,short,read}.py. Step 75 exploratory within-seed Pearson correlations between signed yaw work and approximate 10 ms stride are −0.69, −0.07, −0.67, −0.67, −0.38, −0.75. Seed 1 in particular is not explained by yaw alone.

### Step 77 — recovery before local forward firing

Hypothesis: mean A1–A5 length divided by initial length over the last 100 ms before each local A27h spike predicts stride (within-seed Pearson r ≥0.5 in ≥5/6 training seeds, including seed 1). Reject otherwise. A6 has no unique onset under the interval definition. Compare cast/noncast separately when ≥4 observations. Interpolate centroid endpoints from the archived 10 ms trace. Diagnostic only.

Step 77. Correlations −0.610, −0.307, +0.327, +0.410, +0.530, +0.458. Reject (1/6). Cast-only subset (seeds 0,1,2,5) −0.814, −0.427, −0.121, +0.562. No-new-cast correlations −0.297, +0.591, −0.085, +0.805, +0.454, +0.739. Local crawl_v77/recovery.py.

### Step 78 — Maxwell branch crossing audit

The current Maxwell increment uses the end-of-step branch stiffness times the entire previous displacement. For a crossing this overestimates the force increment in both directions. Hypothesis: on a straight step 62 replay the difference accumulates to ≥1% of the segment force limit in at least one segment by 35 s. Compare with a shadow arm using the difference of the continuous piecewise-linear elastic force, identical relaxation and trajectory. Reject below threshold. Check the same estimate with 50 µs physics.

Step 78. Maximum final force discrepancy 0.855% at 100 µs, 0.404% at 50 µs. Reject ≥1% at 35 s. The error is positive in all segments with 101–471 crossings at 100 µs and accumulates. Local crawl_v78/cross.py.

### Step 79 — full duration piecewise integration

Hypothesis: eliminating the one-sided crossing bias over 120 s reduces late shortening and restores pilot stride. Change only the Maxwell increment on crossing steps, preserving the previous decay, constitutive law, and all neural parameters. Require ≥5/6 stride 140–179 µm, every period 3.75–6.12 s and contraction 41–54%, compare last-third stride and signed speed. Reject as sufficient otherwise. Step 78 provides the isolated comparison.

Step 79. Strict crossings only (previous × current < 0, exact zero endpoints retain the legacy formula). Strides 134.8, 84.4, 140.5, 149.9, 149.7, 145.7 µm, 4/6. Last-third strides decreased in seeds 0–3 and increased in 4–5. Periods 5.10–5.28 s, contraction 39.3–48.2%, signed speed median 16.61 vs 18.72 µm/s. Reject, no default change. This shows sensitivity to an integration detail, not physiological validity of the baseline. Local crawl_v79/pilot79.py and lag368.json.

### Step 80 — crossing error and closed-loop divergence

Hypothesis: a centroid difference >1 µm precedes the first differing A27h spike in ≥5/6 seed pairs with unchanged cast timestamps. Reject otherwise. Compare archived 10 ms poses and 1 ms spikes, then distinguish mechanical divergence from feedback by applying the original motor activations to a shadow body with the step 79 crossing integral. No model selection.

All casts agree and first A27h differences precede 1 µm divergence in all seeds (0/6). Test whether feedback amplifies the difference: with identical step 63 motor commands, require the median across seeds of the ratio of time-RMS centroid separation (shadow vs baseline)/(step 79 vs baseline) below 0.5. Verify every archived step 63 array exactly. Also compare stride on original wave intervals.

Step 80. All archived step 63 arrays exactly matched by diagonal bridge replay. With unchanged commands, shadow strides 140.63, 113.10, 146.50, 148.84, 149.67, 142.45 µm. RMS distance ratios 0.0199, 0.0282, 0.0213, 0.0196, 0.3683, 0.8968 (median 0.0247). Supports feedback amplification, not attribution to a specific receptor. Shadow results are not closed-loop gate results. Local crawl_v80/{first,shadow}.py.

### Step 81 — graded mechanotransduction

The effective shortening channel saturates at 2e−8 strain or 0.001/s shortening even without compression, upstream of the tension and adaptation gates. Hypothesis: the same graded response curve as the model's stretch channel, applied to shortening magnitudes, preserves a brain-free forward wave while reducing sensitivity to tiny length changes. This is a model symmetry control, not a measured receptor fit. Reject if straight stride, period or contraction miss pilot bands. If viable require ≥5/6 closed-loop strides and all period and contraction gates before further evaluation.

Step 81. Brain-free 151.5 µm, 5.39 s, 45.7–48.3%, slip 18.9 µm. Closed loop 90.4, 124.2, 108.4, 123.0, 123.5, 110.2 µm. Periods 5.12–5.70 s, median signed speed 12.59 µm/s, coverage 85.49%. Reject (0/6). Does not isolate strain vs rate or prove that the original saturation threshold is physiological. Local crawl_v81/{graded,pilot81}.py and lag368.json.

### Step 82 — neural versus mechanical dispersion

Hypothesis: short strides (<140 µm) have at least 50 ms more median absolute link timing error than other strides in ≥5/6 seeds. Test independently for A27h spikes and first half-amplitude shortening after local spike, A5→A1, against step 62 rounded straight link delays 600/590/590/590 ms. For mechanical onset use the midpoint of local max and min from spike to 2 s later, using 10 ms samples. Average absolute link error per cycle. Use original valid intervals and interpolated centroid endpoints. This is a timing diagnostic only.

Step 82 results. Short minus other median errors in ms, neural +9.875, +1.625, +9.875, −6.625, +8.5, +6.125. Mechanical +3.75, −20, +22.5, +2.5, +15, +10. Reject both (0/6). Intervals with a link below the 570 ms shortening-sensor delay numbered 0,8,5,0,0,1. This is possible when the sensor fires before the local premotor neuron. It cannot explain seed 0. Local crawl_v82/timing.py.

### Step 83 — dynamic width evidence

Hypothesis: projected width at annotated contraction trough exceeds width at shortening onset by ≥5% in ≥5 of A1–A6 (median within animal, then median of 12 calibration animals), with ≥9 animals showing the same sign per qualifying segment. Reject a uniform radial expansion assumption otherwise. Check matched cycles and verify source checksum. Projected width alone cannot establish height or volume.

Step 83 results. Width decreased at trough in all 12 calibration animal medians for all eight segments. T3–A7 changes −13.59, −15.78, −16.40, −16.78, −16.41, −14.97, −12.72, −18.86% (990 matched cycles per segment). Trough lengths exactly indexed to source within np.allclose tolerance after MATLAB index conversion. Five-frame median check preserved every sign. This contradicts the projected-width interpretation of the step 18 widening assumption. No height inference. Local crawl_v83/{width,verify}.py.

### Step 84 — measured width and bending energy

Test the omitted coupling of axial strain and yaw under the existing radius-squared bending formula. Fit a through-origin fractional width vs fractional length slope relative to near-rest medians per calibration animal and segment, then median across animals. Use continuous elastic energy 0.5 K (1 + slope q/L)^2 yaw² including its reciprocal slide force. No change to baseline stiffness, damping, traction, neural or pitch parameters. This approximates a passive shape dependence, not a measurement of elasticity. Reject if brain-free stride, contraction or period fail, or if fewer than 5/6 paired closed-loop strides pass or any pilot period or contraction fails. Check that bending is not lost.

Step 84. Fitted fractional slopes T3–A7 0.363, 0.395, 0.347, 0.285, 0.237, 0.284, 0.361, 0.455 using baseLength and widths at ±5% of base length. Reciprocal force gradient checked by centered differences. Brain-free 160.5 µm, 5.11 s, 45.8–48.4%. Training strides 134.7, 107.5, 138.4, 149.3, 148.2, 140.9 µm. Periods 5.06–5.15 s, contraction 39.5–48.2%, median signed speed 17.30 µm/s. Median time bent >30° 32.19 → 30.23%. Reject (3/6 and contraction below pilot margin). This tests passive yaw energy only, not observed width as commanded motion. Local crawl_v84/{fit,shape,pilot84,posture}.py.

### Step 85 — boundary onset relative to shortening

Hypothesis: the posterior margin starts moving at least 0.20 s later relative to shortening in step 63 than in calibration in ≥4/6 abdominal segments. Reject otherwise. Use complete forward measured cycles and no-new-cast model cycles. For each local length minimum take a fixed −1.5 to +1.5 s window, measure 20% shortening from preceding maximum to minimum, and 20% cumulative positive displacement onset separately for both margins. Check 10% and 30% sensitivity. Use 50 ms sampling in both and medians per animal or seed. Verify anterior vs posterior indexing by differenced length identity.

Step 85 results. Median absolute differenced identity residual 0.002 µm vs 0.893 µm with the alternative offset. Posterior onset lags A1–A6 0.20,0.30,0.30,0.35,0.30,0.20 s in calibration vs 0.35,0.35,0.40,0.40,0.475,0.35 s in step 63. Reject (0/6). At 10% none exceed 0.20 s and at 30% only A5 does. This is a windowed travel proxy, not the published onset annotation. Local crawl_v85/onset.py.

### Step 86 — bilateral sign audit

Replan toward uncertainty in the upstream brain. Before sharing unknown sign draws across named pairs, require ≥95% agreement among ≥30 pairs with both fast signs known. Require unique reciprocal name swaps plus opposite annotated hemispheres. Exclude fitted, known, conflicting and modulatory neurons from any resampling. No fit or sign selection by behavior. If supported, compare the same six uniform-field train runs at 120 s with a single random draw per eligible pair (first in compiled order). Reject as a material brain change if fewer than three seeds change any descending spike count by ≥10%.

Known-sign check 198/198 agree (156 positive, 42 negative), 739 eligible unknown pairs. These annotations may share source assumptions. Pairing is a modeling prior only. Uniform-field brain comparison ≥10% changes on at least one projection for all seeds, including MDN changes ≥10% in 5/6. Proceed to closed-loop step 63 using the same pairing, requiring ≥5/6 strides, all periods and all pilot contractions, reporting coverage and signed speed. No downstream tuning.

Step 86 closed loop. Strides 113.3,146.3,137.4,128.4,154.7,153.8 µm. Periods 5.01–5.11 s, contraction 40.8–48.3%, median signed speed 17.65 µm/s, coverage 83.39%. Cast bouts/min 8.5,2.5,7.5,6.5,0.5,1.0. Reject (3/6 plus contraction below pilot margin). Seed 1 recovers but seeds 2 and 3 fall below band. No selection by individual seed. Local crawl_v86/{pairs,brain,pilot86}.py and lag368.json.

### Step 87 — descending rate versus temporal pattern

Hypothesis: changes in marginal PDM-DN activity account for most of the step 63 vs 86 change in cast bouts. Require exact replay of all original cast timestamps in the isolated steering circuit. Permute the 119999 post-initial PDM count bins five times with paired permutations across conditions, preserving total and coincident spikes, steering input and background noise. Reject if summed absolute error between paired mean permuted and original bout-count differences exceeds half the summed absolute original difference. Uniform field, seeds 0–5. Offline only.

Step 87. Exact original timestamps in all 12 runs. Original paired differences in bouts per 120 s +8,−8,+5,+8,−2,−5 vs permuted mean +12.4,−15,+4.2,+5.6,−1,−3.6. Relative summed error 47.22%, just inside the 50% criterion. This supports a substantial contribution of marginal counts but five permutations are not precise and do not identify a causal single-cell mechanism. Local crawl_v87/replay.py.

### Step 88 — inspect evidence coverage of the PDM-DN inputs

Hypothesis: unknown signed inputs to PDM-DN can be resolved for at least 10% of total direct contacts by borrowing a published fast sign from a unique, reciprocal contralateral named homolog. Exclude fitted signs and indirect evidence as donors. Reject below 10% and avoid changing the model. Also audit the fitted vector against its serialized sign identities.

Step 88. 0/396 contacts eligible for transfer, 240 sampled, 150 fitted, 5 anatomy-derived and 1 published. Just one eligible recipient in the whole network. Fitted sign mismatch 0. Reject. Local crawl_v88/audit.py.

### Step 89 — direct PDM afferents versus wider network

Hypothesis: repeating step 86 pairing only for changed presynaptic neurons with direct contacts onto either PDM-DN recovers ≥50% of the paired PDM count shift (relative summed absolute error ≤0.5 across seeds). Preserve each neuron's sign on every outgoing edge. Also run the complementary set and unmodified control. Require exact baseline and full-pairing bridge reproduction. Diagnostic, no model selection.

Step 89. Baseline and fully paired 120 s bridge arrays match exactly across all seeds. Of 302–321 changed signs per seed, 6–10 neurons directly contact PDM-DN. Direct-only error 57.47%, complement-only error 62.39%. Reject direct-only sufficiency. Exploratory additive prediction residuals −144,−29,−31,+46,−18,+19 spikes (15.87% relative summed absolute error). The groups are defined by direct connectivity, so all their recurrent effects are retained. This does not assign additive causal percentages to individual synapses. Local crawl_v89/split.py and counts.npy.

### Step 90 — local-axis losses across sign priors

Replan around a common physical bottleneck. Hypothesis: within each seed, extra backward travel along the instantaneous local body tangents accounts for >50% of the mean centroid stride difference between ≥140 and <140 µm valid cycles in ≥5/6 seeds in both arms (steps 63,86). Missing comparisons count as unsupported. Decompose exactly into positive axial distance minus negative axial distance minus the signed residual between axial net and centroid displacement. Residual includes turning and lateral translation, not pure rotation. Use all 13 nodes, interpolated 10 ms boundaries, centered local axes. No gate changes.

Step 90. Extra reverse travel fractions 12,27,14,18,23,3% (63) and −1,−20,9,45,2,17% (86). Reject both. Positive local travel at node 0 averaged 33.7 and 25.3 µm less in short cycles (equal seed weights). This motivates a capacity check, not attribution. Local crawl_v90/local.py.

### Step 91 — anterior motor reach

Hypothesis: extending the existing derived thoracic pool to the currently passive T1 increases gross head advance and restores stride. T1 homology is uncertain and used solely as a feasibility test. Preserve the original T2/T3/A1/A2 hold window, turn-hold fraction, timing, ground and all existing synapses. Require 140–179 µm stride, 41–54% A1–A6 and 3.75–6.12 s period in the brain-free model. If viable require ≥5/6 paired pilot strides, every contraction and period within margins, higher median gross local head advance and preserved bends. Reject otherwise.

Step 91. Brain-free stride 170.0, slip 16.3 µm, period 5.12 s, contractions 45.8–48.4%. Closed loop strides 145.9,88.9,145.9,157.9,157.6,149.4 µm. Head positive travel median 154.11 → 161.43 µm, bent time 32.2 → 33.5%, signed speed 18.72 → 19.56 µm/s. Strides 5/6 but seed 1 A2 contraction 39.4%, accepted time 58.1%. Reject under 41% pilot margin. Local crawl_v91/{anterior,pilot91,head}.py.

### Step 92 — isolate T1 wave recruitment

Hypothesis: duplicating the A1 steering pathway on T1 interferes with the terminal forward wave. Omit the derived T1 steering projection (both excitation and crossed relaxation), preserving the T1 wave relay and every other segment. This is an anatomical sensitivity test, not measured wiring. No steering in brain-free straight run so step 91 straight control applies. Require step 91 pilot gates against step 63, and report seed 1 coverage and bends. Stop T1 changes after this comparison.

Step 92. Strides 145.0,92.1,148.6,164.3,157.2,149.3 µm. Periods 5.01–5.11 s. Minimum A2 in seed 1 rises to 40.7%, still below 41% pilot margin. Seed 1 coverage 67.7%, two repeated and one misordered intervals. Median signed speed 19.41 µm/s, positive head travel 159.29 µm, bent time 32.1%. Reject. No additional T1 adjustments. Local crawl_v92/{wave_t1,pilot92,head}.py.

### Step 93 — A2 crossed relaxation lesion

Advisor diagnostic after two T1 tests. Step 70 found seed 1 uniquely high suppression. Remove only both A2 crossed relaxation channels in step 92. Keep brain and cast input unchanged, allow feedback. No cast in straight reference so no effect there. Require all pilot gates, improved seed 1 stride and coverage, no decrease in median fraction bent >30° vs step 92. This lesion tests causation, not an anatomical recommendation.

Step 93. All cast timestamps identical to step 92. Strides 145.3,97.3,146.9,164.6,155.8,143.9 µm. Seed 1 coverage 67.7→77.3%, A2 40.7→42.4%, A1 41.0%. Pilot stride, period and contraction screens met, but median bent fraction 32.1→31.9% violates the prespecified no-decrease condition. No claim of meaningful bend loss from this small change. No adoption or test registration. Median signed speed 18.64 µm/s. Local crawl_v93/{lesion,pilot93,head}.py.

### Step 94 — extra anterior spikes

Hypothesis: extra A2 spikes in repeated step 92 intervals arise from A3 shortening before local A3 premotor recruitment and within 1 s of a cast. Verify the actual sensor spike and local tension at the source before inferring causality. Require both conditions in every repeated seed 1 interval. Compare all six seeds and step 93. No new test seeds.

Step 94. Exact prefix replay across affected seeds 0/1/5 for 32/81/43 seconds. Seed 1 extra A2 spikes at 35.858 and 77.682 s followed A3 sensor spikes by 572 ms. At those sensor spikes local A3 premotor age was 4.831 and 6.152 s, time since cast 1.412 and 0.100 s, weaker-side tension proxy 0.392 and 0.064, both side signals saturated. No new A3 premotor recruitment before either event in the extra wave. Reject proximity (1/2). Step 93 eliminates both repeats in seed 1 but not in seeds 0/5. Local crawl_v94/{events,source,read}.py.

### Step 95 — GDL input topology

Fushiki et al. 2016, https://elifesciences.org/articles/13253 Fig. 4D–E, describes GDL excitation from the next posterior premotor segment and local inhibition. In the reduced model A27h instead excites its local GDL. Hypothesis: moving that input one segment anterior restores orderly progression while preserving step 92 pilot margins. Keep existing delay and all outputs, including the model-specific motor relaxation proxy. At A6 no posterior A27h exists, so retain its original boundary closure. Reject if brain-free stride, period or contraction fails. If viable require fewer repeated intervals, ≥5/6 strides, every period and contraction in pilot bands and preserved bending. No gain change.

Step 95. Brain-free 174.2 µm, 5.12 s, 45.8–49.0%. Paired strides 147.8,122.2,136.0,157.2,156.5,151.9 µm, minimum contraction 40.8%, repeated intervals 4→8, median signed speed 18.15 µm/s, coverage 73.1%, bent fraction 31.4%. Reject. Local crawl_v95/gdl.py.

### Step 96 — direct GDL motor projection

Fushiki et al. 2016 discussion (doi:10.7554/eLife.13253) reports no direct GDL motor synapses. From step 95 remove only direct inhibitory GDL → motor edges. Retain the reduced relaxation proxy as an indirect model assumption. Require step 95 gates against step 92. Stop GDL changes after this comparison.

Step 96. Brain-free metrics unchanged from step 95. Strides 146.5,97.8,114.6,164.8,156.4,151.9 µm, minimum contraction 42.1%, repeated intervals 7, median speed 19.09 µm/s, coverage 76.0%, bent fraction 26.9%. Reject as sufficient (4/6). Neither failure validates the older wiring. Treat its GDL label as a reduced timing proxy pending a reconstruction that separates inhibitory pathways. Local crawl_v96/indirect.py.

### Step 97 — tension feedback

Replay step 92 bridge streams, compare A3 weaker-side activation with actual tendon force normalized by actuator capacity on the same fibers. Hypothesis: filtered force reduces the gated bilateral signal during the preceding 100 ms through the sensor spike at both 35.286 and 77.110 s in seed 1. Reject if either window shows no reduction. Compare ordinary A3 events too. Verify exact replay, no tuning.

Step 97. Exact step 92 prefix replay in seeds 0,1,5. In the 101 samples through 35.286 s, minimum weaker-side activation 0.3921 and normalized force 0.4079, identical saturated gates. Through 77.110 s, physical force increased gated drive for five samples and never reduced it. At the event, activation 0.0645 and normalized force 0.0185 both saturate. Reject, no feedback swap. Some ordinary A3 events do differ. Local crawl_v97/force.py.

Measurement correction. The crawl CLI used 179.5 µm rather than the LOOP_PROMPT 179 µm upper bound, and compared rounded medians. New runs preserve full precision for stride, period and contraction before counting passes. Historical JSON retains rounded values and is not retroactively upgraded to proof of a boundary pass. Regression tests cover endpoints and misses previously rounded into all three bands.

### Step 98 — shared causal replay of step 92

Hypothesis: the opt-in delayed A6 output can carry the original source, spike time and causal trace while preserving all archived step 92 arrays exactly across six training seeds. Reject on any differing array, absent source for active delayed output, or cross-instance history. No behavioral adoption. Re-evaluate with full precision, no fresh seeds.

Step 98. All six 120 s runs matched every saved step 92 trajectory, cast and A27h spike array exactly. Full-precision seed 1 stride 92.130501 µm and A2 40.710747%, so the previous pilot rejection stands. The shared body path now keeps delayed A6 motor identity, spike time and feedback history separate from the current A7 copy. A7 is derived from A6, with no independently measured motor pool. The lead is kinematic and applies in both directions, so reverse locomotion remains unverified. No default changes. The command below reproduces the research condition. Its shared body options were checked against the replay parameters.

```bash
PYTHONHASHSEED=0 .venv/bin/python tools/run_brain_crawl.py \
  --fit data/local/l1em_public_connectome/runs/control/joint_v7_orn/fit_intact.json \
  --forward-current-a 1.5e-10 --mdn-current-a 1.5e-10 --pdm-input-gain 12 \
  --body-engine mujoco --cast-body --posterior-calibration --t1-wave-only \
  --thoracic-homolog T1 T2 T3 --thoracic-forward-wave \
  --turn-hold-current-a 2e-10 --turn-hold-model lif --turn-hold-shift 1 --turn-hold-fraction 0.25 \
  --steering-crossed-inhibition-a 4e-10 --sez-current-a 9e-10 --sez-inhibition-a 4e-9 \
  --pdm-tonic-tau-s 2 --pdm-tonic-fraction 2 --cast-tonic-fraction 0 \
  --axial-param shortening_sensor_bilateral_min=1 --axial-param forward_intersegmental_delay_s=0.57 --axial-param pair1_gate_tau_s=2 \
  --mujoco-param adhesion_n_per_node=1e-5 --mujoco-param ground_stick_force_n=7e-6 \
  --mujoco-param drag_backward_n_s_per_m=1.0 --mujoco-param drag_forward_n_s_per_m=1.0 \
  --mujoco-param drag_lateral_n_s_per_m=1.0 --mujoco-param swing_traction_fraction=0.1 \
  --transducer-hz 48000 --transducer-beta 1 --transducer-tau-s 1 --transducer-inhibition 0.05 \
  --gate-current-a 8e-12 --cast-steering-input-a 0 --cast-background-hz 200 \
  --cast-background-current-a 5e-11 --cast-background-balanced \
  --seeds 0 1 2 3 4 5 --workers 6 --duration-s 120 --save-traces \
  --out data/local/l1em_public_connectome/runs/control/mujoco_v1/replay_step92.json
```

### Step 99 — 세 경로 독립 대조

Step 98 전체 테스트 종료 코드 0. 균일장 학습 시드 0–5의 기준 배열을 고정한다. 각 진단은 대조와 개입을 별도 프로세스로 실행한다. 아래 가설별 사전 조건을 만족한 후보만 한 번에 하나씩 6워커로 120초씩 폐루프에서 비교한다. 보폭 140–179 µm 5/6 이상, 모든 시드 주기 3.75–6.12초와 A1–A6 수축 41–54%를 반올림 전에 평가한다. 진단 결과로 본시험 통과를 추정하지 않는다.

- [Tastekin 등 Fig. 5](https://elifesciences.org/articles/38740)의 A6·A7 입력을 고려해 A5 대리 억제만 제거한다. A5 투사 부재를 가정한 민감도 분석이다. 시드 1 뇌 출력 재생 42초에서 첫 A5 공백 복구, 35.858초 구간 유효화, 반복·기각 감소와 유효 시간·부호 속도 증가를 모두 요구한다.
- [Greaney 등](https://pmc.ncbi.nlm.nih.gov/articles/PMC13107222/) 보정군의 폭²에 비례해 A1–A6 근력 합계를 재배분한다. 폭²은 근단면적의 대리량이다. 뇌 없는 35초 중 마지막 25초에 유효 3주기 이상, A2 수축 증가, 후퇴 비증가와 파일럿 운동 범위를 요구한다.
- [Vaadia 등](https://pmc.ncbi.nlm.nih.gov/articles/PMC6624193/)과 [He 등](https://pubmed.ncbi.nlm.nih.gov/30853433/)의 변형 감각 관찰을 참고해 A2–A5 수축 감각의 근활성도 곱셈항만 제거한다. 같은 35초 조건에 유효 3주기 이상, 누락·중복·순서 오류 없음과 파일럿 운동 범위를 요구한다.

저장 자료에서 분석 가능한 77/109주기의 주전진 직후 0.5초 후퇴량은 총후퇴의 3.0–9.8%였다. 시드 1 주전진 73.0 µm, 보정군 143.2 µm로 관측했으나 이동 구간 분할과 기준 시계가 달라 직접적인 힘의 추정은 어렵다. A3 추가 발화 두 건에서 A4와 A2 수축 차이는 −0.194와 +0.008로 부호가 달랐다. 시드 0에는 유효한 정상 대조가 없었다.

| 2워커 대조 | 관찰 | 판정 |
|---|---|---|
| A5 억제 제거 | 시드 1 대조 접두부 배열 일치. 34.611초 A5 복구, 반복 1→0, 기각 2→1, 유효 시간 36.53→61.14%, 부호 속도 10.786→10.934 µm/s | 승격. 보폭 89.69→55.08 µm로 오히려 하락해서 주기 선택 효과 주의 |
| 근력 재배분 | 각 4주기, A2 46.39→48.62%, 보폭 169.99→171.17 µm, 후퇴 16.31→16.50 µm | 후퇴 증가로 기각 |
| 변형만으로 감각 구동 | 전진 순서 오류 0→4, 유효 4→0 | 기각 |

로컬 crawl_v99_{neural,body,sensory}에 계획과 스크립트, 결과 보관. 폐루프는 PYTHONHASHSEED=0 PYTHONPATH=tools:src .venv/bin/python data/local/l1em_public_connectome/runs/control/mujoco_v1/crawl_v99/run.py neural a6 로 실행한다.

6워커 120초 종료 코드 0. A5 억제 제거 시 보폭 134.53, 112.21, 137.97, 161.02, 157.77, 140.96 µm로 3/6. 주기 5.008–5.117초, 수축 41.410–48.307%. 시드별 중앙값을 다시 요약하면 유효 시간 84.62→88.26%, 부호 속도 19.41→20.26 µm/s지만 보폭 148.97→139.47 µm. 기각한다. 다음 단계는 유효 주기 선택과 실제 이동의 기여를 분리하고 새 기전을 독립 검토한다.

### Step 100 — 운동과 주기 판정 분리, 새 독립 대조

Step 99와 기준의 A5 구간을 두 궤적에 각각 적용했다. 시드 0·2에서 구간 선택 변화가 −6.33/−5.34 µm, 궤적 변화가 −4.12/−5.31 µm였다. 위상 효과가 섞여 있어 인과 분해는 아니다. 별도로 1초 이상 떨어진 캐스트 묶음의 시작을 A2 발화 전후로 나누면 기준에서 두 그룹이 각각 2주기 이상인 시드가 2개뿐이다. 4시드 이상 같은 방향의 15 µm 차이라는 가설을 지지할 자료가 부족하다.

신경은 Step 99 시드 5의 A5 공백에서 A1 회복 신호 의존성, 신체는 [Carayon 등 Fig. 4A](https://elifesciences.org/articles/57547)의 배아 DA3 경계 부착을 이용한 후퇴 감소, 감각은 근활성도를 유지한 정적 수축 신호의 충분성을 독립 평가한다. 사전 계획은 로컬 crawl_v100_{neural,body,sensory} 참조. 감각 대조와 정적 단독은 각각 4주기 통과, 보폭 169.99→169.15 µm, 주기 5.118→5.1395초. 양쪽 모두 직진 시 발화 29건의 정적 신호가 포화됐다. 속도만으로 발화한 증거는 없다. 굽힘 및 발화 전 입력 누적의 영향을 분리하기 위해 Step 98 대비 속도 항만 제거한 6시드 120초 폐루프를 기존 기준으로 비교한다.
