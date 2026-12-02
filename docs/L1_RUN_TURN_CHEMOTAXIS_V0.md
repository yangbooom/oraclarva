# L1 run-and-turn chemotaxis (v0)

Follows `L1_HEAD_CAST_BODY_V0.md`. Its "Next" section asked for:

- an odor-OFF and learned-value input to the cast gate;
- a stop during casts.

This step also adds a trajectory analysis in the terms larval tracking papers use (runs, turns, head sweeps, bearing), with stage-checked reference values. That analysis is the start of roadmap item 2: comparing movement with published data.

## Reference values (stage checked)

Collected from full texts (Europe PMC XML or journal HTML). Rows marked (F) were extracted with a fetch tool rather than read in raw text. "Figure-only" means the paper plots the value but never states it.

| Quantity | Value | Stage | Source |
|---|---|---|---|
| Turns toward the local odor gradient | 79.4% of 114 turns (29 larvae); about 50% without odor | **L1** (30 h AEL) | Almeida-Carvalho et al. 2017 J Exp Biol 220:2452 (F) |
| Fraction of frames with the body bent ≥ 30° | about 30% (free locomotion); about 25% in a heat gradient | **L1** | Almeida-Carvalho 2017, Fig. 7F, 8F (F) |
| Head sweeps per turn | exponential, mean about 1.5 | **L1** (thermotaxis) | Luo et al. 2010 J Neurosci 30:4261 |
| Heading change within a run | RMS about 20° | **L1** (thermotaxis) | Luo 2010 |
| First head sweep direction | unbiased (50%); sweeps toward the favourable side are accepted more often | **L1** (thermotaxis) | Luo 2010, Fig. 4 |
| Body length | 1.29 mm (median, > 300 larvae) | **L1** | Almeida-Carvalho 2017 (F) |
| Turn rate | 3.2 ± 0.1 /min (warming), 3.8 ± 0.1 /min (cooling) | L2 | Lahiri et al. 2011 PLoS ONE 6:e23180, Table 1 |
| First head-sweep size | 53 ± 1°, 57 ± 1° | L2 | Lahiri 2011, Table 1 |
| Turns starting at down-gradient bearings (\|bearing\| > 90°) | 81.6 ± 1.1% of 1,243 turns | L3 | Gomez-Marin et al. 2011 Nat Commun 2:441 |
| Correct direction within the first two casts | > 70% of turns | L3 | Gomez-Marin 2011 |
| Stop duration during casting | 2.81 ± 0.11 s, back to running after 1–2 casts | L3 | Tastekin et al. 2018 eLife 7:e38740 |
| Learned odor valence and turning | fewer turns when heading toward a learned-rewarded odor, more when heading away; run speed unchanged (no numbers in text) | L3 | Schleyer et al. 2015 Learn Mem 22:267 |

There is no stated L1 value for turn rate, run duration, or turn rate as a function of bearing or of the rate of odor change. Absolute L1 crawl speed is also not stated in these texts: Almeida-Carvalho 2017 gives only a ratio (L1 about 4× slower than L3). Greaney 2026 (the existing calibration, 25.7–38.2 µm/s cycle speed) could not be reopened here.

## What changed

None of these changes alters an earlier result: every new option is off by default.

### 1. Odor decrease -> PDM-DN: a PDM-DN input gain

The v7 brain has no OFF response at PDM-DN, so two ways to get one were tried.

**Fixing the motif signs.** Tastekin et al. 2018 describe a feedforward motif from the Or42a/Or42b PNs through LH-LN1 and LH-LN2 to PDM-DN, and say its signs "are unknown". In the snapshot, LH-LN1 is probably "LH bilateral axon 3". v7 had fitted LH-LN2 left as inhibitory and LH-LN2 right as excitatory.

On train seeds, the four sign hypotheses for LH-LN1 and LH-LN2 were set by hand. Only "both inhibitory" moved PDM-DN in the right direction: down during odor and up after it.

A refit (`joint_v8_off`) then did four things:

- fixed those four neurons as inhibitory (`--fixed-signs`; a MODEL_ASSUMPTION, since no larval transmitter identity was found);
- tied left/right homolog signs (`--tie-pairs`);
- freed the top 20 unknown-sign inputs to PDM-DN (`--free-pdm-input-signs`);
- weighted the PDM terms 3× (`--pdm-weight`).

**It failed.** PDM-DN still rested at 0.6 Hz, and there was no OFF response (held-out medians 0.0 Hz). PDM-DN fires so rarely that sign changes on its inputs barely matter.

**A postsynaptic input gain.** `BrainContext(input_gain={"PDM-DN": g})` scales every synapse onto the two PDM-DNs. It is one fitted excitability number. It was chosen on train seeds as the smallest gain that meets the existing fit target, a resting rate of at least 2 Hz:

| Gain (v7, train seeds 0-5) | Resting rate | Odor onset | Odor decrease (control-corrected) |
|---|---|---|---|
| 1 | 0.2-1.2 Hz | about 0 | -1 to +1.5 Hz |
| 2 | 0.8-2.8 Hz | -1.5 to +0.5 Hz | -1 to +3 Hz |
| **3** | **1.2-3.8 Hz** | **-3.5 to 0 Hz** | **-2 to +4.5 Hz** |
| 4 | 1.5-5.5 Hz | -4.5 to 0 Hz | -2 to +4 Hz |

With gain 3 and the v7 fit unchanged, odor lowers PDM-DN and an odor decrease raises it, as Tastekin 2018 infer from behaviour.

PDM-DN has 34 output contacts inside the brain and none onto mushroom-body neurons, so conditioning is not affected. The v7 conditioning results are reused.

### 2. Learned value does not reach PDM-DN (negative)

v7 with gain 3 was trained A+ or B+, as in M4, on train seeds 0-3. During odor A, PDM-DN differed between the groups by -0.08, -0.08, +0.42 and +0.50 Hz. That difference is about zero and does not point the expected way (A+ should be lower). In this connectome model, memory does not act on the cast gate. It acts only through the continuous left-right steering DNs (see M4 below).

### 3. Stop during casts

PDM-DN activation already stops the cast body without the SEZ-DN1 relay. On train seeds 0-1, the net centroid displacement over 8 s fell from 506 µm to 44 µm while the larva cast in place. Adding the relay (`--sez-current-a`, now available in the steering tools) did not stop it further (107 µm). The relay stays optional.

### 4. The steering body crawled 2-4× too fast

Under brain drive, the steering body (v1 and cast body) moved about 80 µm/s. The axial crawl body moved 21 µm/s, and L1 larvae move 25.7-38.2 µm/s (Greaney 2026, cycle speed).

**What causes it.** With the same brain seed and the same six forward waves in 30 s, the steering body went 2,377 µm and the crawl body 699 µm. With the steering current set to 0, the steering body went 394 µm on four waves, the same per wave as the crawl body.

The brain's steering DNs fire tonically on both sides. Each relay spike latches an A1-A3 hemisegment fully contracted for about 1.8 s, and the anisotropic ground friction turns these contractions into forward thrust. The earlier navigation and M4 results were all obtained with this extra propulsion.

**What was done.** `brain_steering_crossed_inhibition_a` adds feedforward crossed inhibition: each steering-DN spike also inhibits the opposite relay. Bilateral tonic input then cancels, and the left-right difference drives the relays. This is a reduced, unidentified interneuron, like the other relays.

The selection rule was fixed before the runs: among combinations whose crawl speed in uniform odor is at most 38.2 µm/s, take the one with the largest train mirror-pair score. Train seeds 0-3, 20 s:

| Steering current | Crossed inhibition | Speed in odor (µm/s) | Mirror-pair mean (µm) |
|---|---|---|---|
| 2e-10 | 2e-10 / 4e-10 | 13 | -14 / -18 (relays silent) |
| 4e-10 | 0 | 83 | 259 |
| 4e-10 | 2e-10 | 45 | 149 |
| **4e-10** | **4e-10** | **43** | **265** |
| 4e-10 | 8e-10 | 41 | 32 |
| 8e-10 | 0 / 2e-10 / 4e-10 | 86 / 85 / 81 | 48 / 146 / 215 |

No combination meets the speed bound. Below about 4e-10 the relays stop firing and the larva no longer navigates. Above it, the speed stays at 41 µm/s or more, because even unilateral relay drive propels the body.

4e-10 / 4e-10 was taken as the closest: half the excess speed, and the best mirror-pair score. Its speed is still 12% above the L1 bound. Fixing the rest needs relays that bend the body without driving it forward, i.e. lateral activity that does not latch.

### 5. Cast gate

Rule, fixed before the runs: in a field with no odor, take the gate current whose turn rate is closest to 3.5 per minute (L2, Lahiri 2011; no L1 value was found). Train seeds 0-3, 60 s:

| Gate current | Turns/min | Sweeps per turn | Sweep size | Bent ≥ 30° | Net speed (µm/s) |
|---|---|---|---|---|---|
| **1e-11 (unchanged)** | **4.75** | 1.9 | 43° | 16% | 45 |
| 5e-11 | 8.0 | 3.0 | 37° | 14% | 7 |
| 1e-10 | 8.75 | 2.3 | 31° | 9% | 9 |
| 2e-10 | 6.0 | 4.6 | 29° | 7% | 10 |

Stronger gates make the larva cast constantly and barely move. The gate stays at 1e-11, so at physiological PDM-DN rates (2-5 Hz) the generator is almost silent. Turns at rest then come from steering-DN noise.

### 6. Run-and-turn analysis

`tools/run_brain_chemotaxis.py` runs the closed loop in a linear gradient with a set start bearing. It segments the trajectory into head sweeps (Gershow 2012 thresholds), turns (clusters of sweeps less than 2 s apart) and runs. It reports, for each condition:

- turn rate up and down the gradient;
- whether turns improve the bearing;
- sweeps per turn, sweep size and the fraction of frames bent ≥ 30°;
- net speed;
- PDM-DN while odor rises or falls.

The scorecard gains a "Natural movement" group built from these values (pass bands above).

## Held-out results (seeds 100-109, intact network)

Settings: v7 fit, PDM-DN input gain 3, cast body, steering current 4e-10 with crossed inhibition 4e-10, gate 1e-11.

| Test | Result | Verdict |
|---|---|---|
| PDM-DN after an odor step down (control-corrected) | 5/10 seeds rise by more than 1 Hz, median +1.25 Hz; onset -1.5 Hz | marginal pass |
| Crawl (axial body) | 26.7 µm/s, period 5.13 s, 10/10 forward; PDM-DN activation stops waves | pass |
| PDM-DN activation in the cast body | sweeps 11 -> 45 /min, alternating in 10/10; net displacement over 8 s 291 -> 101 µm | pass (cast and stop) |
| Odor step down in the cast body | more sweeps in 3/10; net 302 -> 364 µm | fail: no cast |
| Steering in a gradient | steering-DN left-right difference has the right sign (-270 vs +151 spikes), lateral displacement does not | fail |
| M4 (learned odor) | 4/10 positive, mean -51 µm | fail |
| Chemotaxis, start up / down the gradient (500/m, 60 s) | navigation index +0.55 / -0.64; turn rate going down 5.2 /min = going up 5.24 /min | fail: keeps its start heading |
| Free crawl, no odor | 4.3 turns/min, 2.0 sweeps per turn, sweeps 50°, 27% of frames bent ≥ 30°, 41 µm/s | mostly inside the paper bands (see scorecard) |

The body side works: driving PDM-DN produces casting and a stop. What fails is the front end. An odor decrease does not raise PDM-DN enough to open the cast gate, so the larva has no reason to turn more when heading down the gradient.

Two problems with the chemotaxis assay itself were found after these runs:

- The ORNs got `orn_max_hz x concentration`, with no adaptation. The `OrnTransducer` (adaptation and below-rest offset) was used only in the step probe. A slow decrease in a gradient therefore never produced an OFF signal.
- At 500/m from a baseline of 0.5, the concentration reaches 0 or 1 after about 1 mm, i.e. within about 25 s, and then stops changing.

### Front-end attempt after the held-out runs (negative)

The ORN transducer was added to the chemotaxis loop (`--transducer-hz`, `--transducer-beta`, `--transducer-tau-s`, `--transducer-inhibition`), and the gradient was reduced to 150/m so that it does not clip within 60 s. Rule, fixed before the runs: take the setting with the highest mean navigation index over start bearings 0 and 180. Train seeds 0-3, 60 s:

| ORN input | Navigation index (start up / down) | Mean | PDM-DN falling / rising odor |
|---|---|---|---|
| proportional (`orn_max_hz x C`) | +0.27 / -0.36 | -0.04 | 1.42 / 1.29 Hz |
| transducer 500 Hz, beta 0.7, tau 1 s | +0.27 / -0.31 | -0.02 | 1.40 / 1.27 Hz |
| transducer 1500 Hz, beta 0.9, tau 2 s | +0.21 / -0.54 | -0.17 | 1.61 / 1.46 Hz |
| transducer 2500 Hz, beta 1.0, tau 2 s, inhibition 0.05 | +0.74 / -0.80 | -0.03 | 2.54 / 2.36 Hz |

The rule picks beta 0.7, but its gain over proportional input (0.02) is well inside seed-to-seed spread, so it was not adopted and no held-out run was made. Whatever the ORN model, PDM-DN differs by only 0.1-0.2 Hz between falling and rising odor, against a resting rate of about 2 Hz. No gate setting can separate that from noise.

The bottleneck is the PDM-DN OFF response of the fitted brain, not the ORN model. The fit targets PDM-DN rest (≥ 2 Hz) and its decrease at odor onset, but not its rise after odor removal.

## Connectome specificity (held-out, 3 block-shuffled networks)

Shuffle fits are the v7 ones (`joint_v7_orn`), run under the same changes (gain 3, cast body, crossed inhibition, gate 1e-11). Scorecard: `build_l1_scorecard.py --control runturn_v7g3 --base-control joint_v7_orn` (18 / 24 rows pass).

| Row | Model | Shuffles (mean) | Pass | Connectome-specific |
|---|---|---|---|---|
| Crawl speed per cycle | 26.7 µm/s | 22.4 | pass | yes |
| Mushroom-body odor responses stay ipsilateral | 10/10 | 1.7 | pass | yes |
| Odor decrease raises PDM-DN | 5/10 | 3.0 | pass | yes |
| Odor-sugar conditioning (paired LI) | 2.01 | -0.02 | pass | yes |
| Fictive punishment memory | -3.09 | 0.02 | pass | yes |
| PDM-DN activation stops crawling | 0 waves | 0 | pass | no |
| PDM-DN activation makes the head cast | 10/10 | 10 | pass | no |
| Turn rate without odor | 4.3 /min | 4.6 | pass | no |
| Frames bent ≥ 30° (no odor) | 27% | 29% | pass | no |
| Head-sweep size (no odor) | 50° | 41° | pass | no |
| Turns toward an odor gradient | 7/10 | 7.0 | fail | no |
| Learned preference changes navigation (M4) | 4/10 | 2.7 | fail | no |
| Turns that improve the bearing | 45% | 48% | fail | no |
| Turns starting down the gradient | 57% | 55% | fail | no |
| Head sweeps per turn | 2.24 | 2.8 | fail | no |
| Crawl speed of the steering body in odor | 40.8 µm/s | 6.1 | fail | no |

The natural-movement rows that pass (turn rate, bending, sweep size) also pass in the shuffles. They come from the body and the cast generator plus steering-DN noise, not from the connectome. M4 fails on held-out seeds with the crossed-inhibition steering body. It passed in `L1_HEAD_CAST_BODY_V0.md` with the faster body, so part of that pass came from the propulsion artifact.

## Limits

- Chemotaxis does not emerge: turning is not biased by the odor change (57% of turns start down-gradient vs 81.6% in L3).
- The PDM-DN input gain is one fitted excitability number, chosen on a rest-rate target; its OFF response is marginal (5/10).
- The steering body is still 7% above the L1 speed bound in odor (40.8 vs 38.2 µm/s) because unilateral relay drive also propels it.
- Most reference values are L2/L3; L1 turn statistics apart from Almeida-Carvalho 2017 and Luo 2010 were not found.
- LH-LN signs in the failed v8 refit are MODEL_ASSUMPTION.

## Next

Follow-up: `L1_DERIVATIVE_ORN_CHEMOTAXIS_V0.md` (derivative ORN front end; brain OFF signal fixed, body chemotaxis still negative).


1. Add a PDM-DN OFF target to the fit (rise after odor removal, Tastekin 2018), with the input gain fitted jointly, then rerun chemotaxis on train seeds.
2. Steering relays that bend without propelling (non-latching lateral activity), so the steering body meets the speed bound.

## Commands

```
# held-out battery for one network (intact, 1, 2, 3)
bash data/local/l1em_public_connectome/runs/control/cast/runturn/battery.sh intact 1e-11
# scorecard
.venv/bin/python tools/build_l1_scorecard.py --control runturn_v7g3 --base-control joint_v7_orn \
  --out data/local/l1em_public_connectome/runs/scorecard_runturn_v7g3.json
# chemotaxis, train seeds, ORN transducer
.venv/bin/python tools/run_brain_chemotaxis.py --fit <v7 fit> --pdm-input-gain 3 --cast-body \
  --steering-current-a 4e-10 --steering-crossed-inhibition-a 4e-10 --gate-current-a 1e-11 \
  --seeds 0 1 2 3 --bearings 0 180 --duration-s 60 --gradient 150 --transducer-hz 500 --out <out.json>
```

The battery script lives in `data/local/` (not committed); its commands are the ones above with `--seeds 100 ... 109` and `--workers 4`.
