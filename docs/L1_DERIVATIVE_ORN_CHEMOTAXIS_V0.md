# L1 derivative-ORN front end for chemotaxis (v0)

Follow-up to `L1_RUN_TURN_CHEMOTAXIS_V0.md`. That step left chemotaxis failing because PDM-DN barely tells falling odor from rising odor (0.1-0.2 Hz). This step locates the bottleneck in the brain and then tests whether a derivative ORN front end makes the body navigate.

All selection is on train seeds (0-7 for brain probes, 0-3 for body runs). Each rule was written into the run script before the run.

## 1. Where the OFF signal is lost (brain only)

`tools/diagnose_pdm_inputs.py` runs the odor step protocol and ranks PDM-DN inputs by weight × rate change. Findings with the v7 fit:

- PDM-DN rests near its floor (about 2 Hz). Its main odor-driven input, LH-LN1 (`LH bilateral axon 3`, inhibitory, +16 Hz in odor), can only push it down by 1-2 Hz.
- After odor offset, PDM-DN returns to rest without overshoot. No descending neuron in the model has an OFF response above about +1.4 Hz.
- With proportional ORN input, ORNs run at about 4.8 Hz at rest, about 40 Hz in odor and about 0.1 Hz just after offset. All other resting activity comes from generic background input, not from the ORNs.
- Changing the LH-LN1 gain or the PN/LN1 background did not produce an OFF overshoot. Log (Weber) compression of the concentration (`--transducer-log-c0`) did not help either.

## 2. Derivative ORNs plus PDM-DN input gain (brain only)

`tools/probe_pdm_ramp.py` sets a concentration c0 = 0.5, waits, then ramps it down or up. It reports PDM-DN rate during falling vs rising ramps over seeds 0-7.

At a fast ramp (0.03/s, 3 s), with perfect adaptation (beta 1, tau 2 s, inhibition scale 0.05) and PDM-DN input gain 8, falling minus rising is 5.15 Hz (z 6.9). Rest is 7.4 Hz. The v7 setting (gain 3) gives 0.21 Hz. A sustained ORN component (beta 0.8-0.9) drives PDM-DN to its floor in odor and halves the difference.

A larva at about 50 µm/s in a 150/m gradient sees about 0.008/s. At that rate, with 4 s ramps (one run) and the rule "largest difference with z ≥ 4":

| ORN gain | tau | Falling − rising | z |
|---|---|---|---|
| 3000 Hz | 2 s | 1.30 Hz | 4.9 |
| 6000 Hz | 2 s | **1.89 Hz** | 6.2 |
| 12000 Hz | 2 s | 1.62 Hz | 5.5 |
| 3000 / 6000 / 12000 Hz | 4 s | ≤ 0.34 Hz | < 3 |

With tau 4 s the ORNs are not yet adapted when the ramp starts, so PDM-DN is still at its floor. That is partly a probe artifact.

beta 1 (perfect adaptation) is a MODEL_ASSUMPTION. Larval ORNs keep a small sustained response (Schulze et al. 2015).

## 3. Body chemotaxis with derivative ORNs (train seeds, negative)

Body: cast body, steering 4e-10 with crossed inhibition 4e-10, forward 2e-10, MDN 1.5e-10, PDM-DN gain 8, transducer 3000 Hz / beta 1 / tau 2 s / inhibition 0.05. Gradient 150/m, 60 s, bearings 0/90/180/270. Rule: among gates with a no-odor turn rate of 2.4-4.75 /min, take the highest mean navigation index.

| Gate | No-odor turns /min | Sweeps / turn | Speed µm/s | NI at 0 / 90 / 180 / 270 | Mean NI |
|---|---|---|---|---|---|
| 3e-12 | 5.5 | 1.55 | 44.9 | +0.64 / 0.00 / −0.85 / +0.11 | −0.03 |
| 5e-12 | 5.25 | 1.71 | 44.3 | +0.70 / −0.23 / −0.82 / +0.10 | −0.06 |
| 7e-12 | 4.75 | 2.11 | 39.9 | +0.70 / −0.13 / −0.82 / +0.15 | −0.03 |
| 1e-11 | 4.5 | 3.28 | 32.4 | +0.67 / −0.07 / −0.60 / +0.22 | +0.06 |
| 1.5e-11 | 4.25 | 5.24 | 4.5 | +0.29 / −0.01 / −0.25 / +0.01 | +0.01 |

The rule picks 1e-11 (+0.06). That is within seed spread, so the setting is not adopted. The larva keeps its start heading.

In the body, PDM-DN does follow the odor: 5.1 Hz heading up vs 6.5 Hz heading down (no-odor 6.35 Hz). But the turn rate does not follow PDM-DN. Going up it is 6.25 /min, going down 5.2 /min, and across gates it stays at 4.25-5.5 /min. The gate controls sweeps per turn and speed, not turn starts. Turns are started by steering-DN spikes that excite the cast neurons (`steering_input_current_a` 1e-10).

## 4. Turn starts driven by the gate (body, negative)

`--cast-steering-input-a` sets how strongly steering-DN spikes excite the cast neurons. The transducer gain was 6000 Hz, chosen on the slow-ramp probe; the other body settings were as in section 3. Grid: steering input {1e-10, 3e-11, 0} × gate {1e-11, 1.2e-11}. The rule, fixed in `chemo_v3/grid.sh` before running: among settings with a no-odor turn rate of 2.4-4.75 /min and no-odor speed ≥ 20 µm/s, take the highest mean navigation index, and adopt it only if it is > 0.15.

| Steering input | Gate | No-odor turns /min | Speed µm/s | Turns /min heading up / down | Mean NI |
|---|---|---|---|---|---|
| 1e-10 | 1e-11 | 4.5 | 32.4 | 5.24 / 4.65 | +0.03 |
| 1e-10 | 1.2e-11 | 3.75 | 20.5 | 3.01 / 4.84 | **+0.10** |
| 3e-11 | 1e-11 | 5.5 | 44.4 | 2.86 / 6.33 | −0.08 |
| 3e-11 | 1.2e-11 | 5.75 | 41.5 | 5.53 / 5.35 | −0.04 |
| 0 | 1e-11 | 5.75 | 44.9 | 4.60 / 4.75 | −0.06 |
| 0 | 1.2e-11 | 5.5 | 42.6 | 6.02 / 4.03 | −0.04 |

The rule picks steering input 1e-10 with gate 1.2e-11 (+0.10). That is below 0.15, so it is not adopted and no held-out run or shuffle control was made. Across the six settings the up/down turn-rate bias changes sign, so with 4 seeds it is not distinguishable from noise.

Even where turning is biased (3e-11 / 1e-11: 2.9 vs 6.3 /min), the navigation index does not improve. Head sweeps reach about 50°, but the median heading change per turn is only 7-14°. In the cast body the head returns to the midline before forward crawling resumes, so the body does not follow the head. A turn re-samples the gradient but barely reorients the larva.

## 5. Ground friction so the trunk follows the head (body, negative for navigation)

Diagnosis on one seed (no odor, 40 s): the larva crawls just as fast while bent (46 vs 50 µm/s). But when the head bends by +65°, the rear half rotates about −20°, and both swing back when the bend relaxes. The body acts like a free elastic beam because ground friction acted only on carried-over velocity. Constraint corrections (bending, straightening) were never resisted by the ground.

New body option (off by default): `lateral_slip_tau_s`, set with `--lateral-slip-tau-s`. In contact, sideways slip of trunk nodes over a whole step, constraint corrections included, settles with time constant tau. Head nodes 0-1 stay free (`--lateral-free-head-nodes`). `--resist-backward-slip` resists backward sliding the same way (rear-pointing denticles). Straight crawling is unchanged by lateral resistance alone; with backward resistance its net speed rises (12.9 → 28.9 µm/s, one seed, 20 s). Tau is a MODEL_ASSUMPTION.

Same rule as section 4 (no-odor speed ≥ 20 µm/s, turn rate 2.4-4.75 /min, best mean NI, adopt if > 0.15), on the section-4 pick (steering input 1e-10, gate 1.2e-11):

| Ground | tau | No-odor turns /min | Speed µm/s | Sweeps / turn | Bent ≥ 30° | Turn angle (median) | Mean NI |
|---|---|---|---|---|---|---|---|
| isotropic | none | 3.75 | 20.5 | 4.67 | n/a | 7-14° | +0.10 |
| sideways only | 0.1 / 0.3 / 1 s | 5.75 / 5.5 / 4.75 | 11.2 / 9.6 / 7.7 | 1.05-1.87 | 0.13-0.24 | 8-17° | +0.04 to +0.06 |
| sideways + backward | 0.3 s | 5.5 | 32.1 | 1.82 | 0.21 | 16-32° | +0.06 |
| sideways + backward | 1 s | 4.5 | 32.7 | 1.44 | 0.21 | 17-27° | −0.10 |

Sideways resistance alone makes the trunk slide backward while it straightens: 45% of samples move backward against 25% before, and net speed drops. Adding backward resistance fixes that. The heading change per turn then roughly doubles, and sweeps per turn (1.44) and speed fall inside the paper bands. Bent frames (21%) drop just below the band (22.5-37.5%), though.

Navigation is still absent (eligible: tau 1 s, mean NI −0.10), so nothing is adopted. With about 5 turns per minute of about 20°, a larva cannot reverse its heading within 60 s even if every turn were correct. What matters now is turn direction: which side the larva resumes running on.

## 6. Sweep acceptance and a longer assay (train seeds, negative)

The sweep-by-sweep diagnosis used the ground-slip body (tau 1 s + backward), 4 seeds × 4 bearings, 60 s, 106 head sweeps, split into quartiles of the odor change at the head during the sweep:

| Odor change during sweep | PDM-DN during sweep | Run resumes (gap ≥ 2 s) |
|---|---|---|
| strongest fall | 6.2 Hz | 41% |
| mild fall | 5.8 Hz | 77% |
| mild rise | 5.5 Hz | 58% |
| strongest rise | 4.3 Hz | 70% |

The sweep signal reaches PDM-DN (about 2 Hz between the extreme quartiles). Acceptance leans the right way at the extremes, but not monotonically.

The 180 s assay was fixed before running. The gradient is 80/m, so the concentration stays inside [0, 1]. Mean NI over 4 bearings × 4 seeds:

| Body | NI 0 / 90 / 180 / 270 | Mean |
|---|---|---|
| ground slip (tau 1 s + backward) | +0.10 / 0.00 / −0.07 / +0.21 | +0.06 |
| isotropic ground | +0.40 / −0.14 / −0.41 / +0.26 | +0.03 |

Both are below 0.15. The ground-slip body loses its start heading (0 and 180 converge), but it does not head up the gradient. In both bodies, bearing 270 is positive and bearing 90 is not, which points to a left-right turning bias rather than gradient following.

A missing piece was found: the chemotaxis runs did not use the PDM-DN → SEZ-DN1 stop relay (the crawl battery does), so the larva kept crawling while casting. Real larvae stop while they cast (Tastekin 2018) and resume in the head's direction. That is tested next (`chemo_v6`).

## 7. Stop while casting (train seeds, negative for navigation)

The PDM-DN → SEZ-DN1 stop relay was added to the ground-slip body. Rule (`chemo_v6/grid.sh`): no-odor turn rate 2.4-4.75 /min and net speed ≥ 15 µm/s; then the best mean NI over 4 bearings (100/m, 120 s, seeds 0-3); adopt if > 0.15.

| SEZ relay | No-odor turns /min | Sweeps / turn | Bent ≥ 30° | Speed µm/s | Mean NI |
|---|---|---|---|---|---|
| 3e-10 | 4.5 | 1.44 | 0.21 | 32.7 | +0.04 |
| 9e-10 | 3.75 | 1.47 | **0.27** | 30.3 | +0.02 |

Not adopted. With relay 9e-10, all four no-odor movement rows fall in the paper bands: turn rate, sweeps per turn (which failed in v7g3), bent frames and speed. That body is the best natural-movement candidate so far, but it still does not navigate. At resting PDM-DN rates the relay barely stops the larva: speed changes little.

## 8. Oracle gate: the body can navigate (diagnostic, not model)

`tools/diagnose_oracle_gate.py` replaces the PDM-DN gate input with an ideal odor-decrease signal (rate = 2·clip(6.35 − K·dC/dt, 0, 100), dC/dt low-passed 0.3 s). Body: ground slip τ 1 s + backward, SEZ-DN1 9e-10, 100/m, 120 s, train seeds 0-3.

| gate signal | PDM-DN falling / rising (Hz) | mean NI (0/90/180/270) | turns /min up / down |
|---|---|---|---|
| brain (section 7) | 5.4 / 4.6 | +0.02 | — |
| oracle K 300 | 7.1 / 5.2 | **+0.24** | 2.95 / 5.94 |
| oracle K 1500 | 10.2 / 2.6 | **+0.43** | 3.82 / 6.48 |

The body and cast generator navigate when the gate signal is clean and fast, even at a contrast (K 300) close to what the brain gives on slow ramps. The bottleneck is the brain's PDM-DN signal in situ: smaller contrast, and an ORN that adapts with τ 2 s, slower than a head sweep (about 1-2 s). Over the brain runs, turns improve bearing in 45-51% of cases and are 55-62% leftward in every condition.

### Sweep-scale ramps (brain only)

A head sweep moves the head at about 100 µm/s, so in 100/m it sees about 0.01/s for about 1 s. `probe_pdm_ramp.py --rate 0.01 --ramp-s 1`, seeds 0-7, rule "largest falling − rising with z ≥ 4":

| ORN gain | tau 0.5 s | tau 1 s | tau 2 s |
|---|---|---|---|
| 6000 Hz | −0.12 Hz (z −0.1) | 2.69 Hz (z 3.3) | 0.25 Hz (z 1.3) |
| 12000 Hz | 2.06 Hz (z 3.9) | 1.62 Hz (z 2.6) | 0.06 Hz (z 0.6) |
| 24000 Hz | 1.56 Hz (z 1.4) | **3.25 Hz (z 6.0)** | 0.25 Hz (z 1.9) |

The setting used so far (6000 Hz, τ 2 s) separates 1 s ramps by only 0.25 Hz. The winner is 24000 Hz, τ 1 s. ORN rates stay capped at 150 Hz (`orn_max_hz`).

Chemotaxis with the winner (`chemo_v7`, same body as section 8, rule fixed before running: no-odor turn rate 2.4-4.75 /min, net speed ≥ 15 µm/s, mean NI > 0.15): no-odor movement stays in band (3.75 /min, 1.47 sweeps per turn, 27% bent, 30.3 µm/s), and in-situ PDM-DN contrast rises to about 5.8 vs 4.4 Hz. But mean NI is −0.16 (0°: −0.04, 90°: −0.22, 180°: −0.49, 270°: +0.11). Negative. A larger mean contrast alone does not help, so the timing of PDM-DN within a sweep has to be checked against the oracle.

`tools/diagnose_pdm_lag.py` cross-correlates head odor decrease (−dC/dt, 0.3 s low-pass) with PDM-DN rate in body runs (train seeds 0-1, 4 bearings, 60 s):

| gate signal | peak correlation | at lag |
|---|---|---|
| oracle K 300 (navigates) | 0.15 | 0 s |
| brain, ORN 24000 Hz, τ 1 s | 0.09 | 0.22 s |
| brain, ORN 6000 Hz, τ 2 s | 0.05 | 0.34 s |

The faster ORN closes about half of the gap. The brain's PDM-DN is still weaker and about 0.2 s late relative to a sweep.

PDM-DN sensitivity on the same 1 s ramps (τ 1 s; rule fixed before running: largest falling − rising with z ≥ 4 and rest rate 4-12 Hz):

| PDM-DN input gain | rest | ORN 24000 Hz | ORN 48000 Hz |
|---|---|---|---|
| 8 | 7.4 Hz | 3.25 Hz (z 6.0) | 2.69 Hz (z 6.2) |
| 12 | 9.4 Hz | 2.88 Hz (z 5.5) | **4.31 Hz (z 5.2)** |
| 16 | 12.2 Hz (excluded) | 3.88 Hz (z 6.6) | 3.81 Hz (z 5.7) |

Chemotaxis with gain 12, ORN 48000 Hz, τ 1 s (`chemo_v8`, same rule as `chemo_v7`): in-situ PDM-DN contrast is about 7.8 vs 5.6 Hz, but the no-odor turn rate rises to 5.75 /min (out of band), and mean NI is −0.30, with 13 of 16 runs going down-gradient. Negative. A stronger PDM-DN signal makes the larva avoid the odor more consistently, so some pathway has the wrong sign.

Two diagnostics on the `chemo_v8` brain (train seeds, same assay; not model candidates):

| | gate | left/right steering into the body | mean NI | runs below 0 |
|---|---|---|---|---|
| A | brain PDM-DN | off (steering 0, cast steering input 0) | −0.01 (no turns at all) | — |
| B | oracle K 300 | v8 brain (ORN 48000 Hz, τ 1 s) | **−0.17** | 11 / 16 |
| section 8 | oracle K 300 | brain with ORN 6000 Hz, τ 2 s | **+0.24** | — |

- A: without steering-DN input the cast generator never starts a cast, so in this body every turn depends on the left/right steering path.
- B: an ideal gate does not rescue chemotaxis when the steering path carries the fast derivative ORN signal. The left/right steering path, not the gate, now drives turns down-gradient. A likely reason: with derivative ORNs the left/right difference reports d(C_L − C_R)/dt, which flips sign with the direction of each head sweep, instead of the static left/right concentration difference.

## Next (updated)

1. Done (sections 6-8): sweep acceptance is biased but too weakly; a 180 s assay alone does not help; the body navigates with an ideal gate.
2. Done (`ramp_fast`, `ramp_fast2`, `chemo_v7`, `chemo_v8`): a faster, larger PDM-DN signal alone makes chemotaxis worse, because the left/right steering path then steers down-gradient.
3. Paused for body v1: the body's geometry and mechanics are mostly hypotheses (28 of 36 spec items; mechanics scaled from L3), and every turn depends on the steering-DN → cast-generator coupling. Rebuild and validate the body against L1 data first, then redo the steering path (how left/right ORN signals reach the cast generator) on that body. Target from Almeida-Carvalho 2017: 79% of turns toward the odor gradient in L1 (about 50% without odor); the model gives 45-51%.

## Result

- Brain: a derivative ORN front end (perfect adaptation) with PDM-DN input gain 8 makes PDM-DN separate falling from rising odor at gradient rates: 1.9 Hz at 0.008/s, against 0.2 Hz in v7. In the body, PDM-DN is about 1.5-2 Hz higher heading down than heading up.
- Body: this does not yet give chemotaxis. Two bottlenecks remain, in order:
  1. Turn starts are only weakly coupled to PDM-DN, because the gate trace sums tonic PDM-DN activity and a 20-30% change moves it little.
  2. Turns do not reorient: the heading change per turn (7-14°) is much smaller than the head sweep (about 50°).
- Nothing in the scorecard changes; the v7g3 held-out scorecard (18/24) stands.

## Next

1. Reorientation: let forward crawling resume while the head is still bent, so the body follows the head (non-latching relays or a cast-to-run handover in the nerve cord). Measure heading change per turn against the L1/L3 papers before any chemotaxis grid.
2. Make turn starts depend on the PDM-DN change, e.g. a cast-gate neuron that adapts to tonic PDM-DN. It must stay neuron-based (no rule on rates).
3. Then repeat the chemotaxis grid, held-out seeds and the shuffle control.

## Commands

```
# brain-only ramp probe (train seeds 0-7)
.venv/bin/python tools/probe_pdm_ramp.py --fit <v7 fit> --gain PDM-DN=8 --rate 0.008 --ramp-s 4 \
  --gain-hz 6000 --beta 1 --tau-s 2 --inhibition 0.05 --workers 6 --out <out.json>
# PDM-DN input ranking on the step protocol
.venv/bin/python tools/diagnose_pdm_inputs.py --fit <v7 fit> --gain PDM-DN=8 --out <out.json>
# body chemotaxis (train seeds 0-3)
.venv/bin/python tools/run_brain_chemotaxis.py --fit <v7 fit> --pdm-input-gain 8 --cast-body \
  --steering-current-a 4e-10 --steering-crossed-inhibition-a 4e-10 --forward-current-a 2e-10 \
  --mdn-current-a 1.5e-10 --transducer-hz 6000 --transducer-beta 1 --transducer-tau-s 2 \
  --transducer-inhibition 0.05 --gate-current-a 1.2e-11 --cast-steering-input-a 1e-10 \
  --seeds 0 1 2 3 --bearings 0 90 180 270 --duration-s 60 --gradient 150 --workers 6 --out <out.json>
```

Grid scripts and outputs are in `data/local/.../runs/control/cast/{chemo_v2,chemo_v3,ramp_slow}/` (not committed).
