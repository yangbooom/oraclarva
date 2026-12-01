# Nerve-cord touch route, ORN resting rate, and a first M4 test (v0)

Follows `L1_TOUCH_PATH_AND_ODOR_RERUN_V0.md`. Its next steps were:

1. Model the nerve-cord touch route to MDN.
2. Give model ORNs a measured spontaneous rate.
3. Test whether a learned preference changes navigation (M4).

No parameter was tuned on held-out seeds. Reported numbers come from held-out sign seeds 100-109. Development used the v6 brain (`joint_v6_touch`). The new model of record is v7 (`joint_v7_orn`, section 4).

## 1. Head touch through the nerve cord

The previous note showed that the brain EM volume cannot carry gentle touch to MDN:

- the route runs through body-wall class III da neurons and the nerve cord (Omamiuda-Ishikawa et al. 2020);
- ascending neurons give 4 of 1183 MDN input contacts in the volume.

The axial body already has a reduced version of this route: an anterior touch sensor (`environment_touch:anterior`) that excites the body's MDN node. The standalone body was calibrated with it. Until now, brain-body runs left it off, so backing up had to come through the brain.

`run_brain_body_crawl.py --vnc-touch` now fires that sensor at the start of the brain touch window. It uses the body's calibrated 2 ms pulse; `touch_onset_s` (default 0) sets when the pulse comes. The brain still receives its own head-touch input, and both routes converge on the same MDN node. No parameter was fitted or selected for this.

`--lesion descending:MDN` silences the body's MDN node. MDN is required for touch-induced backing up (Carreira-Rosario et al. 2018).

| network (v6) | backs up within 3 s | forward crawling resumes | mean displacement (30 s) |
|---|---:|---:|---:|
| intact, brain route only (previous note) | 0/10 | - | - |
| **intact, brain + nerve-cord route** | **10/10** | 0/10 | 115 µm |
| intact, MDN silenced | 0/10 | (keeps crawling forward) | 623 µm |
| shuffle 1, brain + nerve-cord route | 10/10 | 0/10 | 45 µm |
| shuffle 2, brain + nerve-cord route | 10/10 | 0/10 | 133 µm |
| shuffle 3, brain + nerve-cord route | 10/10 | 0/10 | 120 µm |

Shuffle 3 had up to 5004 untraced frames.

- **Backing up now passes, and it needs MDN.** With MDN silenced, touch causes no backup and the larva keeps crawling.
- **It is not connectome-specific.** The route is in the body, so every network backs up.
- **New failure: forward crawling does not resume.** Each touch gives two backward waves. The second comes from the body's A6 recovery loop. No forward wave follows, even in two 50 s runs. Two things cause this:
  - The Pair1 gate puts 4e-9 A × exp(-t / 4 s) of inhibition on every A27h. That stays above the brain's forward drive (1.4e-10 A per spike) for about 15 s.
  - Before the touch, the body's A1-to-A6 recovery loop kept the forward waves going. After a backup, only the brain can restart forward crawling, and its drive is weak. From rest, the first forward wave took 7.6 s.

### Pair1 gate time constant

`pair1_gate_tau_s` (4 s) is `MODEL_FITTED`, and the Greaney calibration does not constrain it. With 1, 1.5, 2 or 4 s, the frozen calibration gives the same result: 29/29 comparisons, all shape, progress and causal gates passing, and identical backward-response progress.

`run_brain_body_crawl.py --pair1-tau-s` overrides it. Like GVLI, this is a bridge option; the body config and its frozen calibration are unchanged.

The value was selected on train seeds 0-3 (v6 intact, brain + nerve-cord touch). The rule, fixed before the sweep, was: the largest tau at which forward crawling resumes in most train runs.

| Pair1 tau | backs up | forward resumes | first forward A1 wave after touch |
|---:|---:|---:|---:|
| 4 s | 4/4 | 0/4 | - |
| **2 s** | 4/4 | **4/4** | 11.4-12.2 s |
| 1.5 s | 4/4 | 4/4 | 11.0-11.5 s |
| 1 s | 4/4 | 4/4 | 10.7-11.1 s |
| 0.5 s | 4/4 | 4/4 | 4.3-5.2 s |

Held-out seeds with tau 2 s (v6):

| network | backs up | forward resumes (3-15 s after touch) |
|---|---:|---:|
| intact | 10/10 | 4/10 |
| intact, MDN silenced | 0/10 | (keeps crawling) |
| shuffle 1 | 10/10 | 4/10 |
| shuffle 2 | 10/10 | 7/10 |
| shuffle 3 | 10/10 | 7/10 |

Spontaneous crawling and the PDM-DN stop are unchanged by tau: cycle speed 26.73 µm/s, period 5.37 s, 0 waves during activation.

Resumption improves but still fails for intact v6, and the first forward wave comes about 11 s after the touch. Between tau 1 and 2 s the delay hardly changes, so most of it is the brain's slow forward restart. Only tau 0.5 s shortens it to about 5 s, and that value was not selected under the pre-set rule.

## 2. ORN resting rate

Larval ORNs fire spontaneously. Hoare et al. 2011 measured this in identified single-functional-OSN larvae:

- wild-type (w1118) mean 7.6 ± 0.62 Hz (n = 296, range 0-31);
- Or42a 4.0 Hz and Or42b 5.5 Hz.

Model ORNs got the same 100 Hz × 6 mV background input as every other neuron and fired only about 0.4 Hz.

`fit_l1em_celltype_scales.py --orn-bg-hz` gives ORNs their own input rate. About 265 Hz gives 7.6 Hz on average over all 42 ORNs; the appetitive ORNs then rest at 5.1 Hz. The fit file stores the value as `orn_background_hz`. Every consumer that loads the fit reads it: `BrainContext`, conditioning and the bridge tool.

With a resting rate, an odor decrease now produces a real OFF signal. After the step decrease, `OrnTransducer` drives appetitive ORNs from 43 Hz to 0.1 Hz, below their 5.1 Hz rest.

### v6 with the resting rate, no refit

| | odor decrease raises PDM-DN (seeds) | PDM-DN step response (median) |
|---|---:|---:|
| v6 | 0/10 | -0.25 Hz |
| v6 + ORN rest | 3/10 | +0.5 Hz |

### v7: refit with the resting rate and an OFF target

v7 is the v6 protocol plus three changes:

- `--orn-bg-hz 265`;
- `--pdm-targets`, extended with one more target: silencing the ORNs' spontaneous input must raise PDM-DN by at least 2 Hz;
- `--free-pdm-path-signs 40`.

Each network started from its v6 fit with v6's signs frozen, under the shuffle control.

| network | held-out fit loss | KC ipsilateral (seeds) | ORN silenced -> PDM-DN (median) | paired LI | fictive punishment LI | runs toward odor (Wilcoxon p) | odor decrease raises PDM-DN (seeds) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **intact v7** | 14.10 | **10/10** | -0.62 Hz | **+2.01** | **-3.09** | **9/10 (0.049)** | 3/10 |
| shuffle 1 | 37.45 | 1/10 | -0.62 Hz | -0.02 | +0.00 | 6/10 (0.70) | 3/10 |
| shuffle 2 | 16.53 | 4/10 | -0.31 Hz | +0.02 | -0.01 | 5/10 (0.49) | 4/10 |
| shuffle 3 | 29.75 | 0/10 | -1.25 Hz | -0.05 | +0.05 | 3/10 (0.19) | 4/10 |

Every network crawls forward spontaneously (10/10) and stops on PDM-DN activation.

Compared with v6:

- The same four rows are connectome-specific: KC laterality, conditioning, punishment memory, and turning toward an odor gradient.
- Learning is stronger (paired +1.45 to +2.01; punishment -2.62 to -3.09).
- Navigation is more robust (Wilcoxon p 0.084 to 0.049).

The OFF target was not met: on held-out seeds, ORN silencing changes PDM-DN by a median of -0.62 Hz. PDM-DN's resting rate also stayed at 0.62 Hz against the 2 Hz target.

The intact held-out loss rose from 5.68 to 14.10. Part of the rise comes from the new PDM terms. Part comes from the ORN resting rate itself, which raised the v6 parameters' train loss before any refit.

## 3. M4: learned preference and navigation

`tools/run_learned_navigation.py` works in four steps:

1. It trains the brain with the same reciprocal odor-sugar protocol as `run_l1em_conditioning.py`, in two groups: A+ (A paired with sugar) and B+ (B paired with sugar).
2. It fixes the learned KC->MBON weights (`Plasticity.bake`).
3. It lets the trained brain drive the body in a gradient of odor A only. Odor A's ORNs on each side sample the field at that side of the head.
4. It scores each seed as M4 = (y in the +y gradient − y in the −y gradient) after A+, minus the same quantity after B+.

The learning parameters (DA threshold 4, eta 2e-3) and the steering current (4e-10 A) are those selected for v6 on train seeds.

| v6 intact | value |
|---|---|
| seeds with M4 > 0 | 5/10 |
| mean M4 score | -4.6 µm |
| Wilcoxon p | 0.85 |
| steering-DN spikes, A+ / B+ | 1545 / 1547 |

**M4 fails.** The memory is there at the MBON level (paired LI +1.45), and MBONs reach the steering DNs anatomically: 19 of the 92 steering DNs are one hop from an MBON. But training does not change steering-DN activity.

This body steers only by comparing the two sides at once. The memory raises or lowers the response to odor A equally on both sides. In larvae, odor-reward memory acts on turn rate and turning direction during head casts, not on run speed (Schleyer et al. 2015). This body has no head-cast or turn-rate pathway.

The shuffles were not run on v6, because intact already fails.

v7, run under the shuffle control with its own selected learning parameters:

| network | seeds with M4 > 0 | mean M4 score | Wilcoxon p |
|---|---:|---:|---:|
| intact v7 | 6/10 | -6.4 µm | 0.49 |
| shuffle 1 | 2/10 | 0.0 µm | 1.0 |
| shuffle 2 | 0/10 | 0.0 µm | 1.0 |
| shuffle 3 | 3/10 | -0.7 µm | 0.49 |

The shuffles barely learn, so their A+ and B+ brains are nearly identical, and their M4 scores are close to 0. M4 fails for v7 too, for the same reason as v6.

## 4. v7 under the full shuffle control

`run_shuffle_control.py` now has two more stages, so every protocol gets these tests too:

- **Stage 5:** head touch through brain + nerve-cord route, with backup and forward resumption, plus an MDN-lesion control for intact.
- **Stage 6:** M4.

Its held-out crawl stage also runs `forward_cut`. The criteria `head_touch_backup_runs` (at least 5 of 10), `forward_resumes_runs` (at least 5 of 10) and `m4_positive_seeds` (at least 8 of 10) were added. `judge` skips a criterion whose stage did not run.

v7 was run with the bridge `--mdn-current-a 1.5e-10 --sez-current-a 9e-10 --gvli-current-a 1e-9 --gvli-tau-s 1.2`. Stages 5 and 6 also used `--pair1-tau-s 2`; stages 1-4 had already run with the default 4 s. Pair1 only acts after MDN fires, and in v6 spontaneous crawling and the PDM-DN stop were identical with either tau.

| network | forward current | cycle speed | stride | period | backs up | forward resumes | M4 > 0 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **intact v7** | 2e-10 | 26.65 µm/s | 139.4 µm | 5.12 s | 10/10 | **8/10** | 6/10 |
| shuffle 1 | 3e-10 | 19.55 µm/s | 99.8 µm | 5.04 s | 10/10 | 3/10 | 2/10 |
| shuffle 2 | 3e-10 | 25.21 µm/s | 127.4 µm | 5.04 s | 10/10 | 7/10 | 0/10 |
| shuffle 3 | 3e-10 | 23.88 µm/s | 120.8 µm | 5.04 s | 10/10 | 7/10 | 3/10 |

Untraced frames, at most: 660 for intact spontaneous crawling, 426 for shuffle 1, and 4322-7683 for shuffle 3.

- **Resumption passes for v7** (8/10, against 4/10 for v6). V7's selected forward current is stronger (2e-10 A against 1.4e-10 A), so it restarts sooner. The first forward wave still comes about 11-15 s after the touch.
- **Resumption is not connectome-specific.** Shuffles 2 and 3 also pass.
- **Brain route alone:** v7 backs up in 0/10 runs, the same as v6.
- **MDN silenced:** v7 backs up in 0/10 runs.

### Why v7 is the model of record

- It keeps the measured ORN resting rate, so an odor decrease is a real OFF signal.
- The same four brain rows stay connectome-specific, and three of them get stronger.
- Its held-out loss (14.10) is higher than v6's (5.68), but the losses are not comparable. V7's objective adds terms v6 never had, and its input includes the ORN resting rate.

## Scorecard

`tools/build_l1_scorecard.py` now defaults to `--control joint_v7_orn`. It gives 14 pass, 2 fail and 1 not built, over 17 rows (previous note: 11, 2 and 2, over 15). The new rows are the MDN-lesion control and forward resumption, and M4 is now measured.

- **Connectome-specific (6):**
  - KC laterality, turning toward an odor gradient, conditioning, punishment memory.
  - Cycle speed and stride, newly specific under v7. Every v7 shuffle crawls slower than the L1 10th percentile (19.6-25.2 µm/s against 25.7 µm/s). Shuffle 2 misses only narrowly, and under v6 every shuffle was in range. Treat these two rows as marginal.
- **Pass, not specific:** cycle period, spontaneous crawling, the PDM-DN stop, head-touch backup, and forward resumption.
- **Pass, not tested against shuffles:** wave speed (set by the body), forward-output cut, and the MDN lesion.
- **Failing (2):**
  - The PDM-DN odor-offset response: the OFF signal exists now, but the ORN->PDM-DN path does not turn it into a PDM-DN rise.
  - M4: no cast or turn-rate pathway.
- **Not built (1):** head casts.

## Next

Head casts are now built, and M4 passes with the cast body: see `L1_HEAD_CAST_BODY_V0.md`.


- Forward restart latency after backing up (about 11-15 s): the brain's forward drive restarts crawling slowly once the body's recovery loop is broken.
- Head casts and turn-rate modulation driven by PDM-DN and the MBONs. M4 and the odor OFF response both need this behaviour pathway. A brain-only check (v6, train seeds 0-3) shows the brain does not generate casts:
  - Driving PDM-DN at 150 Hz for 3 s raises the 100 ms left-right steering-DN difference by about 15% (SD 2.6 to 3.1 spikes).
  - The difference does not alternate more (sign switches 11 to 12 per 3 s).
  - An odor decrease does the same.

  The cast generator therefore belongs in the nerve cord. Larvae without a brain still explore with turns (Berni et al. 2012), and turning is generated in the thoracic nerve cord (Berni 2015). The brain would then gate the generator through PDM-DN/SEZ-DN1 and bias its direction through the steering DNs.

  The body must be able to cast first. A feasibility check stopped the larva and fed the steering relays a test-only drive: left for 1.5 s, then right, and so on. The head-body angle reached only ±4° in the first 1.5 s and then returned to 0°. Later drive to either side moved it no further, and this did not change from 4e-10 to 6.4e-9 A per spike. The steering relay modulates crawling contractions, but it cannot bend a stopped body much. A cast pathway therefore needs lateral bending of the anterior segments at rest, checked against cast data, before a neural generator can drive it.

  Two caveats for this design:

  - Two mutually inhibiting LIF interneurons gated by SEZ-DN1 would be a neural circuit like Pair1 and GVLI, not an external phase generator.
  - Greaney 2026 has no cast metrics, so new reference data are needed. Candidates are cast-driven turn direction (Gomez-Marin et al. 2011) and a lateral head oscillation of about 0.3 Hz (Wystrach et al. 2016). The larval stage used in these papers still has to be checked against L1.
- The ORN->PDM-DN OFF response: the LH-LN motif signs (Tastekin 2018) under a constrained fit, or more free signs on that path.

## Sources

- Hoare DJ, Humble J, Jin D, et al. 2011. Modeling peripheral olfactory coding in Drosophila larvae. PLoS ONE 6:e22996. https://pmc.ncbi.nlm.nih.gov/articles/PMC3153476
- Omamiuda-Ishikawa N, et al. 2020. PLoS Genet 16:e1009120. https://pmc.ncbi.nlm.nih.gov/articles/PMC7605633
- Carreira-Rosario A, et al. 2018. eLife 7:e38554. https://elifesciences.org/articles/38554
- Tastekin I, et al. 2018. eLife 7:e38740.
- Berni J, Pulver SR, Griffith LC, Bate M. 2012. Autonomous circuitry for substrate exploration in freely moving Drosophila larvae. Curr Biol 22 (PMID 22940472).
- Berni J. 2015. Genetic dissection of a regionally differentiated network for exploratory behavior in Drosophila larvae. Curr Biol 25:1319-1326.
- Gomez-Marin A, Stephens GJ, Louis M. 2011. Active sampling and decision making in Drosophila chemotaxis. Nat Commun 2:441. https://www.nature.com/articles/ncomms1455
- Wystrach A, Lagogiannis K, Webb B. 2016. Continuous lateral oscillations as a core mechanism for taxis in Drosophila larvae. eLife 5:e15504. https://elifesciences.org/articles/15504
- Schleyer M, et al. 2015. The impact of odor-reward memory on chemotaxis in larval Drosophila. Learn Mem 22:267-277. https://pmc.ncbi.nlm.nih.gov/articles/PMC4408773

## Commands

```text
R=data/local/l1em_public_connectome/runs/control
B="--mdn-current-a 1.5e-10 --sez-current-a 9e-10 --gvli-current-a 1e-9 --gvli-tau-s 1.2"
# Pair1 tau selection (train seeds), v6 intact with the nerve-cord touch route
.venv/bin/python tools/run_brain_body_crawl.py --fit $R/joint_v6_touch/fit_intact.json --seeds 0 1 2 3 \
  --conditions head_touch --forward-current-a 1.4e-10 $B --vnc-touch --pair1-tau-s {4,2,1.5,1,0.5} --out ...
# v7: fits and stages 1-4
.venv/bin/python tools/run_shuffle_control.py --tag joint_v7_orn \
  --fit-args "--generations 80 --free-signs 30 --free-mdn-input-signs 40 --free-touch-path-signs 80 \
    --free-pdm-path-signs 40 --motor-targets --pdm-targets --freeze-classes sensory,PN,KC,MBON,MBIN,MB_FB_FF \
    --freeze-init-signs --reward-contrast --bg-hz 100 --bg-mv 6 --orn-bg-hz 265 --strict-laterality --workers 4" \
  --init $R/joint_v6_touch/fit_intact.json --shuffle-init "$R/joint_v6_touch/fit_{k}.json" --bridge-args "$B" --workers 2
# stages 5-6 (existing outputs are skipped)
.venv/bin/python tools/run_shuffle_control.py --tag joint_v7_orn --intact-fit $R/joint_v7_orn/fit_intact.json \
  --shuffle-fit "$R/joint_v7_orn/fit_{k}.json" --bridge-args "$B --pair1-tau-s 2" --workers 2
# brain-route-only head touch and forward cut for the scorecard
.venv/bin/python tools/run_brain_body_crawl.py --fit $R/joint_v7_orn/fit_intact.json --seeds 100 ... 109 \
  --conditions forward_cut head_touch --forward-current-a 2e-10 $B --pair1-tau-s 2 \
  --out $R/joint_v7_orn/crawl_intact_reflex.json
.venv/bin/python tools/build_l1_scorecard.py
```
