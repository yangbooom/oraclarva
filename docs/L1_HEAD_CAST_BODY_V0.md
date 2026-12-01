# L1 head casts: cast body and nerve-cord cast generator (v0)

Follows `L1_NERVE_CORD_TOUCH_ORN_REST_M4_V0.md`, whose "Next" section found two gaps:

- The brain does not generate casts.
- A stopped body bent only about ±4° under steering-relay drive.

This step makes the body able to cast and adds a neural cast generator in the nerve cord, gated by the brain's PDM-DNs.

## Why the stopped body did not bend

Probes on a stopped body (no crawl drive, test drive to the left steering relays) showed three causes:

1. **The muscle state latches.** In the axial-v1 muscle model, one motor-neuron spike sets the excitation to `muscle_event_excitation` = 1500, which decays with τ ≈ 0.25 s. The target activation therefore stays at 1 for about ln(1500) × 0.25 ≈ 1.8 s after a single spike. This is how one spike per wave produces a full segment contraction during crawling. When the drive switches sides, though, the first side stays contracted, and the head returns to straight.
2. **Stray spikes on the other side.** A shortening-triggered forward-wave fragment, or the brain's ongoing steering-DN activity, makes the opposite motor neurons fire a few times. Because of the latch, each of these spikes contracts that side fully.
3. **The bend was measured too narrowly.** The earlier ±4° compared node 0→2 with node 2→6. With the standard body bend used below (head→midpoint against midpoint→tail), the same drive gave up to 23°.

## Changes

All of these are off by default, so the v1 body and every earlier result are unchanged. The full test suite passes.

- **Crossed relaxation** (`steering.py`, `axial.py`): a cast-neuron spike relaxes the opposite A1–A3 hemisegments. Parameters: `contralateral_relaxation_s_1` (relaxation rate, 10 s⁻¹) and `contralateral_relaxation_tau_s` (decay, 0.3 s). Unlike the existing segmental GDL relaxation, this one also clears the residual excitation, so the latch can be released. It stands in for an unidentified crossed inhibitory premotor neuron.

  The first version was driven by every steering premotor spike, and it erased crawling. On train seed 0 with a 10 s gradient run, forward displacement was 4.5 µm with this relaxation alone, against 754 µm with the gain change alone. The relaxation is therefore driven by the cast neurons only.
- **Nerve-cord cast generator** (`BilateralSteeringCircuit`, `cast_generator`): two LIF interneurons, `cast:left` and `cast:right`, with:
  - mutual inhibition;
  - spike-frequency adaptation (a slow self-inhibitory trace, τ 1 s);
  - a tonic gate: brain PDM-DN spikes feed a slow trace (τ 0.5 s) that excites both neurons;
  - same-side input from the brain steering DNs (`lv dVNC to T3+A1`), which breaks the symmetry and lets the odor bias the direction;
  - output: excitation of the same-side steering relay and inhibition of the opposite relay.

  Turning is generated in the thoracic and anterior nerve cord (Berni et al. 2012; Berni 2015, L1), which is why the generator sits there. The neurons themselves are reduced and unidentified, in the same way as the Pair1 and GVLI gates. SEZ-DN1 cannot be used as the gate because no neuron of that name exists in this L1EM snapshot, so PDM-DN is used.
- **`cast_body_config()`**: the v1 steering body plus the elements above, with `active_curvature_gain` raised from 0.11 to 0.18.
- **`tools/run_brain_cast.py`**: the brain-driven cast test. `run_brain_odor_navigation.py` and `run_learned_navigation.py` gain a `--cast-body` option.

## Reference data (stage checked)

| Quantity | Value | Stage | Source |
|---|---|---|---|
| Head-sweep definition | starts when bend > 20°, ends when bend < 10° or changes sign | L2 | Gershow et al. 2012 |
| First head-sweep size | 53 ± 1° (warming), 57 ± 1° (cooling) | L2 | Lahiri et al. 2011, Table 1 |
| Head swings | 45° is "significantly below the mean size of head swings" | L1 | Luo et al. 2010 |
| Head sweeps per turn | mean about 1.5 | L1 | Luo et al. 2010 |
| Lateral head oscillation | about 0.3 Hz | L3 | Wystrach et al. 2016 |

There is no measured L1 value for sweep frequency or duration.

## Parameter setting (stopped body; MODEL_FITTED)

| Curvature gain | Sweep amplitude (alternating drive, 1.65 s per side) |
|---|---|
| 0.11 (v1) | ±30–34° |
| 0.15 | ±43–47° |
| **0.18** | **±52–57°** |
| 0.22 | ±64–69° |

The generator was tuned with a circuit-only grid:

- With the gate driven (PDM-DN near 100 Hz), the two neurons fire about 100 Hz in total and switch sides about 0.65 times per second, i.e. a 0.3 Hz cycle.
- At the resting PDM-DN rate (about 2 Hz) they are silent.

On the stopped body, PDM-DN-like gate input gave alternating casts of ±40–58°, one side about every 1.5 s. Without crossed relay inhibition, stray relay spikes from the steering DNs cancelled the bend; the remaining A1 left-right difference was about 0.05.

## Brain-driven results

Settings: v7 intact fit, cast body, steering 4e-10 A, forward 2e-10 A, MDN 1.5e-10 A (the v7 selections). Runs last 20 s. Windows are 0–8 s (before) and 8–16 s (during). Train seeds 0–3 were used only for checks; the table shows held-out seeds 100–109. The pass rule ("alternating" = at least two side changes between head sweeps during PDM-DN activation, in ≥ 8 of 10 runs) was fixed before the held-out run.

| Condition (held-out, n = 10) | Sweeps/min before → during | Sweep peak, median | Runs alternating | Path, µm per 8 s, before → during |
|---|---|---|---|---|
| Spontaneous (no odor) | 7.5 → 15 | 32.7° | 0 | 632 → 708 |
| PDM-DN at 100 Hz, 8–16 s | 7.5 → 45 | 44.7° | **10** | 632 → **331** |
| Same, cast neurons silenced | 7.5 → 7.5 | 29.5° | 0 | 632 → 700 |
| Odor (field 0.5) drops to 0 at 8 s | 3.75 → 7.5 | 29.3° | 1 | 640 → 700 |

- PDM-DN activation makes every held-out larva cast left and right while it slows down. The path halves, and no explicit stop circuit is involved, because this body has no SEZ-DN1 relay. Silencing the two cast neurons removes the alternation, so the casts come from the generator and not from the steering DNs.
- Sweep peaks of about 45° sit at the L1 lower bound (Luo 2010: mean swings well above 45°) and below the L2 first-sweep size of 53–57°. Sweeps last about 1.3 s here, shorter than the 1.65 s used to set the gain, so they do not reach full amplitude.
- **Not connectome-specific.** All three block-shuffled networks also give 10/10, with peaks of 41–44° and paths that halve. PDM-DN is driven from outside and the generator is in the body, so the brain wiring plays no part in this row.
- An odor decrease barely raises casting, because the fitted PDM-DN has no odor-OFF response (see the ORN-rest write-up).

### Navigation and M4 with the cast body

All of these use held-out seeds 100–109 and the networks' v7 selections (steering 4e-10 A; learning η and DA threshold per network). The cast body was fixed on stopped-body probes and the literature before these runs, and nothing was reselected on them.

| Test | v1 body | Cast body | Shuffles 1 / 2 / 3 (cast body) |
|---|---|---|---|
| Turns toward odor (runs of 10) | 9, p = 0.049 | **8, p = 0.014** | 4 / 4 / 1 |
| M4: learned preference changes navigation (seeds of 10) | 6, p = 0.49 | **10, mean +115.5 µm, p = 0.002** | 6 / 1 / 4 |
| M4, cast neurons silenced | – | 9, mean +103.3 µm, p = 0.014 | – |

- **M4 now passes and is connectome-specific.** No shuffle reaches 8, and the shuffle mean is 3.7.
- **What causes it: the larger curvature gain, not casting.** With both cast neurons silenced, M4 stays at 9/10, and most per-seed scores are identical. During the odor runs PDM-DN is low, because odor lowers it, so the generator is almost silent. What changed is how much the body turns for a given left-right difference in the steering DNs. With gain 0.11, the learned left-right difference was too small to move the body reliably. With 0.18, which was set to the measured head-sweep size, it does.
- **The larval mechanism is not reproduced.** In larvae, memory acts on turn rate and on accepting head casts (Schleyer et al. 2015). Here it acts through the continuous left-right steering comparison. A model that carries memory through casts needs PDM-DN, or another gate, to respond to the learned odor value and to odor decreases.
- Crawling forward is unchanged: 1534–1628 µm per 20 s, against about 1680 µm with the v1 body.

### Scorecard (v7 + cast body)

16 pass, 1 fail, 0 not built. The new head-cast row passes but is not connectome-specific (shuffles 10/10). M4 moves from fail to pass and is connectome-specific. The remaining fail is "Odor decrease raises PDM-DN" (3/10).

## Limits

- The curvature gain also acts while crawling. That is why navigation and M4 change (above).
- The generator and the crossed inhibition are reduced, unidentified neurons. Their numbers are fitted to amplitude and frequency, not measured in L1.
- The fit does not give PDM-DN an odor-OFF response, so an odor decrease does not by itself raise casting (see the ORN-rest write-up).
- Spontaneous sweeps (7.5–15 per minute, peaks of about 30°) come from steering-DN noise and are below the 20° threshold most of the time. There is no L1 reference value for the spontaneous sweep rate.

## Next

- An odor-OFF and learned-value input to the cast gate (PDM-DN or another DN), so that casting, and accepting a cast, carry chemotaxis and memory as in larvae.
- Stop during casts: the PDM-DN → SEZ-DN1 relay exists only in the crawl body (`run_brain_body_crawl.py --sez-current-a`). The cast body slows down but does not stop.

Follow-up: `L1_RUN_TURN_CHEMOTAXIS_V0.md` (PDM-DN input gain, stop during casts, crossed inhibition in the steering relays, run/turn analysis against papers).
