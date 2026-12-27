# Oraclarva

**An on-device, connectome-driven digital Drosophila L1 larva.**  
Sensory fields enter a spiking `L1EM` connectome (`3,066` neurons, `110,492` sparse synapses), propagate through descending pathways (`PDM-DN`, `MDN`, `dVNC`, bilateral steering) into LIF steering/hold and segmented axial/thoracic motor circuits, and drive a 13-node soft-body **MuJoCo v1** organism whose physical deformation feeds back to mechanosensory and olfactory receptors.

> **Current Governance Posture:** Experimental **Step 98** ([`data/validation/research_step98.json`](data/validation/research_step98.json)) is the immutable reference baseline (`training seeds 0–5` only). **No single unified configuration is officially adopted yet, unseen validation seeds (`> 5`) remain strictly LOCKED** (`pilot readiness < 80%`), and on-device Android APK execution/GL rendering remain pending local SDK/NDK setup.

See [`docs/STATE.md`](docs/STATE.md), [`docs/HANDOFF.md`](docs/HANDOFF.md), [`docs/FOUR_TRACKS.md`](docs/FOUR_TRACKS.md), and [`docs/LOOP_PROMPT.md`](docs/LOOP_PROMPT.md) for full details and rules.

---

## Causal Contract & North Star Architecture

```text
environment (odor / touch / substrate)
  -> ORN & mechanosensory transduction (adaptation + background thinning)
  -> L1EM connectome (3,066 neurons, KC->MBON DAN-gated plasticity)
  -> descending pathways (PDM-DN, MDN, dVNC, bilateral steering)
  -> LIF steering / TurnHoldCircuit / thoracic & A1–A6 axial cord
  -> 460 Maxwell muscle fibers -> 13-node MuJoCo v1 body physics -> next sensory sample
```

No behavioral shortcuts (`if food: turn_left()`), external force injections, or rule-based brain-to-body overrides are permitted. All research approximations and fitted gains are explicitly tracked against [`oraclarva.research_baseline`](src/oraclarva/research_baseline.py).

---

## 4-Track Checkpoint Summary (M1–M4 Wave 1)

| Track | Milestone & Verified Metrics | Status / Pending Gate |
|---|---|---|
| **A · Locomotion** ([`TRACK_A.md`](docs/TRACK_A.md)) | **M2 (`seed1_diag`):** Isolated cast relaxation (`10 s⁻¹`), anterior pad slip, and `SEZ-DN1`→`A5` `5008 ms` lock.<br>**M4 Wave 1:** `sm_30` (`cpp_parity_ready: true`) `crawl 6/6` period (`5.10 s`), `5/6` stride (`146.7 µm`), `6/6` contraction; `sm27_v24_dal_g65` `5/6` stride (`156.1 µm`); **`draft1_v34_sm30_gc68_adapt55_cs0` passes all 3 crawl metrics `6/6`** (`5.01 s`, **`164.3 µm`**, `6/6` contraction, Seed 1 `92.1 → 165.0 µm`). | `draft1` regressed on chemotaxis (`H1=0.0091`); unified single-config crawl + chemo + preference pending Wave 2. |
| **B · Behavior & Learning** ([`TRACK_B.md`](docs/TRACK_B.md)) | **M1 (`keystone_gradient`):** 384/384 cut trials (`0.0 µm` intact parity, `4 passed`); hypothesis refuted (`paired 1/6`, `adjusted 1/6`).<br>**M4 Wave 1:** **`sm_30` passes Step 39 chemotaxis** (`all_pass: true`, `H1=0.516`, `P1=6/6`, `L1=9/12`) + `touch_v5` pilot (`4/6` bk, `4/6` rs); **`sm27_v24_dal_g65`** (`6/6` bk `-152.1 µm`, `6/6` rs `+193.2 µm`, `0/6` sp/les) & **`sm27_v34_trilr_g72`** (`6/6` bk `-143.8 µm`, `6/6` rs `+191.75 µm`, `0/6` sp/les) hit `6/6` touch; `brain_unified_v34_sm30_gc72_cs10` retention `s0` `+90.94/+23.68 µm` (Odor A `2/2`) & 6-seed `preference` `fictive_punishment=[+67.43, +32.49]` (`4/6, 4/6`), `paired=[-43.36, +43.96]` (`3/6, 4/6`), `learning_off=0`; `draft1` `s3` `4/4` positive preference. | 6-seed 4-contrast `joint` preference `< 5/6`; `brain_fit_v36_sym_anchor` (`BR;L<->R` homolog alias, `--symmetrize-all-homologs`, `--protect-pdm-anchors`, `thr=6.8`) running ahead of Wave 2. |
| **C · Mobile C++/JNI** ([`TRACK_C.md`](docs/TRACK_C.md)) | **M3 `KTVSBM` Host C++/JNI:** **`0.5961 ms/tick`** (`1.678x` real-time on `IndexedLive`), **`0.9996x`** async 60 Hz pacing (`SquareLive`, P95 lag `5.760 ms`, `0` missed slots), **`6/6` seeds `120 s` `0.0 µm` exact parity** (`170 passed`).<br>**M4 `--native-accel` (`liboraclarva_m4_accel`):** **`0.0` / `<= 1.14e-13 µm`** parity vs Python, **~18x** speedup on `20 s` probes (`28m49s` for 6-seed preference), `4x` `_PREF_TRAIN_CACHE`. | Host macOS arm64 verified; **Android SDK / NDK / MuJoCo Android / adb** missing on host, so APK build & on-device GL/FPS remain unverified. |
| **D · Validation & Gates** ([`TRACK_D.md`](docs/TRACK_D.md)) | Connectome causal-path audit (`m4_connectome_audit.py`), bilateral homolog symmetry fitting (`m4_brain_fit.py --tie-pairs`), 6-worker Track D acceleration, and offline North Star gate verifier (`tools/m5_gate_audit.py`, **`52 passed`** with `tests/test_m4_harness.py`). | Unseen seeds (`> 5`) strictly **LOCKED** until a single config hits `>= 80%` pilot readiness + formal `docs/` pre-registration; full `shuffle1..3` / §9 validation pending Wave 2 candidate. |

---

## Motion Showcase (`videos/`)

All showcase videos and the offline interactive viewer in [`videos/`](videos/README.md) are rendered directly from stored `L1EM` + MuJoCo 13-node `.npz` trajectories (no synthetic sine waves):

- [`videos/00_oraclarva_showcase_all.mp4`](videos/00_oraclarva_showcase_all.mp4) — Combined 4-scene highlight reel (~40 s, H.264 1280x720 30 fps)
- [`videos/01_crawl_peristalsis.mp4`](videos/01_crawl_peristalsis.mp4) — Seed 1 peristalsis before/after (`92.1 → 165.0 µm` stride, casts `63 → 1`, `1,471 → 3,340 µm` over 120 s)
- [`videos/02_touch_escape_recovery.mp4`](videos/02_touch_escape_recovery.mp4) — Head touch (`12.0–12.5 s`) → MDN escape reversal (`-121.0 µm`) → forward recovery (`+388.2 µm`)
- [`videos/03_chemotaxis_odor_navigation.mp4`](videos/03_chemotaxis_odor_navigation.mp4) — `180°` down-gradient start → head sweep (`81°` peak) → full U-turn alignment (`<30°`)
- [`videos/04_learned_preference.mp4`](videos/04_learned_preference.mp4) — Mirrored `±Y` odor gradient preference after `A+` conditioning (`+203.9 µm` vs `-191.9 µm`)
- [`videos/larva_motion_viewer.html`](videos/larva_motion_viewer.html) — Self-contained offline HTML5 Canvas player with speed (`0.5x–8x`), scrubbing, Follow-Cam, and segment labels

---

## Quick Start & Verification Commands

> **Data Boundary Note:** Raw third-party connectome snapshots and simulation artifacts live strictly in gitignored `data/local/` and are never committed or redistributed. Offline unit/gate tests run with `0` simulations and do not require `data/local/` archives.

Requires Python 3.11+ (`.venv` recommended):

```bash
python -m venv .venv
. .venv/bin/activate
python -m pip install -e '.[test]'
```

### Offline Governance, Harness & Gate Checks (0 simulations)

```bash
export PYTHONHASHSEED=0 PYTHONPATH=tools:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1

# M4 harness & M5 North Star gate audit unit tests (52 passed)
.venv/bin/python -m pytest -q tests/test_m5_gate_audit.py tests/test_m4_harness.py

# Verify Step 98 immutable baseline & pilot gate status
.venv/bin/python tools/m5_gate_audit.py --check-step98 --mode pilot

# Dry-run single-config evaluator & sensorimotor screen
.venv/bin/python tools/m4_sensorimotor_screen.py --dry-run
.venv/bin/python tools/m4_candidate_eval.py --candidate-id dryrun_audit --stage all --dry-run

# M1 Keystone gradient offline scorer & unit tests (4 passed; requires local valence10 data for CLI)
.venv/bin/python -m pytest -q tests/test_keystone_gradient.py
```

### Host C++ / JNI Parity & Mobile Verification (Track C)

```bash
# Host mobile core, plasticity, and Android bridge unit suites (requires local bundles for full parity runs)
PYTHONHASHSEED=0 PYTHONPATH=tools:src OPENBLAS_NUM_THREADS=1 .venv/bin/python -m pytest -q \
  tests/test_mobile_*.py tests/test_android_*.py tests/test_indexed_*.py

# Optional native acceleration shared library build check
PYTHONHASHSEED=0 PYTHONPATH=tools:src .venv/bin/python tools/export_mobile_accel.py --help
```

### Key Documentation

- [`docs/STATE.md`](docs/STATE.md) — Concise 1-page current 4-Track status & lock posture
- [`docs/HANDOFF.md`](docs/HANDOFF.md) — Operational handoff, Wave 1 metrics, and offline verification paths
- [`docs/FOUR_TRACKS.md`](docs/FOUR_TRACKS.md) — Parallel A/B/C/D track protocol & M4→M5 governance entrypoints
- [`docs/LOOP_PROMPT.md`](docs/LOOP_PROMPT.md) — Master completion criteria (`1..6`) and research invariants
- [`docs/TRACK_A.md`](docs/TRACK_A.md) · [`docs/TRACK_B.md`](docs/TRACK_B.md) · [`docs/TRACK_C.md`](docs/TRACK_C.md) · [`docs/TRACK_D.md`](docs/TRACK_D.md) — Detailed per-track experimental logs and pre-registrations

---

## Non-goals & Historical Context

- **Non-goals:** claiming consciousness or a complete mind upload; hiding missing anatomy behind behavior trees or learned control policies; treating anatomical connection count alone as functional proof; or tuning against visual appearance without neural and behavioral validation.
- The original research plan is preserved in [`Drosophila Larva Whole-Brain Emulation Project.md`](Drosophila%20Larva%20Whole-Brain%20Emulation%20Project.md) as historical project context.
