# Oraclarva 연구 인수인계 · 2026-12-27

목표는 실제 초파리 L1 유충 연결체에서 감각·운동·학습·적응 행동이 창발하고 모바일에서 실시간 작동하는 디지털 생명체다. **공식 단일 설정 채택은 아직 없으며 미사용 시드(> 5)는 엄격히 잠금 상태다(`pilot < 80%`).**

## 인수 시 확인할 것

- [현재 상태](STATE.md) → [최종 판정과 운영 규칙](LOOP_PROMPT.md) → [4트랙 운영](FOUR_TRACKS.md) 순서로 읽는다. [12월 23일 인계본](HANDOFF_2026-12-23.md)은 이력용이다.
- [Step 98](../data/validation/research_step98.json)(`fit_sha256=e2e6a1d5...`)은 불변 실험 기준이다. 훈련 시드 0–5만 사용했다. 반복 조건을 독립 개체로 세지 않는다.
- 시뮬레이션은 전체 최대 6워커를 지킨다. 한국어 표로 보고한다.
- 데이터 업로드, 외력 주입, 행동 지름길, 뇌↔몸 규칙 기반 행동 제어, 결과 확인 후 기준 변경, 비인가 외부 도구·AI 에이전트 명칭 표기를 금지한다.
- 현재 `brain_fit_v36_sym_anchor`(`BR;L<->R` 상동 별칭 + `--symmetrize-all-homologs` + `--protect-pdm-anchors` + `thr=6.8` + `--retention-screen`) 적합이 백그라운드에서 진행 중이며 `data/local/.../brain_fit_v36_sym_anchor/`만 사용한다.

## 4트랙 현황 (M1–M4 Wave 1 동기화)

| 트랙 | 현재 달성 수준 | 이번 체크포인트 성과 (M1–M4 Wave 1) | 핵심 병목 | 다음 실험 |
|---|---|---|---|---|
| [A 운동](TRACK_A.md) | `draft1_v34_sm30_gc68_adapt55_cs0` **크롤 6/6 보폭(`164.3 µm`), 6/6 주기(`5.01 s`), 6/6 수축**; `sm_30` 5/6(`146.7 µm`) | M2(`seed1_diag`)로 캐스트 이완·전방 미끄러짐·SEZ-DN1(5008 ms 잠금) 분리; M4 `sm_30`·`sm27_v24_dal_g65`·`draft1`에서 A2 수축 6/6 및 보폭 회복 | `cs0`/`adapt55` 적용 시 화학주성 회귀, 반대로 `sm_30`에서는 시드 1 보폭 `97.47 µm` 잔존 | 단일 통합 후보에서 크롤 `≥5/6`·수축 `6/6`과 화학주성·선호 동시 유지 |
| [B 행동·학습](TRACK_B.md) | `sm_30` 화학주성 **전 항목 통과**(`H1=0.516, P1=6/6, L1=9/12`); `sm27_v24_dal_g65`·`sm27_v34_trilr_g72` 터치 **6/6** | M1 `keystone_gradient` 384/384 기각(`4 passed`); `unified_v34_sm30_gc72_cs10` retention s0 양측 `+90.94/+23.68 µm`(Odor A `2/2`), 6시드 `fictive_punishment=[+67.43, +32.49]`(4/6·4/6), `off=0`; `draft1` `s3` 선호 4/4 양수 | 6시드 4-대비 선호 `joint < 5/6` (`paired=[-43.36, +43.96]`, 3/6·4/6) 및 단일 설정 동시 통과 미완 | `v36_sym_anchor` 완료 후 Wave 2 통합 평가(크롤·터치·화학주성·선호·유지) |
| [C 모바일](TRACK_C.md) | 호스트 `KTVSBM` **`0.5961 ms/tick`**, 비동기 **`0.9996x`**, 6/6 120초 **`0.0 µm`** parity(`170 passed`) | M4 `--native-accel`(`liboraclarva_m4_accel`) **`0.0` / `≤1.14e-13 µm`** 정합, 20초 판독 **~18배** 가속, `_PREF_TRAIN_CACHE` 4배 | 호스트 환경 Android SDK/NDK/MuJoCo Android/adb 미설치로 APK 조립·실기기 GL 미검증 | Android SDK/NDK 환경 확보 후 실기기 `benchmark_android_research.py` 및 APK 검증 |
| [D 검증](TRACK_D.md) | `m5_gate_audit.py`·`m4_connectome_audit.py`·`m4_candidate_eval.py` 구축(`52 passed`) | M1 `384/384` 정합(`0.0 µm`), M4 상동 부호 대칭 적합, 6워커 Track D 가속 검증, 미사용 시드(`>5`) 코드 잠금 | 통합 후보 6시드 파일럿 `<80%`로 미사용 시드 잠금 유지; §9 목표 및 셔플 1–3 최종 대조 대기 | 단일 후보 파일럿 `≥80%` 도달 시 사전 등록 후 M5 본 시험 및 `track-d` 실행 |

## 오프라인 검증 및 쇼케이스 경로 (시뮬레이션 0회)

```sh
export PYTHONHASHSEED=0 PYTHONPATH=tools:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
.venv/bin/python tools/keystone_gradient_score.py
.venv/bin/python tools/m5_gate_audit.py --check-step98 --mode pilot
.venv/bin/python tools/m4_sensorimotor_screen.py --dry-run
.venv/bin/python tools/m4_candidate_eval.py --candidate-id dryrun_audit --stage all --dry-run
.venv/bin/python -m pytest -q tests/test_m5_gate_audit.py tests/test_m4_harness.py
```

- **모션 쇼케이스:** `videos/00_oraclarva_showcase_all.mp4`, `01_crawl_peristalsis.mp4`, `02_touch_escape_recovery.mp4`, `03_chemotaxis_odor_navigation.mp4`, `04_learned_preference.mp4`, `videos/larva_motion_viewer.html` ([안내](../videos/README.md)). 모두 실제 L1EM + MuJoCo 13-노드 `.npz` 궤적으로 렌더링했다.
- **거버넌스 확인:** Step 98 기준(`research_step98.json`, `fit_sha256=e2e6a1d5...`) 및 `data/local/` 비공개 경계를 유지하며, 모든 검증·후보 평가는 훈련 시드 0–5만 사용했다(미사용 시드 `> 5` 잠금 유지).
