# 현재 상태 (루프 시작점)

1쪽 이내로 유지한다. 단계가 끝날 때마다 덮어쓴다. 상세 기록은 `docs/L1_MUJOCO_BODY_V1.md`(아래 step 번호로 검색).
마지막 갱신: 2026-12-15, step 51 (PR #72)과 step 52 첫 확인.

## 완료 기준과 현재값

크롤 기준 데이터는 Greaney 2026 (사용자 결정, 2026-12-14). 크롤은 이제 뇌를 연결한 상태로 잰다(`tools/run_brain_crawl.py`, 균일장, 120 s).

| 항목 | 목표 | step 47 설정 | 통합 후보 (학습 시드 파일럿, 시험 아님) |
|---|---|---|---|
| 크롤 주기 | 3.75–6.12 s | 5.0 s | 5.0 s |
| 크롤 보폭 | 140–179 µm | 66 µm (120 s, 첫 판독법) | 151 µm, 시드 4/6 |
| 체절 수축 A1–A6 | 39–54% | 37–40% (같은 실행) | 42–49%, 시드 6/6 |
| 터치 | 후진 ≥5, 재개 ≥5, 자발 ≤2, MDN 절제 ≤2 (각 10회) | 별도 설정으로 통과 (touch_v10) | 후진 5/6, **재개 2/6**, 자발 0/6, 절제 0/6 |
| 화학주성 H1 / P1 / L1 | > 0.15 / ≥ 5/6 / ≥ 9/12 | 0.227 / 6/6 / 7/12 (새 시드) | NI 0.296 / 미측정 / 8/18 |
| 학습한 선호 (M4) | 시험 전에 등록 | MuJoCo 몸에서 미시험 | 미시험 |

통합 후보 = step 47 설정 + 앞방향 지연 0.47 s, 뇌→A6 전류 1.5e-10, hold 0.25, gate 0.8e-11, Pair1 τ 2 s. **화학주성 값은 이 후보가 아니라 지연 0.53 s, 전류 2e-10, Pair1 4 s에서 잰 것이다.** **채택한 것은 없다. 새 시드 시험도 하지 않았다.**

## 병목

1. **뒤로 미끄러짐이 보폭을 깎는다.** 체절 경계의 주기당 후퇴가 뇌 없이 56 µm, 뇌 연결 시 21–58 µm(실측 5.5, 시드 2개). 지면 파라미터로는 풀리지 않았다(98–131 µm).
2. **지금의 레버는 서로 맞바꾸기다.** 뇌→A6 전류를 낮추면 A6 수축은 44%로 좋아지지만 보폭이 146 → 131 → 113 µm로 준다. 지연을 0.47 s로 줄이면 보폭은 151 µm로 돌아오지만 파동이 1.8–2.0체절/초로 실측(약 1.5)보다 빠르다. 체절 간 지연만 보면 0.55–0.59 s가 맞다.
3. **캐스트가 보폭을 깎는다.** 휨 유지 때문이며, hold 0.25가 회전량을 거의 유지하면서 대부분 되돌린다.
4. **180° 회전.** 보폭이 늘어도 나아지지 않았다(180° 출발 2/6).

## 시도한 레버

| 레버 | 결과 |
|---|---|
| 속도: 쓰지 않는 힘 계산 생략 (PR #71) | 2.6배 빨라짐, 결과 동일 |
| 체절 수축 부족 (예전 병목 2) | 틀린 진단. 몸만 47–54%, 뇌 없는 크롤 46–50% |
| 지면 파라미터, 수축 시간 늘리기 | 기각 |
| 앞방향 지연 단축 | 보폭에 유효. 보폭을 보고 맞춘 보정값이며 예측이 아님 |
| 캐스트 빈도만 낮추기 | 기각 (분당 2–6회여도 98–113 µm) |
| hold 0.25 | 크롤에 유효 |
| 뇌→A6 전류 낮추기 | 수축은 좋아지고 보폭은 나빠짐 |
| 근육 흥분 짧게 (1500 → 150, step 52) | 후퇴는 28–35 → 22–23 µm로 줄지만 보폭도 122/137 → 100/101 µm로 줄어 보폭 레버로는 기각. A6 수축은 좋아짐 |
| Pair1 τ 2 s (화학주성 설정에 빠져 있었음) | 터치 재개 2/6 → 4/6. 단 전류 1.5e-10과 지연 0.47 s로 바꾸면 다시 2/6 |
| 캐스트 조절 (44, 46–50) | 정체. 크롤이 통과하기 전에는 다시 하지 않는다 |

## 다음 행동

1. 지연·전류·hold 조정은 그만한다. 캐스트가 가장 많은 시드 1은 모든 조건에서 보폭 미달(97–127 µm)이다. 뒤로 미끄러짐의 원인을 몸과 신경에서 찾는다. 남은 후보: 꼬리 고정(A7 이하가 모델에 없음. 뇌 없는 시험에서 보폭 +10–28 µm).
2. 크롤이 새 시드에서 통과할 확률이 80% 이상이면 사전 등록하고 시험한다. 기준: 실행의 5/6 이상이 보폭 범위 안, 모든 체절 수축 41% 이상.
3. 그 설정으로 터치와 화학주성 파일럿을 다시 잰다.

## 재현 정보

- 새 시드는 136부터. 학습 시드는 0–7. 132–135까지는 사용함.
- 기본값이 바뀌어서 예전 실행을 재현하려면 `--neural-muscle-identity v1`(step 41 이전), `--mujoco-param compression_relaxation=1`(step 45 이전)이 필요하다.
- `run.sh`는 git에 없는 `data/local/` 아래에 있다. 터치: `.../mujoco_v1/touch_v10/run.sh`, 화학주성: `.../mujoco_v1/chemo_v19/run.sh`.
- step 47 설정 (`tools/run_brain_chemotaxis.py`, fit `joint_v7_orn/fit_intact.json`, `PYTHONHASHSEED=0`, gradient 100):

```
--pdm-input-gain 12 --cast-body --steering-current-a 0 --steering-crossed-inhibition-a 4e-10 --cast-steering-input-a 0 --sez-current-a 9e-10 --mdn-current-a 1.5e-10 --forward-current-a 2e-10 --transducer-hz 48000 --transducer-beta 1 --transducer-tau-s 1 --transducer-inhibition 0.05 --body-engine mujoco --pdm-tonic-tau-s 2 --pdm-tonic-fraction 2 --cast-tonic-fraction 0 --mujoco-param adhesion_n_per_node=1e-5 --mujoco-param ground_stick_force_n=7e-6 --mujoco-param drag_backward_n_s_per_m=1.0 --mujoco-param drag_forward_n_s_per_m=1.0 --mujoco-param drag_lateral_n_s_per_m=1.0 --mujoco-param swing_traction_fraction=0.1 --thoracic-homolog T2 T3 --thoracic-forward-wave --axial-param shortening_sensor_bilateral_min=1 --turn-hold-current-a 2e-10 --turn-hold-fraction 0.5 --turn-hold-shift 1 --turn-hold-model lif --cast-background-hz 200 --cast-background-current-a 5e-11 --gate-current-a 1.0e-11 --cast-background-balanced
```
- 통합 후보는 위 설정에서 `--turn-hold-fraction 0.25 --gate-current-a 0.8e-11 --forward-current-a 1.5e-10 --axial-param forward_intersegmental_delay_s=0.47 --axial-param pair1_gate_tau_s=2`로 바꾼 것이다. 파일럿 스크립트: `.../mujoco_v1/crawl_v51/`.
