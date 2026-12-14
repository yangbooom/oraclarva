# 현재 상태 (루프 시작점)

1쪽 이내로 유지한다. 단계가 끝날 때마다 덮어쓴다. 상세 기록은 `docs/L1_MUJOCO_BODY_V1.md`(아래 step 번호로 검색).
마지막 갱신: 2026-12-14, step 50까지 (PR #69).

## 완료 기준과 현재값

크롤 기준 데이터는 Greaney 2026 (사용자 결정, 2026-12-14). Heckscher 2012는 참고로만 적는다.

| 항목 | 목표 | 현재 | 판정 |
|---|---|---|---|
| 크롤 주기 | 3.75–6.12 s | 약 5 s | 통과 |
| 크롤 보폭 | 140–179 µm | 87–88 µm, 120 s 동안 유지 (뇌 없이, step 45) | 미달 |
| 체절 수축 A1–A6 | 39–54% | 31–37% (step 45 이전 몸에서 측정, 재측정 필요) | 미달 |
| 터치 | 후진 ≥5, 재개 ≥5, 자발 ≤2, MDN 절제 ≤2 (각 10회) | 8 / 7 / 0 / 1 (touch_v10) | 통과, 단 아래 주의 |
| 화학주성 H1 평균 NI | > 0.15 | 0.227 (step 47) | 통과 |
| 화학주성 P1 | ≥ 5/6 | 6/6 (step 47) | 통과 |
| 화학주성 L1 | ≥ 9/12 | 7/12 (step 47) | 미달 |
| 학습한 선호 (M4) | 시험 전에 등록 | 예전 몸: 10/10 통과했으나 추진력 부작용이 섞였고, 교정 후 4/10. MuJoCo 몸에서는 미시험 | 미달 |

**주의: 터치와 화학주성은 서로 다른 설정으로 통과했다.** 터치 설정에는 cast body와 turn hold가 없다. 완료하려면 한 설정으로 모두 통과해야 한다.

## 병목

1. **속도:** 120 s 폐루프 실행 하나에 약 20분. 결과는 전부 끝나야 저장된다. 후보는 `mujoco_body.py`의 `_passive`, `_update_ground`(매 스텝 파이썬 반복문). 아직 프로파일링하지 않음.
2. **체절 수축:** 압축 강성 0.3을 맞출 때는 49–52%였는데, 지면(접착, stick)을 바꾼 뒤의 몸에서는 이상적인 시험 파형도 33–39%에 그친다. 따라서 신경 구동만으로는 목표에 닿지 않는다.
3. **180° 회전:** 매번 옳게 캐스트해도 100 s에 137°라서 시간상 한계 근처다. 보폭이 늘면 빨라질 것으로 보지만 아직 가설이다.

## 시도한 레버

| 레버 | 결과 |
|---|---|
| VL1 운동뉴런 추가 (41), 압축 완화 끄기 (45) | 채택 |
| 캐스트 조절: 평균 0 노이즈 (44, 47) | 47의 설정이 최선. 채택은 안 함 |
| 캐스트 조절: 적응 문턱 (46, 48a), 조향 편향 (48b), 개체별 보정 (50) | 개선 없음. 46과 48은 표본이 작음 |
| hold 강도 0.25 / 0.75 (49) | 개선 없음 |
| 활성 파형만 바꾸기 (41b) | 보폭은 135 µm로 늘지만 수축은 33–38%라 근거 부족으로 제외 |

캐스트 조절은 정체 상태다. 보폭이 바뀌기 전에는 다시 하지 않는다.

## 다음 행동

1. 프로파일링 후, 결과가 같다는 테스트를 두고 2배 이상 빠르게 만든다. 실행별로 바로 저장하게 한다.
2. 지금 몸에서 체절 수축을 120 s 동안 다시 잰다.
3. 수축이 50%에서 35%로 줄어든 원인을 몸만으로 가른다. 가설: 지면 저항. 지면 힘을 낮춰도 수축이 35% 근처면 기각.

## 재현 정보

- 새 시드는 136부터. 학습 시드는 0–7. 132–135까지는 사용함.
- 기본값이 바뀌어서 예전 실행을 재현하려면 `--neural-muscle-identity v1`(step 41 이전), `--mujoco-param compression_relaxation=1`(step 45 이전)이 필요하다.
- `run.sh`는 git에 없는 `data/local/` 아래에 있다. 터치: `.../mujoco_v1/touch_v10/run.sh`, 화학주성: `.../mujoco_v1/chemo_v19/run.sh`.
- step 47 설정 (`tools/run_brain_chemotaxis.py`, fit `joint_v7_orn/fit_intact.json`, `PYTHONHASHSEED=0`, gradient 100):

```
--pdm-input-gain 12 --cast-body --steering-current-a 0 --steering-crossed-inhibition-a 4e-10 --cast-steering-input-a 0 --sez-current-a 9e-10 --mdn-current-a 1.5e-10 --forward-current-a 2e-10 --transducer-hz 48000 --transducer-beta 1 --transducer-tau-s 1 --transducer-inhibition 0.05 --body-engine mujoco --pdm-tonic-tau-s 2 --pdm-tonic-fraction 2 --cast-tonic-fraction 0 --mujoco-param adhesion_n_per_node=1e-5 --mujoco-param ground_stick_force_n=7e-6 --mujoco-param drag_backward_n_s_per_m=1.0 --mujoco-param drag_forward_n_s_per_m=1.0 --mujoco-param drag_lateral_n_s_per_m=1.0 --mujoco-param swing_traction_fraction=0.1 --thoracic-homolog T2 T3 --thoracic-forward-wave --axial-param shortening_sensor_bilateral_min=1 --turn-hold-current-a 2e-10 --turn-hold-fraction 0.5 --turn-hold-shift 1 --turn-hold-model lif --cast-background-hz 200 --cast-background-current-a 5e-11 --gate-current-a 1.0e-11 --cast-background-balanced
```
