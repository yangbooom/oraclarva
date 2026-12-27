# 4트랙 통합 상태 · 2026-12-27

**공식 채택 없음. 미사용 시드(> 5) 엄격 잠금 유지(< 80% 파일럿 게이트).** [최신 핸드오프](HANDOFF.md) · [운영](FOUR_TRACKS.md) · [판정 기준](LOOP_PROMPT.md) · [영상 쇼케이스](../videos/README.md) 참조.

## 공통 기준
Step 98 [설정](../data/validation/research_step98.json)(`fit_sha256=e2e6a1d5...`) 불변 고정. 훈련 시드 0–5, `PYTHONHASHSEED=0`, 최대 6워커. 단일 설정 파일럿 성공 추정 ≥80% 및 [B](TRACK_B.md)·[D](TRACK_D.md) 사전 등록 완료 전까지 미사용 시드(> 5) 실행 금지(`tools/m5_gate_audit.py` 강제).

## 트랙별 현황 (M1–M4 Wave 1 반영)
- [A 운동](TRACK_A.md) M2(`seed1_diag`)로 캐스트 이완·전방 미끄러짐·SEZ-DN1(5008 ms 잠금) 분리. M4 `sm_30`(`cpp_parity_ready=True`) 보폭 5/6(`146.7 µm`), 주기 6/6(`5.10 s`), 수축 6/6; `sm27_v24_dal_g65` 보폭 5/6(`156.1 µm`); `draft1_v34_sm30_gc68_adapt55_cs0` **크롤 전면 통과**(주기 6/6 `5.01 s`, 보폭 **6/6** `164.3 µm`, 수축 6/6).
- [B 행동·학습](TRACK_B.md) M1 `keystone_gradient` 384/384 기각(`intact 0.0 µm`, `4 passed`). `sm_30` 화학주성 **전 항목 통과**(`H1=0.516`, `P1=6/6`, `L1=9/12`), 터치 `4/6·4/6·1/6·0/6`. `sm27_v24_dal_g65` 및 `sm27_v34_trilr_g72` 터치 **6/6**(`-152.1/+193.2`, `-143.8/+191.75 µm`, 자발/절제 `0/6·0/6`). `brain_unified_v34_sm30_gc72_cs10` retention s0 양측 `+90.94/+23.68 µm`(Odor A `2/2`), 6시드 4-대비 `fictive_punishment=[+67.43, +32.49]`(4/6·4/6), `paired=[-43.36, +43.96]`(3/6·4/6), `off=0`. `draft1`은 `s3` 선호 4/4 양수이나 화학주성 회귀(`H1=0.0091, L1=3/12`).
- [C 모바일](TRACK_C.md) `KTVSBM` 호스트 C++ **`0.5961 ms/tick`**(`IndexedLive`), **`0.9996x`**(`SquareLive` 비동기), **6/6 `0.0 µm`** 120초 parity, `170 passed`. M4 `--native-accel`(`liboraclarva_m4_accel`) **0.0 / ≤1.14e-13 µm** 정합 및 20초 판독 **~18배** 가속. Android SDK/NDK/실기기 미설치 차단은 유지.
- [D 검증](TRACK_D.md) `m4_connectome_audit.py`·`m5_gate_audit.py`·`m4_candidate_eval.py` 구축(`52 passed`), 6워커 Track D 가속 검증.

## 진행 중 체크포인트
`brain_fit_v36_sym_anchor`(`BR;L<->R` 상동 별칭 + `--symmetrize-all-homologs` + `--protect-pdm-anchors` + `thr=6.8` + `--retention-screen`) 실행 중(차기 통합 검증 대비). [영상 쇼케이스](../videos/larva_motion_viewer.html) (`00..04_*.mp4`) 추가 완료.
