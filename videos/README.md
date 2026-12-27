# Oraclarva L1 실제 신경-물리 모션 쇼케이스 영상

이 디렉토리의 모든 영상(`.mp4`)과 오프라인 인터랙티브 뷰어(`larva_motion_viewer.html`)는 **합성 사인파 없이 100% 실제 저장된 L1EM 커넥톰 + MuJoCo 연체 물리 시뮬레이션 13-노드(`.npz`) 궤적**으로 렌더링되었습니다.

- 인코딩 규격: `H.264 (libx264)` · `yuv420p` · `1280×720` · `30 fps` · `CRF 18` · `+faststart` (VS Code Remote, QuickTime, Safari, Chrome, VLC 호환)
- 체절 렌더링: `data/body/l1_body_v0.json` 해부 비율 (`PSC · T1–T3 · A1–A8`) + 푸아송 부피 보존 반경 팽창 ($r \propto \sqrt{L_0 / L}$)

## 파일 목록

| 파일 | 내용 | 원본 실측 `.npz` | 핵심 실측 지표 |
| :--- | :--- | :--- | :--- |
| **`00_oraclarva_showcase_all.mp4`** | 전체 4개 장면 통합 하이라이트 릴 (~40초) | 아래 4개 장면 통합 | 한 번에 전체 행동 쇼케이스 시청 |
| **`01_crawl_peristalsis.mp4`** | 전진 보행 & `A6→A1` 체절 수축파 (Seed 1 개선 전/후 동일 축척 비교) | **BEFORE:** `data/local/l1em_public_connectome/runs/control/mujoco_v1/boundary_crawl98/seed1.npz`<br>**AFTER:** `data/local/l1em_public_connectome/runs/control/mujoco_v1/candidates/draft1_v34_sm30_gc68_adapt55_cs0/crawl_traces/seed1.npz` | 평균 스트라이드 **`92.1 → 165.0 μm` (+79%)**<br>120초 총 변위 `1,471 → 3,340 μm`<br>캐스팅 빈도 `63회 → 1회` · 주기 `5.01 s` |
| **`02_touch_escape_recovery.mp4`** | 머리 접촉 자극(`12.0–12.5 s`) → MDN 후진 회피 → 전진 보행 복귀 | `data/local/research98/turn_touch_diag/touch_10ms.npz` (`seed3`) | 최대 후진 회피 **`121.0 μm`** (피크 `24.77 s`)<br>전진 복귀량 **`+388.2 μm`** (`24.8 → 40.0 s`) |
| **`03_chemotaxis_odor_navigation.mp4`** | 냄새 경사 탐색 & 머리 스윕 180° U-턴 + 확대 추적 뷰(Follow-Cam) | `data/local/research98/turn_touch_diag/chemo_10ms.npz` (`s5_b180`) | 냄새원(`+x`) 반대 방향 `180°` 출발 → 머리 스윕(최대 `81°`) 후 완전한 U-턴 정렬 (`<30°`) |
| **`04_learned_preference.mp4`** | 보상 학습(`A+` vs `B`) 후 동일 커넥톰의 대칭 반전 냄새장 추적 | `data/local/conditioning98/odor-check.pgShD5/positive.npz`<br>`data/local/conditioning98/odor-check.pgShD5/negative.npz` | `A+ (+y)`: 중심 **`+203.9 μm`** / 두부 **`+429.9 μm`**<br>`A+ (-y)` 반전: 중심 **`-191.9 μm`** / 두부 **`-430.4 μm`** |
| **`larva_motion_viewer.html`** | 100% 오프라인 단일 HTML5 Canvas 인터랙티브 플레이어 | 위 4개 장면 실제 13-노드 궤적 내장 | 재생/배속(`0.5x–8x`) · 타임라인 스크러버 · Follow-Cam 전환 · 체절 라벨 토글 |
