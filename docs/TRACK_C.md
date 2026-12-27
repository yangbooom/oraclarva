# Track C · 모바일 수치 동등성

## 현재 범위

Android 기본 빌드는 기존 축소 모델을 표시한다. MuJoCo 선택 빌드와 앱 전용 연구 번들을 함께 제공하면 연구 경로를 사용한다. 두 모드 모두 시뮬레이션이 계산한 좌표를 그린다. 기기 빌드와 성능은 아직 검증하지 않았다.

### 연구 경로

- 연구 번들은 `tools/export_research_bundle.py`로 생성한다. 호스트에서 `PYTHONHASHSEED=0 .venv/bin/python tools/export_research_bundle.py data/local/research98/seed0 --verify`로 검사한다. 처음 생성할 때만 `--verify`를 생략한다.
- MuJoCo를 포함한 앱은 전용 `filesDir/research98/seed0`가 있으면 GL 스레드에서 메타데이터와 모든 12개 파일의 SHA-256을 검사한다. 디렉터리나 파일의 심볼릭 링크, 누락·추가 파일, 잘못된 기준·fit 해시, 시드 불일치와 버전 오류는 연구 실행을 차단한다. 파일 목록과 해시 검사는 손상 탐지용이며 별도 서명 검증은 없다. 앱은 자료를 내려받지 않는다.
- 상시 배지는 `STEP 98 · MuJoCo · SEED 0`과 `REDUCED MODEL`을 구분한다. 연구 모드는 균일장 0.5를 유지하며 축소 모형의 빛·접촉 도구를 숨긴다. OBSERVE에는 시뮬레이션 시간, 실제 시간 대비 배율, 표시 FPS, A27h 체절별 발화·캐스트 수를 표시한다. 파일이 잘못되면 축소 모델로 바꾸지 않고 오류를 표시한다.
- 연구 경로는 C++ ResearchLoop의 1 ms 적분을 유지하면서 프레임별 처리량을 조절한다. 부하가 높으면 시뮬레이션 시간이 실제 시간보다 느리게 흐른다. 14.6초 초기화는 없다. 화면 내 일시정지는 상태를 보존하지만 앱이 백그라운드에 갔다 오면 GL 수명주기에 따라 다시 시작한다.
- 표면은 13개 노드의 실제 좌표·회전과 접촉 패드의 타원 단면으로 210개 정점, 416개 삼각형을 구성한다. 색은 인접 체절의 실제 MuJoCo 근육 활성 평균이다. 형상은 표시용 근사이며 물리를 제어하지 않는다. 중심이 화면에서 멀어지면 카메라만 따라간다.
- 호스트 JVM에서 실제 JNI로 시드 0 번들을 열어 1 ms 전진했다. 첫 13개 노드의 평면 좌표를 µm 단위 float32로 바꾸면 step 98 저장 배열과 일치했다. 각 메시 단면 중심은 원래 3차원 좌표와 0.0001 µm 이내였고 0스텝에서 상태가 보존됐다. Kotlin 데이터 검사와 GL 화면은 소스만 점검했다.

### 축소 모델과 별도 진단

기본 앱의 OBSERVE는 별도 로컬 그래프가 있을 때만 독립 C++ 뇌 진단을 실행한다. 24 ms 배경 입력과 선택적인 66 ms 양측 후각 시험이 축소 모델을 구동하지 않는다. 로딩과 실행을 합친 경과 시간은 지속 실행 속도가 아니다.

| 단계 | Android 기존 경로 | step 98 기준과 남은 작업 |
|---|---|---|
| 뇌 | MainActivity → JNI → RepeatSimulation. repeat 164개와 spatial 168개 뉴런을 별도 fixture에서 읽는다. | fit_l1em_celltype_scales.setup이 공개 5,013개 중 Winding 3,066개를 선택한다. seed 0의 영이 아닌 CSR 항목은 110,492개다. 비가소성 커널을 연결했다. |
| 감각과 운동 출력 | 빛 기울기와 후방 접촉이 축소 모델에 들어간다. | 독립 시험에서 ORN 적응·억제, 배경 재추첨, MDN·PDM-DN·dVNC 그룹 집계와 1 ms 지연 출력을 구현했다. 연구 모드에서는 이 출력을 축 회로와 캐스트 회로에 전달한다. |
| 근육 | native/repeat_core.cpp의 축소된 근육 활성과 힘 전달을 사용한다. | A27h와 흉부 LIF 출력으로 섬유별 활성과 A7·A6 발화 이력을 갱신한다. |
| 몸과 화면 | RepeatBody를 1 ms씩 전진하고 14,600스텝마다 초기화한다. JNI가 계산한 메시를 GL에서 그린다. | 연구 경로에는 MuJoCo와 신체 피드백이 있다. 기기에서의 학습과 실시간 성능은 미검증이다. |

## 로컬 재현

저장소 루트에서 실행한다. 원본과 변환 그래프는 data/local 아래에만 두고 APK에 포함하거나 업로드하지 않는다.

```sh
export PYTHONHASHSEED=0
.venv/bin/python tools/export_mobile_brain.py --seed 0 --out data/local/mobile/step98-seed0.olb
.venv/bin/python -m pytest -q tests/test_mobile_brain.py
```

기본 입력은 data/local/l1em_public_connectome/runs/control/mujoco_v1/crawl_v98.json 및 해당 fit과 로컬 L1EM 자료다. fit에서 시냅스 부호·시냅스 가중치와 입력 이득을 계산한 뒤 Python의 CSR 순서를 그대로 저장한다. seed 0 그래프 SHA-256은 `ad2272c679818667920bc7c1cc80246f57e39243b88839e49b614789395b534b`이다. Android는 앱 전용 filesDir에 step98.olb가 있을 때만 진단을 표시한다. 실제 기기로 전송하거나 APK를 설치하지 않았다.

## 커널 검증

- native/mobile_brain.cpp는 brain_kernel.run_kernel의 비가소성 경로를 구현한다. 시간 간격 0.1 ms, 지연 18틱, 불응기 22틱이다. 불응기에는 새 입력이 누적되고 전도도 감쇠는 멈춘다. MT19937 난수 순서와 기하분포 간격을 맞추고 부동소수점 연산 융합을 끈다.
- OLBRAIN1은 little-endian 형식이다. 36바이트 헤더에 매직 8바이트, 뉴런 수·CSR 항목 수·시드(uint32), 배경 가중치·감쇠율(float64)을 저장한다. 이후 행 경계 uint32, 대상 uint16, 가중치와 배경 확률 float64 순서다. seed 0 파일 1,141,752바이트, 지연 버퍼 441,504바이트다. 매 틱 뉴런 전체를 한 번 순회하고 발화한 행의 연결만 방문한다. 발화 목록을 미리 예약해 Advance 내부에서 매 틱 메모리를 할당하지 않는다.
- 호스트 C++17에서 합성 4뉴런은 180틱 각각, 실제 seed 0 그래프는 1 ms씩 24회 비교했다. 구간별 발화 수, 막전위, 전도도, 불응기, 지연 버퍼, 다음 배경 이벤트 시점이 Python BrainStepper와 모두 정확히 일치했다. 로컬 자료가 없으면 실제 그래프 시험은 건너뛴다.
- 같은 그래프의 호스트 JVM JNI 결과도 Python 24 ms 배경 입력 결과와 뉴런별로 일치했다. 12개 뉴런에서 총 13회 발화했다. 이 검증은 Android 기기나 ARM 빌드의 동등성을 입증하지 않는다. 이 환경의 기본 경로에서 Android SDK와 adb를 찾지 못했다.

## 좌우 감각과 하행 출력

변환기는 .olb와 같은 이름의 .orn 파일도 만든다. 앱 전용 filesDir의 step98.orn과 step98.olb는 반드시 같은 내보내기에서 가져온다. seed 0 부가 파일은 6,844바이트, SHA-256은 `8b71bc0822c50cfc35581287f73011ea79da3054fc77546ffba6708b53ca62a2`이다. 런타임은 시드와 뉴런 인덱스 범위를 검사하지만 같은 시드의 서로 다른 fit을 구별하지 않는다.

- 좌우 ORN 6개씩의 적응, 농도 하강 시 자발 입력 억제 및 시점 재추첨을 처리한다. 각 방향의 PCG64 초기 상태와 지수분포 표를 내보낸다. 계수는 step 98의 선형 변환 설정만 지원한다. 대수 압축은 지원하지 않는다. 모바일 뷰어는 학습이 꺼진 상태로 실행한다.
- 매 1 ms마다 뇌를 10틱 전진한다. 좌우 방향 그룹 46개씩, MDN 4개, dVNC 29개, PDM-DN 2개의 발화를 합산하고 직전 구간의 결과를 반환한다.
- 66 ms 고정 입력은 좌우 상승, 부분 억제, 완전 억제, 회복을 포함한다. 호스트에서 실제 그래프와 합성 그래프 각각에 대해 Python BrainLoop와 C++의 감각 상태, 전 뉴런 막전위·발화 수·다음 배경 입력 시점, 다섯 채널 출력을 매 ms 정확히 대조했다. seed 0의 전 뉴런 발화는 1,939회, 전달된 좌우·MDN·dVNC·PDM 합계는 5·2·0·6·0회다. 실제 자료에서 0회인 두 채널도 합성 그래프에서 발화를 유도해 검사했다. 호스트 JNI에서도 합성 그래프의 지연 출력을 대조했다.

## 운동뉴런과 근육 이력

모바일 근육 모듈은 344개 축 뉴런의 발화와 별도의 154개 흉부 LIF 상태를 받는다. 복부 348개·흉부 174개 섬유의 자극과 활성을 따로 적분한다. A7은 A6의 현재 출력을 복사하고 A6은 368 ms 지연된 값과 원래 운동뉴런 발화 시점을 읽는다. T1에는 전진파 입력만 전달한다. 지연된 A6를 포함한 양측 활성 평균 중 낮은 값이 감각 피드백에 쓰인다.

`tests/test_mobile_muscles.py`는 610 ms 동안 Python 축 회로를 자극하는 단위 시험이다. 460개 액추에이터 입력과 원래 발화 시각, 348개 복부 활성, 6개 체절 감각 입력, T1–T3 전진파 발화가 매 ms 일치했다. 해부학적 연결의 독립 실측이나 모든 상류 신호의 인과 이력을 검증한 것은 아니다.

## MuJoCo 몸 모듈

```sh
PYTHONHASHSEED=0 .venv/bin/python tools/export_mobile_body.py --out data/local/mobile/body98
PYTHONHASHSEED=0 .venv/bin/python -m pytest -q tests/test_mobile_mujoco.py
```

Python이 만든 body.xml과 body.params에는 13노드, 460개 근육 액추에이터, 26개 지면 저항과 13개 부착 액추에이터, 섬유 ID 대응표와 외부 물성 계수가 들어간다. C++은 0.1 ms마다 mj_step1, 부착·Maxwell·접촉 저항, mj_step2, 법선력 필터를 순서대로 적용한다. 명령에서 생략한 섬유는 직전 입력을 유지한다. 물리 입력 목록에는 활성 액추에이터가 없는 섬유를 넣지 않는다.

호스트 MuJoCo 4.1.0에서 A2·A6 좌우 비대칭 입력, 유지, A1 일부 추가, A2·A6 해제를 각각 1 ms씩 적용했다. 매 ms 39개 일반화 좌표와 속도, 460개 활성 상태, 499개 힘, 노드 위치, Maxwell 상태와 필터 법선력에서 Python 대비 최대 절대차가 모두 0이었다. 장시간 전진이나 강한 압축의 동등성은 아직 검증하지 않았다.

기본 앱에는 MuJoCo 의존성이 없다. 선택 빌드는 Gradle 속성 `-PoraclarvaMujocoRoot=/path/to/sdk`로 켠다. SDK에 include/mujoco/mujoco.h 및 lib/arm64-v8a/libmujoco.so, lib/x86_64/libmujoco.so가 필요하다. 내보낸 모델과 같은 버전의 배정밀도 라이브러리만 사용한다. nativeBodyProbe는 새 몸에 섬유 ID와 활성값을 넣어 1 ms 뒤 좌표를 반환하는 진단용 JNI다. 연속 실행은 별도 nativeResearchAdvance가 담당한다.

## 호스트 물리 계측

`tools/check_native_research.py --profile`은 신경·신체 구간별 초 단위 누적 시간과 물리 구간별 µs 단위 JSON을 표준 오류로 출력한다. 프로파일 빌드에서만 단일 프로세스의 MuJoCo 시계 콜백을 설정하며 모델 초기화 시간은 제외한다. step1_us, passive_us, step2_us, normals_us는 서로 겹치지 않는다. mujoco_us의 내부 시간은 서로 포함 관계가 있어 합산하면 중복된다. contacts, constraint_rows는 각 0.1 ms 물리 하위 단계에서 관찰한 수의 누적값이다. 속도 판정은 계측을 끈 빌드에서 한다.

일반 빌드와 계측 빌드의 4 ms 단위 시험 출력은 바이트 단위로 일치했다. 이 짧은 시험에서 물리 호출 중 기구학과 제약 풀이 시간이 컸으나 전진파 전체를 대표하지 않는다. `ORACLARVA_SINGLE_TREE`는 단일 연결 트리인 모델에서 독립된 제약 묶음을 나누는 과정만 생략하는 별도 실험 옵션이다. 기본 빌드는 유지한다. 460개 섬유의 비대칭 자극과 해제를 포함한 4 ms 단위 시험 출력도 기본 빌드와 바이트 단위로 일치했다. 통합 시간·물성·해법·허용오차를 바꾸지 않았다. 10초 호스트 비교에서 기본 14.6812초, 단일 트리 14.6851초로 자세와 이벤트는 정확히 일치했다. 관측된 속도 이득이 없어 단일 트리 옵션은 기본으로 켜지 않는다.

### step 98 병목과 후보

10초 프로파일에서 신체가 13.84초로 전체의 94.3%였다. 내부 계측에서 pos_kinematics 4.82초, constraint 4.31초, advance 2.29초였다. 나머지 비용이 고정되면 실시간에 도달하기 위해 신체 비용을 약 9.16초 이하로 줄여야 한다. 다음은 seed0 MJCF와 C++을 정적으로 대조한 결과다. 후보는 적용하지 않았다.

- 공간 힘줄 460개의 양 끝점 경로가 전부 고유하다. 946개 site의 소속 몸체와 위치 조합도 전부 다르다. 한 분절에 붙은 근육이라도 모멘트 팔이 다르므로 하나의 힘으로 합치지 않는다. 13개 adhesion 액추에이터와 Passive의 외부 부착력도 각각 접촉과 높이 조건에 따라 작용하므로 둘 다 유지한다.
- node0…node12는 힘줄·지면 저항에서 참조하지 않는 중심 표시용 site다. 모바일은 몸체 xpos를 읽는다. 별도 복사본에서 이 13개를 제거하면 하위 단계마다 중심 위치와 방향 변환을 줄일 수 있다. 물리 모델의 site 인덱스가 달라지므로 이름 기반 참조와 전체 결과를 재검증해야 한다. 946개 중 13개라 큰 단축을 기대하기 어렵다.
- SetControls와 SetFiber에서 460개 근육 입력을 [0,1]로 검사한다. 지면 저항 26개는 0, 부착 13개는 1로 고정한다. 이 번들의 499개 ctrlrange가 모두 [0,1]인 점을 로드 시 확인하면 별도 실험에서 mjDSBL_CLAMPCTRL로 하위 단계마다 반복하는 포화 처리를 생략할 여지가 있다. 기존 입력 검사는 유지한다. 시간 간격·해법·허용오차·접촉 조건은 변경하지 않으며 전체 자세·이벤트 동등성과 계측 없는 속도 향상을 확인하기 전에는 채택하지 않는다.

### Android 기기 측정

개발용 로컬 기기에서만 실행한다. 아래 명령은 검증한 번들을 앱 전용 경로에 처음 배치하고 디버그 APK의 Instrumentation을 호출한다. 이미 동일한 번들을 배치했다면 mkdir과 tar를 생략한다. 디버그 빌드에만 러너가 포함된다. SDK·adb가 없는 현재 호스트에서는 통계와 모의 adb 응답만 시험했고 APK 빌드와 실기기 실행은 미검증이다.

```sh
export ANDROID_SERIAL=기기일련번호
PYTHONHASHSEED=0 .venv/bin/python tools/export_research_bundle.py data/local/research98/seed0 --verify
(cd android && ./gradlew :app:assembleDebug -PoraclarvaMujocoRoot=/path/to/sdk)
adb install -r android/app/build/outputs/apk/debug/app-debug.apk
adb shell run-as org.oraclarva.mobile mkdir -p files/research98
COPYFILE_DISABLE=1 tar -C data/local/research98 -cf - seed0 | adb shell -T run-as org.oraclarva.mobile tar -C files/research98 -xf -
PYTHONHASHSEED=0 .venv/bin/python tools/benchmark_android_research.py --warmup-ms 2000 --duration-ms 10000 --batch-ms 10 > data/local/research98/android-benchmark.json
```

예열 2초와 측정 10초는 시뮬레이션 시간이다. 같은 인스턴스를 연속 진행하고 10 ms마다 뷰어와 같은 JNI와 메시 갱신을 호출한다. GL 그리기·화면 동기화는 제외한다. wall_s_per_sim_s는 측정 루프의 전체 경과 초를 시뮬레이션 초로 나눈 값이며 1 이하면 이 구간에서 실시간 속도를 충족한다. sim_s_per_wall_s는 그 역수다. P50과 P95는 배치별 경과 ms를 오름차순 정렬해 올림 순위로 구한다. 원본에는 배치별 ns, 마지막 상태, 기기·OS·앱·MuJoCo 정보, 기본 APK와 번들 manifest SHA-256, 로드 전·후와 예열·측정 직후의 프로세스 PSS·RSS·최대 RSS(KiB) 및 native heap 할당량(bytes)을 남긴다. 최대 RSS는 프로세스 시작부터 누적된다. 기기 manifest가 로컬과 다르거나 경과 틱과 샘플 수가 맞지 않으면 결과를 거부한다. 장시간 발열이나 화면 렌더링 성능은 별도 측정이 필요하다.

### C++ 조건화 커널

`native/mobile_plasticity.*`는 선택적으로 `MobileBrain::Attach`를 통해 새 그래프의 KC→MBON 항목을 추출한다. 같은 시냅스가 두 번 전달되지 않도록 원래 CSR 자리는 0으로 보존한다. 발화 시 갱신 전 가중치를 지연 버퍼에 넣은 뒤 KC와 DAN 활동 이력을 증가시키고, 문턱을 초과한 DAN 활동과 연결체의 DAN→MBON 행 정규화 비율로 감쇠량을 정한다. 이력은 학습이 꺼져도 각각 500 ms와 300 ms 시정수로 감쇠한다. 가중치는 증가할 수 없다. step 98의 6개 시드에서 정적으로 확인한 KC 222개, MBON 48개, DAN 14개와 KC→MBON 연결 3,053개를 사용하며 음의 KC→MBON 가중치는 없었다.

`ConditionBrain`은 Track B의 η=0.002, 문턱 8을 기본으로 하며 paired, learning_off, fictive_punishment, unpaired를 지원한다. 보상 대상 냄새와 대조 냄새는 호출자가 A+/B+에 맞춰 지정한다. 자극 그룹 내부만 뉴런 순으로 정렬해 Python과 난수 소비 순서를 맞춘다. 150 Hz 입력으로 세 회차를 구성하며 각 회차는 seed × 100 + 회차 번호로 시작한다. 가중치만 이어받고 전압·전도도·지연 큐·활동 이력은 매회 초기화한다. 종료 후 학습된 값을 CSR에 복구하고 원래 시드로 새 검사를 준비한다.

`tests/test_mobile_plasticity.py`는 6개 뉴런에 고정 자극을 가한 500틱 중 네 구간 끝에서 Python Numba와 발화 수, 전압, 전도도, 불응기, 지연 큐, 배경 일정, 활동 이력 두 종류와 가중치가 정확히 일치함을 검사한다. 학습 중지 구간과 음수 조절 계수 거부도 확인한다. 전체 3회 훈련과 행동은 아래 호스트 검사로 확인했다. Android 기기 훈련은 미검증이다. 기본 뷰어는 이 선택 기능을 호출하지 않는다.

### 독립 조건화 대조 명령과 새 신체 연결 순서

저장 위치는 매번 `data/local/` 아래 새 디렉터리로 정한다. 연구 앱의 seed0 디렉터리는 파일 목록이 고정돼 있어 이 산출물을 넣지 않는다. 다음 두 명령은 별개다. 첫 번째 명령은 설정과 초기 상태만 검사한다. 두 번째는 전체 훈련을 C++과 Python에서 차례로 수행한다.

```sh
PYTHONHASHSEED=0 .venv/bin/python tools/check_native_conditioning.py data/local/conditioning98/inspect-A --seed 0 --group A+ --training paired --export-only
PYTHONHASHSEED=0 .venv/bin/python tools/check_native_conditioning.py data/local/conditioning98/paired-A --seed 0 --group A+ --training paired
```

- `training.cfg`는 버전 OLTRAIN1, 대상 그래프 크기, 시드, 보상군과 조건, 학습률과 문턱, KC·MBON·DAN·A·B·당·처벌 뉴런 인덱스와 DAN→MBON 조절 행렬을 그 순서로 보존한다. `brain.olb`는 훈련 전 그래프다. `brain.orn`은 Track B 검사에 쓰는 냄새 A의 좌우 각 3개 ORN을 담는다. `training.json`에 입력 파일·원본 보고서·fit 해시를 기록한다.
- seed 0 A+ paired 실물 설정만 내보낸 검사에서 3,066개 뉴런 중 KC 222개와 MBON 48개의 초기 가중치 10,656개가 바이트 단위로 일치했다. `comparison.json`의 phase가 initial이면 훈련 전 검증만 의미한다.
- 전체 명령은 `ConditionBrain`이 반환한 10,656개 값과 Python `cond.train` 결과를 대조한다. 원래 시드로 다시 초기화한 두 뇌에 냄새 A, 무자극, 냄새 B, 무자극을 각 100 ms씩 연속 입력한다. 자극은 150 Hz다. 각 구간의 뉴런별 발화 수와 구간 말 전압·전도도·불응기·지연 큐·배경 입력 예정 시점을 비교한다. 네 시점의 24개 배열과 가중치까지 25개 항목을 확인한다. `comparison.json`에는 phase, 해시, 불일치한 배열별 최초 인덱스와 값, 불일치 개수, 가중치 변화 수를 남긴다. 한 비트라도 다르거나 증가한 가중치가 있으면 실패한다. 이 검사는 몸을 연결하지 않는다.
- 실제 seed 0 A+ paired 훈련에서 10,656개 KC→MBON 가중치 중 96개가 감소했고 증가한 값은 없었다. 훈련 후 가중치와 400 ms 신경 활동 25개 항목 모두 바이트 일치했다. 비교 SHA-256은 79fad40ab45fa9571c7c3da15dcc9288c83c4b171d47c3045d7221de0f0205d8이다.
- 새 ResearchLoop에서 ConditionBeforeProbe로 C++ 훈련 후 새 몸의 20초 이동을 대조했다. seed 0 보상 A+/B+ 및 양방향 경사 4건에서 Python 결과와 최종 y 변위 차이가 전부 0이었다. 선호 점수는 −64.245467 µm로 행동 가설을 지지하지 않는다. 명령은 tools/check_native_preference.py data/local/research98/seed0 --native-training --group A+ 와 B+다. 동일한 판독을 위해 훈련 중 몸은 움직이지 않고 훈련과 감각 판독 사이에 가중치만 보존한다.
- 균일장 120초의 위치·발화 대조와 성능은 [통합 결과](FOUR_TRACKS.md)에 기록했다. 전체 검증은 호스트 전용이며 앱에서 훈련을 실행했다는 의미는 아니다.

시드 0 A+ 가상 처벌과 학습 차단도 각각 훈련 후 25개 항목이 정확 일치했다. 가상 처벌에서 289개 가중치가 바뀌고 차단에서 0개가 바뀌었다. 이 두 조건의 검사에는 신체 이동이 포함되지 않는다.

### Android 학습 실험 선택 빌드

MuJoCo가 포함된 로컬 개발 빌드에서만 동작한다. 기존 `filesDir/research98/seed0`는 그대로 둔다. 별도 경로 `filesDir/conditioning98/seed0`에 한 조건을 설치하면 상단 MODE 메뉴가 나타난다. 시작 화면은 기존 균일장 모드이며 기존 번들이 없으면 축소 모델이다. MODE 메뉴에서 새 실험을 고르면 훈련 뒤 선택한 냄새가 +Y 또는 −Y로 증가하는 장에서 같은 시드의 새 몸을 관찰한다. 첫 화면으로 돌아가는 항목도 같은 메뉴에 있다.

```sh
PYTHONHASHSEED=0 .venv/bin/python tools/check_native_conditioning.py data/local/conditioning98/inputs-A --seed 0 --group A+ --training paired --export-only
PYTHONHASHSEED=0 .venv/bin/python tools/export_android_conditioning.py data/local/conditioning98/install-A/seed0 --inputs data/local/conditioning98/inputs-A
PYTHONHASHSEED=0 .venv/bin/python tools/export_android_conditioning.py data/local/conditioning98/install-A/seed0
adb shell run-as org.oraclarva.mobile mkdir -p files/conditioning98
COPYFILE_DISABLE=1 tar -C data/local/conditioning98/install-A -cf - seed0 | adb shell -T run-as org.oraclarva.mobile tar -C files/conditioning98 -xf -
```

앱을 닫은 상태에서 배치한다. B+ 또는 대조 조건은 별도 빈 출력 경로에 다시 내보내 설치한다. 기존 schema 2에는 12개 연구 파일 외에 training.cfg가 있고, brain.orn은 냄새 A 전용이다. 새 schema 3에는 brain_b.orn도 포함된다. 앱은 파일 목록·각 SHA-256·기준과 fit·seed 0·훈련 헤더·A+/B+·paired/learning_off/fictive_punishment를 대조한다. C++은 설정의 시드와 뇌 시드, 선택한 냄새와 실제 ORN 집합도 검사한다. 엉뚱한 방향이나 학습 파일이 없는 균일장 번들을 학습 JNI로 요청하면 실패한다. 파일 해시는 손상 검사용이며 별도 서명은 없다.

작업 스레드에서 세 회차를 실행하고 완료한 핸들을 GL 스레드에 한 번 넘긴다. 기울기 크기는 5,000 m⁻¹, 기준 농도는 0.5다. 표시한 자세에서 좌우 머리 표면 농도와 13개 노드의 평균 Y, A27h 발화와 cast 누적량을 표시한다. 움직임은 매 1 ms의 양측 감각과 신경·근육·신체 피드백에서 계산한다. 20초에 마지막 자세를 유지하며 메뉴에서 다시 시작할 수 있다. 화면의 일시정지는 신체 진행을 멈춘다. 앱을 백그라운드로 보내면 기존 실행을 폐기하고 복귀 시 새로 시작한다. 이미 시작한 훈련 계산은 끝난 뒤 자원을 해제한다. SDK가 없어 기기 빌드와 표시 속도는 확인하지 못했다.

### 냄새 A와 B의 양방향 판독

위 `--export-only` 명령에서 새로 만든 입력을 패키징하면 schema 3이 된다. 이미 만들어 둔 A 전용 입력과 설치 폴더는 재사용하지 않는다. 이전 schema 2 패키지는 A ±Y 메뉴만 제공한다. 새 패키지에서는 MODE에서 odor A +Y, odor A −Y, odor B +Y, odor B −Y를 각각 선택할 수 있다. **훈련군 A+/B+와 검사 냄새 A/B는 독립적이다.** 메뉴는 검사 냄새와 경사 방향만 바꾼다. 각 선택은 같은 훈련 프로토콜과 시드로 새로 시작한다.

| 검사 냄새 | ORN 유형 | 왼쪽 뇌 인덱스 | 오른쪽 뇌 인덱스 |
| --- | --- | --- | --- |
| A | 42a, 42b, 24a | 228, 206, 199 | 105, 288, 294 |
| B | 74a, 85c, 22c | 786, 200, 2 | 298, 330, 301 |

표의 인덱스는 seed 0 실물 파일에서 읽은 채널 순서다. 유형별 순서 대응을 뜻하지 않는다. 공개 연결체의 좌우 주석으로 분리하고 훈련 설정의 해당 집합과 일치하는지 검사한다. 두 냄새는 뉴런을 공유하지 않는다. 입력 파일을 비교할 때 좌우 ORN 목록을 제외한 바이트는 감각 변환 계수, 하행 채널, 난수 초기 상태를 포함해 동일해야 한다.

20초 완료 화면에는 같은 manifest SHA-256으로 이 앱 프로세스에서 완료한 네 조건의 최종 평균 Y(µm)가 표시된다. 각 칸은 원래 좌표의 부호를 유지한다. −Y 조건에서 음수는 농도 증가 방향이다. 빈 칸은 아직 끝내지 않은 조건이며 다시 실행하면 해당 칸을 갱신한다. 한 조건의 변위를 학습 효과나 선호의 증거로 해석하지 않는다. 프로세스 종료 시 비교 기록은 사라진다.

seed 0 A+ paired의 두 채널을 내보내고 파일 구조·해시·초기 가중치와 C++/JNI 구문을 확인했다. B의 양방향 동적 일치와 Android 기기 실행은 이 정적 검사에서 확인하지 않았다.

### B 호스트 판독 명령

```sh
PYTHONHASHSEED=0 .venv/bin/python tools/check_native_preference.py data/local/research98/seed0 --native-training --odor B --group A+ --training paired
PYTHONHASHSEED=0 .venv/bin/python tools/check_native_preference.py data/local/research98/seed0 --native-training --odor B --group B+ --training paired
```

각 명령은 원본 연구 번들을 검사하고 임시 디렉터리에 훈련 설정과 두 냄새 채널을 생성한다. C++에서 같은 조건으로 훈련한 뒤 B 채널로 +Y·−Y 경사를 순차 실행한다. 기준은 `tools/run_reciprocal_probe.py`가 Python으로 훈련해 동결한 뇌를 **같은 native 몸**에 연결해 저장한 `reciprocal98` 결과다. 양쪽에서 각각 20초 뒤 평균 Y의 정확한 값과 20초 동안 cast가 활성화된 1 ms 단계 수가 모두 일치해야 통과한다. 전체 자세 궤적이나 cast 발생 시점은 이 기준 파일에 없어 판정하지 않는다. `--odor`를 생략하면 기존 A 검사를 수행한다.

### 전체 균일장 재현 범위

호스트에서 tools/check_native_research.py로 Step 98 시드 0–5를 각각 120,000스텝 실행했다. 6/6에서 10 ms마다 기록한 13개 노드의 평면 위치가 µm 단위 float32에서 최대 오차 0이며, A1–A6과 캐스트 발생 시각은 1 ms 단위로 일치했다. 전체 내부 뉴런의 상태, 모든 자세 성분, Android의 장시간 동등성까지 검증한 결과는 아니다.

#### Seed 0 · paired · 냄새 B 대조 결과

위 두 명령을 1워커로 직렬 실행했다. 네 조건 모두 기준과 평균 Y의 차이가 0 µm였고 cast 활성 단계 수도 정확히 일치했다. 표시는 소수점 여섯 자리로 반올림했고 비교에는 원래 값을 사용했다.

| 훈련군 | 경사 | 20초 평균 Y (µm) | cast 활성 단계 (1 ms) | 호스트 실행 시간 (초) |
| --- | --- | ---: | ---: | ---: |
| A+ | +Y | +245.850524 | 1 | 28.7257 |
| A+ | −Y | -282.508459 | 2 | 29.7586 |
| B+ | +Y | +273.688407 | 1 | 28.3969 |
| B+ | −Y | -177.627203 | 4 | 30.1142 |

원본은 `data/local/conditioning98/host-b-seed0.nTLxa2/`의 그룹별 JSON과 로그다. 실행 시간은 훈련과 초기화를 제외한 20초 폐루프 구간이다. 같은 native 몸을 사용하는 두 훈련 경로의 일치 결과로, 기기 성능이나 전체 시드에서의 학습 효과를 판정하지 않는다.

### 기구학 비용 분해와 희소 Jacobian 검사

`PYTHONHASHSEED=0 OMP_NUM_THREADS=1 .venv/bin/python tools/profile_mobile_kinematics.py data/local/research98/seed0 --compare-sparse`는 기존 앱과 호스트 실행 파일에 연결되지 않는 별도 드라이버를 빌드한다. 검증된 원본 MJCF와 임시 복사본을 사용한다. 복사본은 Jacobian 저장 방식만 sparse로 지정한다. 물성, 0.1 ms 간격, 해법과 허용오차는 그대로 둔다. MuJoCo 4.1.0에서 초기 자세를 고정해 각 함수를 2,000회씩 일곱 차례 호출하고 호출당 시간의 중앙값을 기록했다. 측정 순서를 회차마다 바꿨고 시뮬레이션 시간은 0으로 유지했다.

| 호출당 µs | 기본 1 | sparse 1 | sparse 2 | 기본 2 |
| --- | ---: | ---: | ---: | ---: |
| mj_fwdKinematics | 40.141 | 40.175 | 40.168 | 40.112 |
| mj_kinematics | 6.464 | 6.448 | 6.458 | 6.473 |
| mj_tendon | 32.948 | 32.992 | 32.949 | 32.971 |
| mj_transmission | 7.554 | 7.981 | 7.987 | 7.616 |

호출 범위가 겹치므로 행을 합산하지 않는다. 자유도 39에서 기본 제약 Jacobian은 dense지만 두 설정 모두 힘줄 계수 nJten은 1,380개(460 × 3), 액추에이터 계수 nJmom은 2,481개였다. 비용이 가장 큰 개별 함수 mj_tendon에서 일관된 단축이 없고 transmission은 두 번 모두 더 느렸다. 기구학 개선 근거가 없어 기본 빌드와 호스트 경로를 변경하지 않았다. 이 검사는 동적 제약 풀이 성능이나 궤적 동등성을 검증하지 않는다. 원본 기록은 `data/local/conditioning98/kinematics.Vqp7gW/results.json`이다.

기존 10초 호스트 결과에서 나머지 비용을 고정하면 기구학 4.82초를 전부 제거해도 9.8612초가 남는다. 기구학만으로 실시간에 도달하려면 그 비용의 97.1%를 줄여야 한다. 초기 자세의 mj_tendon 시간을 10만 하위 단계에 단순 외삽한 약 3.30초를 전부 절약한다고 가정해도 약 11.39초가 남는다. 이는 초기 자세 기반 추정치다. 다음 검증에서는 11개 인접 분절 쌍별로 중복되는 힘줄 Jacobian 준비 연산을 실제로 공유할 수 있는지 엔진 내부에서 확인하고, 제약 풀이 4.31초도 따로 분해해야 한다. 근육별 부착점과 힘, 부동소수점 누적 순서는 유지한다.

### 실제 10초 폐루프에서 제약 풀이 비용

`PYTHONHASHSEED=0 OMP_NUM_THREADS=1 .venv/bin/python tools/profile_mobile_constraints.py data/local/research98/seed0`는 별도 호스트 드라이버를 사용한다. MuJoCo 타이머에 시뮬레이션 스레드의 CPU 시계를 연결하고 매 하위 단계에서 완료한 제약 풀이의 누적 시간 차와 반복 통계를 모은다. 반복 수, 접촉 수, Cholesky 갱신 유무로 같은 시간을 세 번 분류하므로 그룹 간 합산하지 않는다. 각 분류가 100,000단계와 전체 제약 시간을 보존하는지 검사한다. 숫자 행렬 비교와 프로파일링 비용은 전체 CPU 시간에 포함된다. 일반 빌드의 속도 판정에는 쓰지 않는다.

- seed 0에서 스레드 CPU 14.82679초 중 제약 풀이가 4.26695초(28.8%)였다. 5~11회 반복한 88,116단계가 3.72441초(제약 시간의 87.3%)였다. 접촉점이 6~9개인 69,487단계는 2.87122초였다. 저장된 10 ms 간격의 13노드 평면 자세와 매 ms A1~A6·cast 이벤트는 10초 동안 기준과 정확히 일치했다.
- 제약 행 3,085,964개에 대해 787,447회 반복하고 선 탐색에서 비용을 3,653,860회 평가했다. 활성 제약 상태 변경과 Cholesky 갱신이 각각 3,364,623회였다. 하위 단계 중 99,999개에서 갱신이 발생했다.
- macOS에서 실행 중인 드라이버 자체의 명령 위치를 약 1 ms 간격으로 표본 추출했다. 전체 9,858개 중 mju_cholUpdate 1,558개(15.8%), mj_solPrimal 427개, mju_cholSolve 193개, PrimalEval 118개였다. 이는 전체 실행에서 관측한 개별 함수 위치의 빈도다. 제약 함수가 호출한 모든 하위 함수의 시간이나 정확한 CPU 시간 비율을 뜻하지 않는다.
- 연속한 99,999쌍 중 제약 행 수가 같은 경우는 33,273쌍이었다. 제약 Jacobian(efc_J), 관성 행렬(M), 제약 질량(efc_D) 각각에 대해 이전 배열 전체와 바이트가 동일한 경우는 0쌍이었다. 접촉 개수만으로 이전 단계의 수치 분해를 재사용할 수 없다. 반복 중 Cholesky 갱신도 상태 변경을 반영하므로 무조건 생략하지 않는다. 다음 후보는 행렬의 실제 숫자와 독립적인 인덱스·구조 준비 비용이다. 내부 함수별 준비 비용이 유의미한지 먼저 확인해야 한다.

측정 기록은 `data/local/conditioning98/constraints.MseRoI/summary.json`에 있다. 기존 빌드·솔버·시뮬레이션 설정을 변경하지 않았다.

### 연구 모드의 머리 촉각 검사

MuJoCo 선택 빌드와 원본 seed 0 연구 번들이 있어야 한다. 아래 명령은 공개 연결체의 감각 입력 목록을 새 파일로 내보낸다. 기존 연구 번들 안에 파일을 추가하지 않는다. 앱을 닫고 같은 로컬 개발 기기에 별도 폴더를 배치한다.

```sh
PYTHONHASHSEED=0 .venv/bin/python tools/export_android_touch.py data/local/touch98/seed0/touch.cfg
adb shell run-as org.oraclarva.mobile mkdir -p files/touch98
COPYFILE_DISABLE=1 tar -C data/local/touch98 -cf - seed0 | adb shell -T run-as org.oraclarva.mobile tar -C files/touch98 -xf -
```

MODE에서 Head touch를 선택하면 축소 모델로 전환하지 않고 40초 검사를 새로 시작한다. 이 메뉴는 학습 번들이 없어도 사용할 수 있다. 원본 연구 manifest와 별도 입력 파일의 SHA-256을 각각 고정하고 앱이 검사한 바이트를 JNI로 전달한다. 해시 불일치와 누락·중복·범위 밖 뉴런은 거부한다. 촉각 검사에서 화면을 누르거나 기기를 회전해도 입력 시점이나 자극 크기가 달라지지 않는다.

`tools/check_native_touch.py`와 내보내기 도구가 같은 설정 추출 함수를 호출한다. 호스트와 Android는 `native/mobile_touch.hpp`의 시간표를 공유한다. 냄새 기준 농도는 0이다. 12,000 ms 이상 12,500 ms 미만에 touch_II_III 뉴런 34개에 150 Hz씩 입력하며, 그중 첫 2 ms만 environment_touch:anterior 감각 노드에 4 nA를 입력한다. 화면은 자극 전·중·후와 완료 상태, 실제 전달된 MDN 누적 발화 수, A27h A1~A6 발화와 cast 누적량을 보여준다. 운동 명령이나 신체 외력을 추가하지 않았다.

정적 검사에서 입력 시작 직전, 두 감각 채널이 겹치는 구간, 뇌 입력만 남는 구간, 종료 경계와 잘못된 설정 거부를 확인했다. 호스트 JVM의 동적 검사는 아래에 기록했다. Android 기기 동작은 확인하지 않았다.

### Android 촉각 JNI의 호스트 JVM 검증

아래 첫 명령은 새 출력 폴더에서 실행한다. 두 번째 명령은 이전에 저장한 40,000개 상태를 읽어 추가 시뮬레이션 없이 대조한다.

```sh
PYTHONHASHSEED=0 .venv/bin/python tools/check_android_touch_jni.py data/local/touch98/jni-new
PYTHONHASHSEED=0 .venv/bin/python tools/check_android_touch_jni.py data/local/touch98/jni.JZnb9O --read-saved
```

실제 앱의 `research_bridge.cpp`를 호스트 라이브러리로 빌드해 JVM에서 1 ms 단위로 40초간 호출했다. 69개 상태값과 메시의 유한성, 누적 틱과 시간, 입력 경계 전후의 0 ms 일시정지, 40초 초과 요청 거부를 확인했다. JNI가 관찰한 각 단계의 입력은 [12000,12500) ms에 감각 뉴런 34개에 각 150 Hz, [12000,12002) ms에 전방 감각 노드 4 nA였다. 모든 단계에서 전달된 MDN 누적값이 바로 전 단계의 뇌 발생 누적값과 일치했다.

| seed 0 판독 | 호스트 JVM JNI | Python 저장값 |
| --- | ---: | ---: |
| 7~12초 전진축 변위 | +158.8 µm | +158.8 µm |
| 12~22초 후퇴 구간 | −42.8 µm | −42.8 µm |
| 22~37초 복귀 구간 | −147.5 µm | −147.5 µm |
| 뇌 MDN 발화 | 267 | 267 |
| 축 회로 MDN 발화 | 2 | 2 |
| A27h A1 발화 | 5 | 5 |

Python `track_b98/2.json`의 기존 변위 필드 이름에는 5초·10초가 남아 있지만 실제 판독 길이는 10초·15초다. 축 MDN의 두 발화는 0부터 센 12,003 ms와 14,019 ms에 발생했다. 복귀 구간에서 A5 주기가 25.650~30.797초에 한 번 있었지만 전진축 순변위 기준의 전진 복귀는 실패했다. 두 구현의 후퇴·복귀 판정은 각각 참·거짓으로 일치했다. 변위 일치는 Python의 0.1 µm 저장 정밀도에 한정한다. 이 결과로 Android 런타임, Kotlin 화면 처리, GPU 표시나 실제 기기에서의 성능을 판정할 수 없다.

### 연속 훈련과 이동의 독립 호스트 경로

`native/research_continuous.cpp`는 `tools/continuous_experience.py`의 한 조건을 대조하기 위한 별도 드라이버다. 기존 학습 후 새 몸 검사는 종전대로 `ConditionBeforeProbe`를 사용한다. 시드·훈련군·학습 여부·경사 방향이 같은 Python 결과가 `continuous98/{seed}/`에 있을 때 다음처럼 실행한다.

```sh
PYTHONHASHSEED=0 .venv/bin/python tools/check_native_continuous.py data/local/research98/seed0 --group A+ --learn on --sign 1
```

`--group A+` 또는 `B+`, `--learn on` 또는 `off`, `--sign 1` 또는 `-1`로 한 조건을 지정한다. `--capture-only`는 Python 파일이 없어도 실행하며 동등성 판정은 null로 남긴다. 새 명령은 임시 디렉터리에 중간 입력과 실행 파일을 만들고 표준 출력으로 판독값을 보낸다. Python 결과를 덮어쓰지 않는다.

| 항목 | 기존 학습 후 새 몸 검사 | 연속 경험 |
| --- | --- | --- |
| 훈련 순서 | 보상 냄새가 먼저, 대조 냄새가 나중 | 매 6초의 [0,2)초 A, [3,5)초 B, 세 번 반복. 지정한 냄새에만 당 감각 입력을 함께 준다. |
| 상태 | 매 회차 뇌를 초기화하고 가중치만 유지 | 같은 뇌와 몸을 38초간 유지. 감각 적응, 지연 큐, 활동 이력, 난수, 근육과 물리 상태를 이어간다. |
| 자극 | 훈련 중 독립 Poisson 입력 | 기저 농도 0.5의 양측 A 감각을 계속 변환한다. 150 Hz 추가 입력과 겹친 ORN에는 Python의 dict.update와 같이 추가 입력값을 사용한다. |
| 검사 | 학습된 CSR과 새 몸으로 검사 | 18초에 학습만 끄고 같은 가소성 행렬과 지연 상태로 냄새 A의 ±5,000 m⁻¹ 경사를 20초 검사한다. |

18초 경계에서 KC→MBON 전체 행렬·13노드 자세·전 뉴런 누적 발화 수의 SHA-256을 비교한다. 가중치 변경 수, 경계의 평균 Y와 이후 20초의 Y 변화, 검사 중 PDM 발화 합계도 정확히 대조한다. PDM은 Python의 pdm_per_ms처럼 발생 시점 기준이다. 180,000틱과 380,000틱의 뇌 시계, 검사 중 가중치 불변, 학습을 끈 경우 전체 구간의 가중치 불변을 검사한다. 아래 호스트 사례에서 이 항목을 비교했다.

연속 38초 호스트 검증에서 시드 0 A+ 학습 +Y, 1 B+ 학습 −Y, 2 A+ 차단 −Y, 5 B+ 차단 +Y 네 건은 18초의 가중치·위치·누적발화 해시, 시작 Y, 판독 Y 변화, PDM 수 모두 Python과 정확히 일치했다. data/local/research98/continuous{0,1,2,5}.json에 기록했다. 기존 호스트 드라이버와 별도로 Android 연구 모드에서도 기본 연속 프로토콜을 선택할 수 있다.

### Android 연구 모드의 연속 38초 관찰

기존 seed 0 조건화 번들의 paired 또는 learning_off 조건에서 MODE의 **Continuous · 18 s + odor A +Y** 또는 **−Y**를 선택한다. 훈련군 A+/B+는 번들 메타데이터로 정한다. 이 모드는 훈련 중에도 매 1 ms 계산한 몸을 표시한다. 처음 18초에는 회차·제시한 냄새·당 자극 유무, 다음 20초에는 동결 시점까지 바뀐 가중치 수·검사 중 Y 변위·PDM 누적 발화를 보여준다. 38초에 마지막 자세를 유지한다. 기존 훈련 뒤 새 몸을 쓰는 모드, 균일장과 촉각 모드는 독립적으로 유지한다. 호스트 전용 기억 복원 대조는 Android 빌드와 메뉴에 포함하지 않는다.

```sh
PYTHONHASHSEED=0 OMP_NUM_THREADS=1 .venv/bin/python tools/check_android_continuous_jni.py data/local/conditioning98/android-dual/seed0 --sign 1
```

이 명령은 실제 Android용 JNI를 호스트 JVM에서 매 1 ms씩 38,000회 호출한다. 호스트에만 포함되는 관찰 함수로 18초 경계의 가중치·자세·뉴런별 누적 발화 수를 읽어 Python이 저장한 해시와 대조한다. 단계별 자극과 시계, 경계 전후 일시정지, 메시의 유한성, 동결 뒤 가중치 불변도 검사한다.

seed 0 A+ paired +Y에서 해시 세 개와 모든 판독값이 일치했다. 283개 가중치가 감소했고 PDM은 검사 중 304회 발화했다. 시작 Y는 약 3.42 × 10⁻¹⁴ µm, Y 변화는 약 2.03 × 10⁻¹³ µm로 사실상 0이다. 한 조건에서 구현을 대조한 결과이며 방향 선호의 증거로 해석하지 않는다. 기록은 `data/local/conditioning98/live-jni.cSfhi7/result.json`이다. Android 기기 실행과 Kotlin 화면 동작은 이 호스트 검사 범위 밖이다.

### 연속 38초 호스트 할당 계측과 전류 입력 재사용

`tools/profile_android_continuous.py`는 호스트 JVM에서만 별도 JNI 진단 빌드를 만든다. 시뮬레이션 1 ms마다 한 번씩 총 38,000회 호출한다. 실제 앱의 화면 프레임별 묶음 실행과 GPU 작업을 포함하지 않는다. 아래 명령은 변경 전 보고서가 남은 로컬 작업 공간에서 비교한다. 첫 계측은 `--compare`를 생략하고 별도 파일로 저장한다.

```sh
PYTHONHASHSEED=0 OMP_NUM_THREADS=1 .venv/bin/python tools/profile_android_continuous.py data/local/conditioning98/android-dual/seed0 --sign 1 --compare data/local/conditioning98/memory.1n7Qd1/before.json > data/local/conditioning98/new-profile.json
```

seed 0 A+ paired +Y에서 변경 전 `MobileCast::Begin`이 1 ms마다 같은 인덱스 8과 9에 대한 map 노드를 두 개씩 할당했다. 각 인스턴스가 노드 두 개를 생성 시 한 번 할당하고 매 호출에서 양쪽 값을 모두 덮어쓰도록 변경했다. 회로와 적분, 난수 소비 순서는 그대로 유지했다. 표에서 실행 중 할당은 모델 로드 이후부터 38초 검사 종료까지다.

| 호스트 관측값 | 변경 전 | 변경 후 |
| --- | ---: | ---: |
| C++ new 호출 수 | 117,677 | 41,677 |
| C++ 요청량 (바이트) | 5,783,696 | 2,135,696 |
| 시뮬레이션 1초당 호출 수 | 3,096.8 | 1,096.8 |
| 시뮬레이션 1초당 요청량 (바이트) | 152,203 | 56,203 |
| JNI 호출 경과 시간 1초당 요청량 (바이트) | 106,447 | 39,205 |
| Java 검사 스레드의 시뮬레이션 1초당 할당 (바이트) | 1,444 | 1,444 |
| JVM 프로세스 RSS 로드 전 / 직후 (바이트) | 44,941,312 / 56,033,280 | 45,056,000 / 56,082,432 |
| JVM 프로세스 최대 RSS (바이트) | 63,275,008 | 62,537,728 |
| 1 ms 호출 P50 / P95 (ms) | 1.406 / 1.657 | 1.411 / 1.642 |
| cast 시작 구간 누적 (ms) | 7.886 | 5.426 |
| 신체 물리 누적 (초) | 51.140 | 51.278 |
| 뇌 계산 누적 (초) | 2.845 | 2.850 |
| JNI 호출 총 경과 시간 (초) | 54.334 | 54.476 |

할당 호출 수가 64.6%, 요청량이 63.1% 줄었다. 변경 후에도 신체 물리가 전체 JNI 시간의 약 94%를 차지했다. 두 실행에서 전체 속도가 개선됐다는 근거는 없었다. RSS는 JVM 전체의 관측값이며 두 번의 실행 차이를 이 최적화만의 효과로 귀속할 수 없다. C++ 카운터는 진단 라이브러리의 실행 스레드에서 일반 new/new[]로 요청한 바이트를 센다. MuJoCo의 직접 malloc, JVM, 정렬 전용 할당이나 해제량은 포함하지 않는다. Java 할당량에는 검사 코드가 포함된다. Android 기기 메모리와 속도는 별도 측정이 필요하다.

두 실행 모두 Python 기준과 18초 경계의 가중치·자세·뉴런별 누적 발화 해시, 가중치 변화 수, 시작 Y, Y 변화와 PDM 합계가 정확히 일치했다. 변경 전후 38,000개 프레임의 JNI 상태값 69개와 메시 값 1,470개를 순서대로 합산한 SHA-256이 동일했다. 뇌 0.1 ms 발화와 축·흉부 발화를 순서대로 기록한 누적 체크섬도 매초 일치했다. 원본과 초별 요약은 `data/local/conditioning98/memory.1n7Qd1/{before,after,summary}.json`이다.

### 제어 범위 재검사 생략 실험

앞서 제안한 `mjDSBL_CLAMPCTRL`을 별도 호스트 실행 경로에서 검증했다. 1 ms마다 검사한 제어값을 0.1 ms 하위 단계 10회에 재사용한다. 근육 입력 검사와 39개 고정 입력은 유지했다. 원본 번들의 해시, 499개 입력의 범위 [0,1]과 제한 여부, 제어 콜백·플러그인 부재를 확인했다. 임시 복사본에서만 포화 검사를 껐다. 해당 플래그를 원복한 두 컴파일 모델은 직렬화한 바이트까지 동일했다.

```sh
PYTHONHASHSEED=0 OMP_NUM_THREADS=1 .venv/bin/python tools/check_mobile_control_clamp.py data/local/research98/seed0
.venv/bin/python -m pytest -q tests/test_mobile_control_clamp.py
```

한 워커에서 각 모델을 250 ms씩 직렬 실행하고 매 구간 실행 순서를 뒤집었다. 시간은 폐루프 Step 호출만 측정했다. seed 0의 첫 10초를 두 차례 측정한 원자료는 `data/local/conditioning98/clamp.em0PAL/{report,repeat}.json`에 있다.

| 회차 | 기본 경과 초 | 생략 경과 초 | 시간 변화 | 생략이 빠른 구간 |
|---|---:|---:|---:|---:|
| 1 | 13.91877 | 13.86741 | −0.369% | 36/40 |
| 2 | 14.28187 | 14.23699 | −0.314% | 35/40 |

각 회차 10,000개 시점의 13노드 XYZ와 A1–A6 발화·cast가 두 C++ 경로에서 비트 단위로 일치했다. 매 구간 끝의 위치·속도·가속도·warmstart, 활성도·제어·작동기 힘·제약력, 접촉 및 제약 수와 지면 내부 상태도 일치했다. Python 저장 XY(10 ms, float32 µm) 최대 오차는 0이고 이벤트(1 ms) 불일치는 없었다. 두 측정 모두 절감 폭이 0.4% 미만이었다. 같은 시드의 짧은 호스트 측정이므로 Android 성능과 다른 입력에 대한 검증은 남아 있다. 기본 호스트·앱 경로는 그대로 유지했다.

### 앱 CMake 두 구성의 호스트 링크 검사

`PYTHONHASHSEED=0 .venv/bin/python tools/check_android_cmake_host.py`로 앱의 실제 `android/app/src/main/cpp/CMakeLists.txt`를 기본·연구 구성 각각 Release로 직렬 빌드했다. macOS CMake 4.3.1, JDK 17, 호스트 MuJoCo 4.1.0으로 두 공유 라이브러리를 로드했다. `NativeBridge.kt`의 17개 선언 중 기본 구성에서 11개, 연구 구성에서 17개 JNI 이름이 예상대로 해석됐다. `nativeResearchAvailable()`은 각각 false와 true였다. 기본 구성에서 없는 6개는 연구 생성 4종과 진행·해제다. `MainActivity.kt`와 debug의 `ResearchBenchmark.kt`에서 기능 확인 후 연구 경로로 진입한다.

배포 단계에서 다음 확인이 남는다.

- `android/app/build.gradle.kts`는 arm64-v8a와 x86_64 두 ABI를 지정한다. 선택 빌드는 각 ABI용 libmujoco.so를 요구한다. 호스트 검사는 임시 host 디렉터리에서 macOS 라이브러리로 링크했다. Android용 ELF의 SONAME, 전이 의존성, 페이지 정렬, APK 내 라이브러리 포함과 로더 동작은 확인하지 못했다.
- Gradle에 지정된 CMake 3.28.3 및 NDK, Kotlin 컴파일, JNI 인자 형식과 서명된 APK는 이 검사 범위에 포함되지 않는다. SDK 설치나 약관 처리는 하지 않았다.
- 기본 assets 경로 `data/parity`에 앱이 읽는 repeat·spatial TSV 두 파일은 있다. 연구 모델은 assets에 포함되지 않는다. 개발용 배포 시 앱 전용 filesDir에 연구·학습·촉각 번들을 별도로 배치해야 한다. 일반 release 설치에서 debug용 run-as 배포를 전제하면 안 된다.

### 개발 기기용 번들 사전 검사와 재현 가능한 아카이브

기존 tar 직접 복사 절차는 이전 schema의 파일이 남거나 전송이 중단되면 앱이 불완전한 폴더를 열 수 있다. 새로 설치한 연구용 debug 앱에는 아래와 같이 검증한 단일 아카이브를 준비할 수 있다. 이 도구는 기기와 통신하지 않는다. 기본 입력은 균일장 seed 0이다. 학습·촉각 옵션은 각각 생략할 수 있다.

```sh
PYTHONHASHSEED=0 .venv/bin/python tools/android_research_archive.py data/local/step98.tar \
  --training data/local/conditioning98/android-dual/seed0 --touch data/local/touch98/seed0
```

도구는 앱의 파일명·크기·seed·학습 헤더 조건, 모델별 manifest와 파일 해시, 촉각의 고정 입력과 원본 manifest 해시를 확인한다. 정렬된 USTAR 파일은 소유자와 시각을 고정하고 macOS 확장 메타데이터를 제외한다. 이미 있는 출력은 덮어쓰지 않는다. SHA256SUMS는 앱이 파일 목록을 검사하는 seed0 폴더 바깥에 둔다. 이 목록은 전송 오류를 찾기 위한 것이며 배포자 인증을 제공하지 않는다.

세 모드를 모두 준비한 개발 기기의 최초 설치 예시는 다음과 같다. 앱을 종료한 상태로 진행한다. 먼저 출력한 아카이브 SHA-256과 기기에서 받은 파일의 SHA-256을 대조한다. 이미 staging이나 대상 폴더가 있으면 절차를 중단한다. 아래 명령은 이번 호스트 검사에서 실행하지 않았다.

```sh
adb shell -T 'run-as org.oraclarva.mobile sh -c "mkdir -p files && mkdir files/step98-stage && cat > files/step98-stage/input.tar && sha256sum files/step98-stage/input.tar"' < data/local/step98.tar
# 두 해시가 일치할 때만 실행
adb shell 'run-as org.oraclarva.mobile sh -c "cd files/step98-stage && tar -xf input.tar && sha256sum -c SHA256SUMS && test ! -e ../research98 && test ! -e ../conditioning98 && test ! -e ../touch98 && mv conditioning98 .. && mv touch98 .. && mv research98 .."'
```

모드별 디렉터리 이동은 개별 연산이므로 세 번들의 전환 전체가 원자적이지 않다. 전송이 중단되면 앱을 시작하기 전에 staging과 대상 위치를 확인한다. 실제 호스트 입력으로 두 번 생성한 3,041,280바이트 아카이브는 바이트 단위로 일치했다. SHA-256은 `e207088e44023b01790b6dde7843d300ad662475de30b37dac77147ebb90ce40`이다. 로컬 추출 후 29개 파일의 체크섬이 모두 일치했다. 아카이브·조건화·촉각 단위 검사 9개가 통과했다.

### 균일장 번들 반복 로딩과 해제 후 RSS

`PYTHONHASHSEED=0 OMP_NUM_THREADS=1 .venv/bin/python tools/profile_android_load.py data/local/research98/seed0`로 호스트 JVM 한 프로세스에서 seed 0 연구 핸들을 201번 생성·해제했다. 실제 앱 JNI의 진단 빌드로 실행했다. 학습이나 물리 진행 호출은 없으며 단계별 카운터와 신경 이벤트 체크섬이 변하지 않았다. 원자료는 `data/local/conditioning98/load.ipiXs4/long.json`에 있다.

- 첫 생성 12.37 ms, 이후 200회 생성 P50/P95 7.89/13.50 ms, 해제 P50/P95 0.029/0.074 ms였다. 최초 생성 전에 라이브러리를 로드했다. 별도 Python 번들 검사는 2.66 ms였다. 앱의 Kotlin 검증·화면 준비·디스크 콜드 스타트는 측정하지 않았다.
- 이후 200회 생성당 일반 C++ new/new[] 요청 중앙값은 22,436회, 7,997,421바이트였다. 직접 malloc과 JVM 할당을 제외한 요청량이며 살아 있는 객체 크기와 구별한다.
- JVM 전체 RSS는 첫 생성 직전 38.02 MiB였다. 1·51·101·151·201번째 해제 직후에는 각각 49.86·120.12·130.81·131.34·132.23 MiB였다. 161번째 해제에서 201번째 해제까지 16 KiB 증가했다. 이 실행 후반에는 증가세가 크게 둔화했다. JVM 및 할당자의 메모리 보유와 실제 누수를 RSS만으로 구별할 수 없다. Android 기기 메모리는 별도 검사 대상이다.

### 수용체별 판독 난수의 Python 및 C++ 동등성

기본 모델과 분리한 호스트 실험 경로다. Python BrainStepper.enable_indexed_retrieval()과 C++ ORACLARVA_PROBE_COUNTER + ORACLARVA_PROBE_THIN을 비교했다. tests/test_mobile_brain.py의 test_indexed_odor_step98에서 실제 시드 0의 3,066 뉴런에 66 ms 양측 농도 변화를 주고 매 ms 양측 변환 상태, 5개 하행 집단, 뉴런별 발화 수·다음 배경 사건 시각·막전위가 정확히 일치했다. 20초 이동 전체나 Android 검증은 아니다. 진단은 고정 가중치 판독 전용이며 0.1 ms tick 2²⁰개, 신경 ID 4,096개 미만 범위다. 120초 본 시험 전에 시간 범위를 확대하고 별도 검증해야 한다.

### 120초 판독 범위 확장

난수 입력의 상위 비트 중 하나를 시간에 배정했다. 시드 30비트, 감각·배경 구분 1비트, 시간 21비트, 신경 ID 12비트다. 이전 짧은 판독의 시간 하위 20비트·시드·신경 ID 배치는 그대로다. 기존 104.8576초 한계 양쪽과 120초 마지막 tick을 Python 정수 참조, Numba, C++로 비교했다. 기존 20초 144건 대조는 확장 전 빌드에서 시작했다. 이 변경은 기본 모델의 난수열에 영향을 주지 않는다.

### JNI 핸들의 네이티브 힙 독립 검사

`PYTHONHASHSEED=0 .venv/bin/python tools/check_android_heap.py data/local/research98/seed0`는 macOS에서 앱의 실제 ResearchState를 생성하고 JNI 해제 함수를 호출한다. 201회 동안 진행·학습을 호출하지 않았다. JVM과 기존 할당 카운터를 제외하고 malloc_zone_statistics 및 task_info로 생성 전·보유 중·해제 후를 구분했다. 공유 native 소스는 변경하지 않았다.

- 첫 회 제외 핸들 보유 중 사용량 증가 중앙값은 20,275,360바이트였다. 최초 해제 후 3,613,248바이트, 마지막 해제 후 3,782,672바이트가 사용 중이었다. 두 시점 사이 사용량은 169,424바이트, 할당자 확보량은 24 MiB, RSS는 10.72 MiB 늘었다.
- 같은 명령에 `--leaks`를 추가해 별도 프로세스에서 201회 반복 후 macOS leaks --atExit로 검사했다. 최초 샌드박스에서는 task port 접근이 거부됐다. 진단 프로세스 접근을 허용한 재실행에서 종료 시 566개 할당 노드가 있었고 누수 판정은 0건, 0바이트였다. 결과 파일은 `data/local/conditioning98/load.ipiXs4/{heap.json,leaks_retry.txt}`이다.
- 시험한 생성·해제 경로에서는 반복적인 핸들 누수를 뒷받침하는 증거를 찾지 못했다. 도달 가능한 캐시, JVM 문자열 처리, Android 로더, 실제 시뮬레이션이나 다른 모드의 수명 문제까지 배제하지 않는다.

test_indexed_full_duration_crosses_counter_boundary에서 2뉴런 입력을 120초 동안 전개했다. 이전 인덱스 경계 전·경계·직후 및 종료 시점에서 구간 발화 수, 막전위, 전도도, 불응기, 지연 버퍼, 다음 배경 시각이 C++과 Python에서 모두 정확히 일치했다. 3,066 뉴런의 120초 신체 결합 검증은 별개다.

### 실제 L1 그래프의 120초 indexed retrieval 경계 검사

`PYTHONHASHSEED=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1 .venv/bin/python tools/check_indexed_l1_duration.py`로 기존 2뉴런 경계 검사를 Step 98 seed 0의 3,066뉴런에 확장했다. 다시 내보낸 그래프는 균일장 번들 brain.olb와 SHA-256이 동일했다. 기존 소형 검사의 고정 자극 130/390 Hz를 각각 왼쪽·오른쪽 후각 뉴런 6개씩에 적용했다. 실제 냄새 변환기를 통과하는 자극과 구분되는 수치 검사다. 기존 가중치와 기본 빌드를 유지하고 별도 호스트 실행 파일에서만 indexed retrieval을 켰다.

0.1 ms씩 1,200,000 tick을 연속 진행했다. 매초와 완료 tick 수 1,048,575·1,048,576·1,048,577·1,199,999를 합친 124개 검사점에서 구간별 뉴런 발화 수, 막전위, 전도도, 불응기, 지연 링, 다음 배경 사건 시각을 비교했다. Python과 C++의 68,433,120바이트가 일치했다. 총 발화 수는 2,926,057이었다. 원자료는 `data/local/conditioning98/indexed-l1.libSDX/result.json`이다. 검사점 사이 개별 발화 시각 전체, 학습, 신체 폐루프와 실기기 동등성은 이 검사에 포함되지 않는다.

### 영 토크 입력의 생략 가설과 사전 기준

Step 98의 Passive는 높이 조건을 통과한 노드에 매 하위 단계 수직 부착력을 적용한다. mj_applyFT에 명시적 (0,0,0) 토크를 주는 대신 API가 허용하는 null을 전달하면 회전 Jacobian과 영 벡터 곱 비용이 줄어들 수 있다. 힘·작용점·몸체·높이 판정·시간 간격·제약 풀이와 별도 부착 액추에이터는 그대로 둔다. 기존 호스트와 앱 기본 실행은 바꾸지 않는다.

사전 기준은 seed 0 폐루프 10초를 두 번, 250 ms 구간별 AB/BA 교차 순서로 한 워커에서 대조하는 것이다. 매 ms 46개 출력, 구간 끝의 기존 제어 포화 실험과 같은 내부 상태, Python 저장 자세·발화·cast 모두 정확 일치해야 한다. 두 회 모두 총 시간이 감소하고 각 회 40개 구간 중 과반에서 단축되면 후속 검토 대상으로 남긴다. 불일치가 나타나면 중단한다.

`PYTHONHASHSEED=0 OMP_NUM_THREADS=1 .venv/bin/python tools/check_mobile_null_torque.py data/local/research98/seed0`로 같은 번들을 두 번 로드하고 진단 빌드에서만 후보의 mjData 주소를 지정했다. 비교하는 두 객체 모두 같은 분기 비용을 부담한다. 제어 포화는 양쪽 모두 기본 설정이다. 원자료는 `data/local/conditioning98/torque.HIXtDY/report.json`이다.

| 회차 | 기본 경과 초 | 생략 경과 초 | 총 시간 변화 | 생략이 빠른 구간 | 구간 시간 차 중앙값 |
|---|---:|---:|---:|---:|---:|
| 1 | 13.99633 | 13.96993 | −0.189% | 29/40 | −0.512 ms |
| 2 | 14.14772 | 14.14359 | −0.029% | 29/40 | −0.551 ms |

두 회 모두 출력과 검사한 내부 상태가 비트 단위로 일치했다. Python 저장 XY 최대 오차 0 µm, 발화·cast 불일치 0이었다. 두 회 출력 SHA-256도 앞선 제어 포화 실험과 동일했다. 후속 검토 기준은 충족했지만 총 시간 차이가 0.2% 미만이고 호스트 시간 변동이 커 기본 실행 경로는 유지한다. 전체 경과 시간으로 회전 Jacobian의 개별 비용을 분리할 수는 없다.

### 부착력의 수직 Jacobian 직접 계산 사전 기준

이전 null 토크 실험은 위치 Jacobian 세 행과 일반 행렬 곱을 유지했다. 이번 독립 가설은 매 0.1 ms 최대 13회의 mj_applyFT 전체를 수직 한 행의 조상 자유도별 직접 계산으로 대체하면 폐루프 총 시간이 1% 이상 줄 수 있다는 것이다. 노드 순서와 힘·높이 조건은 유지한다. 각 노드의 위치에서 루트 하위 트리 질량중심을 뺀 벡터 r과 현재 cdof의 회전 성분 w, 병진 성분 v를 사용한다. 각 조상의 기여는 (v_z + (w × r)_z) × F_z이다. 하위 단계별 힘 배열 자체를 기본 함수와 비교하는 선행 검사에서 불일치가 있으면 속도 측정에 앞서 연산 순서를 확인한다. 허용오차를 도입하지 않는다.

동일 seed 0 번들로 10초씩 2회, 250 ms AB/BA 교차 대조, 매 ms 46개 출력 및 각 구간 끝 물리 상태와 기존 Python 저장값의 정확 일치를 요구한다. 두 회 모두 1% 이상 단축해야 실질 개선으로 판정한다. 기본 설정은 유지한다.

재현 명령은 `PYTHONHASHSEED=0 OMP_NUM_THREADS=1 .venv/bin/python tools/check_mobile_null_torque.py data/local/research98/seed0 --vertical`이다. 첫 선행 검사에서 초기 자세의 −0.0과 +0.0이 달랐다. 직접 곱한 수직 기여를 기본 내적과 동일하게 +0.0부터 누적하도록 수정했다. 이후 500 ms의 5,000개 하위 단계에서 각 부착력 적용 직후 39개 일반화 힘의 바이트 대조를 통과했다. 시간 측정에서는 이 추가 계산을 껐다.

| 회차 | 기본 경과 초 | 직접 계산 경과 초 | 총 시간 변화 | 단축 구간 |
|---|---:|---:|---:|---:|
| 1 | 13.56934 | 13.52489 | −0.328% | 30/40 |
| 2 | 13.59120 | 13.62399 | +0.241% | 25/40 |

두 회 모두 출력과 검사한 내부 상태가 일치하고 Python 저장 XY 최대 오차와 이벤트 불일치가 0이었다. 총 시간 단축은 재현되지 않아 1% 목표를 충족하지 못했다. 기본 코드 경로에는 채택하지 않는다. 원자료는 `data/local/conditioning98/vertical.iwn9e6/report.json`이다. 부착력 계산 축의 추가 최적화보다 이전 프로파일에서 큰 비중을 차지한 힘줄·제약 계산에 우선순위를 둔다.

### 호스트 실시간 1배속에 필요한 개선 폭

기존 측정만 다시 계산했다. 전체 시간 T 중 대상 구간 P를 s배 빠르게 만들면 예상 시간은 `T − P + P/s`이다. 목표 시간 D에 대한 예상 실시간 배율은 `D / (T − P + P/s)`이다. 따라서 나머지 시간이 D 이상이면 해당 구간만 최적화해서는 목표에 도달할 수 없다. 병렬화·메모리 대역폭·캐시 경쟁과 추가 검사 비용은 고정한다고 가정한 이론적 한계다.

**호스트 JVM 연속 학습·이동의 벽시계 기준.** `memory.1n7Qd1/summary.json`의 변경 후 기록은 38초를 54.47576초에 실행해 0.698배속이었다. 1배속에는 16.47576초, 즉 30.24%의 전체 시간 절감이 필요하다. 신체가 51.27793초(94.13%)여서 나머지 코드를 모두 무료로 실행해도 최대 0.741배속이다. 뇌만 2배 빠르게 해도 0.716배속이다. 나머지 비용을 그대로 두면 신체를 34.80217초 이하로 줄여야 한다. 이는 신체 1.4734배 가속, 시뮬레이션 1 ms당 신체 예산 약 916 µs에 해당한다. 화면 렌더링·기기 발열까지 고려한 여유는 포함되지 않았다.

**10초 균일장 폐루프의 스레드 CPU 예산.** 아래는 같은 `constraints.MseRoI/summary.json`의 14.82679 CPU초만 사용했다. 목표를 10 CPU초로 놓고 나머지 비용을 고정했다. 벽시계 1배속에 필요한 단일 스레드 예산을 점검하는 근사다. 기구학은 pos_kinematics, 제약 풀이는 constraint, 적분은 advance이며 서로 포함되지 않는 항목만 더했다. 상위 step, position이나 초기 자세의 mj_tendon 단독 시간은 중복 합산하지 않았다.

| 개선 대상 | 대상 CPU초 | 대상 2배 가속 후 총 CPU초 | 대상 비용이 0일 때 총 CPU초 | 10 CPU초 달성에 필요한 대상 가속 |
|---|---:|---:|---:|---:|
| 기구학 | 4.74682 | 12.45338 | 10.07997 | 단독 불가 |
| 제약 풀이 | 4.26695 | 12.69332 | 10.55984 | 단독 불가 |
| 적분 | 2.26351 | 13.69503 | 12.56328 | 단독 불가 |
| 기구학 + 제약 풀이 | 9.01377 | 10.31991 | 5.81302 | 2.153배 |
| 기구학 + 제약 풀이 + 적분 | 11.27728 | 9.18815 | 3.54951 | 1.748배 |

**다음 실험의 우선순위.** 먼저 실제 궤적에서 460개 공간 힘줄의 양 끝점 계산과 Jacobian 준비·누적 시간을 분리해 측정한다. 11개 인접 분절 쌍별로 공유 가능한 조상 자유도 목록과 고정 인덱스만 미리 구성하고 매 단계 고유한 부착점·모멘트 팔과 힘은 다시 계산하는 엔진 수준의 후보가 유력하다. 다음으로 제약 풀이의 선 탐색과 Cholesky 갱신에서 행렬 구조 준비와 수치 연산을 구분한다. 직전 스텝의 행렬값 재사용은 앞선 99,999쌍 검사에서 근거가 없었다. 두 영역을 모두 2배로 가속해도 약 0.320 CPU초가 부족하므로 적분에서도 약 14.14% 이상을 추가 절감해야 한다. 이 수치는 작업 예산이며 실제 가속 실적이 아니다.

**검증 범위.** 위 두 기록은 프로토콜·시간계·계측 방식이 달라 서로의 구간 비율을 곱하지 않았다. 앞선 벽시계 14.6812초 기록에서 기구학 전부 제거 시 9.8612초였던 추정과 이번 CPU 기준 10.07997초의 차이는 한 구간만으로 1배속을 장담하기 어려움을 보여준다. 120초 균일장 기록 170.916초(0.702배속)는 6개 워커 병행 조건이었다. 다음 후보는 물성·시간 간격·해법·허용오차와 부동소수점 누적 순서를 유지하고 하위 단계 힘줄 길이·Jacobian·일반화 힘·제약 상태부터 비교한다. 이후 같은 호스트의 비계측 교차 대조, 전체 궤적·이벤트·학습 상태 검증과 별도 Android 기기 측정이 필요하다. 호스트의 평균 처리율만으로 기기 프레임 지연이나 실시간 동작을 판정하지 않는다.

### 폐루프의 실제 자세에서 힘줄 위치와 Jacobian 분리 계측

`PYTHONHASHSEED=0 OMP_NUM_THREADS=1 .venv/bin/python tools/profile_mobile_tendons.py data/local/research98/seed0`로 시드 0 균일장 10초를 실행했다. MuJoCo 4.1.0의 공개 함수 mj_tendon은 경로와 Jacobian을 함께 계산한다. 따라서 원본은 함수 전체를 측정하고, 아래 두 부분 시간은 같은 입력으로 만든 별도 특화 구현에서 측정했다. 원본 함수 내부 각 부분의 직접 측정값으로 해석하지 않는다.

- 진단 실행 파일은 매 하위 단계의 제어 콜백에서 이미 계산된 site_xpos, subtree_com, cdof를 읽는다. 기본 모델의 상태·입력·통합 방식은 바꾸지 않는다. 460개 힘줄이 모두 부모·자식 노드의 두 site만 잇고 각 Jacobian 행의 열 인덱스가 자식의 3개 자유도와 일치할 때만 검사한다. 두 점에 공통인 상위 관절의 강체 운동은 두 점 사이 길이를 바꾸지 않는다.
- 위치 단계는 두 끝점의 현재 좌표를 복사하고 경로 주소·점 개수·종류, 길이와 단위 방향을 구한다. Jacobian 단계는 자식 관절별 점 속도를 힘줄 방향에 투영한다. site 자체를 전역 좌표로 변환하는 mj_kinematics 비용은 두 구현 모두 제외한다.
- 100,000개 하위 단계마다 길이·유효 경로 좌표·경로 메타데이터와 Jacobian 1,380개가 MuJoCo 결과와 바이트 단위로 일치했다. Python 저장 XY 최대 오차 0 µm, A1–A6 발화·cast 불일치 0이었다. 1 ms 출력 전체의 SHA-256도 앞선 기본 실행과 동일했다.
- 100단계마다 실제 자세를 복사해 총 1,000개 자세를 측정했다. 각 자세에서 함수별 12회 반복 평균을 내고 측정 순서를 순환했다. 복사와 검사는 측정 시간에서 제외했다. 단위는 460개 힘줄 전체를 한 번 처리하는 µs다.

| 함수 | 중앙값 | 평균 | P95 |
|---|---:|---:|---:|
| 원본 mj_tendon 전체 | 31.615 | 31.665 | 32.073 |
| 특화 위치·길이·경로 | 1.983 | 2.779 | 6.219 |
| 특화 Jacobian | 1.965 | 1.979 | 2.014 |
| 특화 두 단계 연속 호출 | 3.939 | 4.025 | 4.175 |

특화 연속 호출은 1,000개 자세 모두에서 더 빨랐다. 네 가지 측정 순서별 연속 호출의 중앙값은 3.924~3.955 µs였다. 실측한 원본과 연속 호출의 평균 차이에 100,000을 곱하면 10초당 2.764초 절감 여지가 있다. 같은 자세 반복에 따른 캐시 효과와 엔진 교체 비용은 이 추정에 들어 있지 않다. 실제 궤적은 여전히 원본 함수의 출력을 사용했다. 이 절감량만으로는 앞서 계산한 4.827 CPU초 차이를 메우기 어렵다. 다음 검증은 엔진의 원래 호출 지점에서 중복 계산 없이 교체할 수 있을 때 비계측 실행으로 수행해야 한다. 원자료는 `data/local/conditioning98/tendon.krcU16/report.json`에 있다.

### 특화 힘줄 계산의 폐루프 통합 사전 기준

설치된 MuJoCo 4.1.0은 mj_tendon 교체 콜백을 제공하지 않는다. 대신 공개 API들로 mj_step1의 해당 모델 계산을 구성할 수 있다. 정지 자세 한 건에서 속도·위치를 바꾸고 원본 mj_step1과 공개 API 순서를 비교했을 때 노출된 int32와 float64 배열이 모두 일치했다. 별도 호스트 빌드에서만 모델 조건을 검사하고 힘줄 단계를 특화 구현으로 한 번 계산한다. 이후 기존 Passive와 mj_step2를 그대로 호출한다. 초기화는 공통 경로를 유지한다.

한 워커로 seed 0 10초씩 두 회 AB/BA 교차 비교한다. 250 ms마다 물리 상태와 힘줄 길이·Jacobian·모멘트·힘, 매 ms 46개 출력 및 기존 저장 XY와 이벤트가 정확히 일치해야 한다. 격리된 통합 실험의 목표는 두 회 총 경과 시간 각각 10% 이상 단축이다.

`PYTHONHASHSEED=0 OMP_NUM_THREADS=1 .venv/bin/python tools/check_mobile_null_torque.py data/local/research98/seed0 --two-site`는 명령 이름의 영 토크 실험과 상호 배타적인 별도 옵션이다. `ORACLARVA_TEST_TWO_SITE` 빌드만 사용한다. 직전 별도 버퍼 시험의 계산을 `native/research_two_site.hpp`로 분리해 공유한다. 후보는 460개 힘줄의 위치·경로 및 Jacobian을 실제 mjData에 기록하고 관성·접촉·제약·전달·속도 관련 공개 함수를 호출한다. 원본 mj_tendon이 이 하위 단계에 중복 실행되지 않는다. 모델 버전, 구조, 적분기, 콜백·센서·플러그인·옵션 조건을 시작 시 확인한다. 이 구현은 한 워커 전용이며 앱과 일반 호스트 빌드에 포함되지 않는다.

| 10초 폐루프 | 기본 경과 초 | 특화 경과 초 | 시간 변화 | 특화 실시간 배율 | 단축 구간 |
|---|---:|---:|---:|---:|---:|
| 1회 | 13.93436 | 11.17220 | −19.823% | 0.895 | 40/40 |
| 2회 | 14.33376 | 11.49137 | −19.830% | 0.870 | 40/40 |

두 회 모두 사전 기준을 통과했다. 1 ms마다 XYZ 및 발화·cast 46개 값, 250 ms마다 힘줄 길이·속도·Jacobian·작동기 모멘트와 일반화 힘, 앞서 검사한 물리 내부 상태가 두 경로에서 바이트 단위로 일치했다. Python 저장 XY 오차 0 µm, 발화·cast 불일치 0이었다. 원자료는 `data/local/conditioning98/tendon-live.L6txAZ/report.json`이다.

동시에 Track B의 5개 워커가 실행되어 CPU 경합 가능성이 있다. 순서 교차로 같은 시간대의 상대 차이를 비교했으며 이 수치를 단독 실행이나 기기 성능으로 일반화할 수 없다. 실시간 1배속까지 추가로 1.17~1.49초를 줄여야 한다. 이 구현은 현재 seed 0 균일장 첫 10초와 MuJoCo 4.1.0에서만 폐루프를 검증했다. 다른 시드, 장기 실행, 학습·촉각 및 Android에서는 추가 검증이 필요하다.

다른 연구 시뮬레이션 종료 후 단독 재검사에서도 13.73838→11.00510초(−19.895%), 13.71233→10.99980초(−19.782%)로 80/80 구간이 단축됐다. 두 회 모두 XY 최대 오차 0 µm, 이벤트 불일치 0, 출력 해시 일치. 약 0.909배속으로 단독 호스트에서도 1배속 미달이다. 원본은 data/local/conditioning98/tendon-solo.FXBXhB/report.json, 명령은 .venv/bin/python tools/check_mobile_null_torque.py data/local/research98/seed0 --two-site.

### 특화 힘줄 폐루프의 추가 시드와 머리 촉각 대조

`PYTHONHASHSEED=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1 .venv/bin/python tools/check_two_site_touch.py`는 시드 1과 5를 두 워커로 나누고 각 워커에서 기본 경로와 특화 경로를 1 ms씩 번갈아 실행한다. 두 모델 모두 기존 Step 98 머리 촉각 프로토콜을 40초간 사용했다. 뇌의 감각 뉴런 34개에 [12,000, 12,500) ms 동안 각 150 Hz, 축 회로의 전방 감각 노드에 [12,000, 12,002) ms 동안 4 nA를 입력했다. 두 자극 파일의 SHA-256은 기존 Android 촉각 설정과 일치했다.

두 시드 총 80,000개 시점에서 3,066개 뇌 뉴런의 구간 발화 수·막전위·전도도·불응기·지연 링·다음 배경 사건 시각, 양측 감각 상태, 뇌와 축의 MDN 판독, 46개 출력과 기존 내부 물리 검사 항목이 모두 정확히 일치했다. 이번 검사는 힘줄 길이·속도·Jacobian·작동기 모멘트와 일반화 힘도 매 1 ms 대조했다. 물리 내부의 0.1 ms마다 비교한 것은 아니다.

| 시드 | 12~22초 변위 µm | 22~37초 변위 µm | A1–A6 발화 합계 |
|---|---:|---:|---:|
| 1 | +122.6 | +52.8 | 30 |
| 5 | +4.2 | +148.0 | 21 |

두 변위는 기존 Python 결과의 저장 정밀도 0.1 µm에서 일치했다. 각 시드의 A1–A6 발화 시각 전체·회복 파동 목록·반올림 전 두 변위도 이전 호스트 기록 `data/local/research98/touch98.jsonl`과 일치했다. Python 원자료의 두 시드 모두 후퇴와 복귀 판정은 거짓이다. 목표는 모델 변경 전후의 수치 동등성이며 행동 성공을 의미하지 않는다. 결과는 `data/local/conditioning98/tendon-touch.7eW5Cz/results.jsonl`에 있다. 학습·냄새 경사와 Android 실행은 이 검사에 포함하지 않았다.

### 특화 경로 잔여 비용과 힘줄 연산 통합 사전 기준

`PYTHONHASHSEED=0 OMP_NUM_THREADS=1 .venv/bin/python tools/profile_two_site.py`로 기존 특화 경로의 seed 0 균일장 10초를 다시 계측했다. Python 저장 XY와 이벤트가 모두 일치했다. 전체 11.4501초, 신체 10.6524초였다. mj_step1에 대응하는 공개 API 단계 3.3995초, 수동력 0.0744초, mj_step2 7.1626초, 수직항력 갱신 0.0108초다. 두 번째 단계의 제약 풀이 4.1000초와 적분 2.1720초가 가장 컸다. 첫 단계에서는 전달 0.6920초, 기구학 0.6486초, 속도·센서 0.5788초였다. 힘줄의 위치·길이 0.4716초, Jacobian 0.1972초, 결과 복사 0.0885초로 합계 0.7573초였다. 중첩 구간을 총계에 중복해 더하지 않는다. 원자료는 `data/local/conditioning98/tendon-profile.i88Yti/profile.json`이다.

제약 풀이와 적분은 앞선 검사에서 이전 행렬값 재사용 근거가 없었다. 다음 후보는 특화 힘줄의 세 단계를 한 반복문에서 수행하고 결과를 바로 mjData에 쓰는 방식이다. 길이와 방향은 기존 제곱합·제곱근·역수 곱 순서를 유지하고 짧거나 특수한 길이는 기존 API에 맡긴다. 첫 특화 구현을 대조군으로 사용한다. 250 ms AB/BA 교차, 시드 0 10초 두 회 각각 1% 이상 단축과 기존 정밀도 기준의 일치를 요구한다.

`tools/check_mobile_null_torque.py data/local/research98/seed0 --fused` 결과 두 회 모두 기존 특화 경로 및 Python 기준 자세·이벤트와 정확히 일치했다. 그러나 11.46328→11.64351초(+1.572%, 0/40구간 단축), 11.43034→11.60031초(+1.487%, 2/40구간 단축)로 악화했다. 채택하지 않는다. 원자료는 `data/local/conditioning98/tendon-profile.i88Yti/fused.json`이다.

후속 대조는 두 순차 반복문과 기존 mju_normalize3 호출을 유지한 채 위치·길이와 Jacobian을 직접 기록해 중간 복사만 없앤다. 동일한 정확성 및 1% 기준을 유지한다.

`PYTHONHASHSEED=0 OMP_NUM_THREADS=1 .venv/bin/python tools/check_mobile_null_torque.py data/local/research98/seed0 --direct` 결과 두 회 모두 1 ms 출력과 250 ms 간격의 내부 물리 상태가 기존 특화 경로와 정확히 일치했다. Python 저장 XY와 이벤트 불일치도 없었다. 두 번의 출력 SHA-256이 앞선 원본과 같았다. 원자료는 `data/local/conditioning98/tendon-profile.i88Yti/direct.json`이다.

| 10초 폐루프 | 기존 특화 경과 초 | 직접 기록 경과 초 | 시간 변화 | 단축 구간 |
|---|---:|---:|---:|---:|
| 1회 | 11.92368 | 11.50184 | −3.538% | 40/40 |
| 2회 | 11.11254 | 11.04435 | −0.614% | 36/40 |

두 번 모두 단축했지만 2회차는 사전 기준 1%에 미달했다. 첫 회 절감량은 별도 계측의 복사 시간 자체보다 컸으므로 순수 복사 비용으로 해석할 수 없다. 직접 기록과 한 반복문 통합은 진단 옵션에만 남겨 두며 기존 특화 및 일반 경로를 유지한다. 결과가 좋은 직접 기록 실행도 10초에 11.04초가 필요했다. 이 단계만으로 실시간에 도달하지 못한다.

### implicitfast 속도 미분 계산 특화 사전 기준

Step 98 4.1.0 모델의 속도 미분에는 지면 저항 26개와 관절 감쇠만 기여한다. 정지 상태에서 임의로 지정한 위치·속도·활성도 한 건의 확인 결과, 저항별로 (계수 × 모멘트 행 원소) × 모멘트 열 원소를 순서대로 누적하고 마지막에 관절 감쇠를 빼면 qDeriv가 정확히 일치했다. 그 하삼각부로 M − dt × qDeriv를 구성한 후 공개 mj_factorM과 mj_solveM을 호출하면 qH와 적분한 속도도 일치했다. 캐시한 이전 행렬은 사용하지 않는다.

별도 호스트 후보는 첫 특화 힘줄 경로에서 적분만 바꾼다. 기존 조건에 더해 250 ms 경계에서 qDeriv, qH, qHDiagInv도 바이트 단위로 비교한다. seed 0 10초 두 회 AB/BA 교차 대조 모두 정확히 일치하고 각각 1% 이상 단축해야 후속 후보로 남긴다.

`PYTHONHASHSEED=0 OMP_NUM_THREADS=1 .venv/bin/python tools/check_mobile_null_torque.py data/local/research98/seed0 --implicit`는 기존 두 단계 특화 힘줄 경로를 대조군으로 사용한다. 후보는 `native/research_implicit.hpp`의 호스트 실험 코드로 속도 미분을 현재 모멘트에서 계산하고 별도 mjData에 수정 관성 행렬을 구성한다. 제약 풀이는 기존 mj_fwdConstraint를 그대로 호출한다. 시간 간격·물성·기존 힘·제약 해법은 유지한다. 기존 FILTEREXACT 활성도 갱신과 동일한 연산 순서를 적용한다. 이 경로는 MuJoCo 4.1.0 및 검증한 신체 파일 해시와 활성도·감쇠 구조에 한정한다. 일반 빌드에는 포함하지 않는다.

| 시드 0 균일장 10초 | 특화 힘줄 경과 초 | 특화 힘줄 + 적분 경과 초 | 총 시간 변화 | 후보 실시간 배율 | 단축 구간 |
|---|---:|---:|---:|---:|---:|
| 1회 | 11.29193 | 10.05103 | −10.99% | 0.995 | 39/40 |
| 2회 | 11.46325 | 9.91229 | −13.53% | 1.009 | 40/40 |

두 회 모두 기존 1 ms 출력 및 250 ms 물리 검사와 추가한 미분·분해 행렬 항목이 정확히 일치했다. Python 저장 XY 오차 0 µm, 발화·cast 불일치 0이었다. 46개 출력의 전체 SHA-256은 앞선 기본 실행과 동일했다. 매 0.1 ms의 중간 행렬을 모두 저장·비교한 것은 아니다. 두 회 모두 후속 검토 기준을 통과했으며 원자료는 `data/local/conditioning98/implicit.WQ3ajP/report.json`이다.

한 회는 실시간보다 0.051초 느리고 다른 회는 0.088초 빨랐다. 두 번 모두 여유가 작으므로 장시간 지속 1배속이나 Android 실시간 달성으로 해석할 수 없다. 추가 시드·학습·감각 입력과 장기 실행, 화면 렌더링 및 기기 발열은 검증이 남아 있다.

### 특화 힘줄 및 적분의 120초 연속 검증

`PYTHONHASHSEED=0 OMP_NUM_THREADS=1 .venv/bin/python tools/check_implicit_duration.py`로 seed 0 균일장에서 초기화 후 한 번도 재시작하지 않고 120초를 실행했다. 한 프로세스에서 1,200,000회 물리 하위 단계와 120,000회 신경·신체 폐루프를 계산했다. 경과 시간에는 매 ms 46개 값의 바이너리 기록과 매초 출력 버퍼 비우기가 포함된다. 컴파일·번들 로딩·후처리와 Android 화면 렌더링은 제외했다.

- 120초의 벽시계 경과는 **120.48626초, 0.99596배속**이었다. 시뮬레이션 1초당 경과 시간의 P50과 P95는 각각 0.98470초, 1.13440초였다. 겹치지 않는 10초 구간 12개 중 6개만 1배속 이상이었다. 가장 느린 구간은 90~100초의 0.93435배, 가장 빠른 구간은 20~30초의 1.04881배였다.
- Python의 10 ms 저장 프레임 12,000개에서 13개 노드 전체의 XY 최대 오차는 0 µm였다. 120,000개 시점의 A1–A6 및 cast 이벤트 불일치도 0이었다. 각 채널 사건 수는 21·21·20·20·20·38·20이다. 처음 10초의 전체 46개 출력은 앞선 비특화 호스트의 바이트 해시와 같았다. 120초 전체의 신경·물리 내부 배열을 비특화 실행과 직접 비교한 것은 아니다.
- 다른 워커와의 자원 경합 가능성이 있는 호스트 단일 측정이다. 전체 0.486초 초과와 구간 변동을 고려하면 지속 1배속 달성으로 판정할 수 없다. 이전 경합 조건이 다른 170.916초 결과와의 비율을 통제된 가속률로 사용하지 않는다.

초별 경과와 10초 구간, 기준 파일 및 전체 출력 SHA-256은 `data/local/conditioning98/implicit-long.6LG1wQ/report.json`에 기록했다. `tests/test_implicit_duration.py`는 전체 배율이 총 경과 시간으로 계산되는지와 누락·비유한 표본 거부를 확인한다.

### 호스트 JNI에서 특화 적분을 사용한 38초 연속 학습·이동

```sh
PYTHONHASHSEED=0 OMP_NUM_THREADS=1 .venv/bin/python tools/profile_android_continuous.py \
  data/local/conditioning98/android-dual/seed0 --sign 1 --implicit \
  --compare data/local/conditioning98/memory.1n7Qd1/after.json
```

`--implicit`은 Android용 research_bridge.cpp를 호스트 JVM의 한 핸들 전용 진단 라이브러리로 컴파일할 때만 두 단계 특화 힘줄과 속도 미분 특화를 함께 사용한다. 연구 신체 파일 두 개의 원본 해시를 확인한다. 최종 스냅샷에서 두 경로가 같은 몸에 연결됐으며 적분용 보조 데이터가 생성됐는지 확인하고 핸들 해제 시 초기화한다. 기기용 빌드에서 이 진단 플래그는 금지된다. 기존 앱 빌드와 기본 JNI 동작은 유지한다.

시드 0 A+ paired 조건에서 같은 몸으로 18초 학습 후 +Y 냄새 A 경사에서 20초 이동했다. 학습 경계의 가중치·뉴런별 누적 발화·자세 해시와 모든 Python 판독값이 정확히 일치했다. 가중치 283개가 감소했고 PDM 304회, Y 변화 약 2.03 × 10⁻¹³ µm로 사실상 0이었다. 기존 JNI와 비교한 38,000개 프레임의 상태값 69개 및 메시 값 1,470개 전체 SHA-256은 `5aa652424450d313484ed90878efa1721c63fce0329240a4013e9e842f7dc5e3`로 같았다. 매초 누적 신경 체크섬도 일치했다.

1 ms 단위 JNI 호출 누적 40.624초(0.935배속), P50/P95 1.039/1.284 ms, 신체 계산 누적 37.330초였다. JVM 전체 최대 RSS는 64,962,560바이트였다. 할당 계측을 켠 실행이며 Java 프레임 해시 계산과 GPU 렌더링은 JNI 시간에서 제외된다. 이전 일반 경로 기록은 호스트·번들 메타데이터가 없는 과거 측정이므로 시간 차이를 통제된 비교로 해석하지 않는다. 실기기와 다른 조건에서의 동등성은 남아 있다. 원자료는 `data/local/conditioning98/jni-implicit.J6FSxf/report.json`이다.

### 계측 없는 JNI 호출과 앱의 10 ms 계산 예산

`PYTHONHASHSEED=0 OMP_NUM_THREADS=1 .venv/bin/python tools/check_android_latency.py data/local/conditioning98/jni-implicit.J6FSxf/report.json`은 같은 특화 힘줄·적분 빌드에서 네이티브 할당 추적, 발화 체크섬, 단계 시계를 끈다. seed 0 A+ paired +Y 38초를 한 JVM에서 두 번 순차 실행했다. Java에서 JNI 진입 전후만 측정했다. 프레임 해시 계산, 핸들 초기화, 화면 그리기와 프레임 대기는 제외했다. 학습 경계 검증용 호스트 누적 발화 수는 유지했다.

첫 실행은 매 1 ms 호출한다. 두 번째는 OraclarvaRenderer의 예산 식을 이용해 1틱에서 시작하고 다음 호출의 틱 수를 직전 틱 수 × 10 ms / 직전 경과 시간의 정수부로 설정한다. 범위는 1~50이며 마지막은 남은 틱 수로 제한한다. 항상 계산할 작업이 있다고 가정한다. 실제 앱에서는 프레임 시계, 남은 시간 누적량과 렌더링도 영향을 준다.

| 방식 | JNI 호출 수 | 누적 경과 초 | 실시간 배율 | 호출 P50/P95 ms | 평균 ms/틱 |
|---|---:|---:|---:|---:|---:|
| 매 1 ms | 38,000 | 40.36889 | 0.9413 | 1.037 / 1.272 | 1.0623 |
| 10 ms 예산 | 4,225 | 39.95241 | 0.9511 | 9.504 / 10.002 | 1.0514 |

- 묶음당 중앙값은 9틱이며 219회(5.18%)는 10 ms를 넘었다. 호출 수는 88.9% 감소했으나 총 시간 차이는 0.416초(1.03%)였다. 1 ms 방식에서 학습 18초의 JNI 시간은 19.745초, 이동 20초는 20.624초였다. 두 구간 모두 실시간 예산을 넘었다.
- 이전 계측 포함 실행은 40.624초였고 이 가운데 신체가 37.330초(91.9%)였다. 이번 1 ms 비계측 실행과의 차이는 약 0.255초다. 서로 다른 시점의 단일 측정이고 묶음 실행도 고정 순서이므로 차이 전부를 계측 또는 호출 비용에 귀속하지 않는다. 큰 폭의 호출 수 감소에도 시간이 비슷하다는 결과와 기존 단계별 기록은 신체 계산을 우선 줄여야 함을 뒷받침한다.
- 매 1 ms의 전체 38,000개 상태·메시 해시는 기존 계측 빌드와 같았다. 묶음 호출의 모든 반환 프레임은 같은 시점의 단일 호출 프레임과 일치했다. 두 최종 스냅샷은 바이트가 같았고 기존 Python 학습·이동 판독도 모두 일치했다. 실기기 처리율이나 화면 FPS를 측정한 결과는 아니다.

원자료는 `data/local/conditioning98/jni-latency.IO9vsW/report.json`이다. `tests/test_android_latency.py`는 예산 계산, 마지막 부분 묶음, 잘못된 틱 수 거부를 검사한다.

### 실기기 특화 빌드 전 안전성 점검

현재 앱의 선택적 MuJoCo 빌드와 호스트 전용 특화 경로는 구분된다. `android/app/src/main/cpp/CMakeLists.txt`는 MuJoCo가 제공될 때 일반 연구 JNI를 켠다. 특화 적분·힘줄 플래그를 전달하지 않는다. `research_bridge.cpp`는 기기에서 단일 핸들 진단 옵션을 거부한다. 두 특화 헤더에도 각각 Android 컴파일 차단을 추가해 JNI 진단 플래그를 생략하고 개별 플래그만 강제하는 경우를 막았다. 기본 MuJoCo 경로에는 두 헤더가 포함되지 않는다.

- `research_two_site.hpp`의 경로·출력 버퍼와 후보 포인터, `research_implicit.hpp`의 후보 포인터와 보조 mjData는 프로세스 전역이다. 현재 실험에서는 단일 활성 핸들만 다룬다. 앱의 ResearchOrganism은 비동기 생성 후 adopt로 작업 스레드에서 GL 스레드로 소유권을 넘긴다. 새 핸들 준비와 이전 핸들 해제가 겹치면 단순 전역 포인터 확인만으로 동시 접근을 막지 못한다. 스레드별 저장소로 옮기는 것만으로도 소유권 이전을 해결할 수 없다. 기기 적용 전에는 경로·출력·보조 메모리를 개별 몸체에 귀속하고 생성 실패, 취소, 인계 및 교차 해제를 검증해야 한다.
- 앱에서 manifest의 개별 SHA-256을 확인해도 manifest 자체를 함께 바꾼 다른 모델이 특화 계산의 가정을 만족한다고 볼 수 없다. 특화 실행 전 호스트와 같은 원본 body.xml 및 body.params 해시 고정, MuJoCo 헤더와 런타임 4.1.0, double 정밀도, 적분기·구조 검사가 필요하다. Android 두 ABI별 연산 순서와 수치 동등성, 실행 중 메모리와 지속 속도는 별도다.
- `PYTHONHASHSEED=0 .venv/bin/python tools/check_implicit_preflight.py`는 호스트에서 두 헤더의 Android 매크로 차단을 각각 확인한 뒤, 원본 MJCF를 읽어 특화 계산에 필요한 구조와 보조 버퍼 할당을 검사한다. 원본은 통과했고 메모리상 힘줄 감쇠·관성·고차 감쇠, 관절 고차 감쇠, 활성도 시정수, 출력 주소, 제어 수, 지면 구동 동역학, 힘줄 열 인덱스, 질량 행 구조, 시간 간격, 적분기 변경 12건을 모두 거부했다. 원복 후에도 원본 검사를 통과했다. 이 명령은 물리 진행·학습을 호출하지 않는다. Android 매크로 검사는 호스트 전처리 결과이며 NDK 빌드가 아니다.
- 별도의 회귀 테스트 선택에서 기존 ResearchProbe가 포함되어 기본 JNI를 1 ms 진행한 검사도 실행됐다. 특화 경로의 추가 시뮬레이션이나 SDK 설치는 하지 않았다.

### 특화 계산 버퍼의 몸체별 소유와 JNI 핸들 인계

위 안전성 점검에서 확인한 전역 상태 문제를 수정했다. `native/mobile_mujoco.hpp`의 각 MobileMujoco가 특화 모드 선택 시 전용 `two_site::Workspace`와 `implicit_test::Workspace`를 소유한다. 힘줄 경로·결과 배열, 적분용 보조 mjData와 계측 누계가 개별 몸체에 귀속된다. 전역 후보 포인터 비교와 JNI 해제 시 다른 핸들의 공유 상태를 초기화하던 코드를 제거했다. 소유자가 해제될 때 보조 데이터가 원본 모델보다 먼저 소멸한다. 여러 핸들이 존재할 수 있으며 같은 핸들은 한 번에 한 스레드만 사용한다. 이전 단일 핸들 제한에 관한 설명은 변경 전 기록이다.

`PYTHONHASHSEED=0 OMP_NUM_THREADS=1 .venv/bin/python tools/check_android_handoff.py`는 특화 JNI 호스트에서 다음 수명 주기를 한 번에 한 워커로 검사한다.

1. 작업 스레드가 생성한 핸들을 주 스레드가 인수한다. 138번째 틱만 작업 스레드로 다시 넘기고 이후 주 스레드가 이어서 진행한다. 매번 Future.get으로 이전 작업의 완료를 기다린다.
2. 별도 핸들을 동시에 유지하고 주 핸들 257 ms 시점에 다른 호출 묶음 크기로 257 ms까지 따라잡는다. 상태값 69개와 메시 1,470개가 모두 동일했다. 작업 스레드가 두 번째 핸들을 해제한 뒤 주 핸들만 계속 진행했다.
3. 학습 완료 뒤 18,001 ms 시점에 반대 경사로 세 번째 핸들을 만들고 첫 적분 전에 취소·해제했다. 주 핸들은 38초까지 완료했다.

시드 0 A+ paired +Y의 전체 38,000개 프레임 SHA-256은 기존 `5aa652424450d313484ed90878efa1721c63fce0329240a4013e9e842f7dc5e3`와 같았고 Python 학습·이동 판독 불일치가 없었다. 원자료는 `data/local/conditioning98/handoff.2H7O5L/report.json`이다. 모델 사전 검사 12개 거부 사례, 합성 단위 검사 6개와 기본·계측·직접 기록 구성 구문 검사도 통과했다. 한 핸들에 대한 동시 호출이나 여러 계산 스레드의 경쟁 검사는 포함하지 않았다. Android 매크로 차단은 실기기 수치·성능 검증 전까지 유지한다.

### 같은 호스트 JVM의 독립 핸들 두 개 동시 실행

`PYTHONHASHSEED=0 OMP_NUM_THREADS=1 .venv/bin/python tools/check_android_concurrent.py`는 같은 특화 JNI 라이브러리에서 독립 핸들과 상태·메시 버퍼를 하나씩 소유한 스레드 두 개를 시작한다. 각 개체는 seed 0 A+ paired로 18초간 학습하고, 이후 냄새 A의 +Y 또는 −Y 경사를 20초간 경험한다. 생성 직후 두 스레드가 함께 시작하고 각자 1 ms씩 38,000회 진행한 뒤 자신의 핸들을 해제한다.

- 두 루프의 공통 측정창은 40.36347초였다. JNI 진입부터 반환까지의 구간들을 교차 계산한 중첩 시간은 38.25191초였다. 스레드별 CPU 시간 40.35880초와 40.30720초의 합은 경과 시간의 1.99849배로, 두 스레드가 실질적으로 병렬 실행됐다. 이 측정에는 Java 해시 계산이 포함되며 렌더링과 화면 대기는 제외한다.
- 각 방향의 38,000개 반환 프레임에서 상태 69개와 메시 1,470개의 전체 해시를 직렬 기준과 비교했다. +Y는 앞선 직렬 실행과 동일한 `5aa652424450d313484ed90878efa1721c63fce0329240a4013e9e842f7dc5e3`였다. −Y는 병렬 실행 종료 후 같은 JVM에서 다시 직렬로 검증했다. 전체 프레임 SHA-256 `bb5eefe689209ee084ea78b7efbc76f62ed2500e3fa4d8302915bc28308ed746`과 최종 스냅샷 바이트 모두 일치했다.
- Python 결과와 비교한 학습 경계 가중치·누적 발화·자세 해시 및 모든 판독값이 두 방향 각각 정확히 일치했다. +Y와 −Y의 검사 구간 Y 변화는 각각 약 0과 −116.8553 µm, PDM은 304회와 219회였다. 두 조건은 같은 학습 이후 서로 다른 궤적을 만들었다.

원자료는 `data/local/conditioning98/concurrent.ovf6uZ/report.json`이다. 서로 다른 핸들의 동시 실행 한 건을 검증했다. 같은 핸들에 대한 동시 접근은 허용하지 않으며 이 결과가 모든 경쟁 상태의 부재나 Android 기기 동작을 보증하지 않는다.

### 기기 검증용 Debug 특화 빌드 준비

개별 몸체의 버퍼 소유와 스레드 인계를 검증한 뒤, 이전의 일괄 차단을 명시적으로 켜는 Debug 빌드로 한정해 완화했다. 기본은 OFF다. 선택 속성을 전달하지 않은 일반 MuJoCo 빌드, 축소 빌드와 release 경로는 기존 계산을 유지한다. 다음 명령은 Android 개발 환경이 갖춰진 경우를 위한 예시이며 이번 호스트에서는 실행하지 않았다.

```sh
(cd android && ./gradlew :app:assembleDebug -PoraclarvaMujocoRoot=/absolute/path/to/android-mujoco -PoraclarvaSpecializedDebug=true)
# 검증한 원본 균일장 번들을 배치한 뒤 실제 실행 구성 확인
.venv/bin/python tools/benchmark_android_research.py --specialized
```

- Gradle은 debug 속성이 true일 때만 CMake의 ORACLARVA_SPECIALIZED_DEBUG를 켜고 release에서는 명시적으로 끈다. CMake도 Debug 이외 구성과 MuJoCo 경로 누락을 거부한다. Android 전처리에서는 기기용 명시 플래그가 없거나 NDEBUG가 있으면 특화 헤더를 거부한다. 호스트 JNI 진단 매크로와 기기 검증용 플래그를 분리했다.
- 균일장과 연속 학습에만 특화가 적용된다. Kotlin은 기존 개별 파일 검증 후 균일장 원본과 A+ paired 연속 학습 원본의 manifest 바이트 SHA-256도 고정한다. 다른 학습 번들로 연속 모드를 열면 명시적으로 거부한다. 일반 학습 뒤 새 몸에서 판독하는 모드와 머리 촉각은 일반 연구 경로를 유지한다. 특화 모드에는 실험 물리 표시가 추가된다. 기기 벤치마크에 specialized_debug가 기록된다. `--specialized`와 `--no-specialized`는 표시가 누락되거나 요청 구성과 다르면 거부한다.
- `PYTHONHASHSEED=0 .venv/bin/python tools/check_android_cmake_host.py --smoke`로 실제 앱 CMake의 축소 Release, 일반 연구 Release, 특화 Debug를 호스트에서 차례로 빌드했다. 새 기능 조회 함수를 포함해 JNI 이름 12·18·18개를 확인했다. 두 연구 구성에서 호스트 JVM으로 각각 1 ms 진행해 Python 저장 XY, 메시 중심, 일시정지 동작을 확인했다. 강제 Release 특화 및 MuJoCo 경로 누락은 구성 단계에서 거부됐다. 호스트 컴파일러에서 Android 매크로를 지정한 조건부 C++ 구문 검사도 통과했다. 결과는 `data/local/conditioning98/debug-cmake.8O87fq/smoke.json`에 있다.
- 이 검사는 Android용 ELF와 NDK, Kotlin/Gradle 빌드, APK의 의존 라이브러리 포함·페이지 정렬, 기기 로더와 스레드 전환, 장기 수치 동등성·열 부하·렌더링을 다루지 않는다. 기존 개발용 SDK 설치 또는 약관 처리는 진행하지 않았다. Debug 옵션을 제품 기본값으로 승격하지 않았다.

### 기기 벤치마크에서 선택 가능한 10초 수치 대조

속도 측정만으로는 기기에서 같은 궤적이 나왔는지 판단할 수 없다. Debug 계측에 `--parity`를 추가했다. 앱의 측정 구간과 메모리 표본 수집을 마치고 기존 몸체를 닫은 뒤, 새 균일장 seed 0 몸체로 10초를 1 ms씩 진행한다. 10 ms마다 13개 노드의 XY를 µm 단위 big-endian float32로 기록하고, 매 ms의 A1–A6와 cast 사건은 누적 카운터의 차분을 채널별 1바이트로 기록한다. 각 스트림의 SHA-256만 반환한다. 0부터 세는 Python의 첫 표본은 첫 JNI 틱 직후 상태에 대응한다.

```sh
# 호스트에서 실제 앱 CMake 두 연구 구성과 Debug Java 검사기를 함께 검증
PYTHONHASHSEED=0 OMP_NUM_THREADS=1 .venv/bin/python tools/check_android_cmake_host.py --parity
# 해당 빌드가 설치된 개발 기기에서 각각 사용
.venv/bin/python tools/benchmark_android_research.py --specialized --parity
.venv/bin/python tools/benchmark_android_research.py --no-specialized --parity
```

기기 명령은 원본 manifest를 요구한다. 로컬 Python seed0.npz에서 직접 계산한 두 해시 및 10,000틱 수와 기기 보고서를 대조한다. 결과가 누락되거나 하나라도 다르면 정상 성능 보고서로 받아들이지 않는다. 기기 외부에는 기준 궤적을 보내지 않는다. 해시 검사는 전체 일치 여부를 확인하며 첫 차이 시점이나 오차 크기는 제공하지 않는다.

호스트의 일반 연구 Release와 특화 Debug가 각각 1,000개 XY 프레임과 10,000개 사건 시점에서 Python 기준과 모두 일치했다. 두 구성의 XY SHA-256은 `1b00e805285d823b1d00ba22f23186e7c2406ac23a58ad3f685a99818bdcec02`, 사건 SHA-256은 `2485d19df9c200bdcb1057a18464ad8c10373c0ba6af4154df919e3bf4bdf9db`였다. 원자료는 `data/local/conditioning98/debug-parity.s8mzAE/result.json`이다. 벤치마크 단위 검사 4개가 통과했다. 실제 앱의 CMake와 공유 Java 코드는 호스트에서 실행했으며 Android 계측 클래스·APK·기기는 아직 검증하지 않았다.

### 특화 Debug의 연속 학습과 행동 대조

`PYTHONHASHSEED=0 OMP_NUM_THREADS=1 .venv/bin/python tools/check_android_cmake_host.py --learning`으로 실제 앱 CMake, JNI, 공용 Java 판독기를 호스트에서 실행했다. 축소 Release와 일반 연구 Release도 빌드하고 연구 두 구성에서 기본 환경 1 ms를 확인했다. 특화 Debug에서만 seed 0 A+ 훈련과 −Y 탐색을 한 몸으로 38초 실행했다. Python 기준은 `continuous98/0/1_A+_-1.json`, 호스트 결과는 `data/local/conditioning98/debug-learning.572kYJ/compensated.json`이다.

훈련 중 3,066개 뉴런별 누적 발화 수, 훈련 종료 13개 노드의 XYZ 자세, KC→MBON 222×48 가중치가 각각 Python과 바이트 해시까지 일치했다. 가중치 283개가 감소했고 탐색 종료 시에도 훈련 종료값을 그대로 유지했다. PDM 219회와 Y 변위 −116.85529456160486 µm도 일치했다. 최초 Java 순차 합산에서는 변위가 −116.8552945616049 µm였다. Python 3.14와 같은 보정 합산을 적용해 허용오차 없이 다시 대조했다. 최종 가중치 한 비트를 바꾼 복사본을 거부하는 검사와 벤치마크·연속 학습 단위 검사 6개도 통과했다.

기기에서는 특화 Debug APK와 기본 및 훈련 번들이 모두 준비된 뒤 `.venv/bin/python tools/benchmark_android_research.py --specialized --learning`으로 재검사할 수 있다. 성능 측정을 마친 뒤 별도 개체로 학습을 실행하며 원본 훈련 manifest를 확인한다. Android의 훈련 발화 누계와 스냅샷 JNI는 특화 Debug에만 추가했다. 이번 결과는 한 조건의 누계와 경계 상태에 한정된다. 발화 시계열 전체, 다른 조건의 일반화, Kotlin 계측 및 실기기 실행은 이 검사에서 확인하지 않았다.

### 60 Hz 렌더러의 JNI 실행 예산

호스트 `tools/check_android_cmake_host.py --learning`의 특화 Debug 검사를 10 ms 고정 묶음에서 앱의 동적 묶음으로 바꿨다. 첫 호출 1틱, 다음 예산은 직전 틱 수 × 10 ms / JNI 소요 시간을 내림해 1~50으로 제한한다. 매 프레임 1/60초를 누적하고 잔여는 최대 1 ms만 보관한다. 앱과 마찬가지로 상태와 정점 배열을 매번 받으며 모든 호출에서 시뮬레이션 시계를 검증한다. 앱 자체는 변경하지 않았다.

`data/local/conditioning98/adaptive.lQkVBg/report.json`의 A+ −Y 38초 실행에서 4,075회 JNI 합계 38.573초(0.985배속), 중앙값 9.467 ms, P95 9.994 ms였다. 196회가 10 ms를 초과했고 16.667 ms 초과는 없었다. 앞 절의 가중치·발화·자세 해시와 PDM 및 변위가 모두 일치했다. 관련 단위 검사 6개도 통과했다.

한 화면당 한 호출을 허용하면 이 표본은 4,075/60 = 67.92초, 즉 0.560배속에 해당한다. 이는 수면·GL·Android 스케줄링을 제외한 호스트 호출 기록 기반 계산이다. 이 조건에서는 JNI만 약 1배속에 도달해도 화면 주기와 10 ms 예산이 진행 속도를 제한한다. 같은 예산에 매 프레임 평균 16.67틱을 담으려면 1틱당 약 0.60 ms 이하가 필요하다(관측 1.015 ms). 다음 대조는 프레임마다 상태를 읽는 동안 별도 단일 소유 스레드에서 물리를 연속 실행할 때의 처리량과 표시 지연이다. 기기 수치와 발열 영향은 미측정이다.

### 계산과 화면 판독을 분리한 호스트 Debug 실험

`PYTHONHASHSEED=0 OMP_NUM_THREADS=1 .venv/bin/python tools/check_android_cmake_host.py --decoupled`로 재현한다. 이번에는 이 명령의 특화 Debug 대상만 실행했다. `ResearchDisplayProbe.java`에서 단일 계산 스레드가 JNI 핸들을 생성하고 5 ms씩 7,600회 전진한 뒤 폐기한다. 물리·뇌 적분 간격은 그대로다. 60 Hz 판독 스레드는 핸들을 받지 않으며 잠금 안에서 상태 69개와 정점 성분 1,470개의 최신 복사본만 가져간다. 대기열을 쌓거나 화면을 위해 신경 스텝을 건너뛰지 않는다. 판독 시각 역행, 비유한 값, 마지막 상태 미도달, 기준 학습 결과 불일치를 검사한다.

`data/local/conditioning98/display.5Cr9Hm/report.json`에서 38초 계산 및 게시에 41.485초(0.916배속)가 걸렸다. 화면 판독 2,490회 중 중복과 누락이 모두 0회였다. 잠금 대기와 복사 시간은 P95 1.750 µs, 최대 81.875 µs로 10 ms 예산 초과 0회였다. 마지막 게시부터 읽기 완료까지는 P95 5.365 ms, 최대 16.129 ms였다. 훈련 발화·자세·가중치 해시, 283개 감소, PDM 219회와 Y 변위가 Python과 일치했다. 관련 단위 검사 6개 통과.

이전 0.560배속은 화면 주기를 가정한 추정치다. 이번에는 실제 호스트 타이머로 표시를 분리해 계산을 계속했으며 1배속에는 미달했다. 두 기록의 비율을 실측 가속률로 해석할 수 없다. 게시 경과 시간은 화면에 그려지기까지의 전체 지연을 포함하지 않는다. Android GL 렌더링, 생명주기, 열 제한은 미검증이며 앱 코드는 변경하지 않았다.

공통 호스트 검사에서 새 Java 연구 프로브가 참조하는 ResearchParity 및 ResearchLearningParity 클래스가 javac 입력에서 빠진 오류를 재현했다. tools/build_android_host_bridge.py에 Debug 공용 검증기 두 개를 포함하고 기존 Android JNI 결정성 검사를 포함한 회귀 묶음을 다시 통과했다. Android 배포 경로는 변경하지 않았다.

### 분리 실행의 훈련·탐색 비용

`PYTHONHASHSEED=0 OMP_NUM_THREADS=1 .venv/bin/python tools/check_android_cmake_host.py --profile-display`는 특화 호스트 Debug JVM에서만 MuJoCo 타이머를 설치한다. 훈련 종료와 탐색 종료 직후 누적 시간을 수집해 각각 180,000회와 380,000회 물리 서브스텝을 확인한다. 실제 실행은 해당 특화 대상만 수행했다. Android와 일반 빌드에는 이 JNI 계측 함수를 포함하지 않는다.

`data/local/conditioning98/phase.8NHEDG/report.json`에서 38초에 벽시간 40.339초를 사용했다. 뇌와 감각 2.959초, 방향 전환 준비 0.007초, 축 회로 0.047초, 근육 및 파동 처리 0.092초, 신체 37.169초(92.1%)였다. 이 다섯 구간 밖의 시간은 약 0.065초로 JNI 복사, 게시, 훈련 입력, 기타 계측이 섞여 있다. 2,420회 표시에서 누락과 중복이 없었고 Python 학습 및 행동 대조와 관련 단위 검사 6개가 통과했다.

| 구간 | 신체 전체 | Step1 | Step2 | Step2 중 제약 | 서브스텝당 제약 행 |
|---|---:|---:|---:|---:|---:|
| 훈련 18초 | 18.176초 | 5.847초 | 12.159초 | 8.882초 | 36.32 |
| 탐색 20초 | 18.993초 | 6.504초 | 12.299초 | 8.516초 | 30.81 |

제약은 전체 벽시간의 43.1%이며 시뮬레이션 1 ms당 훈련 493 µs, 탐색 426 µs였다. 다른 비용이 고정이라면 제약 17.398초에서 2.339초(약 13.45%)를 줄여야 이 표본이 1배속에 도달한다. 제약 행 수와 비용의 동반 변화만으로 인과관계를 추정할 수 없다. 다음 최적화는 제약 행 수별 풀이 비용을 분리해 검토할 가치가 있다. MuJoCo 내부 타이머는 외부 단계와 중첩되며 특화 함수에서 기록되지 않는 0 항목도 있다. 앞 절과 실행 환경·계측이 달라 두 벽시간의 차이는 속도 개선 근거로 사용하지 않는다.

### 제약 풀이 반복 예산의 동등성 검사 — 7회 상한 기각

`PYTHONHASHSEED=0 OMP_NUM_THREADS=1 .venv/bin/python tools/check_mobile_solver_budget.py`는 검증된 seed 0 균일장 번들의 임시 복사본에서만 MuJoCo 반복 상한을 7회로 설정한다. 과거 100,000 서브스텝 분포를 고정하면 총 반복은 상한 8회에서 11.43%, 7회에서 17.77% 감소한다. 직전 13.45% 시간 절감 목표보다 반복 감소 추정치가 큰 가장 느슨한 상한으로 7회를 골랐다. 반복 수와 비용이 비례한다는 보장은 없다. 호스트 드라이버는 특화 힘줄을 켜고 기본 MuJoCo 적분을 사용한다. 특화 적분 코드도 컴파일하지만 드라이버는 이를 활성화하지 않는다.

| 10초 실행 순서 | 벽시간(초) | 제약(초) | Python 최대 XY 오차(µm) |
|---|---:|---:|---:|
| 원본 | 11.3316 | 4.1560 | 0 |
| 7회 | 7.8159 | 1.3528 | 2746.38 |
| 7회 | 7.9663 | 1.3404 | 2746.38 |
| 원본 | 11.4188 | 4.0749 | 0 |

원본 두 번은 매 ms 46개 출력의 비트가 모두 일치하고 Python의 저장 자세와 사건에도 일치했다. 두 후보는 모두 첫 출력(인덱스 0)부터 XYZ가 달라졌고 총 390,000개 좌표 성분이 모두 바뀌었다. 최초 발화 차이는 2,210 ms의 A1이며, A1·A3·A4·A5·A6에서 사건 값 12개가 달랐다. 궤적 자체가 바뀌어 제약 작업량도 달라질 수 있으므로 단축 시간을 동일 작업의 속도 향상으로 인정하지 않는다. 원본 번들, 앱 및 기본 솔버 설정은 그대로 유지했다. 기록은 `data/local/conditioning98/solver.wYJzNu/report.json`에 있다.

### JNI 계산 묶음과 표시 지연

`PYTHONHASHSEED=0 OMP_NUM_THREADS=1 .venv/bin/python tools/check_android_cmake_host.py --decoupled --batch-ms 10`의 특화 Debug 대상에서 동일한 38초 A+ −Y 경로를 실행했다. JNI 한 번에 시뮬레이션 10 ms를 계산해 게시하도록 했으며 뇌와 물리의 적분 간격은 그대로다. 60 Hz 판독 스레드는 게시할 때마다 생성되는 최신 상태만 읽는다. 호스트 벤치마크의 기본값은 5 ms로 유지했다.

| 묶음 | JNI 전진 호출 | 벽시간 | 배속 | 중복 판독/전체 | 게시 경과 P95 / 최대 |
|---|---:|---:|---:|---:|---:|
| 이전 5 ms | 7,600 | 41.485초 | 0.916 | 0/2,490 | 5.365 / 16.129 ms |
| 10 ms | 3,800 | 40.042초 | 0.949 | 4/2,403 | 10.083 / 48.764 ms |

10 ms의 판독 복사 시간은 P95 1.708 µs, 최대 30.875 µs였다. 누락된 판독 슬롯은 없었다. Python 기준의 학습 가중치와 발화 누계, 훈련 종료 자세, PDM, Y 변위가 모두 일치했다. 관련 단위 검사 6개가 통과했고 분리 모드 없이 10 ms를 요청하면 실행 전에 거부했다. 원자료는 `data/local/conditioning98/batch.fOakaE/report.json`이다.

두 호스트 기록은 별도 시점에 각 한 번 실행했다. 관측된 벽시간 차이를 호출 수 감소 효과로 단정할 수 없다. 직전 프로파일의 단계 밖 시간이 약 0.065초인 점과 표시 지연을 고려해 이 변경을 앱에 반영하지 않았다. 기기 성능은 미검증이다.

### 액추에이터 계산 특화 — 호스트 10초 대조

Step 98의 고정 이득과 구동 방식에 한정해 `mj_fwdActuation`의 범용 분기를 줄였다. 근육 460개의 필터 미분과 힘, 지면 저항 26개의 속도 편향, 부착 13개의 힘을 계산하고 기존 순서대로 모멘트 행렬을 누적한다. 두 경로 모두 특화 힘줄과 적분을 사용한다. 시간 간격, 접촉 풀이, 제어 입력을 변경하지 않았다. 모델 차원, 필터, 편향, 입력 한도, 힘 제한 등을 검사한다. 별도 호스트 매크로 `ORACLARVA_TEST_ACTUATION`로만 활성화하며 Android 컴파일은 차단했다.

- `ORACLARVA_AUDIT_ACTUATION=1 PYTHONHASHSEED=0 OMP_NUM_THREADS=1 .venv/bin/python tools/check_mobile_actuation.py`로 매 서브스텝의 후보 출력을 원본 함수와 비교할 수 있다. 첫 검사에서 근육 0의 음수 0과 양수 0이 달랐다. 원본이 0 편향을 더하는 연산을 복원한 뒤 100,000회 모두 활성 미분 460개, 힘 499개, 일반화 힘 39개가 비트 단위로 일치했다. 이 검사는 원본을 추가 호출하므로 성능 대조에서 제외했다.
- `PYTHONHASHSEED=0 OMP_NUM_THREADS=1 .venv/bin/python tools/check_mobile_actuation.py`에서 두 개체를 한 워커로 250 ms씩 40블록 실행하며 선후 순서를 뒤집었다. 매 ms XYZ와 7개 신경·행동 출력 전체, 각 블록 끝의 신체 상태가 비트 단위로 일치했다. Python seed 0 균일장 10 ms 간격 XY와 매 ms 사건도 차이가 없었다.
- 벽시간은 기존 10.03653초에서 후보 9.56347초로 4.71% 감소했다. 후보가 40개 중 38개 블록에서 빨랐다. 후보 처리율은 1.046배속이다. 호스트 계산 커널의 단일 10초 경로이며 JNI 게시, 연속 학습, 장시간 발열, 실기기 성능을 포함하지 않는다. 기록은 `data/local/conditioning98/actuation.TfX71N/{audit,report}.json`에 있다. 추가 조건에서 검증하기 전까지 앱과 일반 호스트 설정을 유지한다.

### 특화 액추에이터의 연속 학습 JNI 검증

앞 절의 호스트 전용 제한을 확장해 실험용 Android Debug에서만 추가로 선택할 수 있게 했다. MuJoCo 경로와 `-PoraclarvaSpecializedDebug=true -PoraclarvaActuationDebug=true`가 모두 필요하다. CMake는 상위 특화 설정이 없으면 이 옵션을 거부하고 Release에서는 두 옵션을 강제로 끈다. 연속 학습 생성자만 특화 액추에이터를 켠다. 마지막 스냅샷에서 해당 개체의 실제 활성 여부도 검사한다. 원본과 비교하는 환경변수 기반 감사 코드는 Android에서 제외했다.

`PYTHONHASHSEED=0 OMP_NUM_THREADS=1 .venv/bin/python tools/check_android_cmake_host.py --decoupled --actuation`으로 축소 및 일반 연구 Release와 특화 연구 Debug를 호스트에서 빌드했다. 특화 Debug에서 실제 JNI와 호스트 JVM의 60 Hz 판독기를 실행했다. seed 0 A+ −Y 38초 계산과 게시에 36.88048초(1.030배속)가 걸렸다. 5 ms 묶음, 2,213회 판독, 중복·누락 0회, 게시 경과 P95 4.715 ms와 최대 9.811 ms였다. Python 훈련 종료 가중치·3,066개 발화 누계·자세 해시, 283개 감소와 이후 가중치 고정, PDM 219회, Y 변위 −116.85529456160486 µm가 일치했다. 관련 검사 8개와 Android 매크로 구문 검사가 통과했다.

결과는 `data/local/conditioning98/jniact.Y4Eiut/report.json`에 있다. 단일 호스트 실행이며 Android GL 및 기기 열 제한을 포함하지 않는다. 화면 분리 판독기는 호스트 검사 전용이다. 앞서 다른 시점에 측정한 5 ms 결과와의 차이를 액추에이터 최적화의 인과적 가속률로 해석하지 않는다.

### 연속 액추에이터 기기 검증 준비 상태

현재 호스트의 `~/Library/Android/sdk`는 비어 있고 `ANDROID_HOME`, `ANDROID_SDK_ROOT`가 설정되지 않았다. PATH에서도 adb와 sdkmanager를 찾지 못했다. 설치나 기기 실행은 하지 않았다. Android 개발 환경과 배정밀도 MuJoCo 4.1.0 두 ABI가 준비된 환경에서 아래 Debug APK를 빌드한다. 해당 APK와 원본 `research98/seed0`, A+ paired `conditioning98/seed0` 번들이 기기에 배치된 뒤 두 번째 명령을 실행한다.

```sh
(cd android && ./gradlew :app:assembleDebug -PoraclarvaMujocoRoot=/absolute/path/to/android-mujoco -PoraclarvaSpecializedDebug=true -PoraclarvaActuationDebug=true)
.venv/bin/python tools/benchmark_android_research.py --serial "$ANDROID_SERIAL" --specialized --parity --learning --actuation
```

기기 계측은 균일장의 시간과 메모리를 측정하고 이후 별도 개체에서 38초 연속 학습을 계측한다. `learning_summary`는 개체 생성과 스냅샷 검사를 제외한 18초 훈련 및 20초 탐색의 벽시간, 합산 배속, 10 ms 묶음 3,800회 지연 P50/P95를 담는다. `--batch-ms`는 균일장에만 적용된다. `--actuation`은 종료된 실제 개체의 JNI 활성 상태가 참이어야 통과한다. 대조용 APK는 두 번째 Gradle 옵션인 `-PoraclarvaActuationDebug=false`로 바꾸고 수집 시 `--no-actuation`을 쓴다. 이전 APK의 시간·활성 상태가 누락된 보고서는 거부한다.

합성 보고서 단위 검사 6개와 javac 생성 헤더를 포함한 두 액추에이터 구성의 C++ 구문 검사를 통과했다. 이번 변경에서 시뮬레이션, SDK 설치, Kotlin·APK 빌드 및 기기 측정은 하지 않았다. 실제 기기 결과, 발열 및 GL 표시 지연은 미검증이며 이 계측은 호스트 분리 판독기를 실행하지 않는다.

### 연속 학습 계측기의 독립 JVM 검사

Android Debug와 호스트 검사가 같은 `LearningClock.java`를 사용한다. 기기에서는 단조 시계와 개체 소유 스레드의 전진 함수를 전달한다. 매 10 ms 호출 후 실제 틱을 검사하고, 18초 경계와 38초 종료를 포함한 모든 구간에서 누락이나 역행을 거부한다. 기기 보고서 형식은 유지했다.

`.venv/bin/python -m pytest -q tests/test_android_learning_clock.py tests/test_android_research_benchmark.py tests/test_android_continuous.py`에서 8개 검사가 통과했다. 합성 JVM 검사는 JNI를 로드하지 않고 숫자 카운터만 사용한다. 훈련 1,800개와 탐색 2,000개의 서로 다른 합성 지연, 경계 합산, Python 수집기의 JSON 판독 및 P95를 대조했다. 정지한 시계와 10·18,000·18,010·38,000 ms에서 각각 틱 하나가 빠진 입력을 거부했다. 신경·물리 시뮬레이션과 설치는 수행하지 않았다. 실제 Android 시계·Kotlin 연결·기기 성능은 미검증이다.

### 설치 없는 Kotlin 계측 연결 검사

`.venv/bin/python tools/check_android_kotlin_clock.py`는 로컬 Gradle 9.5.0 배포 캐시의 Kotlin 2.3.20 컴파일러와 JDK를 직접 사용한다. Gradle을 호출하지 않는다. Android 36 플랫폼이 있으면 해당 android.jar를 사용하며, 없으면 임시 폴더에서 Android와 org.json의 필요한 선언만 제공한다. 앱의 실제 NativeBridge·NativeOrganism·ResearchOrganism·ResearchBenchmark Kotlin 4개와 Debug Java 3개를 컴파일하고 매니페스트의 계측 진입점과 바이트코드의 시간 측정, 전진, 활성 조회, 스냅샷, 요약 및 JSON 호출 6개를 검사한다.

이 호스트의 프로젝트 캐시에는 Android Gradle 플러그인 9.3.0 JAR도 있었다. SDK 플랫폼 36, SDK CMake 3.28.3, NDK와 adb는 확인되지 않았다. 임시 선언으로 컴파일과 6개 호출 검사가 통과했다. 이 결과는 앱 내부의 Kotlin·Java 타입 연결에 한정된다. 실제 Android API 선언 호환성, Gradle 의존성 전체 해석, NDK 링크와 기기 실행은 검증 범위 밖이다. 설치, 약관 처리, 시뮬레이션은 수행하지 않았다.

### 실제 앱에서 연속 학습 행동 읽기

훈련 번들을 배치한 뒤 MODE에서 **Continuous · 18 s training + 20 s odor A +Y** 또는 **−Y**를 선택한다. 선택할 때마다 새 개체를 만들고, 한 시행 안에서는 몸과 뇌를 유지한다. 훈련 3회 동안 냄새 A·B, 당 자극 및 공백을 표시한다. 18초부터 가중치를 고정한 채 방향별 냄새 A 기울기에 노출한다. 일반 Train 메뉴는 새 몸을 사용하는 별도 방식이다.

기존 연속 모드는 방향별 완료 결과를 함께 볼 수 없었다. 이제 관찰 패널에 manifest 해시 앞 10자리, 가중치 감소 개수, 현재 자세의 좌우 냄새 농도, 탐색 시작 대비 13노드 평균 ΔY와 PDM 누계를 표시한다. 38초 종료 후 반대 방향으로 새 시행을 마치면 두 방향의 ΔY와 PDM을 함께 볼 수 있다. 같은 프로세스에서 전체 manifest 해시가 일치하는 완료값만 방향별로 보관하며 앱 종료 후에는 사라진다. 표시값은 뇌·신체 입력에 사용하지 않는다. 한 쌍의 결과만으로 학습의 인과 효과를 판정할 수 없다.

`tools/check_android_kotlin_clock.py`의 합성 JVM 검사는 6,000 ms에서 마지막 자극을 1회차로 표시하고 6,001 ms부터 2회차로 표시하는지 확인한다. 18초 기준점, 38초 이전 미완료, 양방향 차이, 접두사가 같은 다른 해시의 결과 분리, 원본 배열 불변도 통과했다. 연속 모드와 UI 관련 정적 검사 4개가 통과했다. 설치·시뮬레이션은 하지 않았다. 실제 GL 화면 및 작은 기기의 줄바꿈과 가독성은 미검증이다.

### 연속 관찰 패널과 Python 기준 대조

`PYTHONHASHSEED=0 OMP_NUM_THREADS=1 .venv/bin/python tools/check_continuous_screen.py`는 특화 Debug CMake의 실제 JNI에서 액추에이터 경로가 활성화된 것을 확인하고, 한 호스트 JVM에서 seed 0 A+의 +Y와 −Y 38초 시행을 순차 실행한다. 실제 상태 69개를 앱의 `ContinuousObservation.describe`에 전달한다. 이번 실행에서는 원시 출력을 먼저 저장한 뒤 같은 도구의 `compare`로 판독했다. 기록은 `data/local/conditioning98/screen.1DmFrT/{raw.txt,result.json}`이다.

- 1초에 A와 당 자극, 4초에 B 자극, 18초에 고정된 변경 가중치 283개와 PDM 0을 두 방향에서 확인했다.
- 각 종료 시점의 JNI 스냅샷 요약은 Python `continuous98/0/1_A+_1.json` 및 `1_A+_-1.json`과 정확히 일치했다. 패널의 +Y는 +0.00 µm / PDM 304, −Y는 −116.86 µm / PDM 219였다. 첫 시행에는 반대 방향을 미측정으로 표시했고 두 번째에는 두 결과가 함께 표시됐다.
- 저장된 출력의 당 자극, 변경 가중치 개수, 변위, 반대 방향 PDM을 각각 바꾼 4개 음성 대조를 거부했다. 좌우 냄새 농도는 Python 요약에 없어 독립 대조하지 않았다. 이 검사는 출력 문자열까지 검증하며 실제 기기의 GL 렌더링과 화면 배치는 다루지 않는다.

### 축소 모델과 Step 98 선택 구분

기존 화면은 균일장 번들만 있으면 MODE가 사라졌고, 연구 파일을 제거한 뒤 화면을 재생성하면 이전 훈련이나 촉각 선택을 잃고 균일장 또는 축소 모델로 바뀔 수 있었다. 이제 균일장이나 훈련 디렉터리가 있는 연구 빌드에서는 MODE에서 축소 모델을 별도로 선택할 수 있다. 새 실행의 기본값은 기존과 동일하다. 화면 재생성 시에는 모델 선택까지 복구하며, 요청한 연구 모드에 필요한 빌드·디렉터리·촉각 파일이 사라졌다면 시뮬레이션을 시작하기 전에 멈추고 축소 모델 열기 또는 종료를 명시적으로 선택하게 한다. 실제 번들 내용과 해시는 기존 로더가 계속 검사한다. 선택 복원은 시행 재시작이며 개체 상태나 진행 시점의 체크포인트를 복구하지 않는다.

`tools/check_android_kotlin_clock.py`에서 앱의 실제 Kotlin 선택 함수를 컴파일해 초기 상태, 명시적 축소 선택, 균일장 유무, 양방향 훈련, 촉각 파일 누락을 합성 입력으로 확인했다. UI·연속 모드·연구 로더 정적 검사 5개도 통과했다. 설치와 시뮬레이션은 하지 않았다. MainActivity 자체의 Android 빌드와 실기기 화면 재생성 동작은 미검증이다.

### 순차 감각 난수와 indexed 판독 분리

기본 Android 뇌는 양의 감각 자극과 배경 사건 간격에 같은 순차 MT19937 스트림을 쓴다. 억제 때는 좌우 PCG로 배경 사건을 재예약한다. 같은 시드라도 감각 입력의 유무가 달라지면 이후 추첨 순서도 바뀐다. Python `BrainStepper.enable_indexed_retrieval()`은 학습하지 않는 새 뇌에만 적용된다. C++에서는 `ORACLARVA_PROBE_COUNTER`로 양의 입력을 시드·0.1 ms 틱·뉴런 번호에 연결하고 `ORACLARVA_PROBE_THIN`으로 배경 후보의 다음 시각을 유지한 채 별도 스트림으로 억제한다. 두 매크로를 앱 전체에 적용하면 훈련과 연속 궤적까지 바뀐다.

기존 Train은 6초 × 3회, `indexed_memory98`은 10초 × 3회 후 가중치를 굳혀 새 몸으로 20초 판독한다. 같은 A+라고 두 훈련을 교환할 수 없다. 새 선택 옵션 `-PoraclarvaIndexedDebug=true`는 MuJoCo Debug 빌드에서만 별도 `liboraclarva_indexed`를 만든다. 이 진단은 seed 0 **learning_off 고정 그래프 대조**만 지원한다. 훈련하지 않으며 앱의 Train·Continuous·균일장과 Release 설정은 유지한다. 훈련된 paired·unpaired 그래프와 다른 시드는 추가 검증 대상이다.

- `.venv/bin/python tools/check_android_indexed.py`로 시뮬레이션 없이 확인했다. 원본 dual 번들 15개 파일의 해시를 고정하고, 임시 복사본에서만 좌우 ORN을 각 3개씩 정렬했다. A/B 채널과 뇌 그래프 해시가 저장된 대조와 일치했다. A/B × ±Y 네 조건에서 기존 A+와 B+의 20,000 × 46개 binary64 궤적이 각각 동일했다. 이 궤적은 저장된 **호스트 C++** 기준이다. 새 JNI 실행 결과가 아니다.
- `tools/check_android_cmake_host.py --indexed-build`의 특화 Debug 대상에서 호스트 두 라이브러리를 빌드하고 JNI 내보내기와 두 매크로의 격리, Release 및 MuJoCo 경로 누락 거부를 확인했다. javac 헤더를 사용한 C++ Android 매크로 구문 검사와 임시 플랫폼 선언을 사용한 Kotlin 계측 컴파일도 통과했다.
- 기기에서 실행할 때는 MuJoCo 경로와 위 Gradle 옵션을 지정한 Debug APK 및 원본 dual 번들이 필요하다. `.venv/bin/python tools/check_android_indexed.py --device "$ANDROID_SERIAL" --odor A --sign -1`은 한 조건만 실행하고 채널 및 전체 궤적 해시를 비교한다. 이번에는 설치, 시뮬레이션, 기기 실행을 하지 않았다. 새 JNI 경로의 수치 동등성과 기기 패키징은 미검증이다.

### Indexed JNI 호스트 판독 사전 검사

`PYTHONHASHSEED=0 OMP_NUM_THREADS=1 .venv/bin/python tools/check_indexed_jni_host.py`는 기본적으로 시뮬레이션을 실행하지 않는다. 두 CMake 라이브러리와 실제 Debug Java 판독기를 빌드하고 같은 JVM에서 함께 로드한다. `-Xcheck:jni` 상태에서 빈 인자를 전달해 개체를 만들기 전 예상된 예외로 거부하는지 확인한다. 원본 입력 파일, A/B 채널 정렬 및 네 조건의 저장 궤적 기준 해시도 재검사한다.

이번에는 `--build-dir data/local/conditioning98/indexed-jni.g1kz3t/build`로 결과물을 남겼다. 최초 빌드와 재사용 검사가 모두 통과했다. 같은 상위 폴더의 `report.json`, `recheck.json`은 `simulated_ms=0`, `parity=null`이다. `tests/test_indexed_jni_host.py`의 합성 출력 검사는 빠진 행, 추가·중복·순서 변경, 채널 및 궤적 해시 변조를 거부했다.

아래 명령은 시뮬레이션 워커가 확보될 때만 실행한다. 이번에는 실행하지 않았다. 입력은 seed 0 학습 비활성 대조이며 A−Y, A+Y, B−Y, B+Y 순서로 각각 새 개체를 20초씩 단일 워커로 실행한다. 네 조건의 정렬된 채널 및 20,000 × 46개 little-endian binary64 전체 SHA-256이 모두 맞아야 통과한다. 소스가 변경됐다면 `--reuse`와 경로를 생략해 다시 빌드한다.

```sh
PYTHONHASHSEED=0 OMP_NUM_THREADS=1 .venv/bin/python tools/check_indexed_jni_host.py --reuse data/local/conditioning98/indexed-jni.g1kz3t/build --run
```

### Indexed 학습 결과의 Debug 화면 재생

기존 indexed JNI는 계측 전용 학습 비활성 대조였다. 앱에서 훈련된 개체의 기록을 확인하도록 **저장된 탐색 결과 재생**을 별도로 추가했다. `.venv/bin/python tools/export_indexed_playback.py`로 세 원본 궤적의 SHA-256을 검증한 뒤 `data/local/indexed-playback-assets/indexed98.bin`을 만든다. MuJoCo 경로와 `-PoraclarvaIndexedDebug=true`로 Debug APK를 빌드할 때만 이 디렉터리를 앱 자산에 포함한다. 파일이 있을 때 MODE → Saved replay에서 진입한다. Release에는 재생 Activity나 기록을 포함하지 않는다.

seed 0, 냄새 A −Y, 20초 탐색에서 learning_off·A+ paired·B+ paired의 13노드 XY를 같은 방향과 축척으로 비교한다. 각 20 ms 구간의 마지막 위치와 매 ms 사건을 누적한 A27h A1–6 발화 및 cast 틱을 표시한다. 화면을 누르면 일시정지·재개하거나 종료 후 다시 재생한다. 실제 앱의 훈련 또는 실시간 indexed 신경 시뮬레이션을 실행하지 않는다. 이 세 가지 단일 시드 기록으로 학습의 효과를 추론하지 않는다.

`.venv/bin/python tools/check_android_kotlin_clock.py --playback`으로 실제 Debug 재생 Activity를 임시 플랫폼 선언과 함께 컴파일하고 JVM에서 396,000바이트를 판독했다. 종료 Y는 각각 −408.04, −412.30, −360.86 µm이고 누적 발화 및 cast 값도 기록과 일치했다. 한 비트 변조와 잘린 파일을 거부했다. 관련 UI 정적 검사 4개가 통과했다. 시뮬레이션, 다운로드, 업로드는 없었다. APK 패키징과 MainActivity 메뉴 연결, 기기의 표시 및 조작은 미검증이다.

### Indexed JNI 호스트 실행 확인

위 --reuse 및 --run 명령이 종료 코드 0, simulated_ms 80000, parity true로 완료됐다. 라이브러리 SHA-256은 9142a59b3e5560fd7d52328a79d6a3e27766ca8c353afb83ea11e394abd344ae다. 학습 비활성 시드 0의 A·B × ±Y 4조건 모두 채널 및 20,000×46 전체 궤적 해시가 일치했다. 실기기 속도나 학습 중 JNI 동등성은 이 결과에 포함되지 않는다.

### Indexed JNI의 학습 그래프 판독 준비

호스트 도구에 `--paired`를 추가했다. 재훈련 없이 `cross_square98/0-1-A+.olb`와 `0-1-B+.olb`의 저장 가중치를 사용한다. seed 0 첫 번째 보상 순서의 두 그래프가 `indexed_memory98/intact/paired/0.json`과 일치했다. 호스트 Java 전용 검사기가 Debug 앱의 원본 입력 준비 함수를 호출하고 임시 폴더의 뇌 그래프만 검증된 A+ 또는 B+로 교체한다. 기기의 기본 indexed 계측은 계속 학습 비활성 대조만 실행한다.

`PYTHONHASHSEED=0 OMP_NUM_THREADS=1 .venv/bin/python tools/check_indexed_jni_host.py --paired --reuse data/local/conditioning98/indexed-jni.g1kz3t/build`로 사전 검사를 수행했다. JVM에서 준비한 네 그래프·채널 조합의 해시, 두 방향을 포함한 기존 호스트 궤적 8개 각각의 20,000 × 46 배열 형식과 유한성을 확인했다. `data/local/conditioning98/indexed-jni.g1kz3t/paired-preflight.json`에 기준 해시와 `simulated_ms=0`, `parity=null`을 기록했다. `tests/test_indexed_jni_host.py` 검사 2개는 누락·중복·순서·조건 및 해시 오류를 거부했다.

실제 판독 대조에는 위 명령에 `--run`을 추가한다. 한 JVM에서 학습군 두 개 × 냄새 A/B × ±Y를 각각 새 개체로 20초씩 직렬 실행하고 총 160초의 모든 출력 해시를 비교한다. 이번에는 시뮬레이션, 업로드, 다운로드를 하지 않았다. 새 JNI의 학습 궤적 동등성은 미검증이다.

### 학습 후 indexed 호스트 결과

--paired --reuse와 --run을 함께 실행했다. paired-run.json에서 종료 코드 0, simulated_ms 160000, parity true를 확인했다. 동일 라이브러리의 시드 0 A+·B+ 각각 냄새 A·B × 양 경사에서 그래프·채널·전체 궤적 해시 8건이 일치했다. 저장 가중치에서 시작한 호스트 판독이다. 기기에서 훈련하거나 렌더링한 결과로 확대하지 않는다.

### Android Debug에서 학습된 indexed 그래프 선택

위 호스트 실험의 **seed 0, 첫 보상 순서, 고정 가중치** A+·B+ 그래프를 기기 계측에서도 지정할 수 있게 했다. 원래 dual 번들을 검증한 뒤 임시 디렉터리에만 지정한 뇌 그래프를 적용한다. 두 그래프의 개별 SHA-256과 크기를 앱에 고정했다. `--paired`를 생략하면 기존 학습 비활성 대조를 실행한다. 일반 앱의 신경 난수, Train·Continuous 및 저장 기록 재생 방식은 그대로다. 이 경로는 훈련 결과를 불러와 새 몸으로 탐색하며 기기에서 재훈련하지 않는다.

1. `.venv/bin/python tools/check_android_indexed.py --stage-paired --paired A+`는 두 그래프를 기존 Debug 선택 자산 경로 `data/local/indexed-playback-assets/indexed98/{A,B}.olb`에 준비한다. 기기 인자를 주지 않으면 시뮬레이션을 시작하지 않는다.
2. Android 환경에서 MuJoCo 경로와 `-PoraclarvaIndexedDebug=true`로 Debug 빌드를 준비한다. 원본 dual 번들은 기존 위치 `conditioning98/seed0`에 필요하다.
3. `.venv/bin/python tools/check_android_indexed.py --device "$ANDROID_SERIAL" --paired A+ --odor B --sign -1`은 한 조건을 20초 실행한다. `--paired A+|B+`, `--odor A|B`, `--sign -1|1`의 여덟 조합을 각각 확인할 수 있다. 학습군·냄새·방향과 그래프, 수용체 채널, 20,000 × 46개 전체 판독 해시가 저장된 호스트 기준과 모두 일치해야 한다.

이번에는 Java 입력 준비부에서 네 그래프·채널 조합의 해시 및 적용 파일을 확인했다. 잘못된 학습군·누락·한 비트 변조를 거부했고, Kotlin 임시 선언 컴파일과 `tests/test_indexed_jni_host.py`의 검사 3개가 통과했다. 시뮬레이션, 업로드, 다운로드는 수행하지 않았다. 실제 APK 자산 포함과 기기 JNI의 수치 동등성은 미검증이다.

### 실시간 GL 표시와 저장 재생 경로의 구분

로컬 기본 SDK 디렉터리는 비어 있고 ANDROID_HOME·ANDROID_SDK_ROOT 및 PATH의 adb가 없었다. macOS USB 목록에서도 Android 또는 ADB Interface 문자열을 찾지 못했다. adb로 기기 연결 상태를 확정할 수는 없었다. 설치·다운로드·업로드와 신경 및 물리 시뮬레이션은 수행하지 않았다.

실시간 Step 98은 GL 스레드에서 요청한 틱만큼 JNI를 전진시킨 뒤 같은 프레임의 210개 정점을 그린다. 관찰 패널에는 **LIVE JNI**와 실제 진행 배율을 표시한다. 일시정지 또는 종료 상태에서 요청된 0틱도 포함해 그리기 직전에 틱과 시간, 상태·정점 유한성, 13개 고리의 평균 중심과 네이티브 좌표, 근육 활성 범위 및 고리와 끝점의 활성 일관성을 검사한다. 중심은 float32 표시 좌표의 반올림만 고려해 축별 최대 절댓값(최소 1 µm)의 2 ULP를 허용한다. 검사 오류는 기존 연구 모드 중단 경로로 전달한다. 신경·물리 기준 자체의 허용오차는 바뀌지 않았다. 별도 Debug **SAVED REPLAY** Activity는 저장 XY와 사건만 표시하며 JNI를 전진시키지 않는다.

`tools/check_android_kotlin_clock.py --playback`에서 실제 Kotlin 검사기에 합성 메시를 주어 반올림된 정상값과 틱·중심·활성·비유한 값 오류를 확인하고 저장된 세 시행의 표시값을 대조했다. 관련 UI·로더·경로 정적 검사 6개가 통과했다. 실기기와 실제 GL의 표시 성능 및 검사 비용은 미측정이다.

### 선택한 학습 그래프로 실시간 GL 탐색

기존 Debug의 **Saved replay**는 세 조건의 저장 궤적을 보여주고, 계측의 **indexed paired**는 20초 전체를 한 번에 계산한다. 새 **Live indexed**는 이 둘과 분리된 전용 Debug Activity에서 현재 몸의 감각을 이용해 매 표시 프레임마다 새로 계산한다. 학습된 고정 그래프를 불러오며 앱에서 재훈련하지 않는다.

1. `.venv/bin/python tools/check_android_indexed.py --stage-paired --paired A+`로 검증한 두 그래프를 준비한다. 기존 원본 dual 번들, Android MuJoCo 경로와 `-PoraclarvaIndexedDebug=true`가 필요하다. 저장 재생용 `indexed98.bin`은 필요하지 않다.
2. MODE → **Live indexed**에서 seed 0 A+ 또는 B+ 학습군, A 또는 B 탐색 냄새, ±Y 중 하나를 선택한다. 20초 시행마다 새 개체를 연다. 제목에 학습군, 냄새, 방향을 표시한다. 완료 Y 비교는 같은 번들과 같은 학습군에 한정하고 기존 순차 Train 결과와 분리한다.
3. 배경 로더에서 dual 번들과 그래프를 검증하고 임시 입력으로 개체를 만든다. 임시 파일은 생성 직후 제거한다. 기본 라이브러리와 indexed 라이브러리의 뇌 객체 구조가 다를 수 있어 생성·전진·해제를 전부 indexed 라이브러리에 맡긴다. 두 경로의 JNI 메시 생성 코드는 `research_frame.hpp`로 공유한다. 기존 GL 스레드의 0~50 ms 전진 예산, 시계 및 메시 검사를 그대로 적용한다.

호스트에서 `tools/check_indexed_jni_host.py --paired`로 두 CMake 라이브러리의 빌드, indexed 전용 JNI 4개 심볼 격리 및 입력 검사를 통과했다. `data/local/conditioning98/indexed-live.aTA76q/report.json`의 `simulated_ms`는 0이다. `tools/check_android_kotlin_clock.py --playback`은 새 Activity와 실제 로더를 컴파일했다. Android 플랫폼 및 GL 표면은 임시 선언을 사용했고 표면 생성자 시그니처는 기존 앱 소스에서 읽었다. UI·로더·indexed 관련 정적 검사 10개가 통과했다. 실제 JNI 전진과 궤적 동등성, MainActivity와 GL 본체의 Android 빌드, 실기기 렌더링은 미검증이다. 시뮬레이션·다운로드·업로드를 하지 않았다.

### Live indexed 호스트 1 ms 검증

`PYTHONPATH=tools:src .venv/bin/python tools/check_indexed_live.py data/local/conditioning98/indexed-live.aTA76q/build/specialized`로 실제 Debug IndexedProbe.openVerified → liveAdvance → liveClose를 호스트 JVM에서 실행했다. A+·B+ × 냄새 A·B × ±Y 여덟 조합 모두 20,000 ms 동안 1 ms 간격 13노드 XYZ 39열과 누적 A27h·캐스트 7열이 저장된 headless 기준과 정확히 일치했다. 0 ms 호출과 종료 후 초과 요청 거부, 시계·표면 정점의 유한성·법선 길이·활성 범위도 확인했다. `live_frames.json`은 69열 전체 출력 해시다. 시드 0의 이미 학습된 그래프만 검사했다. 실제 Android의 GL 표시·성능 및 기기 학습 검증은 남았다.

### 공유 후방 억제 회로의 모바일 입력 범위

기존 입력으로 표현 가능한 범위는 `shared_pair_clock98/shared`다. `axial`의 MDN 입력 2→3을 2→43으로 옮겨 하행 입력이 이미 도달하는 표적 43에 모은다. 43→17·18 억제와 2→25 흥분은 유지한다. `axial.bridge`에서 지속 게이트의 발화원만 3에서 25로 옮기며 2초 시상수와 4 nA는 보존한다. 25는 게이트 시점의 대리 신호이며 세포 동일성에 관한 새로운 해부학적 주장이 아니다.

`PYTHONHASHSEED=0 .venv/bin/python tools/check_mobile_posterior.py`는 시드 0–5의 기존 번들을 검증하고 회로와 브리지의 원본 해시가 모두 같은지 확인한다. 연구 도구의 순수 변환 결과를 독립적으로 두 줄의 예상 교체와 바이트 단위로 비교한다. `--export data/local/conditioning98/posterior-inputs`를 붙이면 새 폴더에 두 파일만 생성하고, `--verify` 뒤에 같은 경로를 주면 다시 확인한다. 앱의 원본 해시 검사를 우회하는 번들을 만들지 않는다.

실제 C++ LoadParityFixture·MobileAxial·MobileFeedback 생성자가 6개 시드에서 344개 뉴런, 1,549개 시냅스 및 개별 감각 입력을 오류 없이 읽었다. 재검사 보고서가 최초와 동일했고 변조 입력·추가 파일·심볼릭 링크 거부 검사 2개도 통과했다. 기록은 `data/local/conditioning98/posterior.urLfLa/{export,recheck}.json`이다.

`shared_conductance98` 및 `shared_crawl98`은 위 두 파일 외에 전진 감각 피드백의 게이트 배율을 1로 두는 변경과 344개 노드 회로 중 13–18의 반암시적 억제 계산을 사용한다. 현재 입력에는 이 둘을 지정할 필드가 없어 별도 코어 및 명시적 버전 구분이 필요하다. 이 검사는 해당 연산을 구현하거나 앱 기본 경로를 변경하지 않는다. 신경·물리 진행 0회이며 행동 동등성과 기기 실행은 미검증이다.

### 공동 표적 실험 옵션

Python의 `axial_params.shared_pair1_sez=1`과 `tools/export_mobile_axial.py OUTPUT --shared-pair1-sez`로 동일 회로를 생성한다. 기본값은 꺼져 있다. MDN 입력을 43번으로 합치고 3번은 인덱스 호환용으로 유지한다. 25번은 기존 MDN 연동 지속 억제의 시각을 복제하는 모델 가정이다. A18b가 생물학적으로 이 억제를 만든다는 증거는 없다. 이 옵션에서는 3번 또는 25번 단독 절제를 거부한다. 344개 축 회로 노드의 전압·흥분 전류·억제 전류가 호스트 C++과 고정 자극에서 매 단계 일치했고 그래프·브리지·피드백 파일도 기존 공동 표적 실험 변환과 일치했다. Android 기기 검증은 별도다.

### 특화 액추에이터 적용 후 JNI의 물리 단계별 비용

`PYTHONHASHSEED=0 OMP_NUM_THREADS=1 .venv/bin/python tools/check_android_cmake_host.py --profile-display --actuation`의 특화 Debug 대상을 단일 시뮬레이션 워커로 실행했다. `tools/summarize_mobile_phases.py`에 결과 JSON을 전달하면 18초 훈련 누계와 38초 전체 누계로부터 탐색 구간을 계산한다. 18만·38만 서브스텝, 누적 시간의 단조성, 하위 단계 합과 상위 단계 잔여 시간을 검사한다. `ORACLARVA_PROFILE_MUJOCO`일 때만 각 개체의 특화 Step2 내부 시간을 수집한다.

seed 0 A+ −Y 38초에 벽시간 37.4398초(1.015배속), 신체 34.310초(91.64%)였다. 아래 행들은 서로 중복되지 않으며 주요 항목만 표시한다.

| 구간 | 훈련 18초 비용(초) | 탐색 20초 비용(초) | 총 벽시간 비율 |
|---|---:|---:|---:|
| 제약 풀이 | 8.655 | 8.390 | 45.53% |
| Step1 | 5.706 | 6.411 | 32.36% |
| 뇌 및 감각 | 1.377 | 1.546 | 7.81% |
| 가속도 검사 및 미분 행렬 준비 | 1.195 | 1.360 | 6.83% |
| 액추에이터와 초기 준비 | 0.467 | 0.528 | 2.66% |
| 행렬 분해·풀이 | 0.374 | 0.425 | 2.13% |
| 가속도 | 0.143 | 0.162 | 0.82% |
| 상태 갱신 | 0.059 | 0.067 | 0.34% |

가장 큰 제약 풀이와 Step1은 합계 77.89%다. 별도 검증 가능한 후보는 감쇠 액추에이터 26개의 속도 미분 행렬에서 실제 분해 입력으로 읽는 하삼각만 순서대로 계산하고 상삼각 진단값은 원본과 일치시키는 방법이다. 상삼각을 단순 복사하면 곱셈 순서로 인해 반올림이 달라질 수 있어 현재 계산을 유지했다.

Python 가중치·발화 누계·자세 해시, PDM 219와 Y 변위 −116.85529456160486 µm가 일치했다. 5 ms 묶음에서 60 Hz 판독 2,247회 중 중복·누락 0회, 게시 경과 P95 4.855 ms였다. `tests/test_mobile_phase_summary.py`의 합산 및 오류 거부 검사가 통과했다. 원자료는 `data/local/conditioning98/phases-act.wat0LA/{report,summary}.json`이다. 호스트 타이머 자체의 비용을 포함하며 실기기 GL과 발열은 측정하지 않았다.

### 감쇠 미분 행렬의 열 연속화 실험

직전 특화 JNI 측정에서 미분 행렬 준비와 가속도 검사에 2.555초가 들었다. 지면 감쇠 액추에이터 26개 각각에서 희소 모멘트 값을 39개 열의 임시 배열에 한 번만 펼치고, 내부 반복은 열 번호를 매번 찾아 쓰지 않고 연속 메모리에 누적한다. 액추에이터 순서와 `(c × moment[j]) × moment[k]` 괄호를 지키며 39 × 39 전체를 계산한다. 상삼각과 하삼각을 서로 복사하지 않는다. `ORACLARVA_TEST_DENSE_DERIVATIVE`는 호스트 실험에만 허용했고 앱 및 일반 빌드의 기본값을 유지한다.

```sh
ORACLARVA_AUDIT_DERIVATIVE=1 PYTHONHASHSEED=0 OMP_NUM_THREADS=1 .venv/bin/python tools/check_mobile_actuation.py --dense-derivative
PYTHONHASHSEED=0 OMP_NUM_THREADS=1 .venv/bin/python tools/check_mobile_actuation.py --dense-derivative
```

첫 검사는 100,000개 물리 서브스텝 각각에서 원본과 후보의 1,521개 미분 성분을 상수 관절 감쇠 합산 전에 바이트 단위로 대조했고 모두 일치했다. 두 번째 검사는 이중 계산을 끄고 동일한 특화 힘줄·적분·액추에이터 위에서 seed 0 균일장 10초를 250 ms씩 40블록으로 나눠 선후 순서를 교대했다. 매 ms XYZ·발화·cast 46값 전체와 각 블록 종료 시 행렬·물리 상태가 일치했고 Python 기준의 10 ms XY 및 매 ms 사건 차이도 0이었다.

기존 9.36349초에서 후보 8.96943초로 4.21% 단축됐다(1.068 → 1.115배속). 40블록 모두 후보가 빨랐고, 기존 계산이 먼저인 블록에서 4.30%, 후보가 먼저인 블록에서 4.12% 단축됐다. `data/local/conditioning98/dense-deriv.0lb8P1/{audit,report}.json`에 원본이 있다. 한 시드의 호스트 10초 결과다. 연속 학습, JNI 표시, 기기 성능은 아직 확인하지 않았다.

### 연속 학습·탐색의 호스트 JNI 교차 검증

`PYTHONHASHSEED=0 OMP_NUM_THREADS=1 .venv/bin/python tools/check_android_cmake_host.py --profile-display --actuation --dense-derivative`로 3개 빌드를 검증했다. 호스트 전용 특화 Debug의 시드 0 A+ −Y에서 18초 훈련과 20초 탐색을 34.847초(1.090배)에 처리했다. 38만 서브스텝에서 미분 준비 등 해당 단계 합은 1.284초였다. 60 Hz 판독 2,091회, 중복·누락 0, 게시 경과 P95 4.556 ms였다. Python 기준 및 이전 특화 실행과 학습 요약 전체가 일치했다. 원자료는 `data/local/conditioning98/jni-dense.0eMsao/{report,summary}.json`이다. 이전 37.440초와 별도 실행이므로 시간 차이 전체를 해당 변경의 효과로 단정하지 않는다. 실제 Android 빌드에는 적용하지 않았다.

### Android 특화 Debug의 연속 학습 미분 계산 선택

Android Gradle Debug 빌드에서 `-PoraclarvaMujocoRoot=/absolute/path/to/android-mujoco -PoraclarvaSpecializedDebug=true -PoraclarvaActuationDebug=true -PoraclarvaDenseDerivativeDebug=true`를 함께 지정하면 연속 학습 개체에서만 미분 계산 최적화를 켠다. 기본값과 Release는 OFF다. 별도 indexed 라이브러리에는 매크로를 전달하지 않는다. 기기에서 `.venv/bin/python tools/benchmark_android_research.py --specialized --learning --actuation --dense-derivative`로 38초 완료 개체의 활성 상태와 기존 Python 학습 기준을 함께 확인한다. 대조 빌드는 마지막 Gradle 속성을 끄고 측정 시 `--no-dense-derivative`로 지정한다. 명시한 상태가 보고서에서 누락되거나 다르면 실패한다.

`.venv/bin/python tools/check_android_cmake_host.py --build-only --indexed-build --actuation --dense-derivative`로 호스트 축소·일반 연구·특화 연구 빌드의 JNI 이름 12/18/18개, indexed 분리, 필수 옵션 누락과 Release 강제 활성 거부를 확인했다. 로그는 `data/local/conditioning98/dense-debug.q3PCNa/`에 있다. Android 매크로를 켠 호스트 구문 검사에서 javac 생성 헤더와 JNI 정의를 옵션 ON/OFF 각각 대조했다. `tools/check_android_kotlin_clock.py`로 플랫폼 선언 스텁에서 Kotlin 호출을 확인했고 관련 테스트 12개가 통과했다. 이번 검사는 시뮬레이션 없이 진행했다. NDK·SDK CMake·adb가 없어 APK 및 실기기 결과는 미확인이다.

### 학습 그래프 indexed 회상의 실시간 JNI 경로에 특화 물리 적용 시험

로컬 `~/Library/Android/sdk`는 비어 있고 Android 환경 변수와 adb가 없어 연결 기기를 열거할 수 없었다. 현재 앱에서 일반 연구 개체는 특화 Debug를 선택하면 힘줄과 암시적 적분을 사용한다. 액추에이터·미분 옵션은 연속 학습 개체에만 적용된다. 별도 indexed 라이브러리의 학습 그래프 회상은 이 옵션을 상속하지 않는다.

호스트 전용 `ORACLARVA_HOST_INDEXED_DENSE`를 별도로 추가해 indexed의 liveOpen에서만 네 최적화를 켜고 liveAdvance마다 활성 상태를 확인했다. 기본값은 OFF이고 Android 구성에서는 이 옵션을 거부한다. 재현 시 새 작업 디렉터리를 지정한다.

```sh
PYTHONHASHSEED=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=tools:src .venv/bin/python tools/check_indexed_live.py data/local/conditioning98/indexed-dense-new/specialized --build-dense --case A+/A/-1 --baseline data/local/conditioning98/indexed-live.aTA76q/build/live_frames.json
```

시드 0의 A+ 학습 그래프에서 냄새 A −Y 회상 20초 한 건을 단일 워커로 실행했다. 20,000개 시점의 13노드 위치와 누적 신경 사건 7열이 저장된 headless 기록과 모두 일치했다. 기존 비특화 JNI와 69열 전체 출력 해시도 일치했다(`data/local/conditioning98/indexed-dense.eC7Dx9/live_A+_A_-1.json`). 호스트 빌드의 매크로 분리 및 Android 구성 거부 확인, 관련 단위검사 4개 통과. 이 결과는 고정 학습 가중치의 회상 한 조건에 한정된다. 학습 과정과 다른 조건, Android 기기 속도는 확인하지 않았다.

### 특화 indexed JNI의 8개 회상 조건 전체 대조

동일한 특화 라이브러리의 빌드 옵션에 `ORACLARVA_HOST_INDEXED_DENSE`, `ORACLARVA_TEST_ACTUATION`, `ORACLARVA_TEST_DENSE_DERIVATIVE`가 포함됨을 확인했다. `tools/check_indexed_live.py data/local/conditioning98/indexed-dense.eC7Dx9/specialized --workers 2 --baseline data/local/conditioning98/indexed-live.aTA76q/build/live_frames.json` 실행 결과 시드 0 A+·B+ × 냄새 A·B × ±Y의 8건 모두 20,000 ms 전체 13노드 위치와 누적 사건 7열이 기준과 일치하고 69열 SHA-256도 모두 일치했다. 출력은 `data/local/conditioning98/indexed-dense.eC7Dx9/live_frames.json`이다. 이전 단일 조건을 포함한 8건이다. 실기기나 새 Pair1 후보의 검증은 아니다.

### 실시간 연구 화면의 첫 프레임 시계

기존 GL 렌더러는 비동기 준비가 끝나기 전에 경과 시간으로 이동할 틱 수를 정했다. 개체를 넘겨받으며 누적 시간을 0으로 지워도 미리 계산한 틱을 실행해 첫 0 ms 관찰이 빠지고 다음 프레임의 누적 시간이 음수가 될 수 있었다. 연구 화면 전용 `ResearchDisplayClock`은 실제 개체가 준비된 첫 화면에서 시계를 시작하고 0틱으로 초기 상태를 읽는다. 이후 정수 나노초 단위로 시간을 누적하고 기존 1 ms 신경 시계, 프레임당 10 ms 연산 예산과 50틱 상한, 실험별 20/38/40초 종료를 유지한다. 축소 모드 시계와 외력·신경·물리 계산은 바꾸지 않았다.

`.venv/bin/python tools/check_android_kotlin_clock.py`로 실제 Kotlin 시계에서 긴 준비 후 첫 프레임, 0.5 ms 누적, 일시정지, 예산 변경 및 종료 경계를 합성 입력으로 검사했다. `.venv/bin/python -m pytest -q tests/test_android_continuous.py tests/test_android_habitat_ui.py tests/test_android_mobile_runtime.py -k 'not jni_boundary'`의 정적 검사 10개도 통과했다. 실제 GL 표시와 Android 기기 속도는 미확인이다. 여전히 GL 스레드에서 JNI 계산을 기다리므로 프레임당 예산을 초과하면 화면이 늦어질 수 있다.

### 실시간 관찰 중 JNI 지연과 GL 호출 간격

기존 Debug 벤치마크의 고정 배치 지연과 화면의 평균 FPS·배속으로는 실제 가변 배치에서 발생하는 순간 지연을 구분하기 어려웠다. 연구 화면의 기존 관찰 정보 갱신 구간(약 250 ms)마다 `JNI max`로 1틱 이상 진행한 ResearchOrganism.advance 호출의 최대 벽시간을 표시한다. 괄호 안은 10 ms를 초과한 호출 수와 전체 유효 호출 수다. 이 시간은 Kotlin 진입 검사와 JNI 상태·메시 복사를 포함하며 후속 프레임 검증과 GL 그리기는 제외한다. `GL gap max`는 같은 구간의 활성 GL 그리기 콜백 시작 간격 최댓값이며 50 ms 따라잡기 제한을 적용하기 전에 기록한다. GPU 표시 완료나 화면 주사율 측정값으로 해석할 수 없다. 유효 진행 호출이 없는 구간은 행을 생략한다.

시뮬레이션을 실행하지 않고 `.venv/bin/python tools/check_android_kotlin_clock.py`에서 0틱 제외, 정확히 10 ms인 호출, 초과 호출, 174 ms 지연 및 구간 초기화를 합성 입력으로 확인했다. `.venv/bin/python -m pytest -q tests/test_android_continuous.py tests/test_android_research_benchmark.py` 12개 통과. Android 기기 지연값과 화면 배치는 아직 미확인이다.

### 양측 후각 초기화와 억제 경계

Python BrainLoop는 첫 감각값을 좌우별로 0 이상으로 제한해 적응 상태를 초기화한다. 모바일 MobileOdorLoop도 첫 신경 틱 전에 같은 순서로 처리한다. 기존 공통 감각 배열은 양측 모두 0.5로 시작해 첫 입력의 좌우 뒤바뀜과 음수 처리를 구분하지 못했다.

`tests/test_mobile_brain.py`에 시드 17, 두 뉴런, 좌측 0.5·우측 −0.25에서 시작하는 5개 합성 표본을 추가했다. 경계 확인용 2 ms 적응 상수로 0.999 위의 억제 계수 올림, 바로 아래의 부분 억제, 양측 완전 억제 및 복귀를 확인했다. 순차·indexed 각각에서 좌우 적응량·구동값·억제 계수, 발화 수, 다음 배경 사건 시점, 막전위와 지연 출력 5개가 Python과 매 표본 정확히 일치했다. 예상 계수의 손계산 대조에만 반올림 허용치를 사용했다.

`PYTHONHASHSEED=0 PYTHONPATH=src:tools .venv/bin/python -m pytest -q tests/test_mobile_brain.py -k 'asymmetric_orn or bilateral_odor_and_delayed_descending'` 합성 검사 3개 통과. 전체 연결체·신체 실험 없이 검사했고 연구 매개변수와 앱 코드는 변경하지 않았다.

### 국소 캐스트와 9개 체절 파동의 동시 입력

기존 Python/C++ 비교는 체절 파동을 20 ms씩 엇갈려 주어 한 틱에 여러 파동이 들어오며 캐스트와 겹치는 경계를 검사하지 않았다. `tests/test_mobile_cast.py`에 시드 0·17 각각 700틱을 추가했다. 첫 160틱에 좌우 다중 발화와 PDM 버스트를 주고, 첫 240틱 동안 T1–T3·A1–A6의 파동 입력을 동시에 켰다가 모든 외부 입력을 끈다. 겹침을 강제한 합성 조건이며 실제 파동 빈도를 나타내지 않는다.

두 시드에서 동시 입력 중과 종료 후 모두 캐스트가 발생했다. 전체 구간의 양쪽 캐스트 및 hold 이동을 확인했고, 이완 펄스가 같은 틱의 반대쪽 A1–A3에만 전달됨을 별도로 확인했다. 매 틱 축·A1·흉부 전류, 이완과 펄스, 캐스트 발화, 두 회로의 전압·전류와 hold 흔적, 게이트·적응을 비교해 Python과 C++가 모두 정확히 일치했다. `PYTHONHASHSEED=0 PYTHONPATH=src:tools .venv/bin/python -m pytest -q tests/test_mobile_cast.py` 총 7개 통과. 뇌·신체 폐루프는 진행하지 않았다.

### 세포별 하행 발화와 전달 집단 합

호스트 `native/recast_cells.cpp`는 29개 세포의 현재 발화 수를 임시 버퍼에 저장하고 다음 1 ms 행에 집단 합계와 함께 출력한다. 실제 관측 도구는 전진 집단 합을 확인하지만, 합계만으로는 세포 순서 오류를 찾을 수 없다. `tests/test_mobile_brain.py`에서 이 판독기를 직접 빌드해 합성 29개 뉴런을 역순으로 요청하고, 같은 세포가 서로 다른 집단에 속하는 입력을 사용했다. 실제 전진 집단의 구성이나 생물학적 중복을 가정한 검사는 아니다.

순차·indexed 두 경로에서 66개 표본의 첫 행은 모두 0이었다. 이후 65개 행의 개별 세포 값은 Python 직전 1 ms 발화와 정확히 일치했다. ID를 원래 순서로 되돌려 좌·우·MDN·전진·PDM을 각각 합산한 결과는 매 행 C++ 집단 출력 및 Python 전달값과 일치했다. 각 채널에서 합이 1을 넘는 행도 확인했다. 마지막 표본에서 새로 발생한 발화는 다음 전달 시점이 없어 세포별 비교 대상에서 제외했다.

`PYTHONHASHSEED=0 PYTHONPATH=src:tools .venv/bin/python -m pytest -q tests/test_mobile_brain.py -k recast_cells` 2개 통과. 호스트 합성 검사이며 앱에 세포별 판독 화면을 추가하지 않았다.

### 흉부 동일 시냅스 행의 보존과 무결성 경계

`src/oraclarva/thoracic.py`는 근섬유 매핑마다 전운동→운동 시냅스를 추가한다. Step 98의 154뉴런 흉부 그래프는 총 177행이다. 한 번만 등장하는 129개와 두 번씩 등장하는 24개로 구성되며, 중복은 T3·T2·T1 전운동 뉴런 151·152·153에서 각각 8쌍이다. 로컬 연구 번들 6시드 모두 기존 manifest 검사를 통과했고 `thoracic.lif` SHA-256 접두사가 `d1d5861dab`로 같았다.

`PYTHONHASHSEED=0 PYTHONPATH=src:tools .venv/bin/python -m pytest -q tests/test_mobile_muscles.py -k parallel_synapses` 1개 통과. 테스트 전용 읽기 접근자로 실제 MobileMuscles 생성 직후 인접 목록의 출발·도착·전류·종류·지연 및 순서를 Python과 대조했다. 원본 177행과 임시 사본에서 동일 행을 한 번씩만 남긴 153행이 각각 해당 기대값과 정확히 일치했다. 두 그래프의 동작이 같다는 의미는 아니다. 신경·근육·물리 스텝은 진행하지 않았다.

범용 C++ 로더는 154뉴런 여부와 유효한 시냅스 형식을 확인하고 두 구성을 모두 허용한다. 단일화한 사본은 원본 manifest 기준 호스트 검증에서 거부됐다. Android ResearchOrganism.verify도 파일별 SHA-256을 확인하고 특화 Debug는 지정된 manifest 해시까지 비교한다. 이번 검사는 호스트에서 수행했고 앱 실행 및 새 manifest로 다시 봉인한 임의 그래프의 일반 모드 차단은 검증하지 않았다.

### Android Step 98 재봉인 사본 차단

로컬 기본 SDK 디렉터리는 비어 있고 ANDROID_HOME·ANDROID_SDK_ROOT·local.properties의 SDK 지정과 adb 실행 파일을 찾지 못했다. 따라서 기기 연결 여부는 확인할 수 없었다. 기존 앱의 일반 모드에서는 다른 흉부 그래프에 맞게 manifest까지 다시 쓰면 파일별 검사를 통과할 수 있었다. 이제 배포 전 `android_research_archive.bundle` 및 JNI 생성 전 `ResearchOrganism.verify`에서 Step 98의 177행 `thoracic.lif` 원본 SHA-256도 확인한다. 형식만 바뀌어도 바이트가 달라지면 거부한다. 별도 연구용 그래프를 읽는 범용 C++ 로더는 유지한다.

`.venv/bin/python -m pytest -q tests/test_android_archive.py` 5개 통과. 로컬 schema 1·2·3 원본을 모두 허용했고, 각각 임시 사본에서 중복을 제거한 153행 파일과 일치하도록 manifest를 다시 작성해도 거부했다. `.venv/bin/python tools/check_android_kotlin_clock.py`로 실제 Kotlin 해시 검사를 호스트 JVM에서 실행해 원본 허용과 단일화 사본 거부를 확인했다. Android 플랫폼은 선언 스텁을 사용했고 새 시뮬레이션은 실행하지 않았다.

### Android 연속 학습 상태의 저장 범위와 반복 검증

앱의 연속 학습은 개체 메모리에서 18초에 가중치를 고정하고 같은 몸에서 20초 동안 회상한다. Activity가 멈추면 GL 소유 개체를 해제하므로 재개 시 기존 학습 상태를 디스크에서 복구하지 않는다. indexed 회상은 사전에 제공된 고정 그래프를 읽는다. 특화 Debug의 완료 스냅샷에는 초기·훈련 후·탐색 후 KC→MBON 행렬, 훈련 발화 수, 두 경계의 13노드 위치, PDM 합계와 시계가 담긴다. 난수 상태·막전위·지연 큐·물리 솔버 전체 상태가 없으므로 중단 지점에서 재시작하는 체크포인트로 쓸 수 없다.

기존 요약은 종료 자세의 X 변화가 있어도 같을 수 있었다. Debug 계측 결과에 `raw.learning_snapshot_sha256`을 추가해 전체 스냅샷 바이트를 비교할 수 있게 했다. 같은 입력·버전으로 반복할 때 `tools/benchmark_android_research.py --specialized --learning --snapshot-sha256 <앞선 실행의 64자리 소문자 해시>`로 검증한다. 요구한 값이 누락되거나 다르면 거부한다. 기존 Python 대조는 유지하며 원본 가중치나 스냅샷을 외부로 내보내지 않는다.

`.venv/bin/python -m pytest -q tests/test_android_learning_clock.py tests/test_android_research_benchmark.py` 9개와 `.venv/bin/python tools/check_android_kotlin_clock.py` 호스트 컴파일 검사 통과. 합성 스냅샷에서 종료 X만 변경하면 기존 요약은 같고 새 해시는 달랐다. Java·Python 해시는 일치했으며 잘린 입력과 동결 후 가중치 1비트 변화도 거부했다. 새 시뮬레이션이나 기기 실행은 없었다.

### 두 보상 창의 난수 자리 비교

기존 C++ `ConditioningPlan`의 paired는 6초 주기(0–2초 냄새와 당, 3–5초 다른 냄새)이며 매 주기 `seed*100+cycle`로 다시 시작한다. 연속 화면은 6초 주기 세 번을 같은 개체에서 진행한다. 두 경로 모두 Track D의 10초 matched 훈련을 현재 앱에서 선택할 수 없다. indexed 회상도 훈련 시 사용한 난수 자리를 바꾸지 않는다.

`native/matched_training_plan.hpp`에 별도 호스트 검사용 자극 배열을 추가했다. 순차 C++ `AdvanceOrdered`는 0 Hz인 항목도 난수를 한 번 뽑는다. Python의 주 자극과 extra_inputs 순서대로 0–2초에는 냄새 6개 뒤에 당 4개, 7–9초에는 당 4개 뒤에 냄새 6개를 둔다. 각각의 집단 안에서만 ID를 정렬한다. 강화 창만 150 Hz이며 나머지 당 입력은 0 Hz다. 생략 대조는 양쪽 모두 0 Hz다. 각 창의 냄새·배경 난수 소비를 맞추기 위한 순서이며 서로 다른 시간의 당 사건이 같다는 의미는 아니다.

`PYTHONHASHSEED=0 PYTHONPATH=src:tools .venv/bin/python -m pytest -q tests/test_mobile_plasticity.py tests/test_track_d_controls.py -k 'matched_two_window_draw_schedule or sugar_windows_reserve'` 2개 통과. 합성 세포 ID로 첫째·둘째 강화 및 양쪽 생략 네 조건에서 각 구간 첫·끝 틱의 ID 순서와 입력률을 Python `paired_sugar_windows` 기준으로 대조했다. 실제 난수열·학습 가중치·행동의 동등성은 미검증이다. 새 시뮬레이션 없이 조건 배열만 만들었으며 일반 훈련과 Android 선택지는 변경하지 않았다.

### 두 창 조건을 호스트 학습 코어로 전달

호스트 전용 `MobileBrain::ConditionMatched`가 위 배열을 기존 훈련과 같은 `TrainPhases`에 넘긴다. 3회 주기마다 `seed*100+cycle`로 순차 난수와 신경 상태를 초기화하고 KC→MBON 가중치를 누적한 뒤 새 검사 상태로 전환한다. 0 Hz 항목도 난수를 소비한다. paired 이외의 프로토콜, 그래프 시드 불일치, indexed·분리 난수 빌드는 거부한다. Android에서는 이 메서드를 컴파일하지 않고 기존 6초 경로가 기본이다.

`tools/check_native_conditioning.py`에서 `--training paired --matched matched-first` 또는 `matched-second`, `omit-first`, `omit-second`를 선택할 수 있다. first/second는 지정한 강화군의 냄새가 나오는 창이며 생략 조건에서도 같은 냄새 순서를 유지한다. 예를 들어 A+ first와 B+ second가 A→B 순서를 공유한다. 옵션은 호스트 비교 실행에만 적용하고 결과의 `matched_schedule`에 기록한다. 내보낸 일반 입력 파일만으로 이 옵션이 자동 선택되지 않는다.

`PYTHONHASHSEED=0 PYTHONPATH=src:tools .venv/bin/python -m pytest -q tests/test_mobile_plasticity.py tests/test_native_conditioning.py` 합성 검사 5개 통과. 6뉴런 시드 1에서 A→B 순서의 보상 및 생략 네 조건을 Python `track_d_controls.train_memory`와 비교했다. 네 KC→MBON 가중치와 훈련 후 100 ms씩 A·무자극·B·무자극의 발화·전압·전도도·불응기·지연 큐·배경 사건 시점 총 25개 배열이 조건마다 바이트 단위로 일치했다. 두 생략 결과는 서로 같았고 첫 창 보상·둘째 창 보상·생략의 가중치 배열은 서로 달랐다. Android 매크로 구문 검사도 통과했다. 전체 연구 연결체, 신체, 기기는 실행하지 않았다.

### 전체 L1 두 창 보상 호스트 대조 계획

`tools/native_matched_panel.py`에서 시드 0–5 전체 초기 3066세포 망의 KC→MBON 초기 가중치를 먼저 비교한다. 각 시드에서 AB·BA 순서와 A+·B+를 교차한 4개 3회 훈련을 C++ 호스트가 실행한다. Python의 기존 matched_a98 이동 시험에 쓰인 동결 그래프와 A 채널 해시를 검산하고, 각 그래프의 KC→MBON 가중치 및 100 ms씩 A·무자극·B·무자극에 대한 24개 신경 상태 배열을 바이트 단위로 비교한다. 이전 6뉴런 합성 확인과 구분하며 Android 기기 검증은 별도다.

`PYTHONHASHSEED=0 PYTHONPATH=tools:src .venv/bin/python tools/native_matched_panel.py` 종료 코드 0. 초기 6망과 24개 전체 연결체 보상 조건 모두 일치했다. 조건별 Python 동결 그래프의 KC→MBON과 400 ms 검사 상태를 합친 25개 배열이 호스트 C++와 바이트 단위로 같았다. 해시 기록은 matched_a98/native_matched.json에 있다. 검증 범위는 원래 두 창 보상이며 새 당 사건열 교환이나 중간 당 훈련, 물리 이동 및 Android 실기기는 포함하지 않는다.

### Android 연구 Debug에서 두 창 학습 코어 선택

`-PoraclarvaMujocoRoot=/absolute/path/to/android-mujoco -PoraclarvaMatchedDebug=true`로 연구 Debug를 빌드할 때만 별도 계측 JNI를 추가한다. 기본값과 Release는 OFF다. 주 앱의 기존 6초 훈련, 연속 관찰과 indexed 회상 경로는 유지한다. 같은 APK에 indexed 진단을 포함해도 matched 훈련은 기본 라이브러리의 순차 난수만 사용한다.

기기용 명령 예시는 `adb shell am instrument -w -r -e matched matched-first -e group A+ org.oraclarva.mobile/.ResearchBenchmark`이다. group은 A+ 또는 B+, matched는 matched-first·matched-second·omit-first·omit-second 중 하나다. indexed·learning·parity 계측과 한 번에 요청할 수 없다. `conditioning98/seed0`에서 시드 0의 A+ paired 원본 brain.olb와 training.cfg만 SHA-256 대조 후 앱 내부 임시 폴더에 복사한다. 프로토콜의 강화군만 명시된 group으로 설정하고 10초 훈련을 3회 수행한다. 별도 개체의 222×48 KC→MBON 가중치에 대한 little-endian binary64 SHA-256을 `km_sha256`으로 반환하고 임시 파일을 정리한다. 기존 관찰 개체를 교체하거나 새 학습 상태를 저장하지 않는다.

`tools/check_android_cmake_host.py --build-only --matched-build --indexed-build`로 호스트 3종 빌드에서 JNI 노출 범위와 부적합한 구성 거부를 확인했다(`data/local/conditioning98/matched-debug.mtPDRr/`). `tests/test_android_matched.py`와 `tests/test_native_conditioning.py` 5개 통과. javac 생성 선언과 JNI 구문 대조, 템플릿 변조 및 잘못된 모드 거부, Android 매크로 적용 전후 6뉴런 합성 회로의 Python 동등성을 확인했다. `tools/check_android_kotlin_clock.py`의 Kotlin 호출 확인도 통과했다. 실제 Android 빌드·기기 및 연구 연결체 훈련은 실행하지 않았다.

### Matched Debug의 시드 0–5 입력 확장

위 계측에 `-e seed 0`부터 `-e seed 5`까지 지정할 수 있다. 생략 시 기존 시드 0이다. 예시는 `adb shell am instrument -w -r -e matched matched-second -e group B+ -e seed 5 org.oraclarva.mobile/.ResearchBenchmark`이다. 계측 결과의 seed는 요청한 시드다. 일반 앱·indexed 회상 및 기존 배포 기본값은 그대로다.

`PYTHONHASHSEED=0 PYTHONPATH=src:tools .venv/bin/python tools/android_research_archive.py <새 파일.tar> --training data/local/conditioning98/android-dual/seed0 --matched-seeds data/local/research98`는 기존 시드 0 자료에 시드 1–5의 brain.olb·training.cfg만 추가한다. 시드별 원본 그래프를 사용하며 0번 그래프의 헤더를 바꿔 대체하지 않는다. 독립적으로 각 시드의 A+ paired 입력을 다시 내보내 여섯 그래프와 훈련 설정이 모두 해당 원본과 바이트 단위로 일치함을 확인했다. 훈련 설정 파일은 헤더 시드만 다르다. Java는 시드별 두 해시를 확인하고 JNI는 요청과 설정의 시드를 대조하며 ConditionMatched는 뇌 그래프 시드 일치를 요구한다.

`tests/test_android_matched.py` 및 `tests/test_android_archive.py` 6개 통과. 호스트 JVM에서 시드 6개 허용, 다른 시드의 그래프·변조된 설정·범위 밖 시드 거부를 검사했다. C++ `--inspect`로 6개 초기 행렬의 크기를 확인했고 javac JNI 선언과 Kotlin 호출 검사도 통과했다. 로컬 아카이브 `data/local/conditioning98/matched-archive.1CyFch/matched.tar`는 38개 입력과 SHA256SUMS, 총 8,775,680바이트다. 연구 훈련, 신체 시뮬레이션, 기기 실행과 전송은 하지 않았다.

### Android Debug 오프라인 빌드 재확인

로컬 SDK 기본 디렉터리는 비어 있고 ANDROID_HOME·ANDROID_SDK_ROOT·sdk.dir와 adb를 찾지 못했다. macOS USB 목록에서 확인한 Android 관련 이름도 없었지만 adb로 기기를 열거할 수 없어 연결 여부는 미확인이다. 기존 JDK 17과 캐시된 Gradle 9.5.0으로 `-p android --offline --no-daemon --max-workers=1 --no-parallel --no-configuration-cache -Pandroid.builder.sdkDownload=false -PoraclarvaMatchedDebug=true :app:assembleDebug`를 실행했다. Gradle 로컬 잠금 소켓 제한을 해소한 뒤 :app 설정 단계에서 `SDK location not found`로 11초 만에 중단됐다. Gradle 스크립트 86–87행에 srcDir 사용 중단 예정 경고도 있었다. APK 생성·NDK 링크·Android용 MuJoCo 연결까지 도달하지 못했다.

`tools/check_android_kotlin_clock.py`는 캐시된 Kotlin 2.3.20과 플랫폼 선언 스텁에서 matched 호출을 포함해 통과했고 `tests/test_android_matched.py`의 호스트 입력·JNI 구문 검사도 통과했다. SDK 설치, 기기 전송, 시뮬레이션은 없었다.

### 좌우 캐스트와 화면 출력 보존

기존 46열 출력의 45번 값과 69열 JNI의 16번 값은 한쪽 이상 발화한 틱을 센다. 양쪽이 동시에 발화해도 1회이므로 이 값만으로는 좌우를 구분할 수 없다. 일반·indexed 실시간 화면은 71열을 요청해 69·70번에 실제 캐스트 뉴런의 좌·우 누적 발화를 추가로 받는다. 한 프레임에 여러 ms를 처리해도 매 틱 집계한다. 관찰 정보에 L/R과 기존 합집합을 함께 표시한다. 기존 69열 호출 및 저장된 46열 재생은 그대로 유지했다. 3D 표면 색상은 각 노드의 근활성 단일 값이며 좌우 캐스트 방향이나 세포별 활동을 색으로 표시하지 않는다.

두 JNI 경로의 Android 매크로 구문 검사와 Kotlin 스텁 검사에서 동시 발화가 있는 합성 프레임을 허용하고 모순되는 계수를 거부했다. `tests/test_android_continuous.py`·`tests/test_android_habitat_ui.py` 정적 검사 9개 통과. 시뮬레이션과 실기기 GL 표시는 실행하지 않았다.

### 69·71열 JNI 기록의 동적 호환성

일반 연구·indexed 경로에서 공통으로 쓰는 `research_record.hpp`에 틱별 집계와 JNI 배열 쓰기를 모았다. 호스트 JVM의 실제 double[]에 `-Xcheck:jni`로 합성 5행을 기록했다. 좌3·우2 중 동시 발화가 한 번이므로 합집합은 4였다. 69열 전체가 확장 71열의 앞부분과 일치했다. 초기 0행, A1·A6 집계, 비사건 열 보존 및 null·0·68·70·72열의 쓰기 전 거부도 확인했다.

`.venv/bin/python -m pytest -q tests/test_android_research_record.py tests/test_android_continuous.py` 7개 통과. 일반·indexed 실제 JNI 진입점은 Android 매크로로 구문 검사했다. 동적 검사는 동일한 기록 함수를 직접 호출하며 모델 생성, 시뮬레이션, GL 표시를 포함하지 않는다.

### 전체 Debug 옵션의 호스트 JNI ABI 대조

로컬 SDK 기본 경로는 비었고 ANDROID_HOME·ANDROID_SDK_ROOT·sdk.dir·adb를 찾지 못했다. 프로젝트는 compile/target SDK 36, min SDK 26, CMake 3.28.3, arm64-v8a·x86_64를 지정한다. ndkVersion은 직접 지정하지 않는다. 로컬 연구 빌드의 lib/host/libmujoco.so는 macOS dylib 심볼릭 링크라 Android용 lib/<ABI>/libmujoco.so에 사용할 수 없다. APK 빌드에 필요한 플랫폼·NDK·Android용 라이브러리가 없어 호스트에서 검증했다.

`tools/check_android_cmake_host.py`의 check를 research·specialized·actuation·dense·indexed·matched 모두 활성화해 한 워커로 빌드하고 `.venv/bin/python tools/check_android_kotlin_clock.py --jni-abi data/local/conditioning98/abi-check.eYKcwm/specialized`를 실행했다. 새 검사는 컴파일된 Kotlin NativeBridge의 공개 native 선언을 javap로 읽고 Java Debug 선언과 함께 javac -h 헤더를 생성한다. 같은 CMake 컴파일 옵션으로 실제 브리지 4개에 헤더를 포함해 반환·인자 형식을 대조하고, 두 호스트 라이브러리에서 심볼 위치를 확인한다. NativeBridge 18개, ResearchLearningParity 3개, MatchedTraining 1개, IndexedProbe 4개 모두 일치했다. 신뢰하는 로컬 빌드 폴더만 지정한다. 이는 호스트 JNI 경계 검사이며 Android CPU별 바이너리 및 패키징 검사는 남았다. 설치·전송·시뮬레이션은 없었다.

### 신체 좌우와 화면 좌표의 부호

71열의 [69]/[70]은 모델의 좌/우 캐스트 뉴런 발화 수이고 [16]은 한쪽 이상 발화한 틱 수다. 화면 문구를 `body cast L/R`로 명시했다. 발화한 쪽과 반대편에 이완 펄스가 들어가며 이 숫자 자체로 자세 변화 방향을 결정할 수 없다. 감각 위치는 Python·C++ 모두 머리의 국소 −Y가 왼쪽, +Y가 오른쪽이다. 시드 0 XML의 좌우 근육 부착점도 각 460개 모두 같은 부호였다.

렌더러의 실제 시점·모델 회전·정사영 설정을 읽어 축 방향을 계산했다. 초기 자세에서 머리가 화면 오른쪽을 향하고 왼쪽 표면은 화면 위쪽, 오른쪽 표면은 아래쪽으로 투영된다. 수평으로 180° 회전하면 이 위아래 관계가 바뀐다. 몸 기준 좌우는 카메라나 세계 좌표의 고정 방향과 독립적이다.

`tests/test_android_continuous.py`와 `tests/test_android_research_record.py` 8개 통과. Kotlin 호스트 검사에서 합성 71열의 `body cast L/R 3/2 · either 4` 표시와 구형 69열로부터 좌우 추정을 거부함을 확인했다. 시뮬레이션이나 GL 렌더링은 실행하지 않았다.

### Android hold 지연 연결의 보존

`tests/test_android_hold_layout.py` 1개 통과. 6개 연구 시드와 Android 기본·훈련 배포 입력에서 `cast.hold` SHA-256은 모두 `627da002325835028af1bae632a34631383805f046a33ca355b3b44bdf4f5296`이었다. 호스트 JVM에서 실제 `IndexedProbe.prepare`로 냄새 A·B를 각각 준비한 뒤 해시를 재확인했다. C++ MobileCast 생성 직후 두 경우 모두 45개 뉴런의 인접 목록에서 AND 29–44 → 같은 쪽 hold 13–28 연결 16개가 각각 20 nA 흥분성·100틱 지연으로 보존됐다. 회로 스텝이나 기기 실행은 없었다.

### 좌우 근활성, 장력 피드백, 화면 색상의 단위

- `MobileMuscles::bilateral_activation()`은 A1–A6 좌·우 각각 23개 축 근섬유의 무차원 활성 평균 12개다. A6는 이력 교환 후 값을 쓴다. `native/observe_bilateral.cpp`가 저장하는 58열 중 마지막 12열이다.
- `tension()`은 같은 섬유에서 모델 이득 165를 곱했다가 나눠 보정 합산하고, 좌우 평균 중 작은 값을 취한 무차원 피드백 6개다. 다음 틱의 `MobileFeedback::Sample` 게이트 입력이다. 물리적인 힘(N)이나 좌우 두 장력의 출력이 아니다. 단순 합과 보정 합의 끝자리가 다를 수 있다.
- Android 3D 색상은 `MobileMujoco::NodeActivation`이 인접 체절의 좌우를 합쳐 평균한 MuJoCo `data_->act` 값이다. 460개 액추에이터는 모두 35 ms filterexact를 쓴다. 노드별 표본 수는 양 끝 0개(값 0), 바로 안쪽 46개, 내부 92개다. 한 단면의 16개 정점에 같은 값을 보내고 셰이더에서 조명과 보간을 적용한다. 화면의 근활성 설명은 이 의미에서 맞다. 71열의 L/R은 캐스트 발화 횟수이며 색상이나 장력의 좌우 값이 아니다.

저장된 `bilateral_recovery98/{0..5}_{-1,1}.npz` 12개, 총 1,440,000행에서 좌우 평균 활성은 모두 [0,1]이었다. 6체절 전체의 평균 절대 좌우 차이는 0.146386이었다. 차이가 가장 큰 시드 1·+Y·105,419 ms의 A2에서 좌 5.06×10⁻¹³, 우 0.999969였다. 이 12개 채널만으로는 필터 상태와 이웃 체절 전부를 알 수 없어 화면 색상을 정확히 복원할 수 없다. 코드·저장 자료만 확인했으며 새 시뮬레이션은 없었다.

### 근육 사건 여기량 1500과 150의 로딩 경계

저장된 `data/local`의 OLMUSCLE1 지도 35개는 모두 복부·흉부 1500/1500이었다. 임시 내보내기에서 Python `axial_params.muscle_event_excitation=150.0`을 적용하면 `muscles.map`의 72행(복부 348개)과 421행(흉부 174개) 두 헤더만 바뀐다. 목표값 1.0, 개별 섬유 계수, `thoracic.lif`는 동일했다. 기준 SHA-256은 `2c6c1305a8791435646743aef35e6ed93440f0b0a34010ab97c186f4923738ff`, 후보는 `cf96f5e82a63a88b106f77fd214ff2f2c89aab6ff79e2ca5f483d8e6fe4ff411`이다.

`PYTHONHASHSEED=0 PYTHONPATH=src:tools .venv/bin/python -m pytest -q tests/test_mobile_muscles.py -k excitation_candidate` 1개 통과. Android 매크로를 켠 호스트 MobileMuscles의 생성 직후 두 값은 Python과 각각 1500/1500, 150/150으로 일치했다. 첫 헤더만 수정한 사본은 150/1500으로 읽혀 다른 조건이 된다. 후보는 기존 Android 세 번들의 manifest와 불일치하므로 원본 파일 교체만으로 앱에서 실행할 수 없다. 연구 번들은 변경하지 않았고 신경·물리 스텝 및 기기 실행은 없었다.

### 전체 액추에이터 인덱스와 A3 hold 표적의 연결

`PYTHONHASHSEED=0 PYTHONPATH=src:tools .venv/bin/python -m pytest -q tests/test_mobile_muscles.py -k actual_actuator_identity` 1개 통과. 6개 연구 시드와 Android dual 번들에서 Python의 근섬유 순서, body.params, XML 액추에이터 이름과 실제 C++ MobileMuscles의 운동뉴런 ID 460개가 모두 일치했다. A7은 A6 원본 운동뉴런을 사용하고 흉부 ID에는 344를 더한다. MobileCast 생성 직후 A3 좌·우 표적 6개씩도 Python과 순서까지 일치했다.

각 측의 표적 6개가 물리 출력 6개에 일대일 대응하지는 않는다. 왼쪽 106과 오른쪽 131은 직접 연결된 액추에이터가 없고, 왼쪽 115는 97·98, 오른쪽 140은 120·121을 구동한다. 나머지 4개씩은 각각 1개를 구동한다. 0부터 세는 출력 인덱스는 좌 [92,95,97,98,109,113], 우 [115,118,120,121,132,136]이며 기존 saturation.json의 시드 2·3 관측 목록과 일치했다. Android 매크로를 켠 호스트 생성자와 저장 자료만 검사했다. 신경·물리 스텝은 없었다.

### shift=2 회로의 모바일 이식 경계 정적 감사

Step 98의 `turn_hold_shift`만 바꿔 Python 생성자와 임시 `write_graph` 출력물을 비교했다. shift=1은 45셀·118연결·AND 16개, shift=2는 43셀·112연결·AND 14개이며 후자의 cast.hold SHA-256은 `1fff812b00515619e2c2e6a133d02a6e68255d44082b4587bffdc12f94784c4a`다. 0–28번 입력·hold 라벨, 초기 창, 좌우 18개 운동 표적 목록은 동일했다. AND는 29번부터 T2좌–A6우 대신 T3좌–A6우로 바뀐다.

`tools/export_mobile_cast.py:31–43`은 shift=1과 기존 라벨을, `native/mobile_cast.cpp:31`은 45셀을 요구한다. 43셀만 허용하면 `End`의 172–173행이 잘못된다. Python `hold_circuit.py:150–155`에 대응하는 출처 인덱스는 `src=id−29`, 목적지는 `src+2×shift`다. 현재 +2는 shift=2의 14개 모두에서 한 체절 앞에 출처를 복사한다. 예를 들어 AND 29는 T1좌→T3좌(0→4)여야 하나 T2좌(2)에 기록된다. 배열 범위 안이라도 다음 Begin의 premotor 전류 허용 여부가 달라질 수 있다. 18칸 배열은 유지 가능하다. 이식 시 연결·라벨과 shift를 함께 검증하고 기존 고정 번들과 구분해야 한다. 구현 변경이나 시뮬레이션은 없었다.

### 감각 피드백의 입력 전류 경계

기존 비대칭 체벽 검사는 LIF 갱신 뒤 전압·전류를 비교하고 A2 단축과 A1 회복 발화를 확인한다. 새 검사는 신경·물리 스텝 없이 Python `_sensory_external`과 C++ `MobileFeedback::Sample`의 입력 전류를 직접 비교한다. 합성 자세 11개에서 A1–A6 단축과 A1·A6 회복 8채널의 88값이 모두 정확히 일치했다. 첫 체벽 길이 초기화, 음수·0·반포화 및 포화 경계 양쪽의 장력 게이트, Pair1 감쇠 후 전진·후진 회복 선택을 포함한다.

Pair1 감쇠율의 역수를 곱해도 이 호스트에서는 정확히 1보다 한 단계 작은 값이 나와 4.44×10⁻²⁵ A의 전진 입력이 남았다. 0으로 간주하지 않고 감쇠 후 1을 사이에 두는 인접한 두 입력을 구성해 억제 전후를 구분했다. 이 값들은 경계용 합성 입력이다. `PYTHONHASHSEED=0 PYTHONPATH=src:tools .venv/bin/python -m pytest -q tests/test_mobile_axial.py -k feedback_direct` 1개 통과. 실제 발화 뒤의 적응은 이번 직접 비교 대상에서 제외했다.

### 발화 뒤 감각 적응과 감쇠

위 8채널 검사에 합성 발화를 추가했다. Python은 LIF 발화 목록만 대체해 실제 적응 갱신을 거치고 C++은 같은 목록을 표본 직후 `Adapt`에 전달했다. 8개 동시 발화 후 포화 자극에서 회복 전류가 처음 양수가 된 시점은 4,395 ms, 단축은 4,836 ms였다. 20 ms 뒤 다시 발화시킨 A6 회복과 A2 단축만 각각 4,415 ms와 4,856 ms로 지연됐다. 누적 대신 적응 최댓값을 다시 적용하는 동작과 일치한다. 위 명령으로 1개 통과, 4,869표본 × 8채널 전류 38,952값 정확 일치. 물리 적분과 자연 발화 생성은 생략했다.

### PDM → SEZ-DN1 43번 노드의 지속 입력 차감

기존 57 ms 검사는 기본·공유 회로에서 LIF 갱신 뒤 상태를 비교한다. 새 검사는 양쪽 LIF를 기록기로 대체하고 실제 브리지에서 43번으로 들어오는 흥분 임펄스와 외부 차감 전류를 분리했다. 무입력, 단일 발화, 2,000 ms 무발화, 연속 2·1·0개 입력의 2,005표본에서 Python과 C++ 4,010값이 정확히 일치했다. 첫 발화에 +900 pA와 −4.5 pA가 같은 표본에 나타났고, 차감 크기는 2초 후 1/e로 감소했다. 이 검사는 이전 시점 PDM 개수를 직접 공급하므로 뇌의 전달 지연은 검증하지 않는다. 물리 적분 없이 `PYTHONHASHSEED=0 PYTHONPATH=src:tools .venv/bin/python -m pytest -q tests/test_mobile_axial.py -k 'pdm_tonic or bridge_on_research'` 3개 통과.

### PDM 발화부터 43번 입력까지의 전달 지연

앞 검사에 합성 4뉴런 냄새 회로를 연결했다. 실제 `MobileOdorLoop::Advance`의 반환값 2·3·4를 앱과 같은 순서로 `MobileAxial::Step`에 전달하고 Python `BrainLoop.descending`과 축 회로에 대조했다. 54개 1 ms 표본에서 PDM 2세포 발화 합, 전달 개수, SEZ-DN1 흥분·차감 전류의 216값이 모두 일치했다. 첫 전달은 0, 이후 53개는 직전 발화 합과 일치했다. 두 세포 동시 발화도 포함하며 첫 발화 표본까지 전류가 0이고 다음 표본에 두 전류가 함께 생겼다. Python cast 게이트도 같은 전달 개수였다. 축 LIF는 기록기로 대체했고 물리 적분·Android 실행은 생략했다. `PYTHONHASHSEED=0 PYTHONPATH=src:tools .venv/bin/python -m pytest -q tests/test_mobile_axial.py tests/test_mobile_brain.py -k 'pdm_tonic or bilateral_odor_and_delayed_descending or recast_cells_reconstruct'` 5개 통과.

### 배포 전 Step 98 모델과 좌우 감각 채널 확인

`MainActivity`와 `ModelSelection`에서 새 실행은 연구용 native 빌드와 `research98/seed0`가 함께 있으면 균일 냄새 모델, 그 외에는 축소 모델로 시작한다. `conditioning98/seed0`만 있으면 학습은 메뉴에서 선택한다. 일반 앱은 시드 0을 사용하며 indexed 학습 그래프 선택에는 별도 Debug 자산과 양쪽 냄새 번들이 필요하다. 호스트의 다른 연구 변형은 자동으로 반영되지 않는다.

파일과 manifest를 함께 고치면 기존 로컬 검사가 변형된 축 브리지·근육 매핑·뇌 그래프와 6개 수용체 집합을 유지한 좌우 교환까지 허용했다. `tools/android_research_archive.py`는 이제 균일·학습 A·학습 A/B 각각의 기존 시드 0 기준 파일명과 SHA-256 목록을 고정해 네 사례를 모두 거부한다. 조건별로 달라지는 `training.cfg`는 기존 헤더와 manifest 검사만 유지한다. 이 추가 검사는 로컬 아카이브 생성 시 적용되며 직접 복사한 파일의 기기 내 검증은 달라지지 않는다. `PYTHONHASHSEED=0 PYTHONPATH=src:tools .venv/bin/python -m pytest -q tests/test_android_archive.py tests/test_android_matched.py` 10개 통과. 시뮬레이션·기기 전송 없이 확인했다.

### ORN 포화 억제 이후의 회복

기존 5표본 검사는 2 ms 시정수로 초기 조건과 억제 경계만 확인했다. 같은 합성 2뉴런에 Step 98 시정수 1초를 적용해 좌우 농도를 (1, 0)에서 (0, 1)로 9,900 ms 유지한 뒤 다시 뒤집었다. 순차·indexed 각각 9,902표본에서 좌우 적응값·drive·배경 발화율 배율 59,412값이 Python과 C++에서 정확히 일치했다. 왼쪽 배율 목표가 2,995 ms에 처음 양수가 됐지만 변화량이 0.001 미만이어서 실제 배율은 2,996 ms에 처음 증가했고 9,899 ms에 1로 복귀했다. 이때도 drive는 음수였다. 재전환 후 왼쪽 drive는 0.998을 넘고 오른쪽 배율은 0이 됐다. 물리 적분 없이 `PYTHONPATH=src:tools PYTHONHASHSEED=0 .venv/bin/python -m pytest -q tests/test_mobile_brain.py -k asymmetric_orn` 2개 통과.

### 앱에서 직접 복사한 번들 확인

앞서 로컬 배포에 추가한 세 기준 해시를 Android `ResearchOrganism.verify`에도 적용했다. 파일을 읽으며 계산한 SHA-256을 재사용해 JNI 생성 전에 검사한다. 따라서 manifest를 함께 수정해도 기준과 다른 모델·냄새 채널은 열리지 않는다. `training.cfg`는 조건별로 달라 기존 개별 해시·헤더 검사를 유지한다. 이 검사는 일반 앱의 연구 로더에 적용되며 별도 Debug 프로브의 자체 검사 경로는 변경하지 않았다.

`.venv/bin/python tools/check_android_kotlin_clock.py`에서 Kotlin 2.3.20 호스트 JVM으로 실제 앱 검증 함수를 실행했다. 로컬 세 번들의 파일 해시 목록은 모두 통과했고 단일 항목 교체 37건과 스키마 변경 3건은 모두 거부됐다. `tests/test_android_archive.py`와 `tests/test_android_research.py::test_research_bundle_is_checked_before_open` 11개 통과. Android 선언 스텁으로 컴파일했으며 기기 파일 접근·JNI 실행·물리 적분은 하지 않았다.

### 드문 지연과 연속 지연 구분

`tools/benchmark_android_research.py`는 기존 벽시간과 P50·P95에 호출 P99·최댓값, 배치의 모의 시간보다 오래 걸린 호출 수와 최장 연속 횟수, 50 ms 초과 횟수를 추가한다. 연속 학습은 전체와 훈련 1,800회·이동 2,000회를 따로 집계한다. 합성 입력에서 P99가 9 ms여도 단계 경계에 걸친 50 ms와 50.000001 ms 두 호출이 10 ms 예산을 연속 초과한 것을 검출했다. 50 ms를 엄격히 넘긴 것은 한 건이다.

별도로 앱의 `ResearchDisplayClock`은 각 표시 구간에 GL 콜백 간격이 따라잡기 상한 50 ms를 넘긴 횟수와 전체 간격 수를 최댓값 옆에 표시한다. 이 간격은 화면의 실제 표시 시각이나 누락된 프레임 수를 측정하지 않는다. 합성 시계에서 2/7, 초기화 뒤 0/1을 확인했다. `tests/test_android_research_benchmark.py`와 `tests/test_android_learning_clock.py` 10개, `tools/check_android_kotlin_clock.py` 호스트 JVM 검사 통과. 기기 계측과 물리 시뮬레이션은 실행하지 않았다.

### 기기 벤치마크 입력 재점검과 ABI 검사

`.venv/bin/python tools/check_android_device_inputs.py`로 두 연구 번들의 파일 목록과 측정용 manifest 해시, 선택적 indexed 저장 궤적과 A·B 학습 그래프 해시를 재확인했다. 모두 일치했다. Gradle 9.5.0 배포본과 AGP 9.3.0은 로컬에 있으나 기본 SDK 폴더는 비어 있다. 플랫폼 36, SDK CMake 3.28.3, NDK, Build Tools, adb와 기존 연구 APK를 찾지 못했다. 로컬 검색에서 확인된 MuJoCo 공유 라이브러리는 호스트용뿐이었다. 기기 연결 여부는 미확인이다.

`--sdk /path/to/android-sdk --mujoco-root /path/to/android-mujoco`를 추가하면 Step 98 헤더 버전 4001000, arm64-v8a·x86_64의 ELF64 헤더와 실행·동적 세그먼트, 16 KiB LOAD 정렬을 라이브러리 실행 없이 확인한다. Android용 여부, 전이 의존성, APK 내부 정렬 및 실제 로딩 성공은 이 구조 검사만으로 확정할 수 없다. `tests/test_android_device_inputs.py`와 `tests/test_android_archive.py` 12개 통과. 설치·외부 전송·물리 적분은 없었다.

### MBON-j1 입력의 발화·학습·감쇠 순서

`brain_kernel.py`와 `MobileBrain::Advance`는 KC 발화 시 갱신 전 가중치를 지연 버퍼에 넣고, 같은 0.1 ms에 발생한 KC·DAN 발화를 이력에 더한 뒤 역치를 넘은 DAN 성분으로 가중치를 줄인다. 마지막에 KC와 DAN 이력을 각각 500 ms·300 ms 시정수로 감쇠한다. 학습을 끈 표본에서도 이력은 감쇠한다.

기존 4구간 끝점 검사에 6뉴런 합성 검사를 추가했다. 시드 0 MBON-j1 두 세포(15421363·3299214, 그래프 1889·196)의 48열 중 15·23열에 해당하는 DAN 8·13행 계수를 실제 번들과 대조했다. 동시 자극에서 합성 역치 1과 같은 첫 발화에는 변화가 없고 둘째부터 감소했다. Step 98 역치 8에서는 아홉째부터 감소했다. 두 조건 각각 320틱에서 발화수·지연 버퍼·양쪽 이력·가중치가 모두 Python과 C++에서 정확히 일치했다. 255번 틱 학습 중지와 256번 재개를 포함한다. 이는 실제 학습 행동이나 j1의 인과 효과를 확인하는 검사가 아니다. `PYTHONHASHSEED=0 PYTHONPATH=src:tools .venv/bin/python -m pytest -q tests/test_mobile_plasticity.py` 4개 통과. 물리 적분은 없었다.

### 무당 paired 대조와 0 Hz 난수 추출

기존 선택형 matched Debug 계측의 `ConditionMatched`는 두 2초 창에서 당 자극을 모두 0 Hz로 두더라도 각 슬롯에서 난수를 뽑는다. 가소성은 계속 켜져 있다. AB 순서는 A+ omit-first와 B+ omit-second, BA는 B+ omit-first와 A+ omit-second로 지정한다. 그룹을 고정한 채 first와 second만 바꾸면 냄새 순서도 바뀐다. 일반 앱 훈련과 별도인 계측이며 기기에서는 최종 가중치 해시를 반환한다.

기존 6뉴런 합성 회로에 냄새만으로 DAN이 활성화되는 조건을 추가했다. 호스트 기본·Android Debug 매크로 빌드 각각에서 두 회로, AB·BA, 보상·무당, 첫째·둘째 창 총 32조합의 KC→MBON 가중치 및 400 ms 판독 상태가 Python과 정확히 일치했다. 같은 냄새 순서의 두 무당 결과는 같았다. 냄새가 DAN을 활성화한 경우에만 무당에서도 가중치가 바뀌고, Python에서 0 Hz 슬롯을 의도적으로 삭제한 대조와 달랐다. 기존 회로만으로는 이 차이를 검출할 수 없었다.

`PYTHONHASHSEED=0 PYTHONPATH=src:tools .venv/bin/python -m pytest -q tests/test_native_conditioning.py tests/test_android_matched.py tests/test_mobile_plasticity.py::test_matched_two_window_draw_schedule_without_stepping` 8개 통과. 실제 연결체 훈련·물리 적분·기기 실행은 생략했다.

### Cast 발화 직전 전류와 발화 후 적응

기존 검사는 LIF 갱신 뒤의 전압·시냅스 전류·PDM 게이트·좌우 적응을 대조했다. 새 검사는 테스트 매크로에서만 C++의 실제 LIF 외부 전류를 읽고 Python의 `network.step` 입력과 비교한다. 시드 0에서 PDM 0·1·2개, 연속 입력, 1,800 ms 무입력과 재입력을 구성했다. 1,863표본의 게이트·좌우 전류·발화·적응 13,041값이 정확히 일치했다. 0.5초 시정수로 감쇠한 게이트에 당회 PDM 수를 더하고, 1초 시정수로 감쇠한 좌우 적응을 빼서 전류를 구한 뒤 발화한 쪽만 적응에 1을 더하는 순서를 별도 계산으로도 확인했다. 무입력 끝에서 양쪽 모두 음전류였고 재입력 뒤 양전류로 돌아왔다.

`PYTHONHASHSEED=0 PYTHONPATH=src:tools .venv/bin/python -m pytest -q tests/test_mobile_cast.py` 8개 통과. PDM 전달 수를 직접 공급했으며 전체 뇌와 물리 적분은 실행하지 않았다. 기본 빌드의 계산은 그대로다.

### 실제 앱 파일 읽기 경로의 호스트 검사

재확인 결과 SDK 폴더는 비어 있고 adb·NDK·플랫폼 36·기존 APK는 없다. 기기 연결 여부는 알 수 없다. 두 벤치마크 번들과 indexed 자산 3개의 해시는 일치했다. 이전 JVM 검사는 Python이 계산한 파일 해시 목록에서 시작했다. 앱의 파일 열기·크기·정규 경로·버퍼 해시·목록 검사를 `verifyStep98Files`로 분리해 동일한 Kotlin 코드를 호스트에서도 실행했다. 세 스키마의 원본과 임시 복사본이 모두 통과했다. 스키마마다 추가 파일, 축 브리지 한 바이트 추가, 원본과 내용이 같은 심볼릭 링크를 각각 거부했다(총 9건).

`.venv/bin/python tools/check_android_kotlin_clock.py`에서 3개 스키마 확인, `tests/test_android_archive.py`와 `tests/test_android_research.py::test_research_bundle_is_checked_before_open` 11개 통과. 호스트에서는 Python이 manifest를 파싱한다. Android JSON·기기 파일 시스템·실제 JNI 로딩은 별도 확인 대상이며 이번에 시뮬레이션은 없었다.

### 전진 하행 입력의 인덱스·지연·부호

`tests/test_mobile_axial.py -k forward_assets`에서 연구 시드 0–5와 Android 학습 A·A/B의 8개 brain.olb를 Python에서 다시 내보낸 바이트와 비교했다. C++ 로더로 9개 ORN 파일과 축 회로를 읽어 대조했다. 모두 MDN을 제외한 dVNC_to_A8_A9 세포 29개의 순서, A27h A1–A6 인덱스 13–18, A6 브리지 +150 pA/발화 및 18번에 연결된 모든 시냅스의 부호와 지연이 일치했다. A6에는 Pair1(3)·SEZ-DN1(43)의 4 nA 억제성 연결(설정 지연 0), A1 회복(10)의 1.8 nA 흥분성 연결(600 ms)이 있다. A6→GDL A6(24)는 흥분성 1.8 nA, 50 ms다. 지연 0인 축 시냅스도 발화 판정 후 전달되므로 해당 발화 판정에 소급하지 않는다.

코드 대조에서 Python `BrainLoop.descending`은 직전 pending을 반환한다. C++ `MobileOdorLoop::Advance`도 1 ms 전 pending을 반환하고 `research_loop.hpp`에서 counts[3]을 두 번째 축 입력으로 보낸다. 뇌 내부에서는 이 집단의 출력 448개에 시드별 부호가 반영되며 29개 중 억제성으로 설정된 수는 순서대로 7·11·10·12·8·11개다. 양쪽 모두 축 브리지에서는 부호와 무관하게 전체 발화 수를 양의 전류로 합산한다. 구현 동등성을 확인한 것이며 이 단순화의 생물학적 타당성은 별개다. 테스트 매크로로만 로더를 열어 검사 1개 통과. 신경·물리 스텝 없이 진행했다.

### 연속 관찰 메뉴와 특화 빌드 허용 조건 통일

`MainActivity`와 `ResearchOrganism`이 동일한 `continuousEligible`을 사용한다. 일반 연구 빌드는 paired와 learning_off의 ±Y 선택을 유지한다. 특화 Debug는 검증된 시드 0 A+ paired 양쪽 냄새 manifest와 정확히 일치할 때만 두 연속 관찰 항목을 표시한다. 다른 paired 번들·learning_off·읽기 실패는 해당 항목을 숨긴다. 로더에서는 선택 후에도 파일·프로토콜·해시 검사를 다시 수행한다. 다른 모드 및 네이티브 신경·물리 계산은 변경하지 않았다.

`tools/check_android_kotlin_clock.py`가 호스트 JVM에서 일반·특화 조건과 실제 manifest 및 한 바이트 추가본을 대조했다. `tests/test_android_continuous.py`, `tests/test_android_archive.py`, `tests/test_android_research.py::test_research_bundle_is_checked_before_open` 19개 통과. 메뉴 연동은 소스 검사이며 Android UI 실행과 시뮬레이션은 하지 않았다.

### 연구 화면의 최근 좌우 cast 발화 표시

기존 OBSERVE 패널의 누적 L/R·either 수 아래에 직전 표시 이후의 모의 시간(ms), 해부학적 왼쪽·오른쪽 발화 수와 같은 1 ms에 양쪽이 함께 발화한 횟수를 표시한다. 화면 갱신은 벽시간 약 0.25초 간격이지만 실제로 진행된 모의 시간으로 구간을 표시한다. 동시 횟수는 좌우 증가량 합에서 either 증가량을 뺀 값이다. 정지·완료 뒤 시간이 흐르지 않으면 직전 발화를 다시 표시하지 않는다. 새 화면에서 기준을 초기화하며 신경·물리 상태, 기존 근육 색상과 축소 모델은 바꾸지 않았다.

`tools/check_android_kotlin_clock.py`로 호스트 JVM에서 왼쪽 단독, 오른쪽 단독, 동시, 무발화, 일시정지, 재시작 및 69열 입력 거부를 확인했다. `tests/test_android_continuous.py`와 `tests/test_android_research_record.py` 9개 통과. 합성 기록을 사용했으며 실제 기기 레이아웃과 신경·물리 시뮬레이션은 실행하지 않았다.

### 같은 Activity 안에서 연구 개체 일시정지와 복귀

`OraclarvaSurfaceView.onPause`는 연구 모드에서 진행을 멈추고 기존 개체와 로더를 유지한다. GL 컨텍스트가 다시 생성되면 기존 개체의 버퍼를 다시 준비한다. 복귀 첫 프레임에는 소유 스레드·표시 시계·최근 cast 구간을 재설정한다. 모의 시간은 백그라운드 시간을 따라잡지 않으며 사용자가 누른 일시정지도 유지한다. 이미 시작한 별도 훈련 작업은 백그라운드에서 완료될 수 있으나 복귀 전에는 해당 결과로 신체를 진행하지 않는다. 축소 모델은 기존 GL 큐 해제를 유지한다.

`ResearchLifecycle`이 준비·진행·종료를 직렬화한다. MainActivity와 IndexedLiveActivity는 onDestroy에서 정지된 GL 큐를 기다리지 않고 소유권을 넘겨받아 핸들을 한 번 닫는다. `ResearchDelivery`는 취소 시 이미 준비된 개체를 회수하고, 취소 뒤 완료된 개체는 작업 스레드가 닫는다. 일시정지 중에는 기존 개체 메모리가 유지된다. 모드 교체, Activity 재생성, 프로세스 종료까지의 복원은 지원하지 않는다.

`tools/check_android_kotlin_clock.py`의 Kotlin 호스트 검사에서 가짜 핸들로 3회 복귀·긴 시간 공백·다른 스레드로의 이전·진행과 종료 직렬화·중복 종료·로딩 전/중/후 취소를 확인했다. `tests/test_android_continuous.py`, `tests/test_android_archive.py`, `tests/test_android_research.py::test_research_bundle_is_checked_before_open` 20개 통과. 실제 Android Activity·GL 연결은 소스로 확인했으며 기기 수명주기나 JNI 시뮬레이션을 실행하지 않았다.

### 기억 유지 단계와 기존 파일 재현 범위

`tools/matched_retention.py`는 10초 × 3회 보상 후 KC→MBON 가중치를 원본 망에 복원하고, 가소성을 켠 채 외부 자극 없는 20초(시드 100s+30)를 추가한다. 그 결과에서 AB·BA·rest로 갈라져 각 10초 × 3회(31–33), 원래 보상 재훈련 10초 × 3회(34–36)를 수행한다. s는 개체 시드이며 매 호출에서 빠른 신경 상태와 KC·DAN 이력은 초기화하고 가중치만 유지한다. rest에서도 두 냄새와 당 슬롯의 난수 추출을 0 Hz로 유지한다. 따라서 20초 유지와 30초 rest의 입력·난수 조건이 다르다.

네이티브 `MobileBrain::TrainPhases`도 초기 3회는 같은 초기화 순서이지만 곧바로 가중치를 고정하고 가소성 객체를 없앤다. `MobileContinuous`는 17,999 ms 처리 후 학습을 끄며 Python `continuous_experience.py`의 18,000 ms 입력 직전과 같은 경계다. 이어지는 20초는 같은 몸으로 하는 고정 가중치 판독이다. 두 경로 모두 위의 가소성 유지·분기·재훈련을 실행하지 않는다. 호스트에서 추가하려면 초기 학습 직후 고정하기 전에 20초 단계를 넣고, 행렬 사본에서 분기별로 복원해야 한다. 이미 고정된 그래프에서 0이 된 연결은 원본 투영과 대조해 복원해야 한다.

저장 자료만 검사했다. `matched_a98/native_matched.json`의 24개 보상 조건 모두 `matched_training98` 그래프 SHA-256이 일치했다. A 냄새 `matched_a98` 48개와 B 냄새 `matched_movement98` 48개 양방향 기록의 그래프 연결과 20,000 × 46 크기를 확인했다(B는 시드 JSON에서 연결). Android indexed A.olb는 시드 0 AB A+, B.olb는 BA B+로 둘 다 첫 냄새 보상이다. 같은 순서 내 보상 비교 및 후속 유지 단계는 앱 선택 범위 밖이다. 점검 당시 `matched_retention98` 단계 파일은 없었다. `neural_stages98`에는 24개 파일의 유한한 222 × 48 행렬 120개가 있지만 `probe_memory_stages.py`의 fictive_punishment·6초 조건이다. 이 자료는 별도 호스트 고정 판독으로 내보낼 수 있으나 matched 보상 유지의 기준으로 대체할 수 없다. 신경·신체 시뮬레이션 없이 확인했다.

### Matched 유지·재훈련·무당 분기의 네이티브 일정표

`native/matched_retention_plan.hpp`에 기존 훈련 경로와 분리된 `MatchedRetentionPlan(input, order)`를 추가했다. 갱신된 `tools/matched_retention.py`처럼 trained부터 시작해 매 단계의 복원 원본·저장 이름·첫 시드·반복 수·자극 순서를 반환한다. 30번은 20초간 외부 난수 슬롯이 없다. 31–33번 AB·BA·rest는 각각 retained에서 출발하며 rest에도 0 Hz 슬롯을 남긴다. 각 결과의 재훈련과 무당 분기는 같은 사본에서 출발하고 원래 냄새 순서 및 34–36번 시드를 공유한다. 무당 분기에도 두 냄새는 150 Hz로 유지한다. 실제 시드는 개체 시드 × 100에 회차 번호를 더한다.

`tests/test_native_matched_retention.py`는 Python `resume`에서 회로 계산과 초기 그래프 복원을 기록기로 대체했다. 서로 다른 단계 사본에 고유 번호를 부여해 분기 복원과 저장 순서까지 대조했다. 6개 시드 × 2개 순서 × 2개 보상군의 각 10단계·28회, 총 672회의 원본·시드·0.1 ms 구간·자극 ID 순서와 빈도가 일치했다. `PYTHONPATH=src:tools PYTHONHASHSEED=0 .venv/bin/python -m pytest -q tests/test_native_matched_retention.py tests/test_matched_retention.py tests/test_mobile_plasticity.py::test_matched_two_window_draw_schedule_without_stepping` 5개 통과. 일정표만 검증했으며 실제 가중치 재현, Android 실행 연결, 신경·물리 적분은 수행하지 않았다.

### 호스트 전용 matched 단계별 가중치 갱신과 대조 명령

`native/matched_retention_probe.cpp`와 `tools/check_native_retention.py`를 추가했다. Python은 저장된 보상 그래프를 원본 투영에 복원하고 재출력 바이트·조건별 그래프 해시·DAN 조절 계수를 확인한다. C++은 원본과 훈련 그래프에서 가중치를 각각 읽고, 원본 투영을 유지한 상태로 각 단계의 부모 행렬을 복사한다. 반복별로 빠른 상태와 이력을 초기화하고 순차 난수로 0 Hz 슬롯을 포함해 갱신한다. 각 행렬은 부모보다 증가하지 않는 유한한 비음수여야 한다. 전용 `ORACLARVA_RETENTION_HOST` 빌드에서만 접근하며 일반 앱·JNI·기존 훈련은 그대로다.

`PYTHONHASHSEED=0 PYTHONPATH=src:tools .venv/bin/python tools/check_native_retention.py --seed 0 --order AB --group A+`는 기본적으로 복원만 수행한다. 실제 그래프 533d32c35aaa…에서 초기·훈련 행렬 각 222 × 48이 Python과 바이트 단위로 일치했다. 훈련 행렬 SHA-256은 `0840afcee0008b1ee32a9f874a2e1fa0e7f435b4e00aab9130216a814fc22305`다. `tests/test_native_matched_retention.py` 2개 통과. 합성 비교기에서 12단계 명칭·누락·그래프 불일치·단일 비트 변경을 검사했다.

후속 실행은 같은 명령에 `--evolve`를 붙인다. 해당 `matched_retention98/{seed}-{order}-{group}.npz`가 있어야 하며 단일 조건의 28회 신경 노출 후 12개 행렬별 SHA-256과 불일치 위치를 보고한다. 이번에는 컴파일과 무스텝 복원만 확인했다. 유지·재훈련·무당 행렬의 실제 수치 일치는 아직 검증하지 않았다.

tools/native_retention_panel.py로 하나의 호스트 C++ 빌드에서 6시드 × 최초 순서 2 × 보상군 2 전체를 실행했다. 24조건 각각 28회 신경 노출 후 12단계 KC→MBON 행렬 288개 모두 Python과 바이트 단위 일치. matched_retention98/native.json에 단계별 비교 기록. 학습 행렬 재현이며 안드로이드 단말 시간·메모리 또는 신체 전체의 동등성은 별도다.

### Android matched Debug의 훈련 행렬 인계

기존 JNI는 최초 훈련 행렬만 반환하고 훈련된 그래프의 연결에는 이미 값이 반영된다. 따라서 그 그래프를 다시 초기 회로로 쓰면 완전히 억제된 연결을 잃을 수 있다. 호스트 갱신부를 `native/matched_retention.hpp`로 분리했다. 순차 난수 연구 Debug 전용 `TrainAndRun`은 원본을 복사해 최초 보상 훈련을 하고 반환된 행렬만 원본에 넘긴다. 별도 훈련 그래프 배포가 필요 없다. 기존 JNI 명령과 일반 빌드는 그대로다.

`PYTHONHASHSEED=0 PYTHONPATH=src:tools .venv/bin/python -m pytest -q tests/test_native_matched_retention.py tests/test_android_matched.py` 4개 통과. Android Debug 매크로를 적용한 호스트에서 시드 0의 AB·BA × A+·B+ 저장 행렬을 원본에 복원해 Python 훈련 행렬과 네 건 모두 바이트 일치했다. 길이 오류·음수·증가·NaN·시드 불일치를 거부했다. 기존 호스트 AB A+ 무스텝 검사도 초기·훈련 모두 일치했다. 이번 변경 후 실제 훈련과 단계 진행은 실행하지 않았다. 단말에서 실행하려면 별도 JNI 호출과 단계별 결과 수집이 남아 있다.

### Android matched Debug 유지·재훈련 단계 수집

순차 난수 연구 Debug 빌드에서 `adb shell am instrument -w -r -e matched retention-AB -e group A+ -e seed 0 org.oraclarva.mobile/.ResearchBenchmark`로 요청한다. 순서는 `retention-AB` 또는 `retention-BA`, 보상군은 A+ 또는 B+, 시드는 0–5다. 기존 SHA-256 검사를 통과한 원본과 훈련 설정을 임시 폴더에 복사해 독립 훈련하고 종료 시 정리한다. 기존 단일 훈련과 관찰 개체는 그대로다.

JNI `retain`은 각 단계명 16바이트와 222 × 48 little-endian binary64 행렬을 12건 전달한다. Java는 단계 누락·중복, 길이 오류, 비유한 값, 음수와 부모보다 증가한 가중치를 거부한다. 외부 계측 JSON에는 시드·순서·보상군과 `stage_sha256`에 단계별 행렬 해시만 남긴다. `tests/test_android_matched.py` 2건 통과. 생성된 JNI 헤더와 C++ 선언을 함께 컴파일 검사하고 합성 행렬 12건의 C++ 직렬화와 Java 판독을 Python SHA-256과 대조했다. 신경·물리 계산과 단말 실행은 하지 않았다.

`tools/check_android_kotlin_clock.py`도 Android 선언 스텁과 Kotlin 2.3.20으로 빌드한 계측 바이트코드에서 기존 measure 및 새 retention 호출을 모두 확인했다. SDK·NDK·adb 및 실제 APK 검증은 별도다.

### 저장된 Android 유지 계측의 오프라인 대조

위 계측 명령의 표준 출력을 원문 그대로 저장한 뒤 `.venv/bin/python tools/check_android_retention.py capture.txt --seed 0 --order AB --group A+`로 확인한다. 단말 연결 없이 요청 조건과 일치하는 성공 결과 1건만 허용한다. 중복 JSON 키, 잘못된 단계 집합·해시, 오류나 복수 실행이 섞인 출력은 거부한다. 학습 순서와 보상군에서 보상 위치를 계산하고 원본 학습 그래프 SHA-256을 메타데이터 및 Python 보존 파일의 graph와 대조한다. 공통 `retention_reference.py`로 12개 행렬의 형식과 유한성을 검사한 후 각 행렬의 바이트 해시를 비교한다. 종료 코드는 일치 0, 단계 불일치 1, 잘못된 입력 2다. 보고서의 `mismatches`는 불일치 단계명을 나열한다.

`tests/test_android_retention.py`와 `tests/test_native_matched_retention.py` 총 6건 통과. 추가로 저장된 Python 행렬로 합성한 24개 계측 출력에서 모든 조건의 파일 선택과 판독을 확인했다. 실제 기기 출력은 아직 없으며 이번 검사는 신경·물리 시뮬레이션을 실행하지 않았다.

### Android 유지 실험의 6시드 배포 사전 점검

기존 로컬 점검은 시드 0만 확인했다. 이제 `.venv/bin/python tools/check_android_device_inputs.py`의 `optional_retention`은 배포용 원본과 훈련 설정 6쌍을 Android Debug의 고정 해시와 대조하고 24조건의 학습 그래프·메타데이터·Python 12단계 자료를 검사한다. 잘못된 조건은 `errors`에 따로 기록한다. 이번 결과는 6쌍과 24조건 모두 유효했다. `.venv/bin/python tools/android_research_archive.py inputs.tar --training data/local/conditioning98/android-dual/seed0 --matched-seeds data/local/research98`로 임시 경로에서 실제 생성한 38파일, 8,775,680바이트의 SHA-256은 `23b0ae8c60ded3d41f9300744ed755dce1959ce86056e6a655869051efb33797`로 사전 점검과 같았다. 입력 변조와 단일 조건 누락을 포함해 device_inputs 및 android_retention 검사 6건 통과.

`complete`는 호스트 입력의 준비 상태만 뜻한다. 앱에는 Debug에서 `-PoraclarvaMatchedDebug=true`와 `-PoraclarvaMujocoRoot` 지정이 필요하며 Release는 꺼져 있다. 로컬 SDK 경로에 Android 36 플랫폼, NDK, SDK CMake, 빌드 도구와 adb가 없고 PATH에도 adb가 없어 기기 연결 여부와 APK 실행은 확인할 수 없었다. 설치·전송·시뮬레이션은 하지 않았다.

### 실기 계측의 실패 출력 혼입 방지

호스트에서 성공한 연구 JSON 한 건에 실패 종료 코드나 오류 결과를 붙였을 때 기존 일반 벤치마크와 indexed 회상 검사가 이를 통과시키는 문제를 합성 출력으로 재현했다. `tools/android_instrumentation.py`를 일반·indexed·유지 계측의 공통 판독기로 사용한다. 연구 결과 한 건 뒤에 성공 종료 코드 한 건이 있어야 하며 실패·중단이 섞인 출력, 중복 JSON 키, 비유한 수를 거부한다. 측정 구간과 indexed 방향도 정수형을 확인한다.

`.venv/bin/python -m pytest -q tests/test_android_research_benchmark.py tests/test_indexed_jni_host.py tests/test_android_retention.py tests/test_android_device_inputs.py` 18건 통과. 추가한 두 회귀 검사는 수정 전 모두 실패했다. 모의 adb 출력과 로컬 파일만 사용했고 단말 실행·업로드·시뮬레이션은 없었다.

### 실시간 indexed 관찰에 학습 비활성 대조 추가

기존 Debug 화면은 저장 영상에서만 A+·B+·학습 비활성을 모두 고를 수 있었고 실시간 물리 관찰에는 A+와 B+만 있었다. 기존 indexed Debug 메뉴에 `Live indexed · learning off`를 추가했다. 시드 0의 A·B 냄새와 ±Y 네 조건에서 검증된 원본 brain.olb를 유지하고 학습 그래프 덮어쓰기를 거부한다. A+와 B+는 기존 고정 해시의 훈련 그래프를 사용한다. 세 조건 모두 동일한 `liveOpen → liveAdvance` 경로로 새 몸과 20초 한도를 사용한다. 선택 화면·제목·상태에 학습 조건을 표시한다. 현재 선택은 기존 indexed Debug 자산과 원본 dual 번들을 요구한다. 유지 실험의 12단계 임의 선택이나 관찰 중 추가 훈련은 지원하지 않는다.

`tests/test_android_continuous.py`와 `tests/test_indexed_jni_host.py` 13건 통과. `tools/check_android_kotlin_clock.py`의 선언 스텁 컴파일과 레이블 검사, 호스트 Java 입력 검사에서 두 냄새 모두 원본 바이트 보존과 잘못된 그래프 거부를 확인했다. 훈련 그래프 두 개도 각 냄새에 대해 네 조합 모두 준비 검사를 통과했다. 기기 표시·물리·신경 실행 및 업로드는 하지 않았다.

### 실시간 indexed 세 조건의 입력·초기화와 난수 대조

`tests/test_android_indexed_initial.py`에서 Android Java의 실제 `prepareLive`로 시드 0의 off·A+·B+ × 냄새 A·B를 각각 준비했다. 같은 냄새에서 brain.olb 이외의 파일은 모두 바이트 일치했다. 그래프는 3,066뉴런·110,492연결의 헤더, 시드, 연결 인덱스, 배경 확률이 동일했다. 원본 대비 A+는 96개, B+는 203개의 가중치만 바뀌었으며 모두 KC→MBON의 비음수 감소였다. 호스트에서 Android 매크로로 빌드한 MobileOdorLoop를 생성해 전압·전도도·발화 수·불응기·18칸 지연 버퍼·배경 후보 시점·양측 감각 초기 상태·MDN 대기량이 일치함을 확인했다.

CMake의 indexed 전용 라이브러리는 세 조건에 동일한 COUNTER·THIN을 쓴다. `native/mobile_brain.cpp`에서 양성 입력은 시드·틱·뉴런으로 난수를 조회하고 억제는 별도 상위 비트를 사용한다. 배경 MT19937 후보는 억제 여부와 무관하게 다시 예약한다. `indexed_bridge.cpp`는 조건 구분 없이 같은 새 개체 생성과 농도 0.5, y 기울기 ±5000을 사용한다. 이는 같은 위치에서 입력 조건과 난수 할당이 같다는 뜻이다. 궤적이 달라지면 감각 이력은 달라질 수 있다.

`.venv/bin/python -m pytest -q tests/test_android_indexed_initial.py tests/test_android_continuous.py tests/test_indexed_jni_host.py` 15건 통과. 이번에는 신경 스텝·물리 초기화 및 적분·실기 실행·업로드를 하지 않았다.

### 실시간 indexed 화면의 71열 호스트 대조

실제 GL 로더는 좌우 cast가 포함된 71열을 요청하지만 기존 `IndexedLiveHost.java`는 69열과 학습군만 읽었다. 호스트도 71열을 요청하고 `tools/check_indexed_live.py`에서 매 1 ms 좌우 누적값의 차이가 각각 0 또는 1인지, 둘의 논리합이 저장된 Python cast 발생과 일치하는지 검사한다. 동시 양측 발화도 허용한다. 기존 해시는 공통 69열로 유지한다. 학습 비활성은 `--case off/B/1` 등으로 별도 선택할 수 있다. 최초 두 보상 라벨의 비활성 궤적 전체가 같음을 확인한 뒤 A+ 라벨을 대표값으로 읽는다. 기본 8조건 실행은 그대로다.

`tests/test_indexed_live.py`와 `tests/test_android_indexed_initial.py` 5건 통과. Java 호스트를 컴파일하고 저장된 12조건 × 20,000행에서 13개 노드 좌표와 누적 이벤트를 재구성해 69열과 71열의 공통 해시를 확인했다. 저장 자료에는 좌우 구분이 없어 이 검사에서는 합집합을 전부 왼쪽에 배정했다. 실제 좌우 귀속은 검증되지 않았고, 별도 합성 테스트에서 양측 동시 발화와 잘못된 시점·증가량을 확인했다. JNI 시뮬레이션, 단말 실행, 업로드는 하지 않았다.

### JNI 좌우 캐스트의 방향 검증
tools/check_indexed_live.py에 합집합이 같아도 좌우가 바뀌면 실패하는 검사를 추가했다. 시드 0 첫 순서 A+·B+의 냄새 B ±Y 네 조건은 hjk_replay98 원본 농도가 20초 기준 자세에서 복원한 농도와 매 틱 동일하다. 두 학습군 모두 −Y 1172 ms 왼쪽, +Y 1172 ms 왼쪽과 4460 ms 오른쪽이 기록됐다. 0부터 센 틱이다. 기존 합집합 대조만으로는 방향을 알 수 없다.

tools/indexed_cast_reference.py는 Java가 준비한 채널, 학습·비활성 그래프와 궤적을 확인하고 native/indexed_cast_reference.cpp를 빌드한다. 이 사전 검사 12조건과 관련 테스트 6건 통과. --live에서는 12조건의 복원 농도로 신경·캐스트만 재생한 뒤 JNI 폐루프의 71열 중 좌우 누적값 차분을 매 틱 비교한다. 두 경로가 같은 C++ 검출기를 공유하므로 JNI 전달과 표시용 계수의 검증이다. 생물학적 좌우 판단이나 Android 실단말 프레임 검증은 별도다.

12조건 전부 신경 재생 후 abi-check.eYKcwm/specialized 호스트 JNI 실시간 경로로 실행 완료(종료 코드 0). 240,000틱에서 13노드 좌표, 7종 누적 사건, 양측 캐스트 증가량 일치. 저장 위치 data/local/conditioning98/abi-check.eYKcwm/indexed_bilateral.json. 이 결과는 시드 0의 비학습 및 첫 슬롯 A+·B+ 회상이다. 단말 성능이나 재강화 후 망의 일치까지 보장하지 않는다.

### Android Debug의 indexed 좌우 12조건 대조

`IndexedProbe.measureLive`와 `ResearchBenchmark`의 `-e indexed 1 -e bilateral 1`을 연결했다. 기존 indexed Debug 자산과 시드 0 dual 입력을 검증하고 관찰 화면과 같은 `openVerified`·`liveAdvance`·`liveClose`를 사용한다. 0 ms 초기 상태를 확인한 뒤 매 1 ms 71열을 읽어 20,000행의 공통 69열(little-endian binary64)과 좌우 누적 차분(각 틱 left·right 순서 uint8)의 SHA-256을 각각 계산한다. 차분은 0·1만 허용하고 전체 cast 증가량과 논리합이 같아야 한다. GL 화면 출력이나 성능을 측정하는 모드는 아니다.

`.venv/bin/python tools/check_android_bilateral.py`는 기기를 호출하지 않고 저장된 호스트 기준 12건을 읽는다. 기준 파일은 `data/local/conditioning98/abi-check.eYKcwm/indexed_bilateral.json`이며 SHA-256 `37631f9a315f01aab71433f00574643a95270233308b76f057192a774a45719c`로 고정했다. 같은 파일을 다른 위치에서 읽을 때는 `--reference`를 쓴다. 저장한 기기 출력을 확인하려면 `--capture capture.txt --case A+/B/-1`을 붙인다. 실제 기기용 명령은 `--device SERIAL --case A+/B/-1`이며 `--device SERIAL`만 지정하면 12조건을 직렬 검사한다. 기존 46열 계측과 별개다.

호스트에서 `tests/test_android_bilateral.py`, `tests/test_indexed_live.py`, `tests/test_android_indexed_initial.py` 8건 통과. 저장된 12건의 좌우 사건과 양측 동시 발화·무발화 합성 자료를 Java 누적기에 입력해 Python과 두 해시를 대조했다. 공통 69열은 이 검사에서 합성했다. Kotlin 선언 스텁 컴파일과 바이트코드에서 새 호출도 확인했다. 단말·업로드·시뮬레이션은 수행하지 않았다.

### 정지 화면의 중복 JNI 호출 제거

`tools/check_android_device_inputs.py`로 다시 확인한 로컬 SDK 위치에 Android 36 플랫폼·SDK CMake·NDK·빌드 도구·adb가 없고 PATH에도 adb가 없다. 연결 단말 유무는 확인하지 못했다.

연구 화면은 일시 정지·관찰 종료·1 ms 미만 대기 중에도 매 GL 콜백마다 0스텝 JNI를 호출해 똑같은 210개 정점과 상태를 다시 읽고 검증했다. 이제 `ResearchDisplayClock.refresh`가 최초 읽기와 검증을 성공한 뒤에만 0스텝 호출을 건너뛴다. 화면 그리기와 상태 표시는 계속하며 양수 스텝은 매번 JNI 호출과 검증을 수행한다. 화면 재생성과 복귀 시 첫 프레임을 다시 읽는다.

호스트 Kotlin 검사에서 합성 콜백 364회 중 최초 0스텝 및 양수 3회만 읽었다. 재개 후 최초 읽기 실패 시 다음 호출에서 다시 읽는 것도 확인했다. `tools/check_android_kotlin_clock.py` 선언 스텁 컴파일 및 `tests/test_android_continuous.py` 11건 통과. GL 렌더러 연결은 소스 검사다. 실단말 속도나 전력 절감은 미측정이며 신경·물리 시뮬레이션과 업로드는 하지 않았다.

### 연구 화면에서 변하지 않는 삼각형 인덱스 복사 제거

연구 JNI는 매 프레임 상태와 정점만 갱신한다. Kotlin에서 한 번 생성한 416개 삼각형의 연결은 고정인데도 매 GL 그리기마다 1,248개 Int를 직접 버퍼에 다시 복사하고 있었다. 이제 `MeshIndices`가 연구 화면의 버퍼 생성 시 한 번만 채운다. 화면 재생성 시에는 새 버퍼를 초기화한다. 축소 모델은 nativeReadFrame이 인덱스 배열을 갱신하므로 매번 복사한다.

`tools/check_android_kotlin_clock.py`의 호스트 Kotlin 검사에서 실제 연구 토폴로지로 초기화한 뒤 원본 첫 값을 바꾸고 120회 다시 읽었다. 동일한 직접 버퍼·기본 바이트 순서·시작 위치 및 모든 원래 인덱스를 확인했고, 축소 경로에는 변경한 값이 반영됐다. `tests/test_android_continuous.py` 12건 통과. 초기화 이후 연구 화면에서 그리기당 4,992바이트의 CPU 복사를 제거해 60 fps라면 초당 299,520바이트다. GPU 전송량이나 단말 지연 개선은 측정하지 않았다. 신경·물리 시뮬레이션 및 업로드는 없었다.

### 실시간 JNI 화면의 좌우 냄새 농도 수치 대조

기존 `tools/check_indexed_live.py`는 state[17:19]가 0–1 범위에 드는지만 검사했다. 이제 실시간 대조 명령은 매 행의 0·1번 노드 수평축과 머리 중심, Step 98 반폭 84.5 µm, 기울기 ±5000 m⁻¹로 좌우 농도를 독립 복원한다. 화면은 해당 스텝 직후의 자세를 표시하므로 다음 스텝 감각 입력에 대응한다. 회전행렬 대신 두 위치의 차분을 사용한 농도 검사에만 절대오차 1e−12를 허용한다. 기존 좌표·발화·해시 일치 기준은 유지한다.

원래 JNI 표시 수식을 `ResearchRecord::RecordOdor`로 분리했다. 저장된 12조건 × 20,000개 자세의 머리 표면을 atan2·cos로 복원해 이 C++ 수식에 입력하고 Python의 정규화한 수평축 계산과 480,000개 표시값을 비교했다. 별도 Python `audit_movement_exposure.concentrations`의 다음 시점 감각 농도와 겹치는 구간에서 Python 표시 복원의 최대 절대차는 2.22e−16이었다. 좌우 반전·한 틱 지연 거부, 양단 포화, 연속 훈련 17,999→18,000 ms 경계도 확인했다. indexed_live·android_research_record·android_continuous 검사 18건 및 두 JNI 브리지 구문 검사 통과. 저장된 자세를 쓴 호스트 검사이며 실제 MuJoCo 회전행렬을 포함한 새 JNI 실행이나 시뮬레이션은 하지 않았다.

### 실제 MuJoCo 회전행렬을 사용한 표시 농도 검산

`check_android_cmake_host.check(..., True, True, indexed=True)`로 새 Debug 호스트 빌드를 만들고 시드 0 A+ 학습망의 냄새 B 양방향을 각 20초, 1워커 직렬로 실행했다. 회전행렬 xmat으로 계산한 JNI 표시 농도와 두 노드 좌표에서 독립 복원한 Python 농도 80,000개를 대조했다. 좌·우 최대 절대오차는 +Y에서 3.33e−16·2.22e−16, −Y에서 2.22e−16·3.33e−16이었다. 별도로 `hjk_replay98`의 다음 스텝 감각 농도와 겹치는 79,996개 값도 최대 3.33e−16 이내였다. 기존 69열 해시와 13개 노드 좌표, 7종 누적 사건, 좌우 cast 증가량은 두 조건 모두 일치했다.

`tools/check_indexed_live.py`에 단일 검증 성공 시 71열과 오차를 보관하는 `--capture`를 추가했다. 기존 파일 덮어쓰기는 거부한다. 결과는 `data/local/conditioning98/odor-check.pgShD5/{positive,negative}.npz`다. 재실행 예시는 `d=data/local/conditioning98/odor-check.pgShD5` 설정 후 `.venv/bin/python tools/check_indexed_live.py "$d/specialized" --workers 1 --case A+/B/1 --baseline "$d/baseline.json" --capture "$d/recheck.npz"`다. `tests/test_indexed_live.py` 6건 통과. 이번 실제 행렬 검증은 두 조건의 호스트 JVM으로 한정하며 Android 기기는 별도다.

### 기기용 indexed 계측에서 좌우 농도 오차 자동 검사

기존 기기 검사는 공통 69열의 해시만으로는 농도 오차를 따로 보고하지 못했다. 이제 Debug `IndexedProbe.measureLive`가 1 ms마다 화면의 두 머리 노드 좌표(µm)에서 좌우 농도를 다시 계산해 state[17:19]와 비교한다. 0–1 범위, 머리 수평축 길이와 절대오차 1e−12를 검사하고 결과 JSON에 `odor_left_max_abs` 및 `odor_right_max_abs`를 기록한다. `tools/check_android_bilateral.py`는 기존 69열 및 좌우 사건 해시의 완전 일치를 계속 요구한다. 두 오차가 빠진 이전 계측 출력은 새 검사를 통과하지 못하므로 갱신한 Debug 빌드가 필요하다.

직전 A+/B/±Y 호스트 JNI 71열 저장 자료를 Java 계측 코드에 그대로 입력했다. 좌·우 최대 오차는 +Y 4.44e−16·2.22e−16, −Y 3.33e−16·3.33e−16이었다. µm로 변환된 표시 좌표에서 계산하므로 미터 단위 원본을 이용한 Python 결과와 끝자리가 다르다. 두 해시는 각 방향 모두 기존 기준과 일치했고 첫 행의 좌우를 바꾸면 거부했다. `tests/test_android_bilateral.py` 및 `tests/test_indexed_live.py` 9건과 Kotlin 선언 스텁 컴파일 검사 통과. 저장 자료만 사용했고 새 시뮬레이션이나 기기 실행은 없었다.

### indexed 실시간 JNI의 진행·재조회·검사 비용 분리

로컬 Android SDK 위치에 Android 36 플랫폼·adb·SDK CMake·NDK·빌드 도구가 없고 PATH에도 adb가 없었다. 기기 연결 여부는 확인할 수 없었다. 호스트 1워커에서 `d=data/local/conditioning98/odor-check.pgShD5` 설정 후 `.venv/bin/python tools/profile_indexed_latency.py "$d/specialized" "$d/latency.json"`으로 시드 0 A+/B/+Y 20초를 실행했다. 기존 파일은 덮어쓰지 않는다. 매 1 ms 실제 JNI 진행 호출 직후 0스텝 재조회로 71열 및 1,470개 메시 실수값의 동일성을 검사했다. 20,000건 모두 일치하고 기존 69열·좌우 사건 해시와 표시 농도 기준도 통과했다.

최초 2초를 제외한 18,000건의 측정값이다. 1 ms 진행 JNI는 합계 25.240초, P50/P95 1,391.83/1,558.50 µs로 JNI 단독 처리율은 0.713배속이었다. 0스텝 재조회는 합계 99.58 ms, P50/P95 5.54/5.67 µs로 진행 호출 시간의 0.395%였다. Java 해시·표시 농도 검사는 합계 47.06 ms, P50/P95 2.63/2.96 µs였다. 추가 재조회는 진단 전용이다. 호스트에서 화면 상태 복사만 줄여 달성할 수 있는 속도 개선은 작고, 실제 스텝 계산이 지배적이었다. GL 그리기·기기 전력·단말 속도는 측정하지 않았다. `tests/test_indexed_latency.py`와 `tests/test_android_bilateral.py` 4건 통과.

### 실시간 indexed Debug에서 특화 물리 선택과 호스트 1배속 검증

기본 indexed 실시간 경로는 기존에 호스트에서 검증한 특화 물리를 Android 빌드에서 선택할 수 없었다. `-PoraclarvaMujocoRoot=… -PoraclarvaIndexedDebug=true -PoraclarvaIndexedDenseDebug=true`를 함께 지정하면 별도 indexed Debug 라이브러리의 liveOpen에서만 두 지점 힘줄·암시적 적분·고정 구동·밀집 미분 계산을 켠다. 매 양수 스텝 호출 뒤 활성 상태를 검사한다. 46열 readout 및 일반 연구 경로와 Release에는 적용되지 않는다. 기존 호스트 전용 옵션은 유지하고 동시 사용을 차단했다. 모델 형상·MuJoCo 버전·시간 간격·구동 조건 검사는 그대로다.

호스트 Debug CMake에서 `ORACLARVA_INDEXED_DEBUG=ON`, `ORACLARVA_INDEXED_DENSE_DEBUG=ON`으로 빌드하고 18개 컴파일 단위의 매크로 격리를 확인했다. `tools/profile_indexed_latency.py`로 직전과 같은 시드 0 A+/B/+Y 20초를 1워커에서 측정했다. 초반 2초 제외 진행 JNI 합계는 25.240→16.642초(34.1% 감소), 0.713→1.082배속, P50/P95는 1391.83/1558.50→908.13/1053.83 µs였다. 69열 프레임 해시·좌우 사건 해시·양측 농도 최대 오차 모두 기존 값과 같고 매 틱 0스텝 재조회도 원래 프레임과 같았다. 기록은 `data/local/conditioning98/idx-kernel.OIsage/live.json`이다. 한 조건의 별도 시점 측정이며 P95는 1 ms를 넘는다. Android 단말·GL·지속 발열 환경의 실시간 동작은 미확인이다.

`tests/test_indexed_latency.py`와 `tests/test_indexed_live.py` 8건 통과. Android 매크로 조건의 두 C++ 파일 구문 검사와 indexed 누락·Release 거부 검사를 포함한다. 실제 SDK 빌드나 기기 전송은 하지 않았다.

### Indexed Dense Debug 호스트 JNI 추가 세 조건

`tools/profile_indexed_latency.py`에 `--case`를 추가해 기존 12조건 기준에서 선택하도록 했다. 기본값은 A+/B/1이다. 같은 `data/local/conditioning98/idx-kernel.OIsage` 빌드에서 시드 0의 반대 경사·B+ 학습·학습 비활성을 각각 20초씩 1워커로 직렬 실행했다. 예시는 `d=data/local/conditioning98/idx-kernel.OIsage` 설정 후 `.venv/bin/python tools/profile_indexed_latency.py "$d" "$d/live_A+_B_-1.json" --case A+/B/-1`이다. 새 측정에는 비어 있는 출력 경로를 지정한다.

| 학습군 / 냄새 / 경사 | 진행 JNI 합계(초) | 배속 | P50 / P95 (µs) | 1 ms 초과 건수 / 18,000 |
| --- | ---: | ---: | ---: | ---: |
| A+ / B / +Y (기존) | 16.642 | 1.082 | 908.13 / 1053.83 | 2339 |
| A+ / B / −Y | 17.037 | 1.057 | 929.58 / 1119.46 | 6309 |
| B+ / A / +Y | 16.213 | 1.110 | 890.29 / 1008.46 | 1167 |
| off / A / −Y | 16.086 | 1.119 | 883.96 / 1015.72 | 1242 |

시간은 첫 2초 제외, 해시 대조는 20초 전체다. 추가 60,000행 모두 0스텝 재조회 상태·메시가 같았고 각 조건의 공통 69열 및 좌우 cast 해시가 기존 비특화 호스트 기준과 일치했다. 좌우 표시 농도 최대 절대오차는 4.44e−16이었다. 추가 파일은 `live_A+_B_-1.json`, `live_B+_A_1.json`, `live_off_A_-1.json`이다. `tests/test_indexed_latency.py` 5건 통과. 네 조건 모두 평균 진행은 1배속을 넘었지만 P95는 1 ms보다 길었다. 조건별 단회 측정이므로 조건 간 속도 차이의 원인을 구분할 수 없고 기기·GL 성능은 미측정이다.

### Dense Debug의 실제 Kotlin 60 Hz 예산과 진행 속도

`tools/check_android_kotlin_clock.py --indexed-pacing BUILD REFERENCE OUT`은 명시적으로 요청할 때만 시드 0 A+/B/+Y 한 건을 실행한다. `tools/android_host_bridge/org/oraclarva/mobile/IndexedPacingProbe.kt`가 호스트 단조 시계로 60 Hz 호출 시점을 정하고 실제 앱의 ResearchDisplayClock과 indexed JNI, 메시·상태 검사를 사용한다. 지난 호출 시각을 만회하기 위한 연속 호출은 하지 않는다. 출력 직렬화와 스케줄링 비용이 있고 실제 Android GL·디스플레이는 없다.

`data/local/conditioning98` 아래의 `idx-kernel.OIsage`, `odor-check.pgShD5/positive.npz`, `idx-kernel.OIsage/clock60.bin`을 각각 인자로 사용했다. 원시 기록은 행마다 슬롯·시작 ns·JNI ns·검증까지의 ns 4개 little-endian int64 뒤에 71개 float64를 담는다. 초기 프레임 이후 1,981개 프레임의 71열 모두 1 ms 기준의 동일 시점과 일치했다. 20초 진행에 33.522초(0.597배속)가 걸렸고 배치 크기 P50/P95는 10/12틱이었다. JNI 지연 P50/P95/P99/최대는 9.50/10.30/13.47/30.12 ms, 10 ms 초과 246건, 검증 포함 16.67 ms 초과 2건, 놓친 예약 슬롯 30건이다. 후자는 스레드 스케줄링과 출력 등도 포함한다.

한 프레임당 중앙 10틱이면 60 Hz에서 초당 약 600틱만 전진한다. 따라서 앞서 기록한 JNI 단독 1.082배속으로 앱의 실시간 표시를 보장할 수 없다. 10 ms 연산 한도에서 단순히 한도를 올리면 그리기 시간이 부족해질 수 있어, 다음 검증은 계산 스레드와 화면 게시를 분리하는 편이 적합하다. 실제 앱의 한도는 변경하지 않았다. `tests/test_indexed_latency.py` 6건 통과. 단일 워커 호스트 1회 측정이며 실기 속도는 미확인이다.

### indexed Debug의 비동기 표시 옵션

Live indexed에서 조건을 고른 뒤 `Display thread · standard`와 `Background physics · experimental`을 선택할 수 있다. 기존 표준 경로와 기본 Intent 값은 동기 방식이다. 별도 계산 경로는 `IndexedPublisher`가 초기 0틱 프레임을 확인하고 전용 스레드에서 5틱씩 진행한다. 신경·물리 적분 간격은 유지한다. 단조 시계로 앞서가는 계산을 제한하고 새 71열·메시를 검증한 뒤 완성된 사본만 게시한다. GL 스레드는 최신 사본만 읽는다. 일시 정지·표면 교체 시 계산 스레드 종료를 기다리고 재개 시 정지 기간은 제외한다. 개체 파괴 시 게시자를 닫은 뒤 JNI 핸들을 해제한다. 비동기 모드에서 GL 콜백이 느리면 중간 자세가 생략될 수 있으며 좌우 사건은 누적값이다.

`tools/check_android_kotlin_clock.py`의 기본 검사에서 합성 상태로 초기 표시·게시·정지·재개·중복 종료와 종료 후 접근 거부를 확인했다. Kotlin 선언 스텁 컴파일과 android_continuous·indexed_latency 20건 통과. GL 렌더러 및 MainActivity 연결은 소스 검사다. 앞 절의 호스트 실행 명령에 새 출력 파일과 `--async-physics`를 지정하면 60 Hz 판독과 기존 71열 기준을 대조하도록 준비했다. 비동기 판독 시간은 JNI 진행 시간이 아니다. 이번 비동기 변경에서는 별도 시뮬레이션을 보류했고 실제 JNI 워커와 단말 성능은 아직 검증하지 않았다.

### Dense Debug 비동기 JNI 60 Hz 호스트 실측

`d=data/local/conditioning98`에서 `.venv/bin/python tools/check_android_kotlin_clock.py --indexed-pacing "$d/idx-kernel.OIsage" "$d/odor-check.pgShD5/positive.npz" "$d/idx-kernel.OIsage/clock60_async.bin" --async-physics`를 1워커로 실행했다. 같은 Dense Debug A+/B/+Y의 표준 동기 기록과 대조했다. Kotlin의 실제 게시자·프레임 검사 및 호스트 JNI를 사용했고 GL 그리기나 기기 스케줄링은 포함하지 않았다. 두 실험은 서로 다른 시점에 진행했으며 다른 작업이 병행돼 속도 차이를 동일 부하 반복 측정으로 해석할 수 없다.

| 20초 관찰 | 동기 | 비동기 |
| --- | ---: | ---: |
| 경과 시간 | 33.522초 | 20.007초 |
| 평균 진행 배속 | 0.59662 | 0.99965 |
| 초기 이후 판독 수 | 1,981 | 1,200 |
| 놓친 60 Hz 예약 슬롯 | 30 | 0 |
| 경과 시간 대비 표시 시계 지연 P50 / P95 | 6,556 / 12,945 ms | 8.20 / 121.20 ms |
| 지연 50 ms 초과 | 1,979회 | 150회 |

비동기 판독 1,200건 모두 동일 시점의 1 ms 기록과 71열 전체가 일치했다. 반복 프레임은 0건이며 판독 간격의 진행량 P50/P95는 15/20틱이다. 읽기 자체의 P95는 1.67 µs였다. `tools/indexed_pacing.py`에 추가한 시계 지연은 판독 검증 완료 시각에서 관찰 시작 시각과 표시된 시뮬레이션 시간을 뺀 값이다. 비동기 최대 152.23 ms, 전체 판독의 12.5%가 50 ms를 넘었다. 종료 시점에는 따라잡았으나 일정한 저지연 표시가 보장되지는 않는다. `tests/test_indexed_latency.py` 7건 통과.

### 비동기 지연 원인과 게시 시점 변경

기존 60 Hz 실행에서 50 ms 초과 150회는 모두 첫 3초에 집중됐다. 별도 4조건의 1 ms 진행 기록도 첫 1초 평균이 틱당 1.116–1.240 ms로, 초반에는 계산 자체가 실시간보다 느렸다. 비동기 게시자는 여기에 매번 5틱의 표시 예정 시각까지 기다린 뒤 계산을 시작했다. 이제 이전 프레임을 표시하는 동안 다음 5틱을 비공개 버퍼에서 계산하고 검증한 뒤 예정 시각이 지나야 게시한다. 정지 요청이 배치 도중에 오면 해당 배치 완료와 게시 시점까지 기다린다. 추가 페이싱 대기는 최대 5 ms이며 실제 계산 시간은 별도다. 물리 시간과 20초 종점은 유지한다.

같은 옵션의 A+/B/+Y 호스트 1워커 실측을 `idx-kernel.OIsage/clock60_overlap.bin`에 저장했다. 20.0024초(0.99988배속), 1,200개 표시 프레임 모두 71열 일치, 반복·예약 슬롯 누락·조기 게시 0건이었다. 지연 중앙값은 8.20→5.92 ms였으나 P95는 121.20→292.26 ms, 최대 152.23→312.64 ms, 50 ms 초과는 150→339건으로 악화됐다. 새 실행에서는 3초 이후에도 176회가 50 ms를 넘었다. 두 번의 부하가 동일하지 않아 실제 꼬리 지연 개선은 확인되지 않았다.

`.venv/bin/python tools/indexed_pacing.py data/local/conditioning98/idx-kernel.OIsage/live*.json`은 저장된 각 1 ms 연산 비용을 5개씩 더하고 같은 시간열에 기존과 변경한 게시 순서를 각각 적용한다. 4조건 4,800개 60 Hz 슬롯 중 4,707건에서 더 최신 자세를 표시했고 더 늦어진 건은 없었다. P95는 조건별 5.00–6.67 ms 줄었다. 단일 스텝 비용 합산은 JNI 배치 호출과 다르고 추가 선점·Java 검사·GL 비용을 반영하지 않는다. 이 결과는 게시 순서 효과만 분리한 계산이다. 큰 지연을 해소하려면 초반 계산 비용을 줄여야 한다. `tests/test_indexed_latency.py`와 `tests/test_android_continuous.py` 21건 통과.

### Indexed Dense JNI 초기 계산 지연 교차 대조

A+/B/+Y에서 460개 힘줄의 짧은 벡터 정규화만 인라인으로 바꿔 첫 2초를 검사했다. 호스트 전용 `ORACLARVA_TEST_SHORT_TENDON`은 길이가 `mjMINVAL` 초과 0.99 미만일 때만 적용하고 나머지는 MuJoCo에 맡긴다. 기본 빌드와 Android는 변경하지 않았다. 같은 JVM 단일 스레드에서 매 1 ms마다 두 빌드의 호출 순서를 바꾸고 세 번 새로 시작했다. 로딩·초기화·표시 대기와 GL은 제외하고 첫 틱부터 JNI 진행 시간만 합산했다.

| 구간 | Dense 기준 3회 (ms) | 후보 3회 (ms) | 합계 절감률 |
|---|---|---|---|
| 첫 1초 | 1153.64 / 1170.40 / 1118.12 | 1152.48 / 1170.61 / 1118.73 | 0.010% |
| 첫 2초 | 2146.31 / 2138.19 / 2069.56 | 2144.61 / 2136.98 / 2070.39 | 0.033% |

6,000쌍 전부 71열과 메시 1,470개 값이 일치했고 기존 `positive.npz`와도 71열이 바이트 단위로 같았다. 속도 차이는 반복별로 방향이 바뀌어 채택하지 않았다. 초기 1초 계산 초과분 118–170 ms는 남아 있다.

후보는 기준 호스트 Dense CMake 설정에서 CXX 플래그에 `-DORACLARVA_TEST_SHORT_TENDON`과 `-DJava_org_oraclarva_mobile_IndexedProbe_NAME=Java_org_oraclarva_mobile_IndexedShort_NAME`을 NAME별로 추가해 별도 디렉터리에서 빌드했다(`liveOpen`, `liveAdvance`, `liveClose`, `readout`). 원시 기록은 `data/local/conditioning98/idx-short.kCW6dh/pairs.csv`다. 재검사 명령은 다음과 같다.

```sh
base=data/local/conditioning98
.venv/bin/python tools/check_indexed_startup.py "$base/idx-kernel.OIsage" \
  "$base/idx-short.kCW6dh/liboraclarva_indexed.dylib" \
  "$base/odor-check.pgShD5/positive.npz" "$base/startup-repeat"
```

### 초기 JNI 힘 누적 비용 절감

제약 풀이 입력을 만드는 구동 단계에서 처음 460행은 인접 분절의 연속된 세 자유도에 작용한다. 호스트 전용 `ORACLARVA_TEST_TRIPLE_FORCE`는 힘줄과 액추에이터 대응, 세 열의 연속성 및 행 주소를 첫 단계에 확인한다. 같은 세 열에 연속으로 더하는 동안 각 합을 지역 변수에 보관한다. 각 자유도에 대한 힘의 합산 순서와 개별 모멘트는 유지하며 나머지 39행은 기존대로 누적한다. 제약 풀이와 Android 기본 동작은 그대로다.

직전의 Dense 교차 대조 빌드에서 `ORACLARVA_TEST_SHORT_TENDON`을 `ORACLARVA_TEST_TRIPLE_FORCE`로 교체했다. 호스트 1워커 A+/B/+Y에서 첫 1초는 기준 1090.85 / 1094.48 / 1104.57 ms에서 후보 1077.92 / 1082.03 / 1088.97 ms로 합계 1.245% 단축됐다. 첫 2초는 2021.24 / 2024.65 / 2031.76 ms에서 1995.68 / 1999.51 / 2003.75 ms로 1.295% 단축됐다. 첫 1초에 여전히 78–89 ms 초과하며 기기 지연이나 GL 비용은 측정하지 않았다.

`tools/check_indexed_startup.py` 6,000틱의 71열, 메시 1,470개 값, 기존 저장 71열이 모두 일치했다. 별도 `ORACLARVA_AUDIT_ACTUATION=1` 반복에서도 후보 60,000개 0.1 ms 단계마다 활성도 미분 460개, 구동력 499개, 일반화 힘 39개가 `mj_fwdActuation`과 바이트 단위로 일치했다. 원자료는 `data/local/conditioning98/idx-triple.gFUdWi/{panel,audit}/pairs.csv` 및 같은 폴더의 프레임 파일이다. 감사 실행 시간은 절감률에 포함하지 않았다.

### Indexed 기기용 오프라인 사전점검

`.venv/bin/python tools/check_android_device_inputs.py --require-indexed-device`는 로컬 요건 누락 시 JSON의 `indexed_device_missing`에 항목을 나열하고 종료 코드 1을 반환한다. 다른 위치의 SDK와 Android MuJoCo는 `--sdk PATH --mujoco-root PATH`로 지정한다. 기본 목록 명령의 종료 동작은 유지한다. macOS·Linux 표준 SDK 배치에서 실행 권한, CMake 3.28.3의 Ninja, apksigner, NDK 호스트 clang++·ld.lld·llvm-ar, minSdk 26 두 ABI용 libc 스텁까지 확인한다. 별도 외부 도구 경로나 Gradle 캐시, 라이선스, 실제 단말 연결을 판정하지 않는다.

이번 실행은 코드 1이었다. 기본 SDK 폴더가 비었고 API 36, adb, CMake, Ninja, NDK, Build Tools가 없었다. Android MuJoCo 루트도 지정되지 않아 4.1.0 헤더와 arm64-v8a·x86_64 ELF는 미확인이다. 기존 호스트 dylib는 Android ELF를 대체하지 못한다. 두 번들과 indexed 자산 3개 해시는 일치했다. `.venv/bin/python -m pytest -q tests/test_android_device_inputs.py` 4건 통과. 설치·기기 호출·시뮬레이션 없이 진행했다.

### Android 학습 여부와 번들 직접 감사

로컬 `research98/seed0`와 `conditioning98/android-dual/seed0`의 공통 13개 파일을 바이트 비교했다. 원본 `brain.olb`, 신체·근육·축·cast 등 11개는 동일했다. manifest와 `brain.orn`은 다르며 좌측 채널 수부터 6개와 3개로 다르다. dual에는 `brain_b.orn`과 `training.cfg`가 추가된다. 현재 설정은 seed 0 A+ paired다. 균일장 기본 번들을 학습 비활성 대조로 쓰면 감각 입력까지 달라진다.

`research_bridge.cpp:80,98`은 사전훈련 뒤 판독과 같은 몸의 연속 훈련을 분리한다. `mobile_continuous.hpp:24–65`에서 paired만 가소성을 켜고 learning_off에도 동일한 냄새·당 슬롯을 준다. 17,999 ms 처리 직후 가중치를 고정하고 37,999 ms 처리 후 불변을 검사한다. 반면 Debug `IndexedProbe.java:179–198`의 off는 dual 원본을 유지하고 A+·B+는 해시가 고정된 학습망으로 교체한다. 이 20초 회상에서는 학습하지 않는다.

저장된 `data/local/research98/continuous{0,1,2,5}.json`에서 native와 Python reference 객체가 각각 완전히 같았다. 변경 가중치는 순서대로 283, 323, 0, 0개다. 서로 다른 시드여서 학습 효과의 짝 비교는 아니다. `tools/check_android_bilateral.py`도 호스트 12조건 기준을 읽었으며 단말 측정은 없다. 설치·새 시뮬레이션 없이 검사했다.

### 동일 감각 채널에서 사전훈련 가소성 대조

기존 indexed 초기 상태 검사는 저장된 학습망을 교체한 회상을 다룬다. 새 `.venv/bin/python tools/check_android_learning_pair.py`는 시드 0 A+의 `paired-seed0-A`와 `off-seed0-A`를 각각 Android schema 2 임시 번들로 재구성한다. 원본 뇌·양측 A 감각·몸·근육 등 12개 파일이 바이트 단위로 동일했고 `training.cfg`는 paired와 learning_off 토큰 외에 냄새 B·당 자극 대상까지 동일했다. paired의 13개 입력 파일은 현재 dual 번들의 대응 파일과도 같았다. 별도 B 회상용 `brain_b.orn`은 schema 2에 없다.

각 저장 `comparison.json`을 실제 입력 해시·시드·훈련 메타데이터 및 crawl_v98 기준과 연결해 검사했다. 25필드 비교에서 각 조건의 Python과 C++ 해시가 일치했다. 222 × 48 행렬에서 paired 96개 감소, learning_off 변화 0개였다. 두 조건 모두 증가 0개다. 감각 배열·설정 변형, 가소성 차단 실패 및 보고서 불일치 거부를 포함해 `.venv/bin/python -m pytest -q tests/test_android_learning_pair.py` 3건 통과. 저장된 사전훈련 대조이며 38초 연속 학습, 실행 중 난수열 또는 단말 실행을 새로 검증한 것은 아니다.

### 10슬롯 동결망 정방형 자극의 Android 호환성

`PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 .venv/bin/python tools/check_android_square.py`로 valence10의 paired·gap × 6시드 × AB·BA × 4강화군에서 222 × 48 가중치를 임시 OLBRAIN1 그래프로 다시 만들었다. 96개가 모두 고유하고 각 1,141,752바이트였다. 시드별 원래 research98의 brain.orn과 함께 indexed 매크로를 켠 실제 C++ MobileOdorLoop가 전부 3,066개 뉴런으로 읽었다. A·B·무자극 288개 저장 파일의 그래프 해시, trace 11,000 × 46과 counts 3,066의 차원, 각 세 조건의 자극 전 prefix 해시 일치를 확인했다. 기존 Android Debug A+/B+ 허용 해시와 겹친 망은 0개다. 임시 파일은 검사 후 제거했다. 신경·물리 계산을 실행하지 않았고 저장된 prefix 자체를 재산출하지 않았다.

기존 Debug에 그대로 넣으면 IndexedProbe.preparePaired의 해시 검사가 거부한다. 이식에는 별도 실험 메뉴와 시드별 원본 번들·동결망·원래 순서의 자극 대상 ID의 검증 목록이 필요하다. 기존 20초 ±Y 회상과 분리해 native/square_body.cpp처럼 원래 시드의 brain.orn을 유지하고 균일장 0.5에서 11,000 ms 동안 진행한다. 1,000 이상 3,000 ms 미만에 A 또는 B 여섯 세포 각 150 Hz를 SensoryInput.brain에 추가하거나 비운다. B의 경우도 brain_b.orn으로 바꾸지 않는다. 기존 PROBE_COUNTER·PROBE_THIN과 ResearchLoop.Step을 재사용하고, ORACLARVA_SQUARE_BODY의 세포별 counts와 46열을 같은 순서로 수집해야 한다. 처음 1초의 출력과 세포별 발화 해시, 자극 2초 누적 발화, 전체 궤적을 별도 대조해야 한다. 10슬롯은 동결 전 훈련의 당 4개와 가상 처벌 6개 입력이며 이 회상에 훈련기를 추가할 필요는 없다. 단말 실행과 Android UI는 미구현이다.

### 정방형 회상용 로컬 실험 번들 square98-v1

```sh
export PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1
bundle=data/local/conditioning98/square98-v1.zip
.venv/bin/python tools/check_android_square.py --export "$bundle"
.venv/bin/python tools/check_android_square.py --verify "$bundle"
```

기존 경로 덮어쓰기는 거부한다. 이미 생성된 파일에는 두 번째 명령만 쓴다. 원본 실험 자료가 있는 호스트에서 두 명령을 각각 실행했다. ZIP은 111,788,635바이트, SHA-256 `56b73b729b64d7475316076c915575052e3378048ddc457478ead29f69944b02`, manifest SHA-256 `c7560e50e2e13192e5510b6e4c79fd204166e059c771188dfaabeb041705cee4`였다. 두 번 모두 96망의 C++ 로딩과 저장 288건 대조를 통과했다.

163개 항목은 manifest, 동결망 96개, 시드별 11개 파일이다. 각 실행에는 `seedN/`의 파일과 `graphs/{timing}-{seed}-{order}-{arm}.olb`를 brain.olb로 조합한다. manifest에는 모든 파일의 해시, 원래 순서의 자극 세포 ID, 자극 창과 농도장, 시드별 회상 전 해시 및 조건 순서를 담았다. 검증기는 압축을 풀지 않고 원본에서 재구성한 파일·manifest와 각 항목을 직접 비교한다. 합성 재생성·변조·경로 검사 2건 통과(`tests/test_android_square_archive.py`). 이 번들은 Git 제외 로컬 자료이며 앱 기본 허용 목록과 동작은 변경하지 않았다. 단말 전송과 신경·물리 시뮬레이션은 없었다.

### Android Debug 전용 square98-v1 로더

`android/app/src/debug/java/org/oraclarva/mobile/SquareBundle.java`만 앱에 추가했다. 기존 indexed 허용 목록과 Release 소스, Gradle 설정은 유지했다. 향후 전용 작업 스레드에서 `try (SquareBundle s = SquareBundle.open(archive, cacheDir, "0-0-0-0")) { ... }`로 읽는다. 첫 인수는 앱 내부의 정규 절대 경로여야 하고 두 번째는 비공개 캐시다. 전체 ZIP 길이와 SHA-256을 먼저 확인하고 고정 manifest와 대조한다. 선택 키 범위를 검증한 뒤 고정된 출력 이름 12개만 임시 폴더에 생성한다. 시드별 11파일과 선택한 동결망 brain.olb를 각각 해시 검증한다. 정상 종료와 읽기 오류 시 임시 파일을 삭제한다. 전체 ZIP을 열 때마다 스트리밍 검증하므로 GL 스레드에서 호출하지 않는다.

`.venv/bin/python -m pytest -q tests/test_android_square_loader.py tests/test_android_square_archive.py tests/test_android_continuous.py` 16건 통과. JDK 17 호스트 JVM 힙 32 MiB에서 실제 111,788,635바이트 파일의 0-0-0-0과 1-5-1-3을 각각 읽었다. 출력 12개씩 원본과 일치하고 close 뒤 임시 폴더가 사라졌다. 선택하지 않은 위치의 1바이트 변조는 전체 해시 불일치로, 잘린 파일·심볼릭 링크·범위 밖 또는 경로형 키는 각각 입력 검사에서 거부했다. 기기 전송·앱 메뉴·JNI 실행과 연결하지 않았고 신경·물리 시뮬레이션은 없었다.

### 독립 정방형 JNI 계측 연결

Debug 빌드에 `-PoraclarvaMujocoRoot=/absolute/path/to/android-mujoco -PoraclarvaIndexedDebug=true -PoraclarvaSquareDebug=true`를 지정한다. square는 기본 OFF이며 CMake가 indexed 없는 구성과 Release를 거부한다. 기본 그래프 허용 목록과 일반 앱 메뉴는 유지한다. Debug의 ResearchBenchmark에서만 `SquareProbe.measure`가 앱 비공개 filesDir의 `square98-v1.zip`을 열고, 별도 indexed 라이브러리의 `square_bridge.cpp`에서 새 ResearchLoop를 만든다. 회상 중 가중치는 고정되며 별도 학습은 없다. 앱에 파일이 준비된 뒤 사용할 계측 예시는 다음과 같다. 이번에는 실행하지 않았다.

```sh
adb shell am instrument -w -r -e square 0-0-0-0 -e odor A org.oraclarva.mobile/.ResearchBenchmark > capture.txt
.venv/bin/python tools/check_android_square_capture.py 0-0-0-0 A --capture capture.txt
```

키는 timing(0 paired, 1 gap)·seed(0–5)·order(0 AB, 1 BA)·arm(0 sugarA, 1 sugarB, 2 punishA, 3 punishB) 순서이며 odor는 A·B·blank 중 하나다. 기존 indexed의 공간 경사 설정과 혼용을 거부한다. 11초 중 [1000,3000) ms의 6개 자극 ID와 150 Hz가 원본 순서로 지정된다. 전 구간 균일장 0.5와 기본 시드의 감각 파일을 유지한다. JNI는 재사용 블록에 46열 binary64를 쓰고 첫 1초에만 3,066개 int64 발화 수를 덧붙인다. Java가 이를 순서대로 해시하고 자극 전 해시가 번들과 다르면 실패한다. 전체 궤적과 자극 2초의 뉴런별 발화 합계(binary64)는 저장 결과와 별도 비교한다.

호스트 CMake 빌드 `data/local/conditioning98/square-jni.eFQeps`에서 `.venv/bin/python tools/check_android_kotlin_clock.py --jni-abi data/local/conditioning98/square-jni.eFQeps`로 Kotlin 선언 스텁 및 Java 헤더와 5개 브리지의 JNI 28개 선언·내보내기 위치를 확인했다. 잘못된 JNI 인수 3건은 모델 생성 전 거부했다. 최초 ABI 검사는 기존 continuous 전용 dense 심볼을 요구해 별도 일반 라이브러리에도 specialized·actuation·dense 옵션을 켜고 재검사했다. 정방형 라이브러리는 기본 물리 경로를 유지했다. `tests/test_android_square_probe.py`, `test_android_square_loader.py`, `test_android_square_archive.py`, `test_android_continuous.py` 합계 19건 통과. 저장 288건에서 예상 해시를 계산하고 번들 그래프와 prefix를 대조했다. `--capture` 없이 실행하면 기대값만 표시한다. 실제 정방형 JNI 시뮬레이션 결과 동등성·단말·GL은 미검증이다.

### 정방형 호스트 JVM 단일 조건 재현 명령

```sh
.venv/bin/python tools/check_android_square_host.py data/local/conditioning98/square-jni.eFQeps 0-0-0-0 A --output data/local/conditioning98/square-jni.eFQeps/host-0-0-0-0-A.txt
```

위 명령은 Debug Java 소스와 SquareHost를 컴파일하고 SquareProbe.measure를 한 번 실행한다. 호스트임을 표시한 계측 형식 캡처를 새 파일로 저장한 뒤 11,000틱, 조건, 자극 전·전체 궤적·누적 발화 해시 3종을 저장 기준과 비교한다. 출력 시간에는 JVM 기동과 번들 검증이 포함된다. 이번 준비 단계에서는 `--output 경로`를 `--compile-only`로 바꿔 실제 Java 컴파일과 저장 기준 조회까지만 실행했다. 테스트용 Java 대역의 캡처 생성과 검증을 포함해 `tests/test_android_square_probe.py` 4건 통과. 실제 JNI 시뮬레이션은 실행하지 않았다.

호스트 실실행 후속. tools/check_android_square_host.py로 data/local/conditioning98/square-jni.eFQeps의 indexed JNI와 실제 ZIP의 0-0-0-0을 사용했다. A·B·blank 각각 11000틱의 자극 전 상태, 46열 전체 궤적, 전 뉴런 합계 해시가 모두 저장 자료와 일치했다. 캡처는 같은 폴더 host-0-0-0-0-{A,B,blank}.txt. JVM 전체 경과 시간 16.94·17.04·15.77초에는 시작·검증·출력이 포함된다. Android 실기기 속도나 GL 재현 증거가 아니다.

### 정방형 실시간 프레임 어댑터 (Debug 전용)

기존 indexed 화면은 seed 0 dual 번들, ±Y 경사와 20초 종료 검사를 요구한다. 이 검사를 그대로 두고 `oraclarvaSquareDebug` 전용 `square_live_bridge.cpp`, `SquareLive`, `SquareFrames`를 추가했다. `SquareFrames.open(filesDir.canonicalFile, key, odor)`는 검증된 ZIP에서 독립 개체를 연다. 향후 화면에서는 로더 스레드에서 생성한 뒤 GL 콜백이 `display(nowNs) { frame -> ... }`로 검증된 NativeFrame을 동기 소비한다. 일반 연구 프레임과 같은 71열, 1,470개 정점 값과 416개 삼각형을 쓰며 좌우 캐스트 누적값, 시간과 입력 상태를 `status()`로 제공한다. 정지 시 pause, 종료 시 close로 소유권을 정리한다.

화면 상태의 17·18열(0부터)은 균일 농도 0.5, 20열은 A/B/blank 번호, 21열은 마지막 완료 틱의 추가 자극 대상 수다. 입력 구간 [1000,3000) ms는 자극 완료 시계에서 1001–3000틱으로 표시한다. 11,000틱 이후에는 최종 자세를 유지한다. 이 어댑터는 아직 Activity나 draw 호출에 연결되지 않았다. 실제 단말 화면과 새 프레임 JNI의 수치 동등성은 미검증이다.

`.venv/bin/python tools/check_android_kotlin_clock.py --jni-abi data/local/conditioning98/square-live.osXHGq`에서 호스트 CMake 빌드의 6개 브리지와 31개 JNI 선언, Kotlin 스텁 컴파일 및 합성 시계의 자극 경계·정지·종료·잘못된 blank 입력 거부·중복 해제를 확인했다. square 관련 3개 테스트 파일과 android_continuous 합계 20건 통과. 기존 `square-jni.eFQeps/host-0-0-0-0-{A,B,blank}.txt` 계측 캡처는 세 건 모두 자극 전·궤적·발화 합계 해시가 저장 기준과 일치했다. 새 시뮬레이션은 없었다.

### SquareLive 33,000틱 대조와 Debug 3D 화면

```sh
d=data/local/conditioning98/square-live.osXHGq
OPENBLAS_NUM_THREADS=1 .venv/bin/python tools/check_android_square_live.py "$d" 0-0-0-0 "$d/series-repeat"
.venv/bin/python tools/check_android_kotlin_clock.py --jni-abi "$d"
```

실제 출력은 `series/`에 보관했다. 재실행은 새 디렉터리를 지정한다. `--odor B` 등으로 한 조건만 선택할 수 있다. 호스트 JVM 1워커로 seed 0, AB, 당 A+ 동결망에서 A·B·blank를 순차 실행했다. 33,000틱 각각에서 13개 노드 xyz 39열(저장 m × 10⁶과 JNI µm), A1–6과 cast 합집합의 누적값, 시계와 자극 상태가 일치했다. 매 틱 210개 정점의 유한성·법선·활성 범위와 13개 단면 중심, 매초 0틱 재조회 불변, 11초 초과 거부를 검사했다. 아래 좌우 누적 cast는 별도 저장 좌우 기준이 없어 두 값의 틱별 합집합을 원본과 비교했다.

| 자극 | A1–6 누적 | cast 좌 / 우 / 합집합 |
|---|---|---|
| A | 2 / 2 / 2 / 2 / 2 / 4 | 0 / 0 / 0 |
| B | 2 / 2 / 1 / 1 / 1 / 2 | 1 / 1 / 2 |
| blank | 2 / 2 / 1 / 1 / 1 / 5 | 3 / 2 / 5 |

앞 절에서 미연결이던 프레임 어댑터에 `SquareViewActivity`를 연결했다. 위의 square Debug 빌드 옵션을 켠 앱에서 비공개 filesDir의 검증된 `square98-v1.zip`이 있으면 별도 런처 **Oraclarva · Square**를 열고 A·B·No pulse 중 하나를 선택한다. 현재 화면의 그래프는 검증한 0-0-0-0 하나로 고정했다. 인텐트로 파일이나 그래프를 지정할 수 없다. 동일한 GL 장면·배율·메시 그리기를 사용하며 실시간 체절 발화와 cast, 현재 자극을 표시한다. 일시 정지 후 같은 개체로 복귀하고 종료 시 로딩 대기 중인 핸들까지 해제한다. 기존 앱의 모델 선택, 기본 빌드와 Release 실행 경로는 유지한다.

Kotlin 호스트 검사는 실제 OraclarvaRenderer와 화면 코드를 함께 컴파일한다. Android·GL 외부 API와 리소스는 선언 스텁이며 GL 호출의 시그니처와 단말 실행은 미검증이다. JNI 31개 선언 대조 및 `tests/test_android_square_*.py`, `tests/test_android_continuous.py`, `tests/test_android_habitat_ui.py` 총 25건 통과. 수치 검사는 1 ms JNI 호출이므로 화면의 가변 배치 속도나 단말 성능 근거로 사용하지 않는다.

### Square Debug 설치 전 전달 경로 검사

기존 APK의 indexed 자산 폴더에는 재생 파일과 A/B 그래프만 있다. 일반 연구 번들의 파일당 16 MiB 한도와 디렉터리 구성도 이 ZIP에 맞지 않는다. 파일을 APK 자산에 추가하지 않고, 전용 Debug 앱의 private files 경로에 원본 ZIP 한 개를 그대로 둔다. 시작 화면에 파일이 없으면 필요한 위치를 표시한다. 별도 런처에는 기존 MainActivity와 다른 taskAffinity를 지정해 두 아이콘이 같은 작업으로 복귀할 가능성을 줄였다. 런처 활성화는 계속 square Debug 속성으로 제어한다.

`.venv/bin/python tools/check_android_square_delivery.py`는 Debug 매니페스트, Gradle applicationId·게이트, Java 두 로더의 경로를 확인한 후 실제 ZIP을 임시 작업 디렉터리에서 검산한다. 앱 데이터 루트 기준 `files/square98-v1.zip` 111,788,635바이트, 권한 0600, 고정 SHA-256 일치. 폴더를 만들고 임시 파일의 해시를 확인한 후 같은 폴더 내 하드 링크로 게시한다. 불완전한 입력·기존 파일 덮어쓰기·심볼릭 링크 경유를 거부한다. `--print-command SERIAL`은 향후 사용할 run-as 명령만 출력하며 도구 자체는 adb를 실행하지 않는다.

호스트 indexed CMake 명령의 9개 C++ 단위에 `-D__ANDROID__ -fsyntax-only`를 적용해 조건부 선언 오류를 검사했다. 화면과 렌더러의 스텁 컴파일 및 JNI 31개 선언 대조, square·continuous·habitat_ui 검사 27건 통과. SDK·NDK·adb가 없어 실제 매니페스트 병합, Android 링킹·APK 설치, 기기의 run-as·하드 링크 허용 여부, 런처 복귀 및 GL 동작은 미확인이다. 기기 전송과 시뮬레이션 없음.

### SquareFrames 실제 가변 배치 JNI와 1 ms 기록 비교

```sh
d=data/local/conditioning98/square-live.osXHGq
OPENBLAS_NUM_THREADS=1 .venv/bin/python tools/check_android_kotlin_clock.py --square-pacing "$d" 0-0-0-0 A "$d/clock-A-repeat.bin"
```

`tools/android_host_bridge/org/oraclarva/mobile/SquarePacingProbe.kt`가 60 Hz 호스트 시계로 실제 Debug SquareFrames.display와 JNI를 호출한다. `tools/square_pacing.py`는 먼저 `series/`의 1 ms 기준 전체를 저장 실험의 46열, 입력 상태, 71열 파일 해시와 대조한다. 이어 가변 배치가 표시한 각 양수 틱의 71열을 해당 1 ms 기록과 비교한다. 저장 궤적은 1틱부터 있으므로 0틱은 시계·사건·입력과 앱 자체 프레임 검증만 적용한다. 결과는 같은 디렉터리의 `clock-{A,B,blank}.bin`과 JSON에 보관했다.

| 입력 | 진행 프레임 | 11초 진행 벽시간 | 배속 | 틱/화면 P50·P95 | display P50·P95(ms) | 누락 슬롯 |
|---|---:|---:|---:|---:|---:|---:|
| A | 1,802 | 30.088 s | 0.366 | 6·7 | 8.97·10.04 | 3 |
| B | 1,706 | 28.444 s | 0.387 | 6·7 | 9.18·10.07 | 0 |
| blank | 1,632 | 27.209 s | 0.404 | 7·8 | 9.38·10.04 | 0 |

5,140개 진행 프레임 모두 71열 완전 일치, 반복 0건. 1워커 직렬 실행이며 모델 로딩·GL·단말은 측정에서 제외했다. 시계는 다음 배치의 계산 예산을 10 ms로 제한한다. 세 시행의 display 호출 합계만으로도 16.44·15.79·15.21초여서 화면 대기를 전부 없애도 이번 계산 비용으로 1배속에 도달하지 못한다. 조건 간 부하 차이를 통제하지 않았으므로 자극별 속도 효과를 추론하지 않는다. 저장 출력 재검산과 `tests/test_android_square_pacing.py`, `tests/test_android_square_live.py` 4건 통과.

기존 brain JNI 테스트의 Java 전체 수집에서 별도 Debug 의존성 두 개가 누락되는 회귀를 확인했다. SquareHost.java와 SquareLiveHost.java를 tools/android_square_host 아래로 이동하고 두 실행 도구의 경로를 수정했다. 기존 JNI 테스트 포함 49건 재실행 종료 코드 0.

### SquareLive 선택형 Dense 물리의 가변 배치 검사

기존 `-PoraclarvaIndexedDenseDebug=true`를 square·indexed Debug와 함께 켜면 SquareLive 생성 시 두 지점 힘줄·암시적 적분·고정 구동·밀집 미분을 활성화한다. 양수 틱을 진행한 배치마다 DenseDerivativeActive를 검사한다. 옵션 기본값은 OFF다. SquareProbe 일괄 계측과 Release의 기존 실행 경로는 그대로다.

호스트 `square-dense.fb5aGw`에 `ORACLARVA_INDEXED_DEBUG`, `ORACLARVA_SQUARE_DEBUG`, `ORACLARVA_INDEXED_DENSE_DEBUG`를 켜고 `oraclarva_indexed`를 컴파일했다. 해당 폴더의 series는 기본 경로 `square-live.osXHGq/series`를 참조한다. `d=data/local/conditioning98/square-dense.fb5aGw`에서 `OPENBLAS_NUM_THREADS=1 .venv/bin/python tools/check_android_kotlin_clock.py --square-pacing "$d" 0-0-0-0 A "$d/clock-A-repeat.bin"`로 재검사한다. 원자료는 clock-A.bin과 clock-A.json이다.

seed 0 당 A+의 A 자극에서 양수 틱 1,151개 표시 프레임 모두 71열 일치, 반복 0, 60 Hz 슬롯 누락 2회였다. 이전 기본 실행과 비교해 11초 진행 벽시간은 30.088→19.228초(0.366→0.572배속), 배치 P50/P95는 6/7→10/11틱이었다. display 호출 합계는 16.435→10.935초, 호출당 P50/P95는 9.52/10.10 ms였다. 이번 실행은 10 ms 연산 예산과 다음 60 Hz 표시 시각 사이의 대기 등 호출 밖에서 8.29초를 더 썼다. 동일 부하 교차 실험이 아니며 1배속·모든 중간 틱·B·무자극·실단말 GL 성능은 확인하지 않았다. Android 매크로 구문 검사를 포함한 indexed_latency·android_square_live·android_square_pacing 테스트 13건 통과.

### Square 실시간 병목과 계측 구간 분리

기존 A 조건의 60 Hz 기록을 재분석했다. 각 호출 시작부터 종료까지를 display로 잡고, 직전 종료부터 이번 시작까지의 시간을 이번 선택 슬롯의 예정 시각 전후로 나눈다. 종료가 이미 예정 시각보다 늦었으면 실제 종료 뒤의 공백만 지각분에 포함한다. `tools/square_pacing.py:analyze`는 이 세 값의 합이 종료 벽시간과 나노초 단위로 같은지 검사한다.

| 호스트 | display 합계 | 선택 슬롯 예정 시각 전 공백 | 예정 시각 후 시작 지연 | 전체 |
|---|---:|---:|---:|---:|
| 기본 | 16.435 s | 9.123 s | 4.530 s | 30.088 s |
| Dense | 10.935 s | 5.543 s | 2.750 s | 19.228 s |

Dense에서 예정 시각을 넘긴 지연만 모두 없애도 나머지는 16.478초다. 이 분해는 관측된 슬롯 순서를 유지하는 회계이며 실제 스레드 수면·OS 선점·출력 비용을 식별하지 않는다. 60 Hz에 1배속을 내려면 호출당 평균 16.67틱이 필요하다. ResearchDisplayClock.measured의 10 ms 예산에서는 평균 JNI 비용이 틱당 약 0.60 ms 이하여야 한다. 기존에 측정한 display 전체는 틱당 0.994 ms다. 이 값에는 검증과 프레임 복사도 포함되므로 JNI만의 비용은 별도 확인해야 한다. 다음 판단은 JNI가 예산을 초과하는지, 계산과 표시를 분리할 경우에도 검증과 그리기 시간을 감당할 여유가 있는지다.

새 Debug SquareTiming은 첫 자세부터 종점까지 JNI 호출, 프레임 검증, 그리기 콜백, 나머지 처리, display 내부 진입 사이의 공백을 중복 없이 합산한다. 정지 후 복귀 공백과 마지막 자세의 반복 표시는 제외한다. 단말 종료 화면에 누적 ms를 표시하며 draw는 GL 명령 제출과 상태 문구 처리까지다. GPU 완료나 실제 디스플레이 시각은 측정하지 않는다. 기존 호스트 `--square-pacing`도 다음 실행부터 별도 `adapter_ns`를 기록한다. 호스트 callback에는 71열 복사가 들어가고 GL은 실행하지 않는다. 이 내부 분해와 위 외부 슬롯 분해는 서로 겹쳐 합산할 수 없다.

`.venv/bin/python tools/check_android_kotlin_clock.py`로 Kotlin 스텁 컴파일 및 합성 구간 합계·정지 공백·완료 후 고정 검사를 통과했다. `tests/test_android_square_pacing.py`와 `tests/test_android_square_live.py` 7건 통과. 새 실험·실기 측정은 없으며 표의 두 행은 기존 출력만 이용했다.

### SquareTiming Dense A 실측 1회

`d=data/local/conditioning98/square-dense.fb5aGw`에서 `OPENBLAS_NUM_THREADS=1 .venv/bin/python tools/check_android_kotlin_clock.py --square-pacing "$d" 0-0-0-0 A "$d/profile-A.bin"` 실행. 호스트 JVM 단일 워커로 11초 진행에 18.970초(0.580배속), 첫 화면 제외 1,138프레임 모두 저장된 동일 틱의 71열과 완전히 일치했다. 반복·누락 슬롯 0건, 배치 P50/P95 10/11틱. profile-A.bin의 SHA-256과 profile-A.json 지표를 재검산했다.

| 내부 계측 | 누적 ms |
|---|---:|
| JNI | 10,772.674 |
| 프레임 검증 | 4.095 |
| 호스트 71열 복사 콜백 | 1.091 |
| 시계 등 기타 처리 | 1.632 |
| 호출 사이 공백 | 8,190.157 |

내부 처리의 99.94%는 JNI였다. 초기 0틱 판독을 포함해 진행 틱당 0.9793 ms로, 60 Hz·10 ms 예산을 유지한다면 0.600 ms까지 약 38.7% 단축해야 한다. 공백을 모두 제외한 내부 처리 합계도 10.779초로 11초 대비 여유가 221 ms뿐이다. 외부 시계에서 display 10.784초, 슬롯 예정 시각 전 공백 5.479초, 예정 시각 이후 지연 2.708초였다. 두 집계는 계측 시작·종료 경계가 다르고 서로 겹친다. 다음 분리 후보는 JNI 물리 처리와 표시 스레드의 동기 대기다. 화면 대기만 제거해도 실시간이 보장된다는 근거는 없으며 실제 GL 및 기기 성능은 미측정이다.

### 호스트 Dense 연산에서 정확히 0인 감쇠 행 생략

SquareTiming에서 내부 처리 99.94%가 JNI였다. 앞서 연속 JNI의 Dense 적용 전 단계별 계측에서 제약 풀이 45.53%, Step1 32.36%, 미분 준비 등 6.83%였다. 해당 비율을 현재 Square 수치로 간주하지 않는다. 제약 풀이 반복 횟수나 전달 계산을 줄여도 상태가 보존된다는 근거가 없어, 별도로 직접 비교할 수 있는 미분 준비에서 중복 연산을 확인했다.

`ORACLARVA_TEST_ZERO_ROWS`에서는 감쇠 계수가 0이면 해당 액추에이터를 건너뛰고 계수와 모멘트의 곱이 0이면 해당 행의 39열 갱신만 건너뛴다. 근사 문턱은 없다. 배포 기본값에 넣지 않았으며 Android 컴파일을 차단했다.

```sh
PYTHONHASHSEED=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python tools/check_mobile_actuation.py --zero-rows
ORACLARVA_AUDIT_DERIVATIVE=1 PYTHONHASHSEED=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python tools/check_mobile_actuation.py --zero-rows
```

단일 호스트 워커에서 seed 0 균일장 10초를 기존 Dense와 250 ms씩 40블록 선후 교대로 비교했다. 8.90175 → 8.86442초(0.419% 단축), 34/40블록에서 빨랐다. 선행·후행별 단축률은 0.482%·0.358%였다. 매 ms 46열 및 각 블록 종료의 물리 내부 상태 일치, Python 저장 XY 오차 0 µm, 사건 불일치 0건. 별도 감사에서 100,000개 서브스텝마다 후보의 미분 1,521성분을 기존 희소 계산과 바이트 단위 대조해 통과했다. `data/local/conditioning98/zero-rows.zLciJ4/{report,audit}.json`에 저장했다. 측정은 JNI에서 쓰는 물리 코어의 별도 호스트 대조이며 실시간 목표 38.7%에 비해 작다. 새 SquareLive·단말 가속으로 보고하지 않는다.

## M3 Track C Phase 2: `#ifdef` 게이트 호스트 최적화, 60 Hz 비동기 페이싱 및 6-seed 120 s 동등성 검증

기본 Step 98 및 `ix.base.build()` 기본 경로는 건드리지 않고, 모든 네이티브 최적화를 `-ffp-contract=off` 유지 하에 opt-in `#ifdef` 매크로(`ORACLARVA_TEST_*`, `ORACLARVA_SINGLE_TREE`) 뒤에만 추가·프로파일링·동등성 감사했다. 전체 벤치마크 출력은 `data/local/conditioning98/m3_phase2/`에 새 파일로 기록했다.

### 틱당 시간 분해 및 누적 A/B 제거 실험 (seed 0, 10,000 ms / 100,000 substeps)

`ORACLARVA_PROFILE_MUJOCO` 계측(`stage-decomposition-10k.json`)과 무계측 `ktvsbm_host` 단독 실행으로 단계별 비용과 레버별 누적 개선 효과를 측정했다(모든 구성에서 10초 균일장 Python 기준 `max_error_um = 0.0`, `exact = true`).

| 구성 (`#ifdef` 누적 추가) | 무계측 시간 (s) | 틱당 (µs) | 배속 (`sim/wall`) | Step 98 `max_error_um` |
|---|---:|---:|---:|---:|
| `0_default_step98` (기본 Step 98) | 13.4295 | 1342.95 | 0.745x | 0.0 |
| `1_dense_phase1_baseline` (`TWO_SITE`+`DIRECT_TENDON`+`TRIPLE_FORCE`+`ZERO_ROWS`) | 8.3727 | 837.27 | 1.194x | 0.0 |
| `2_plus_single_tree` (`+ ORACLARVA_SINGLE_TREE`) | 8.6438 | 864.38 | 1.157x | 0.0 |
| `3_plus_brain_opt` (`+ ORACLARVA_TEST_BRAIN_OPT`) | 7.9100 | 791.00 | 1.264x | 0.0 |
| `4_plus_kinematics` (`+ ORACLARVA_TEST_KINEMATICS`) | 7.1530 | 715.30 | 1.398x | 0.0 |
| `5_plus_transmission` (`+ ORACLARVA_TEST_TRANSMISSION`) | 6.6491 | 664.91 | 1.504x | 0.0 |
| `6_plus_velocity` (`+ ORACLARVA_TEST_VELOCITY`) | 6.2258 | 622.58 | 1.606x | 0.0 |
| `7_plus_makem_ktvsbm` (`+ ORACLARVA_TEST_MAKEM`, 최종 `KTVSBM`; 최고 기록 `6.08212 s`) | 6.1106 | 611.06 | 1.636x | 0.0 |

`ORACLARVA_PROFILE_MUJOCO` 기준 틱당 세부 분해 (`stage-decomposition-10k.json`):

| 단계 | `0_default_step98` (µs/tick) | `1_dense_baseline` (µs/tick) | `2_ktvsbm_opt` (µs/tick) | 비고 |
|---|---:|---:|---:|---|
| Brain (`stage[0]`) | 72.07 | 71.44 | 29.36 | `ORACLARVA_TEST_BRAIN_OPT` (`-58.9%`) |
| Cast+Axial+Muscles (`stage[1..3]`) | 5.04 | 4.81 | 4.90 | 미변경 |
| Body Step1 총계 | 569.19 | 295.48 | 112.65 | `-61.9%` vs Dense 기준 |
| └ Kinematics + DirectTendons | 441.59 | 63.55 | 7.29 | `KINEMATICS` + SoA/NEON DirectTendon |
| └ `makeM` / `crb`+`factorM` (`pos_inertia`) | 33.16 (`mj`) | 33.87 / 39.12 (`mj 33.16`) | 21.32 / 20.61 (`mj 13.47`) | `MAKEM` (`MakeM39`) |
| └ Transmission | — | 66.99 | 15.73 | `TRANSMISSION` (`efc_J` 평균 / `cdof` 폴백) |
| └ Velocity (`qfrc_passive`+RNE+ref) | 55.45 | 56.03 | 13.49 | `VELOCITY` (`nsensor==0` 생략, 4-way 내적 순서) |
| Body Step2 총계 | 693.39 | 460.93 | 460.56 | `mj_fwdConstraint` 397.53 µs (Body의 68.3%) |
| 전체 합계 (계측 포함) | 1348.88 | 841.74 | 616.58 | 무계측 `KTVSBM` 608.21 µs (10 s) |

### 채택된 `#ifdef` 레버 및 비채택/격리 레버 감사

- **채택(`KTVSBM` 프리셋)**:
  - `ORACLARVA_TEST_KINEMATICS` (`native/research_two_site.hpp`): 미사용 `site_xmat`·933개 사이트 `site_xpos`·`mj_camlight`·`mj_flex` 계산을 생략하고, MuJoCo의 `mju_` 공간좌표/쿼터니언 및 `cin[3..5]` 누적 순서를 그대로 따르는 `KinematicsComPos`와 body-grouped SoA + NEON `float64x2_t` `DirectTendonsFromFrames`를 실행.
  - `ORACLARVA_TEST_TRANSMISSION` (`native/research_two_site.hpp`): 동일 `ground_k`에 대한 중복 `mj_jacSite` 호출을 제거하고 `460..485`(`ground_ax/lat`) 및 `486..498`(`adh`) 행을 `con.efc_address >= 0`인 피라미드 행의 `d->efc_J` 평균(`w = ±1/nrow`)으로 계산하며 `exclude == 1`인 경우 `cdof` 야코비안으로 폴백.
  - `ORACLARVA_TEST_VELOCITY` (`native/research_two_site.hpp`): `nsensor == 0`인 센서/가속도 검사 생략, `mju_mulMatVecSparse`와 동일한 `(s0+s2)+(s1+s3)` 4-way 누적 순서와 `0.0` 부호 보존 `qfrc_passive`, `mj_rne`/`mj_referenceConstraint` 직접 호출.
  - `ORACLARVA_TEST_MAKEM` (`native/research_two_site.hpp`): NEON `crb` 덧셈과 `mju_dot(f, wj, 6)` 누적 순서를 유지한 `MakeM39`로 `mj_makeM` 대체.
  - `ORACLARVA_SINGLE_TREE` (`native/research_two_site.hpp`, `native/research_implicit.hpp`): `mjDSBL_ISLAND` 허용 및 `mj_island` 호출 생략 (`best 608.21 µs` vs 미적용 `610.82 µs`).
  - `ORACLARVA_TEST_BRAIN_OPT` (`native/mobile_brain.hpp/.cpp`): `uint8_t refractory_`, `log_q_` 사전 계산, `-ffp-contract=off` 하에서 `ref == 0 && next > t_cur` 뉴런군에 NEON `float64x2_t` 일괄 갱신 적용.
  - `ORACLARVA_TEST_ZERO_ROWS` / `ORACLARVA_TEST_DIRECT_TENDON` / `ORACLARVA_TEST_TRIPLE_FORCE` (`native/research_implicit.hpp`, `native/mobile_mujoco.hpp`, `android/app/src/main/cpp/square_live_bridge.cpp`, `indexed_bridge.cpp`): 하삼각 NEON `AssembleDense<true>`, `audit_derivative` 비활성 시 `qH`/`qHDiagInv` 복사 생략, `SetZeroRows()`/`SetFusedTendon()` 브리지 연결(`tests/test_android_square_live.py` 기본 동작 불변).
- **비채택/격리 유지(`KTVSBM` 제외)**:
  - `ORACLARVA_TEST_FACTORM` (`FactorM39`/`SolveM39`, `native/research_implicit.hpp`): float64 비트 일치(`max_abs = 0.0`)를 확인했으나 호스트 측정에서 `mj_factorM + mj_solveM`보다 ~9 µs/tick 느려(`626.64 vs 617.66 µs/tick`) 프리셋에서 제외.
  - `ORACLARVA_TEST_SOLVER` (`LDLT39`, `native/research_implicit.hpp`): 단독 ~562.80 µs/tick까지 단축되었으나, `mj_fwdConstraint`의 `CholUpdate` 반올림 정지점(`grad*scale = 2.93e-10`, `|H*qacc-rhs| = 3.417e-5`)과 달리 `LDLT39`는 `grad*scale = 3.11e-11`까지 진행되어 6,678 ms 부근부터 `max_error_um = 2.753 µm` 및 이벤트 불일치가 발생하므로 정확한 동등성(`0 µm` 및 `SquareLive`/`IndexedLive` float64 `assert_array_equal`) 보장을 위해 비활성 유지.

### IndexedLive / SquareLive Sync·Async 호스트 벤치마크 비교

`IndexedLive` (`tools/profile_indexed_latency.py`, `A+/B/1`, 20,000 ticks 중 초기 2,000 ticks warmup 제외 steady 18,000 ticks)에서 JNI 평균 지연 **`0.5961 ms/tick` (`<= 0.600 ms/tick` 목표 달성)** 및 **`jni_realtime = 1.6776x`**를 달성했다. `SquareLive` `--square-pacing --async-physics` (`SquarePublisher`, `0-0-0-0` odor `A`, 11,000 ticks)는 **`realtime = 0.9996x` (`wall_s_per_sim_s = 1.0004`)**, 표시 지연 P50/P95 **`3.893 / 5.760 ms`**, 누락/반복 슬롯 **0건**을 기록했다.

| 항목 | Baseline Dense | Optimized `KTVSBM` | 개선/비고 |
|---|---:|---:|---|
| `IndexedLive` `advance` 평균 / P50 / P95 (µs/tick) | 864.97 / 854.04 / 989.33 | **596.08 / 590.25 / 717.33** | `-31.1%` (`<= 0.600 ms/tick` 달성) |
| `IndexedLive` `jni_realtime` (`sim/wall`) | 1.1561x | **1.6776x** | `wall_s_per_sim_s = 0.5961` |
| `IndexedLive` `refresh` / `validate` P50 (µs) | 3.542 / 2.458 | 3.541 / 2.458 | 동일 저비용 |
| `SquareLive` Sync `wall_seconds` / `realtime` | 18.6277 s / 0.5905x | 13.2610 s / 0.8295x | JNI(복사 포함) `0.9612 → 0.6966 ms/tick` |
| `SquareLive` Sync `display` / `lag` P50 (ms) | 9.462 / 3881.1 | 9.658 / 1201.5 | `batch P50/P95`: `10/11 → 14/16`, 누락 0 |
| `SquareLive` Async `wall_seconds` / `realtime` | 11.0056 s / 0.9995x | **11.0049 s / 0.9996x** | `wall_s_per_sim_s = 1.0004`, `matched=660/661` |
| `SquareLive` Async `display` / `lag` P50/P95 (ms) | 0.0069 / 37.224–204.869 | **0.0025 / 3.893–5.760** | 표시 지연 P95 `35.6x` 감소, 누락/반복 0 |

### 6-Seed 120초 동등성 및 Track C 전체 검증 결과

1. **6-seed 120,000-step (120 s) 동등성 (`seed0..seed5`, `opt-6seed-120s-parity.json`)**:
   - 기본 `tools/check_native_research.py`: seed 0–5 모두 `max_error_um = 0.0`, `first_pose_ms = null`, `first_event_ms = null`, `mismatched_channels = {}`, `exact = true` (`159.793–164.378 s`, `0.7300–0.7510x`).
   - 최적 `KTVSBM` 빌드: **6개 seed (총 720,000 ms) 모두 `max_error_um = 0.0`, `first_pose_ms = null`, `first_event_ms = null`, `mismatched_channels = {}`, `exact = true`** 달성.
     - Seed 0: `71.7456 s` (`1.67258x`, `597.88 µs/tick`)
     - Seed 1: `72.3984 s` (`1.65749x`, `603.32 µs/tick`)
     - Seed 2: `71.8895 s` (`1.66923x`, `599.08 µs/tick`)
     - Seed 3: `75.7221 s` (`1.58474x`, `631.02 µs/tick`)
     - Seed 4: `74.6832 s` (`1.60679x`, `622.36 µs/tick`)
     - Seed 5: `74.7406 s` (`1.60555x`, `622.84 µs/tick`)
     - 평균 `73.530 s` (`1.6327x` 실시간, `612.75 µs/tick`, 기본 Step 98 대비 **2.20x** 속도 향상).
2. **`SquareLive` (`tools/check_android_square_live.py`, `build_opt/specialized`, `0-0-0-0`)**: `A`/`B`/`blank` 3개 조건 모두 float64 `np.testing.assert_array_equal` 통과 (`sha256`: A `1eee462c9858181e8da0e9e3550200a2270abddab3d5cc0c3fef3e51e42c04e0`, B `bd40e7e39990f1781425bec0507997e035b427ddef8dd88e320451cc5fbbfeec`, blank `2e91973e113f28e2db25cba0cf158b6124d3b991b8c7d8df4219423322204272`).
3. **`IndexedLive` (`tools/check_indexed_live.py`, `build_opt/specialized`)**: 8개 조건(`A+/A/-1`..`B+/B/1`) 모두 float64 71열 및 bilateral cast·odor(`atol=1e-12`) 완전 일치.
4. **기타 호스트 회귀 테스트**: `build_android_host_bridge.py` (`replay exact`), `check_android_bilateral.py` (12조건 스키마 확인), `pytest -q tests/test_mobile_*.py tests/test_android_*.py tests/test_indexed_*.py` **170건 전체 통과**.

### 재현 명령 및 산출물 SHA-256

```sh
export PYTHONHASHSEED=0 PYTHONPATH=tools:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 JAVA_HOME=/Library/Java/JavaVirtualMachines/jdk-17.jdk/Contents/Home
OPT_FLAGS="-DORACLARVA_TEST_FUSED_TENDON -DORACLARVA_TEST_DIRECT_TENDON -DORACLARVA_TEST_TRIPLE_FORCE -DORACLARVA_TEST_ZERO_ROWS -DORACLARVA_TEST_KINEMATICS -DORACLARVA_TEST_TRANSMISSION -DORACLARVA_TEST_VELOCITY -DORACLARVA_SINGLE_TREE -DORACLARVA_TEST_BRAIN_OPT -DORACLARVA_TEST_MAKEM"
# 1) CMake 호스트 최적 라이브러리 빌드 (build_opt/specialized) -> profile_indexed_latency / check_android_kotlin_clock 실행
.venv/bin/python tools/profile_indexed_latency.py data/local/conditioning98/m3_phase2/build_opt/specialized data/local/conditioning98/m3_phase2/opt-indexed-latency.json --case A+/B/1 --warmup-ms 2000
.venv/bin/python tools/check_android_kotlin_clock.py --square-pacing data/local/conditioning98/m3_phase2/build_opt/specialized 0-0-0-0 A data/local/conditioning98/m3_phase2/opt-sync.bin --out data/local/conditioning98/m3_phase2/opt-sync-clock.json
.venv/bin/python tools/check_android_kotlin_clock.py --square-pacing --async-physics data/local/conditioning98/m3_phase2/build_opt/specialized 0-0-0-0 A data/local/conditioning98/m3_phase2/opt-async.bin --out data/local/conditioning98/m3_phase2/opt-async-clock.json
.venv/bin/python tools/check_indexed_live.py data/local/conditioning98/m3_phase2/build_opt/specialized --workers 4
.venv/bin/python tools/check_android_square_live.py data/local/conditioning98/m3_phase2/build_opt/specialized 0-0-0-0 data/local/conditioning98/m3_phase2/build_opt/specialized/series_final
for s in 0 1 2 3 4 5; do .venv/bin/python tools/check_native_research.py data/local/research98/seed$s --steps 120000; done
.venv/bin/python tools/build_android_host_bridge.py
.venv/bin/python tools/check_android_device_inputs.py
.venv/bin/python tools/check_android_bilateral.py
.venv/bin/python -m pytest -q tests/test_mobile_*.py tests/test_android_*.py tests/test_indexed_*.py
```

| 산출물 (`data/local/conditioning98/m3_phase2/`) | SHA-256 |
|---|---|
| `baseline-sync-clock.json` | `0aa36866e31e801357d9193a82ed0846f1967f083311b253b1bda4216cfe3743` |
| `baseline-sync.json` | `25f2e1ff35ca4a41e79e06edeb116cafe4037633ac818b1351ba4aa59570650b` |
| `baseline-async-clock.json` | `d8b502dc06888540fcca32517b4aa2a23c3ab4caab440dc250c4d8b148b547ad` |
| `baseline-async.json` | `3204eaf5fb3bc867c7383ad7139b573fb9fd759bfebdb614c5fd08b06571ba8e` |
| `baseline-indexed-latency.json` | `e5fafcbbf14fec341fbf5131c8d9de927d378a53c2fa80900b1cf918141825c9` |
| `opt-indexed-latency.json` | `e42bbcb276b8aed0ecf92fbbc1a9f8adfbfcd60b271a12abf2d6e8aa075f11e1` |
| `opt-sync-clock.json` | `c799bb8b0e19c58d1de9a2f3ef49797a135654335d299aa6c019a5c1f5ef12cd` |
| `opt-sync.json` | `0439470506210f7f7939c7377329a71569cc0ddb8c6b237db72034033102c489` |
| `opt-async-clock.json` | `dfea6fde2d5631cb157d7d1bf1274d0c51ef62ba2a4b93dbe14ec45d623c8126` |
| `opt-async.json` | `65eb510a3b70fba314db946a863a480380123e8838c7d61d972f2a05b823578d` |
| `opt-6seed-120s-parity.json` | `1c830a8e321e2b728d8cbbfb75bfcf8fe96d9380f88fdf67535dcce35841ed49` |
| `stage-decomposition-10k.json` | `ecccac4c885197764735b29abad56c6fb2e65cf251bc26264f5cca3689900433` |

### 미검증 / 환경 차단 항목 (Android APK 및 실기기)

`tools/check_android_device_inputs.py` 및 `tools/check_android_kotlin_clock.py` 실행 결과 본 호스트 환경에는 `sdk_cmake=false`, `ndk=false`, `adb=false`이며 `indexed_device_missing=["platform","adb","cmake","ninja","ndk","build_tools","MuJoCo 4.1.0 header","arm64-v8a","x86_64"]`가 결여되어 있다. 따라서 **Android APK 조립(Gradle/NDK/MuJoCo-Android `libmujoco.so` 링크), 실기기 OpenGL ES 렌더링 성능, 실단말 JNI 지연 및 60 Hz 페이싱 검증은 차단 상태**로 남아 있으며, 본 보고의 모든 60 Hz/실시간/동등성 검증은 macOS arm64 호스트 JVM/C++ 환경 결과다.

## M4 호스트 평가 가속 브리지 (`--native-accel` / `liboraclarva_m4_accel`)

M4 Wave 1 폐루프 대량 탐색(`preference`, `retention`, `track-d`)을 가속하기 위해 `native/m4_probe_accel.{hpp,cpp}` 및 `tools/export_mobile_accel.py`를 통합했다(`_PREF_TRAIN_CACHE` 4배 캐시, Track D 6워커 병렬 포함).

- **수치 정합성:** 호스트 20초 판독 및 `learning_off` 기준 Python 대비 **`0.0` / `<= 1.14e-13 µm`** 동등성 검증.
- **실행 속도:** `20 s` 학습 선호/유지 프로브에서 **~18x** 호스트 가속(`brain_unified_v34_sm30_gc72_cs10` 6-seed `preference` 전체 28m49s 완료).
- **회귀 테스트:** `tests/test_m5_gate_audit.py` + `tests/test_m4_harness.py` **52 passed** (`0` simulations), Track C 전체 단위/호스트 검사 **170 passed** 유지. Android SDK/NDK/실기기 환경 차단 상태는 동일하게 유지된다.

