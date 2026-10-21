# LYiHub QWOP 물리 구현과 원본 동일성 조사

후속 검증: 현재 원본 Flash direct 환경이 준비된 뒤 배포 DLL과 같은 입력을 직접 재생하여 **동일하지 않음**을 확인했다. O 고정 실패는 Flash 56/DLL58프레임, QO 고정은 Flash43/DLL300프레임 내 실패 없음이었다. Flash51.1333초 완주 tape는 DLL에서257프레임·4.80452m에 실패했다. 아래는 당시 HTML5 비교와 Flash 정적 대조의 역사적 기록이며, 최신 Flash 동적 검증은 `qwop_lyihub_vs_current_flash_20261020.md` 및 `measurements/qwop_lyihub_vs_flash_20261020/comparison.json`을 참조한다.

조사일: 2026-10-20 (Asia/Seoul). 대상 커밋: `a8b29747c03e297f115975f60b8ba11157a1634f`.

## 판단

- **공식 HTML5 QWOP과 동일한 환경은 아니다.** 초기 자세와 같은 키 입력에 대한 궤적·실패 프레임이 다르다.
- **Flash 원작의 설정을 참고한 구현일 가능성은 높다.** DLL이 공개 API로 반환한 몸통·머리·양발의 초기 위치가 공식 Flash SWF의 배치 좌표와 부동소수점 출력 정밀도 범위에서 일치한다.
- **Flash 원작과 물리 계산까지 완전히 동일하다는 확인은 할 수 없다.** 핵심 코드가 공개되지 않았고, 이번에는 원본 Flash 런타임과 DLL의 프레임별 동역학 대조를 수행하지 않았다. 초기 위치 일치는 솔버·접촉·관절·종료 판정의 동일성 증명이 아니다.

## 공개된 구현 구조

```text
Python RunningGameEnv / VectorRunningGameEnv
    → pybind11 _running_env
    → C++ TrainingEnv
    → PhysicsBackend (LoadLibraryExW / GetProcAddress)
    → running_physics.dll
       rg_create / rg_reset / rg_step / rg_read_frame / rg_destroy
```

`TrainingEnv::stepAction()`은 `backend_.step(actionMask(action))`을 한 번 호출하고, 그 직후 상태를 읽는다. 공개 소스가 힘 적분이나 충돌 해석을 직접 구현하는 구조는 아니다.

확인할 수 있는 내용:

| 항목 | 공개 계약·코드 내용 |
|---|---|
| 행동 | Q=1, W=2, O=4, P=8인 4비트 마스크, 총 16개 조합 |
| 스텝 | 행동 하나당 물리 스텝 하나 |
| 물리 시간 간격 | 문서상 0.04 |
| 경기 시간 | 문서상 프레임 수 / 30; DLL 1스텝 출력에서도 약 0.0333333 확인 |
| 신체 상태 | 12개 채널, 각 x/y/각도(도)/선속도 x/y |
| 좌표 | 기준좌표 40 = 물리좌표 1, 기준좌표 400 = 경기 거리 1m |
| 추가 상태 | 점수, 시간, 발 접지, 실패, 점프·착지, 허들·멀리뛰기 상태 등 |
| 학습용 관측 | 일반·멀리뛰기 68차원, 허들 66차원 |
| 공개 C++의 역할 | 관측 포장, 보상, 시간 제한, Gym 종료·중단 결과 |
| 비공개 영역 | 신체 형상, 관절, fixture 필터, 충돌 해석, 게임 실패 로직 |

Box2D 관련 사용 고지는 있지만, DLL 내부의 정확한 Box2D 버전·포팅 방식·적분 및 반복 계산 순서·수치 정밀도는 공개 소스로 확인할 수 없다. ABI에 `float`가 사용된다는 사실만으로 내부 연산도 모두 `float`라고 단정하지 않는다.

100m 외에 110m 허들, 30m 도움닫기 멀리뛰기 모드가 있다. 공개 학습 규칙은 100m·허들에 120초, 멀리뛰기에 45초 제한을 둔다. 이는 RL 환경의 규칙이며 원작 물리와 구분해야 한다.

주요 소스:

- [physics-backend-abi.md](https://github.com/LYiHub/QWOP_rl_training_public/blob/a8b29747c03e297f115975f60b8ba11157a1634f/docs/physics-backend-abi.md)
- [physics_backend_api.h](https://github.com/LYiHub/QWOP_rl_training_public/blob/a8b29747c03e297f115975f60b8ba11157a1634f/src/physics_backend_api.h)
- [physics_backend_loader.cpp](https://github.com/LYiHub/QWOP_rl_training_public/blob/a8b29747c03e297f115975f60b8ba11157a1634f/src/physics_backend_loader.cpp)
- [training_env.cpp](https://github.com/LYiHub/QWOP_rl_training_public/blob/a8b29747c03e297f115975f60b8ba11157a1634f/src/training_env.cpp)
- [course_rules.cpp](https://github.com/LYiHub/QWOP_rl_training_public/blob/a8b29747c03e297f115975f60b8ba11157a1634f/src/course_rules.cpp)
- [THIRD_PARTY_NOTICES.md](https://github.com/LYiHub/QWOP_rl_training_public/blob/a8b29747c03e297f115975f60b8ba11157a1634f/THIRD_PARTY_NOTICES.md)

## HTML5판과의 실행 비교

공식 사이트에서 JavaScript와 assetbundle을 새로 내려받아 현재 작업공간의 원본 보존본과 SHA-256이 같은지 확인했다. 기존 `games/qwop/runtimes/engine.cjs`는 원본 Main/Box2D를 실행하고 표시·음향 서비스를 대체하는 어댑터다. 이번 비교에서는 보상을 수정하는 `prepareRun` 경로를 호출하지 않고 `createGame()`을 직접 사용했다.

DLL은 공개된 C ABI를 Python ctypes로 호출했다. DLL 디컴파일·디스어셈블이나 패치는 수행하지 않았다. 모드는 `classic_100m`, 매 스텝 동일한 키 마스크를 양쪽에 넣었다. 각 사례는 초기 상태에서 시작해 최대 300프레임, 또는 각 엔진의 첫 실패까지만 실행했다. HTML5 어댑터의 기존 물리 스텝·키 우선순위·실패 테스트도 통과했다.

### 초기 상태

좌표는 DLL 문서의 기준좌표에 맞춰 HTML5 물리좌표에 40을 곱했다. 속도는 양쪽 초기값 0이다.

| 초기값 | DLL | 공식 HTML5 |
|---|---:|---:|
| 몸통 x | 101.000000 | 100.446905 |
| 몸통 y | -77.050003 | -74.838070 |
| 몸통 각도(도) | -71.680000 | -71.702787 |
| 오른발 x | -38.700001 | -45.018971 |
| 오른발 y | 310.899994 | 302.687727 |
| 오른발 각도(도) | 42.959995 | 33.790790 |

초기 상태 차이가 존재하므로 다음의 동작 차이에서 솔버만의 영향을 분리할 수는 없다. 그러나 배포 환경 전체가 공식 HTML5 게임과 같은 전이를 제공한다는 주장에는 반례가 된다.

### 동일 입력의 첫 실패 프레임

| 입력 시퀀스 | DLL | 공식 HTML5 |
|---|---:|---:|
| O 계속 유지 | 58 | 48 |
| Q+O 계속 유지 | 300프레임 내 실패 없음 | 82 |
| Q+O와 W+P를 10프레임마다 교대 | 300프레임 내 실패 없음 | 41 |

입력 없음, Q, W, P, W+P도 검사했다. 두 엔진 모두 300프레임 내 실패는 없었지만 궤적은 달랐다. 예를 들어 입력 없이 30프레임 진행한 몸통 y는 DLL -59.100948, HTML5 -43.683886이다. 제한된 시퀀스의 비교이며 정책 성공률이나 일반적인 난이도 차이의 추정은 아니다.

## Flash 원작과의 정적 대조

원작자는 2016년에 HTML5로 갱신했다고 설명한다. 따라서 HTML5와 다르다는 사실만으로 Flash 원작과도 다르다고 결론내리면 안 된다.

- [원작자 설명](https://foddy.net/blog/2010/10/qwop/)
- [공식 Flash 파일](https://www.foddy.net/athletics.swf)

공식 SWF를 FFDec로 XML 및 ActionScript로 내보내 확인했다.

- `DemoView1`은 중력 y=10, 반복 횟수=5, world scale=40, timeStep=0.04를 설정한다. `wck.World`의 기본 timeStep=0.025는 실제 게임 설정으로 덮어써진다.
- SWF 프레임레이트는 30이다.
- `wck.Body.create()`는 표시 객체의 x/y를 scale로 나누고 rotation을 라디안으로 변환해 Box2D 초기 몸체를 만든다.
- SWF 배치 행렬에서 몸통 위치 `(101, -77.05)`, 머리 `(155.85, -227.15)`, 왼발 `(150.5, 324.05)`, 오른발 `(-38.7, 310.9)`를 확인했다. DLL의 해당 4개 채널 위치와 거의 일치한다.
- SWF 배치 행렬에서 추출한 각도는 몸통 약 -71.676545도, 오른발 약 42.961532도이며 DLL 공개 출력은 각각 약 -71.680000도, 42.959995도이다. 이 차이를 곧바로 내부 물리 설정 차이로 단정하지 않는다.

이 결과는 Flash판을 참고했다는 추론을 지지한다. 다만 DLL의 Box2D 버전, 질량·관성·형상, 관절 모터·스프링, 충돌 필터·콜백, 계산 순서 및 종료 처리는 비공개다. Flash 런타임과의 동적 동일성은 미검증이다.

## 제작자가 보장하는 동일성의 범위

README는 배포 DLL로 만든 리플레이가 **제작자의 `run.lyihub.com` 사이트**와 같은 물리를 쓰도록 보장한다고 설명한다. 원작자의 `foddy.net` 게임과 완전히 동일하다는 보장은 아니다. 자체 사이트도 QWOP 기반 2차 창작이라고 명시한다.

- [README](https://github.com/LYiHub/QWOP_rl_training_public/blob/a8b29747c03e297f115975f60b8ba11157a1634f/README.md)
- [자체 사이트](https://run.lyihub.com/)

따라서 이 저장소에서 학습한 기록을 원작 QWOP의 기록으로 간주하거나, 현재 작업공간의 HTML5 환경에 정책이 그대로 전이된다고 가정해서는 안 된다. 원작 실행에서 별도 확인이 필요하다.

## 증거와 재현

- [전체 측정 JSON](artifacts/qwop_lyihub_20261020/comparison.json): 출처, SHA-256, Flash 배치 행렬, 입력별 전 프레임의 API 상태.
- [비교 스크립트](artifacts/qwop_lyihub_20261020/compare.py), [HTML5 실행 스크립트](artifacts/qwop_lyihub_20261020/official_trace.cjs), [입력 시퀀스](artifacts/qwop_lyihub_20261020/action_cases.json).
- 조사용 checkout과 원본 다운로드·Flash 추출 파일: `C:\Users\tkddu\AppData\Local\Temp\qwop-lyihub-review-20261020`.

스크립트 실행에는 checkout의 배포 DLL, `official-QWOP.min.js`, `official-legacy-assetbundle.parcel`, `official-athletics.swf`, FFDec로 만든 `official-athletics.xml`, 작업공간의 기존 HTML5 어댑터가 필요하다. `compare.py --checkout <조사용 checkout> --workspace <작업공간> --node <node.exe>`로 실행한다. 원본 자산과 비공개 DLL은 이 증거 폴더로 복제하지 않았다.

검사한 DLL SHA-256: `7e4efccb76fd157321bb9e41bbf643ad501e37c205aed0198fb60b89159964be`.

검사한 공식 HTML5 JS SHA-256: `da9b65116d3a2ce36e8a6617ae2c9d16da8519b9ed38ae3d4ff31d7cef5b1e21`.

검사한 공식 Flash SWF SHA-256: `7ee17224e0e3377f79c5ffc49e8a95f66e700bcba6a427ea79b8b8d108d70e1f`.
