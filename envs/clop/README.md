# CLOP — `clop`

https://github.com/user-attachments/assets/3f8847da-0fd4-4fb8-8722-eb808494bb35

<sub>한 에피소드 전체 (44초, 결승까지). GitHub 첨부 크기(10 MB)에 맞춰 다시 압축했다.</sub>

최고 모델 [`checkpoints/clop/best.pt`](../../checkpoints/clop/best.pt) (PPO, `math=web`, 속도 제곱 보상, 29,491,200 step).
코스를 **2,400 업데이트**(물리 40초)에 완주한다(평가 클리어율 1.0). 영상은 원본 SWF를 Ruffle web에서 실행하고 같은 행동열을 넣은 녹화다.
학습 backend와 매 업데이트 비트 단위로 일치하는 것을 확인했다. 소리는 원본 SWF의 효과음으로 재구성했다.

## 게임

Bennett Foddy의 Flash 게임 *CLOP*. QWOP의 말 버전이다. 네 다리를 H/J/K/L 키로 따로 움직여
유니콘을 화면 **왼쪽**으로 몰아 언덕과 물을 지나 결승점까지 간다. 넘어지면(원본 사망 판정) 끝난다.
물리 엔진은 Nape(m10.1-r8), 게임 틀은 Flixel이다.

| backend | 실행 |
|---|---|
| `native` (기본) | 당시 Nape 소스와 SWF에서 추출한 장면·Horse 제어를 Haxe 2.10 C++/hxcpp로 컴파일한 worker. `direct`와 모든 출력이 비트 단위로 같고 약 3.5배 빠르다 |
| `direct` | 같은 Nape 소스를 Node에서 실행. Flash의 수치 계산(역제곱근 근사, float32 재해석, CRT 수학)을 재현 |
| `ruffle` | 공식 SWF 안의 Nape를 Ruffle에서 실행하는 검증 기준 |
| `cuda-nape` 등 | GPU 시험 경로. 현재 CPU보다 느려 기본값이 아니다 |

`math` 설정은 sin/cos 등의 구현을 고른다. `web`은 Ruffle web(Rust libm), 기본값은 Ruffle desktop(Windows UCRT)과 같은 결과를 낸다.
최고 모델은 `web`으로 학습해 Ruffle web에서 그대로 재현된다.
원본 SWF와 추출 코드는 저장소에 없고, `flashgame-rl fetch-clop`이 받아 빌드한다(Windows, Node.js, FFDec/JRE 필요).

| 위치 | 역할 |
|---|---|
| [`games/clop/`](../../games/clop) | 원본 다운로드·빌드, native/direct/ruffle/CUDA 실행기, 검증 도구 |
| [`env.py`](env.py) · [`state.py`](state.py) · [`config.py`](config.py) | 환경 · 관측 이름/순서 · 설정 |
| [`gpu_env.py`](gpu_env.py) | 전체 GPU 시험 환경 |
| [`evaluate.py`](evaluate.py) | 원래 시작 상태에서의 greedy 평가 |

## 목표

- **게임 목표:** 넘어지지 않고 결승점(`body2.x < -7600`)까지 달린다.
- **학습 목표:** 몸통을 왼쪽으로 빠르게 옮긴다. 결승점 도착이 성공 종료다.

## MDP

| 항목 | 정의 |
|---|---|
| 상태 | Nape space 전체(신체 30개, 관절·모터 20개, 접촉·warm-start 캐시), 다리 effector 4개(phase, stand timer), 키 상태, 전방 키 카운터, Lame Horse Mode, 게임 시간 |
| 시작 | 원본 생성자 `new Horse(210,110,space)`, 지형 `piecesofground`. 결정적 |
| 행동 | `Discrete(16)` 키 마스크 `H + 2J + 4K + 8L`. H 왼쪽 앞다리, K 오른쪽 앞다리, J 오른쪽 뒷다리, L 왼쪽 뒷다리. 이전 마스크와 비교해 누름/유지/뗌을 원본 Flixel 입력으로 전달 |
| 전이 | 원본 `PlayState.update`: 시간·키 카운터·Lame Mode·충돌/목표 → `space.step(1/480,17,7)` 8회 → `Horse.update()`(effector와 다음 업데이트의 모터 속도) |
| 관측 | float32 358차원: 신체 30×9(몸통 상대 x, y, 각도, sin/cos, 선속도, 각속도, arbiter 수) + 모터 20×3 + effector 4×3 + 게임·과제 상태 16 |
| 보상 | 최고 모델: `speed_squared` — 몸통 진행 속도 기반 (아래). 기본값은 진행량 `(이전 body2.x − 현재 body2.x)/48` |
| 종료 | 원본 사망 플래그 또는 결승 도착(성공)이면 `terminated` |
| 잘림 | 18,000 업데이트(물리 300초) |
| 1 step | 게임 업데이트 1회 = 물리 1/60초 |

- 입력의 모터 효과는 **다음** 업데이트의 물리에 반영된다(원본 순서).
- 전방 키를 오래 누르면(카운터 > 100, 연속 > 5) 뒷다리 모터가 꺼지는 원본 Lame Horse Mode 분기를 유지한다.
- 관측은 Nape의 모든 캐시를 담지 않는다. 완전한 상태 스냅샷이 아니다.

**보상(`speed_squared`)**: 업데이트당 진행량 `p = (이전 body2.x − 현재 body2.x)/48`로

```text
reward = clip(p / target_speed, 0, 1) ** 2      # target_speed = 0.1447 (최고 모델)
```

QWOP `humanoid+speed`의 속도 항만 쓴 것이다. 뒤로 가면 0이고 목표 속도에서 1로 포화한다.
에피소드 합이 거리인 `progress` 보상과 달리, 느리게 오래 버티는 정책보다 빠른 정책을 고른다([`env.py`](env.py)).

## 수정하기

- **State:** [`state.py`](state.py)의 `FEATURES`가 358개 관측의 정확한 이름과 순서다.
- **Reward:** `reward_mode`(`configs/games/clop_*.json`)로 고른다. 새 보상은 backend 보상 코드에 모드를 추가한다.

## 실행

```powershell
flashgame-rl fetch-clop
flashgame-rl train --game clop --algorithm ppo --env-config configs/games/clop_env.json --total-timesteps 30000000
flashgame-rl evaluate checkpoints/clop/best.pt --output evaluation.json
# 원본 게임 녹화 (Ruffle, 비트 단위 대조)
python -m tools.benchmark.record_clop_ruffle --help
```

## 더 보기

- [MDP 상세: 원작 보존 범위, 관측, 검증](../../docs/mdp/clop.md)
- [native 실행: 원인 진단·비트 단위 대조·처리량](../../docs/comparisons/clop_native_20261030.md)
- [환경 전체 구조](../README.md)
