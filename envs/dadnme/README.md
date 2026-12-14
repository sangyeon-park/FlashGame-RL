# Dad 'n Me — `dadnme`

https://github.com/user-attachments/assets/4685daab-6d97-453b-aa8a-3d2ba488b690

<sub>한 에피소드 전체 (3분 35초, 클리어까지), 원본 게임과 원본 소리. GitHub 첨부 크기(10 MB)에 맞추려고 45 fps를 22.5 fps로 줄여 다시 압축했다.</sub>

최고 모델 [`checkpoints/dadnme/best.pt`](../../checkpoints/dadnme/best.pt) (PPO, 보상 `combo_v5`, 말 적 포함, 시작부 사다리 보상, 12,288,000 step).
greedy 10판 중 **8판을 클리어**했고(203–227초), 콤보 계열 8가지를 섞어 쓴다.
영상은 그중 한 판(seed 10009, 215초)을 원본 SWF로 Ruffle web에서 재생한 것이다. 엔진 trace가 9,692프레임 전부에서 일치했다.
소리는 Ruffle의 믹서 출력을 이상적인 시계로 받은 것이다.

## 게임

Newgrounds의 Flash 횡스크롤 격투 게임 *Dad 'n Me*. 아빠를 움직여 동네 아이들과 어른들을 때리고 던지며 오른쪽으로 나아간다.

- 방향키 8방향 이동과 대시, A(주먹), S(발차기/칼), A+S(어퍼컷).
- 버튼 순서에 따라 콤보가 나온다(예: A·A·S 슬램, A·S·A 칼, A 네 번 뒤 S 세 번 저글, 대시 중 S 공중 공격, 밟기).
- 구간마다 적을 정해진 수만큼 쓰러뜨리면 화살표가 나오고 다음 체크포인트로 스크롤된다. 마지막 보스를 이기면 클리어다.
- 체력이 다 떨어지면 끝난다. 게임은 45 fps다.

원본 SWF(AS1/SWF6)의 바이트코드를 그대로 실행하는 **headless AVM1 엔진**을 직접 만들어 학습한다.
엔진은 Ruffle(cac5c99)의 프레임 순서·액션 큐·타임라인 규칙을 한 줄씩 옮겼고, Ruffle web과 프레임 단위로 대조했다.
같은 C++ 코어가 CPU(native)와 CUDA에서 돈다. 원본 SWF는 저장소에 없다.

| 위치 | 역할 |
|---|---|
| [`games/dadnme/`](../../games/dadnme) | SWF 파서, AVM1 인터프리터, 무비클립/플레이어, Ruffle 대조 harness, native/CUDA 코어 |
| [`games/dadnme/env_core.cjs`](../../games/dadnme/env_core.cjs) | MDP 정의(관측·행동·기본 보상)의 기준 구현 |
| [`games/dadnme/combo_reward.py`](../../games/dadnme/combo_reward.py) | 콤보 인식과 콤보 보상, 추가 관측 |
| [`env.py`](env.py) · [`config.py`](config.py) · [`evaluate.py`](evaluate.py) | 배치 환경 · 과제 설정 · 평가 |

## 목표

- **게임 목표:** 죽지 않고 모든 구간과 보스를 지나 레벨을 클리어한다.
- **학습 목표:** 클리어하면서 한 가지 공격만 반복하지 않고 **여러 콤보를 고루** 쓴다.
  기본 보상(`base_v1`)만 주면 한 가지 공격으로 몰리기 때문에, 최고 모델은 콤보 다양성 보상 `combo_v5`를 더했다.

## MDP

| 항목 | 정의 |
|---|---|
| 상태 | 원본 SWF의 전체 AVM1 실행 상태(무비클립 트리, 변수, 타이머, 난수). 난수는 Flash `AvmRng`를 seed로 고정 |
| 시작 | 원본 preload를 기다려 루트 프레임 3(게임 시작)으로 들어간다. 상태를 주입하지 않는다 |
| 행동 | `Discrete(36)`: 방향 9(없음, 8방향) × 버튼 4(없음, A, S, A+S). 결정 하나를 `action_repeat=2`프레임 유지 |
| 전이 | 원본 바이트코드로 2프레임 진행(45 fps) |
| 관측 | float32 389차원 = 게임 256 + 콤보 133 |
| 보상 | 기본 보상 + 콤보 보상 (아래) |
| 종료 | 클리어(루트 프레임 5, 성공) 또는 사망·게임오버면 `terminated` |
| 잘림 | 20,000결정 |

**게임 관측 256:** 전역 10(체크포인트, 남은 처치 수, 콤보 수, 경계까지 거리, 화살표, 살아 있는 적 수, 보스 여부, 경과),
아빠 66(위치·체력·방향·속도 27, 애니메이션 라벨 38개 one-hot 등), 가까운 적 6×27(상대 위치·체력·상태 그룹 등),
주울 수 있는 물건 3×6. 값은 ±10으로 자른다.

**기본 보상:**

| 사건 | 보상 |
|---|---:|
| 새 체크포인트 | +1 |
| 적 처치 | +0.25 |
| 적에게 준 피해 1 | +0.005 |
| 새로 스크롤한 1 px | +0.0005 |
| 받은 피해 1 | −0.005 |
| 결정마다 | −0.0005 |
| 사망 | −1 |
| 클리어 | +5 |

**콤보 보상(`combo_v5`):** 피해 10 이상인 콤보가 인식될 때마다 `2 × min(gap, 9) / 9`를 준다.
`gap`은 같은 계열을 마지막으로 쓴 뒤 다른 콤보를 몇 번 썼는지다. 한 계열만 반복하면 1/9만 받고 9계열을 돌려 쓰면 매번 전부 받는다.
최고 모델은 여기에 길이 가중 0.5(긴 콤보를 쪼개지 않게), 클리어 보너스 30, 시작부 사다리 보상(저글·칼 루프의 앞부분에 부분 점수)을 더했다.
말(spring horse) 안에 숨은 아이를 때려야 체크포인트 1을 넘을 수 있어서, 말을 적 칸으로 보이고 때리면 적 피해 20으로 보상한다(`horse_enemy`).
콤보 계열은 `aas_slam`, `asa_knife`, `aaaasss_juggle`, `aaas_punch_loop`, `aaasasa_knife_loop`, `dash_s_air`, `uppercut`, `stomp`, `dash_a_slam` 9가지다.

## 수정하기

- **관측·기본 보상:** [`games/dadnme/env_core.cjs`](../../games/dadnme/env_core.cjs)의 `observation()`과 `REWARD`.
  native/CUDA 코어(`games/dadnme/native/`)도 같은 정의를 쓰므로 함께 바꾸고 대조 테스트를 다시 돌린다.
- **콤보 보상:** [`config.py`](config.py)의 `combo_*` 옵션과 [`combo_reward.py`](../../games/dadnme/combo_reward.py). `combo_stage`로 학습 중간에 한 번 옵션을 바꿀 수 있다.

## 실행

```powershell
flashgame-rl train --game dadnme --algorithm ppo --total-timesteps 40000000
flashgame-rl evaluate checkpoints/dadnme/best.pt --output evaluation.json
python -m tools.benchmark.record_dadnme_ruffle --help   # 원본 게임 녹화
```

## 더 보기

- [콤보 다양성 보상 v2→v5 설계와 실험](../../docs/plans/dadnme_combo_variety_reward.md)
- [최고 모델 10판 평가](../../docs/comparisons/dadnme_best_ten_20261101.md) · [backend 비교](../../docs/comparisons/dadnme_backends_20261101.md)
- [환경 전체 구조](../README.md)
