# The Fancy Pants Adventures: World 1 — `fancypants`

https://github.com/user-attachments/assets/f7b245cc-44d7-4fa6-aa8f-459abaee714e

<sub>한 에피소드 전체 (3분 4초), 원본 게임과 원본 소리. GitHub 첨부 크기(10 MB)에 맞춰 다시 압축했다.</sub>

최고 모델 [`checkpoints/fancypants/best.pt`](../../checkpoints/fancypants/best.pt)
(PPO + RND 탐험 보너스, CNN 정책 `fancypants_cnn`, route 보상, γ 0.999, 32,768,000 step).
학습 중 평가 최고값은 경로 진행도 3.21이다. Level 1 → Bonus 2 → Level 2를 지나 **Bonus 4까지 가지만 World 1은 아직 깨지 못했다.**
영상은 행동을 샘플링한 한 판(torch seed 5, 진행도 3.28, 5,517프레임)을 원본 SWF로 Ruffle web에서 재생한 것이다.
엔진 trace가 모든 프레임에서 일치했다. 소리는 Ruffle web 믹서의 출력이다.

## 게임

Brad Borne의 Flash 플랫폼 게임 *The Fancy Pants Adventures: World 1*(Newgrounds). 막대 인간 Fancy Pants Man을 달리고 뛰게 해서
지형을 따라 출구 문·파이프·상자로 다음 구역에 들어간다.

- ←/→ 달리기, S 점프, ↑ 문 들어가기, ↓ 웅크리기/구르기. 속도를 붙이면 경사로와 고리를 탈 수 있다.
- 거미·쥐·새 같은 적을 밟거나 피한다. 체력과 목숨이 있고, 목숨이 다 떨어지면 게임 오버다.
- World 1의 경로: Level 1 → (문/상자) Bonus 2·3 → Level 2 → (꼭대기 문) Bonus 4 → (파이프) Level 3 → (상자) Bonus 9의 펭귄 보스.
  펭귄을 쓰러뜨리면 클리어다.

SWF8이고 바이트코드가 난독화되어 있다. Dad 'n Me용 headless AVM1 엔진을 복사해 난독화 코드를 바이트 단위로 해석하도록 고쳤다.
원본 코드는 바꾸지 않고(키 입력 연결만 harness가 넣는다), Ruffle web과 프레임 단위로 대조했다.
원본은 SWF 헤더상 60 fps지만 Flash Player에서는 게임이 직접 30 fps로 맞추므로 30 fps로 돌린다.
Ruffle은 AVM1 `random()`을 `new Date()`로 seed하므로 재현할 때 시계를 고정한다(환경 seed = Ruffle 시계 ms).

| 위치 | 역할 |
|---|---|
| [`games/fancypants/engine/`](../../games/fancypants/engine) | headless AVM1 엔진 |
| [`games/fancypants/env_core.cjs`](../../games/fancypants/env_core.cjs) | MDP 정의(관측·행동·보상·구역) |
| [`games/fancypants/nav.cjs`](../../games/fancypants/nav.cjs) | 구역별 출구까지의 경로 거리장 |
| [`env.py`](env.py) · [`config.py`](config.py) · [`evaluate.py`](evaluate.py) | 배치 환경 · 과제 설정 · 평가 |
| [`models/fancypants.py`](../../models/fancypants.py) · [`algorithms/intrinsic.py`](../../algorithms/intrinsic.py) | 지형 격자 CNN 정책 · RND/ICM 탐험 보너스 |

## 목표

- **게임 목표:** World 1의 펭귄 보스를 쓰러뜨린다.
- **학습 목표:** 경로를 따라 다음 구역으로 계속 나아가고 펭귄을 처치한다. 진행도는 `구역 순위 + 구역 안 진행 비율`이다.

## MDP

| 항목 | 정의 |
|---|---|
| 상태 | 원본 SWF의 전체 AVM1 실행 상태. 난수 seed는 고정한 시계에서 나온다 |
| 시작 | 매 에피소드 실제 메뉴를 고정 키 스크립트로 통과(타이틀 → 메뉴 → 시간 제한 Level 1 문) |
| 행동 | `Discrete(18)`: {없음, ←, →} × {없음, ↑(문), ↓(웅크리기/구르기)} × {없음, 점프}. 결정 하나를 2프레임 유지 |
| 전이 | 원본 바이트코드로 2프레임 진행 (30 fps) |
| 관측 | float32 1,127차원 (아래) |
| 보상 | route 보상 (아래) |
| 종료 | 펭귄 처치(성공) 또는 게임 오버면 `terminated` |
| 잘림 | 9,000결정(10분), 또는 450결정(30초) 동안 구역 최단 경로 거리를 16 px 이상 줄이지 못하면 `truncated` |

**관측 1,127:**

| 묶음 | 차원 | 내용 |
|---|---:|---|
| 전역 | 42 | 구역 one-hot 12 + 구역 밖 1, 최고 경로 순위·목숨·체력·경과, 가장 가까운 출구의 방향/거리 5, 펭귄 체력·프레임, 게임 프레임 카운터, 출구까지의 경로 거리, 캐릭터 주변 8방향 × 2반경(64, 192 px)의 경로 거리 변화 탐침 16 |
| 캐릭터 | 40 | 위치·속도·회전·방향·무적·땅/발판 접촉·피격 등 16, 애니메이션 라벨 23 one-hot, 라벨 안 프레임 |
| 적 | 8×10 | 가까운 적 8마리: 상대 위치·속도·상태, 종류(거미·쥐·새·펭귄) |
| 움직이는 물체 | 4×5 | 움직이는 벽/발판, 점프대 |
| 지형 격자 | 3×21×15 | 캐릭터 주변 32 px 칸의 땅·벽·발판 (구역마다 원본 모양 판정으로 미리 래스터화) |

CNN 정책은 지형 격자를 합성곱으로, 나머지를 MLP로 읽는다.

**보상(`route`):**

| 사건 | 보상 |
|---|---:|
| 같은 구역에서 출구까지의 경로 거리 감소 1 px | +0.001 (퍼텐셜 차: 멀어지면 같은 만큼 −) |
| 새 구역 진입 | +1 |
| 펭귄 타격 / 처치 | +1 / +5 |
| 체력 1 감소 | −0.01 |
| 목숨 감소 / 게임 오버 | −1 / −1 |
| 결정마다 | −0.0005 |

경로 거리는 직선 거리가 아니라 [`nav.cjs`](../../games/fancypants/nav.cjs)가 지형에서 계산한 출구까지의 최단 경로다.
직선 거리로는 Level 1의 고리 구간(되돌아 돌아가야 함)에 갇혔다. 원본 지형에서 실제로 오를 수 없는 벽, 래스터에 없는 스프링 궤적 등은
구역 설정(`noClimb`, `routes`)으로 고쳤다. 최고 모델은 여기에 RND 탐험 보너스(계수 0.005)를 더했다.
남은 막힘(Bonus 4의 바닥 없는 구덩이를 건너는 움직이는 발판)의 원인 분석은 포팅 문서 13.5절에 있다.

## 수정하기

- **관측·보상·구역:** [`games/fancypants/env_core.cjs`](../../games/fancypants/env_core.cjs)의 `REWARD`, `AREAS`, `observation`.
- **보상 모드:** [`config.py`](config.py)의 `reward_mode`(`route`, `explore`, `route_explore`, `route_count`), `stall_steps`.
- 엔진을 바꾼 뒤에는 `tests.test_fancypants`와 `tools/benchmark/verify_fancypants_ruffle.py`로 Ruffle 대조를 다시 한다.

## 실행

```powershell
flashgame-rl train --game fancypants --algorithm ppo --total-timesteps 40000000
python -m tools.benchmark.eval_fancypants --help
python -m tools.benchmark.record_fancypants_ruffle --help   # 원본 게임 녹화
```

## 더 보기

- [포팅·검증·학습 기록 (거리장 수정, RND/ICM 비교 포함)](../../docs/comparisons/fancypants_port_20261102.md)
- [환경 전체 구조](../README.md)
