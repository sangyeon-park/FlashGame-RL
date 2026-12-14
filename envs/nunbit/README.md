# 눈빛보내기 — `nunbit`

https://github.com/user-attachments/assets/acf4e307-e391-407c-a584-3bcade8454ab

<sub>한 에피소드 전체 (2분 3초), 원본 게임과 원본 소리. GitHub 첨부 크기(10 MB)에 맞춰 다시 압축했다.</sub>

최고 모델 [`checkpoints/nunbit/best.pt`](../../checkpoints/nunbit/best.pt) (PPO, 4,096,000 step). 학습 중 평가 성공률 1.0, 평균 117,323점
(참고 봇은 약 2만–2.5만 점).
위 영상은 한 판 전체(seed 10001, 1,050결정, 116,827점)다. 원본 SWF를 Ruffle web에서 실행하고 모델의 마우스 입력을 그대로 넣었다.
엔진과 Ruffle의 프레임별 게임 상태가 에피소드 끝까지 일치했고, 소리는 Ruffle 믹서의 출력이다.

## 게임

일본 쇼크웨이브 계열 학교 연애 게임의 한국어판이다(SWF 8, 18 fps, 600×300). 마우스로만 조작한다.

- 복도를 걷는 주인공이 남학생에게 눈빛(빔)을 쏴서 게이지를 100까지 채우면 남학생이 쓰러지며 하트를 떨어뜨린다.
  하트 위를 지나가야 점수와 사랑을 얻는다. 하트는 6등급(500–25,000점)이다.
- 빔을 쏘는 동안은 프레임마다 점수 +1, 사랑 −2.5다. 사랑이 0이 되면 게임 오버다.
- 같은 남학생을 노리는 라이벌과는 연타 대결이 붙고, 이기면 하트 등급이 올라간다.
- 빔을 쏘다가 선생님 눈에 띄면 벌을 받는다. 계단 버튼으로 층을 옮긴다.
- 시계(1,620프레임)가 다 돌면 남은 사랑이 5당 25점으로 바뀐다.
- `random()`을 쓴다. Ruffle과 같은 방식으로 페이지 시계에서 seed를 정한다(환경 seed = 시계 값).

원본 SWF는 gamegogo에서 받는다. 저장소에는 넣지 않는다.

| 위치 | 역할 |
|---|---|
| [`games/nunbit/game.cjs`](../../games/nunbit/game.cjs) | MDP: 행동, 관측, 보상, 종료 |
| [`games/nunbit/bot.cjs`](../../games/nunbit/bot.cjs) | 참고용 규칙 봇 (19,857–25,281점) |
| [`games/kflash/`](../../games/kflash) | 공용 headless AVM1 엔진과 Node worker |
| [`envs/kflash/`](../kflash/README.md) | 한국 Flash 게임 공용 배치 환경·설정·평가 |

## 목표

게임 오버 없이 시간을 다 쓰고 높은 점수를 얻는다. 높은 점수는 라이벌을 이긴 뒤 나오는 높은 등급 하트에서 나온다.

## MDP

| 항목 | 정의 |
|---|---|
| 상태 | 원본 SWF의 전체 AVM1 실행 상태와 난수 상태 |
| 시작 | 프리로더 → 타이틀의 시작 버튼 → 설명 화면의 시작 버튼을 실제 클릭으로 진행하고 플레이 화면에서 시작한다 |
| 행동 | `Discrete(12)`, 모두 실제 마우스 이벤트: 버튼 떼기 / 주인공 기준 포인터 이동 5단계(−300/−100/0/+100/+300 px: 멈춤·걷기·달리기) / 가까운 남학생 1–3 조준 후 누르기 / 연타(누름·뗌) / 계단 위·아래 |
| 전이 | 결정 하나에 2프레임, 원본 바이트코드로 진행 |
| 관측 | float32 96차원: 시계·사랑·점수(log)·스크롤 속도·남은 인원·라이벌 빔 수·층·상태 플래그 15개·주인공, 가까운 남학생 4×8, 라이벌 3×4, 선생님 2×4, 주울 수 있는 하트 2×4, 계단 버튼 2, 마우스 4 |
| 보상 | 점수 증가/1000 (에피소드 합 = 최종 점수/1000, 남은 사랑의 환산 포함) |
| 종료 | 시간이 다 되고 점수 환산이 끝나면(성공) 또는 게임 오버면 `terminated` |
| 잘림 | 2,000결정 (한 판은 약 1,000결정) |

남학생의 잠금은 rollOver에서만 일어나고, 누른 채 움직이면 dragOver가 된다. 그래서 조준 행동은 잠기지 않은 채 버튼이 눌려 있으면 먼저 뗀다.

## 수정하기

관측, 보상, 조준 좌표 계산은 [`games/nunbit/game.cjs`](../../games/nunbit/game.cjs)에 있다. 고친 뒤에는 `tests/test_nunbit.py`와 Ruffle 대조를 다시 돌린다.

## 실행

```powershell
flashgame-rl train --game nunbit --algorithm ppo --total-timesteps 10240000
flashgame-rl evaluate checkpoints/nunbit/best.pt --output evaluation.json
```

## 더 보기

- [포팅·검증 기록 (이 게임으로 고친 엔진 결함 포함)](../../docs/comparisons/nunbit_port_20261109.md)
- [한국 Flash 게임 공용 엔진·환경](../kflash/README.md)
- [환경 전체 구조](../README.md)
