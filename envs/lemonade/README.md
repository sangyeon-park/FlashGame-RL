# 레모네이드 팔기 — `lemonade`

https://github.com/user-attachments/assets/9ee0c85f-27e6-401b-a7b3-298fd9f3c154

<sub>한 에피소드 전체 (2분 9초), 원본 게임과 원본 소리. GitHub 첨부 크기(10 MB)에 맞춰 다시 압축했다.</sub>

최고 모델 [`checkpoints/lemonade/best.pt`](../../checkpoints/lemonade/best.pt) (PPO, 4,096,000 step). 학습 중 평가 8판 모두 이야기를 끝까지 보고 14점을 받았다.
위 영상은 한 판 전체(seed 10001, 261결정, 14점)다. 원본 SWF를 Ruffle web에서 실행하고 모델의 마우스 입력을 그대로 넣었다.
엔진과 Ruffle의 프레임별 게임 상태가 에피소드 끝까지 일치했고, 소리는 Ruffle 믹서의 출력이다.

## 게임

gamegogo 한국어판 SWF(SWF 4, 12 fps, 400×360)다. 게임이라기보다 선형 이야기다.

- 장면 14개가 있고, 장면마다 버튼 하나를 누르면 다음 장면으로 넘어간다. 점수나 선택, 변수는 없다.
- 몇몇 버튼은 장면이 멈추기 몇 프레임 전에 화면에 나와 눌린다.
- 마지막 장면의 버튼("처음으로")은 처음으로 돌아간다.

원본 SWF는 gamegogo에서 받는다. 저장소에는 넣지 않는다.

| 위치 | 역할 |
|---|---|
| [`games/lemonade/game.cjs`](../../games/lemonade/game.cjs) | MDP: 행동, 관측, 보상, 종료 |
| [`games/lemonade/bot.cjs`](../../games/lemonade/bot.cjs) | 참고 봇: 장면이 멈췄을 때만 누른다 (263결정, 14점) |
| [`games/kflash/`](../../games/kflash) | 공용 headless AVM1 엔진과 Node worker |
| [`envs/kflash/`](../kflash/README.md) | 한국 Flash 게임 공용 배치 환경·설정·평가 |

## 목표

이야기를 끝까지(마지막 장면이 멈출 때까지) 본다. 버튼이 보이면 누르되, 마지막 장면에서는 장면이 멈출 때까지 기다려야 한다.
버튼이 보이자마자 누르는 정책은 마지막 장면에서 처음으로 돌아가 이야기를 끝내지 못한다.

## MDP

| 항목 | 정의 |
|---|---|
| 상태 | 원본 SWF의 전체 AVM1 실행 상태 |
| 시작 | 로드 뒤 타이틀(6프레임, 정지)에서 시작한다 |
| 행동 | `Discrete(2)`: 대기(6프레임, 0.5초) / 다음(화면의 버튼을 실제 이동·누름·뗌으로 누른다, 3프레임). 버튼이 없으면 다음은 대기와 같다 |
| 전이 | 원본 바이트코드로 진행 |
| 관측 | float32 23차원: 루트 프레임, 재생 중, 장면 정지, 누를 수 있는 버튼과 그 위치, 지난 장면 수, 장면 one-hot 14, 마우스 |
| 보상 | 점수(지난 장면 수, 마지막 장면이 멈추면 +1, 최대 14)의 증가분. 마지막 장면을 일찍 눌러 처음으로 돌아가면 −13 |
| 종료 | 마지막 장면이 멈추면(루트 1,546프레임) `terminated` |
| 잘림 | 600결정 |

에피소드 반환은 항상 마지막 점수와 같다.

## 수정하기

관측과 보상은 [`games/lemonade/game.cjs`](../../games/lemonade/game.cjs)에 있다. 고친 뒤에는 `tests/test_lemonade.py`를 다시 돌린다.

## 실행

```powershell
flashgame-rl train --game lemonade --algorithm ppo --total-timesteps 4096000
flashgame-rl evaluate checkpoints/lemonade/best.pt --output evaluation.json
```

## 더 보기

- [포팅·검증 기록](../../docs/comparisons/lemonade_port_20261109.md)
- [한국 Flash 게임 공용 엔진·환경](../kflash/README.md)
- [환경 전체 구조](../README.md)
