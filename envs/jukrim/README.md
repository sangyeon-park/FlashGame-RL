# 죽림고수 — `jukrim`

https://github.com/user-attachments/assets/9c490a4e-d48f-4922-803c-277a82d4ef1e

<sub>한 에피소드 전체 (16초), 원본 게임과 원본 소리. GitHub 첨부 크기(10 MB)에 맞춰 다시 압축했다.</sub>

최고 모델 [`checkpoints/jukrim/best.pt`](../../checkpoints/jukrim/best.pt) (PPO, 10,240,000 step). 학습 중 평가에서 평균 10.1초를 버텼다
(가만히 있으면 1.7초, 참고 봇은 7–9초).
위 영상은 한 판 전체(seed 10002, 207결정, 13.77초 생존)다. 원본 SWF를 Ruffle web에서 실행하고 모델의 키 입력을 그대로 넣었다.
엔진과 Ruffle의 프레임별 게임 상태가 에피소드 끝까지 일치했고, 소리는 Ruffle 믹서의 출력이다.

## 게임

NHN 한게임의 Flash 게임이다(SWF 7, 30 fps, 550×450). 원형의 대나무 숲 링 안에서 사방에서 날아오는 화살을 방향키(←↑→↓)로 피한다.
한 번 맞으면 끝나고, 버틴 시간(1/100초)이 기록이다. 마우스로는 메뉴 버튼만 누른다.
코드는 AS2 클래스이고 제어 흐름 평탄화와 문자열 암호화로 난독화되어 있다.

원본 SWF는 gamegogo에서, 그림 리소스(`gosu_RES.swf`)는 한게임 서버에서 받는다. 저장소에는 넣지 않는다.

| 위치 | 역할 |
|---|---|
| [`games/jukrim/game.cjs`](../../games/jukrim/game.cjs) | MDP: 행동, 관측, 보상, 종료 |
| [`games/jukrim/bot.cjs`](../../games/jukrim/bot.cjs) | 참고용 규칙 봇 (7–9초) |
| [`games/kflash/`](../../games/kflash) | 공용 headless AVM1 엔진과 Node worker |
| [`envs/kflash/`](../kflash/README.md) | 한국 Flash 게임 공용 배치 환경·설정·평가 |

## 목표

화살에 맞지 않고 최대한 오래 버틴다.

## MDP

| 항목 | 정의 |
|---|---|
| 상태 | 원본 SWF의 전체 AVM1 실행 상태와 난수 상태 (난수 seed = 고정한 시계) |
| 시작 | 타이틀의 게임시작 버튼을 실제로 클릭하고 플레이 상태에서 시작한다 |
| 행동 | `Discrete(9)`: 방향키 조합(없음, 상·하·좌·우, 대각선 4)을 2프레임 누른다. 바뀐 키만 keyDown/keyUp을 보낸다 |
| 전이 | 원본 바이트코드로 2프레임 진행 |
| 관측 | float32 80차원: 플레이어 위치·속도(Verlet 차이, [−2, 2]로 자름)·경과 프레임·레벨, 가장 가까운 화살 12×6(존재, 상대 위치, 속도, 거리), 화살 수, 중심까지 거리 |
| 보상 | 버틴 시간(초) 증가분, 맞으면 −1 |
| 종료 | 맞아서 게임 상태가 플레이가 아니게 되면 `terminated` |
| 잘림 | 5,000결정 |

경기장 가장자리에서 게임이 내부 이전 위치를 수천 px 밖으로 옮겨서, 속도 관측을 [−2, 2]로 자른다(2026-11-16).
최고 모델은 이 변경 **전**에 학습했으므로, 가장자리에서는 지금 환경과 입력이 다를 수 있다.

## 수정하기

관측과 보상은 [`games/jukrim/game.cjs`](../../games/jukrim/game.cjs)에 있다. 고친 뒤에는 `tests/test_jukrim.py`와 Ruffle 대조를 다시 돌린다.

## 실행

```powershell
flashgame-rl train --game jukrim --algorithm ppo --total-timesteps 10240000
flashgame-rl evaluate checkpoints/jukrim/best.pt --output evaluation.json
```

## 더 보기

- [포팅·검증 기록 (이 게임으로 추가한 엔진 기능 포함)](../../docs/comparisons/jukrim_port_20261109.md)
- [한국 Flash 게임 공용 엔진·환경](../kflash/README.md)
- [환경 전체 구조](../README.md)
