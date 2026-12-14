# 슈의 라면가게 — `ramen`

https://github.com/user-attachments/assets/fc43d96e-2be5-434a-a380-b3a39a0a817f

<sub>한 에피소드 전체 (1분 44초), 원본 게임과 원본 소리. GitHub 첨부 크기(10 MB)에 맞춰 다시 압축했다.</sub>

최고 모델 [`checkpoints/ramen/best.pt`](../../checkpoints/ramen/best.pt) (PPO, 8,192,000 step). 학습 중 평가에서 8판 모두 이겼고 평균 15,000원을 벌었다.
위 영상은 그중 한 판 전체(seed 10001, 344결정, 15,000원으로 승리)다. 원본 SWF를 Ruffle web에서 실행하고 모델의 마우스 입력을 그대로 넣었다.
엔진과 Ruffle의 프레임별 게임 상태가 에피소드 끝까지 일치했고, 소리는 Ruffle 믹서의 출력이다.

## 게임

아이브라보 슈게임 시리즈(2004)의 마우스 요리 게임이다(SWF 6, 12 fps, 500×400).

- 주전자로 냄비에 물을 붓고 라면과 스프를 넣는다. 물이 끓으면 계란과 파를 넣는다.
- 다 된 냄비를 쟁반으로 끌어 손님에게 낸다. 덜 익히거나 넘치거나 태우면 돈을 받지 못한다.
- 타이머 막대(약 1,111프레임)가 다 줄기 전에 10,000원을 모으면 이긴다.
- 난수를 쓰지 않는다. 같은 마우스 입력이면 결과가 항상 같다.

원본 SWF는 플래시아크 아카이브에서 받는다. 저장소에는 넣지 않는다.

| 위치 | 역할 |
|---|---|
| [`games/ramen/game.cjs`](../../games/ramen/game.cjs) | MDP: 행동 매크로, 관측, 보상, 종료 |
| [`games/ramen/bot.cjs`](../../games/ramen/bot.cjs) | 참고용 규칙 봇 (21,000원, 364결정) |
| [`games/kflash/`](../../games/kflash) | 공용 headless AVM1 엔진과 Node worker |
| [`envs/kflash/`](../kflash/README.md) | 한국 Flash 게임 공용 배치 환경·설정·평가 |

## 목표

제한 시간 안에 10,000원 이상을 벌어 승리 화면을 본다.

## MDP

| 항목 | 정의 |
|---|---|
| 상태 | 원본 SWF의 전체 AVM1 실행 상태 (무비클립 트리, 변수, 타임라인) |
| 시작 | 실제 타이틀 화면까지 진행한 뒤 시작 버튼을 클릭한다. 상태를 주입하지 않는다 |
| 행동 | `Discrete(14)`, 모두 실제 마우스 이벤트: 대기(3프레임) / 재료 집기 5종(주전자·라면·스프·계란·파) / 냄비 4개 안쪽 클릭(집은 재료 넣기) / 냄비 4개 서빙(손잡이를 쟁반 (420, 250)으로 끌기) |
| 전이 | 클릭은 이동 → 누름 → 뗌을 1프레임씩(3프레임), 서빙은 4프레임에 걸쳐 원본 바이트코드로 진행 |
| 관측 | float32 86차원: 타이머, 점수/10000, 남은 냄비, 말풍선·쟁반 프레임, 종료 여부, 마우스, 재료 5종(집었는지·프레임), 냄비 4개 × 17(물 상태와 끓음·덜익음·넘침·탐 구간, 재료 4종, 위치, 점수 등) |
| 보상 | 점수 증가/1000 + 승리 2 + 냄비 속 재료 수 변화 × 0.1 (퍼텐셜 차: 서빙하거나 냄비가 타면 되돌아간다) |
| 종료 | 승리(루트 116) 또는 패배(118) 화면이면 `terminated` |
| 잘림 | 2,000결정 (한 판은 약 370결정) |

재료 퍼텐셜은 무작위 정책이 점수를 한 번도 내지 못해서 넣었다(돈을 받으려면 최소 7단계가 맞아야 한다).
에피소드 합에는 끝에 남은 재료 수 × 0.1만 남는다.

## 수정하기

관측, 보상, 행동 좌표는 모두 [`games/ramen/game.cjs`](../../games/ramen/game.cjs)에 있다.
고친 뒤에는 `tests/test_ramen.py`와 Ruffle 대조(`tools/benchmark/verify_kflash_ruffle.py`)를 다시 돌린다.

## 실행

```powershell
flashgame-rl train --game ramen --algorithm ppo --total-timesteps 10240000
flashgame-rl evaluate checkpoints/ramen/best.pt --output evaluation.json
python -m tools.benchmark.record_kflash_ruffle --help   # 원본 게임 녹화
```

## 더 보기

- [포팅·검증 기록](../../docs/comparisons/ramen_port_20261109.md)
- [한국 Flash 게임 공용 엔진·환경](../kflash/README.md)
- [환경 전체 구조](../README.md)
