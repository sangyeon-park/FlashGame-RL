# 고향만두 만들기 — `mandu`

https://github.com/user-attachments/assets/fc773ac2-fc2f-4c1b-856a-f6fe6327b215

<sub>한 에피소드 전체 (21초), 원본 게임과 원본 소리. GitHub 첨부 크기(10 MB)에 맞춰 다시 압축했다.</sub>

최고 모델 [`checkpoints/mandu/best.pt`](../../checkpoints/mandu/best.pt) (PPO, 8,192,000 step). 학습 중 평가 성공률 1.0.
위 영상은 한 판 전체(seed 10001, 32결정, 성공 엔딩)다. 원본 SWF를 Ruffle web에서 실행하고 모델의 마우스 입력을 그대로 넣었다.
엔진과 Ruffle의 프레임별 게임 상태가 에피소드 끝까지 일치했고, 소리는 Ruffle 믹서의 출력이다.

## 게임

아이브라보가 만든 해태제과 고향만두 홍보 게임(2003, SWF 6, 12 fps, 500×400)이다. 경쟁 만두집을 이기려고 진짜 고향만두를 만든다.

1. 속 재료 14종 중 맞는 것을 고른다.
2. 밀가루와 물의 양을 고른다(3×3).
3. 빚는 모양(긴 반달·또아리·호박)과 조리법(삶기·굽기·찌기)을 고른다.

세 부분이 모두 맞으면 성공 엔딩, 아니면 점수표가 나온다. 판정은 바이트코드에 있다: 맞는 속 재료 7종(돼지고기·두부·양파·양배추·참기름·마늘·대파),
밀가루 2 + 물 1, 모양·조리 조합(긴 반달+굽기, 또아리+삶기/찌기, 호박+삶기). 난수를 쓰지 않는다.

원본 SWF는 플래시아크 아카이브에서 받는다. 저장소에는 넣지 않는다.

| 위치 | 역할 |
|---|---|
| [`games/mandu/game.cjs`](../../games/mandu/game.cjs) | MDP: 행동, 관측, 보상, 종료 |
| [`games/mandu/bot.cjs`](../../games/mandu/bot.cjs) | 정답 봇 (28결정) |
| [`games/kflash/`](../../games/kflash) | 공용 headless AVM1 엔진과 Node worker |
| [`envs/kflash/`](../kflash/README.md) | 한국 Flash 게임 공용 배치 환경·설정·평가 |

## 목표

속·반죽·모양/조리법 세 부분을 모두 맞혀 성공 엔딩을 본다.

## MDP

| 항목 | 정의 |
|---|---|
| 상태 | 원본 SWF의 전체 AVM1 실행 상태 |
| 시작 | 타이틀(루트 88)의 시작 버튼을 실제로 클릭하고 속 재료 화면(92)에서 시작한다 |
| 행동 | `Discrete(17)`: 대기(3프레임) / 위쪽 줄 7칸 / 아래쪽 줄 7칸 / 다음 / 이전. 화면마다 같은 자리가 재료·밀가루·물·모양·조리법 버튼이 된다(픽킹 지도로 확인) |
| 전이 | 실제 마우스 클릭(이동·누름·뗌)을 원본 바이트코드로 진행. 조리법을 확정한 뒤의 조리 애니메이션과 판정은 입력이 필요 없어 그 결정 안에서 끝까지 돌린다 |
| 관측 | float32 59차원: 현재 화면, 재료 14종 선택 여부, 속 점수(`score_sok`), 경고 카드, 밀가루·물·`check1`·모양·`check2`·조리법 one-hot, 점수표 표시, 성공 여부, 마우스 |
| 보상 | 끝날 때만: 성공 엔딩 2, 점수표면 맞힌 부분 수/3 |
| 종료 | 성공 엔딩 또는 점수표 표시면 `terminated` |
| 잘림 | 300결정 (정답 봇은 28결정) |

## 수정하기

관측, 보상, 버튼 좌표는 [`games/mandu/game.cjs`](../../games/mandu/game.cjs)에 있다.
모양 3종 × 조리법 3종의 판정이 게임 규칙과 같은지는 `tests/test_mandu.py`가 확인한다.

## 실행

```powershell
flashgame-rl train --game mandu --algorithm ppo --total-timesteps 10240000
flashgame-rl evaluate checkpoints/mandu/best.pt --output evaluation.json
```

## 더 보기

- [포팅·검증 기록](../../docs/comparisons/mandu_port_20261109.md)
- [한국 Flash 게임 공용 엔진·환경](../kflash/README.md)
- [환경 전체 구조](../README.md)
