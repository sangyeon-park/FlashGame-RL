# 한국 Flash 게임 공용 엔진·환경 — `envs/kflash`

이 폴더는 게임이 아니라, 2000년대 한국 Flash 게임 여섯 개가 함께 쓰는 환경 코드다. 게임마다 README가 따로 있다.

| 게임 | ID | Gymnasium ID | 관측 | 행동 |
|---|---|---|---:|---:|
| [슈의 라면가게](../ramen/README.md) | `ramen` | `FlashGameRL/RamenShop-v0` | 86 | 14 |
| [고향만두 만들기](../mandu/README.md) | `mandu` | `FlashGameRL/GohyangMandu-v0` | 59 | 17 |
| [눈빛보내기](../nunbit/README.md) | `nunbit` | `FlashGameRL/Nunbit-v0` | 96 | 12 |
| [죽림고수](../jukrim/README.md) | `jukrim` | `FlashGameRL/Jukrim-v0` | 80 | 9 |
| [줌마의 고기굽기](../gogi/README.md) | `gogi` | `FlashGameRL/Gogi-v0` | 169 | 21 |
| [레모네이드 팔기](../lemonade/README.md) | `lemonade` | `FlashGameRL/Lemonade-v0` | 23 | 2 |

## 공용 엔진

여섯 게임 모두 원본 SWF의 바이트코드를 그대로 실행하는 **공용 headless AVM1 엔진**([`games/kflash/engine/`](../../games/kflash/engine))에서 돈다.
Fancy Pants 엔진을 복사해 SWF 버전별 의미론(SWF4–8)과 마우스 입력(픽킹, rollOver/press/release, 드래그, 버튼 상태)을
Ruffle(cac5c99)에서 옮겨 넣었다. 게임마다 `games/<id>/game.cjs` 하나가 MDP를 정의하고, `bot.cjs`가 참고용 규칙 봇이다.

- **행동은 실제 입력 이벤트**다. 행동 하나는 마우스 이동·누름·뗌(또는 키 누름)을 몇 프레임에 걸쳐 보내는 매크로다. 클릭할 좌표는 엔진의 픽킹 지도로 정했다.
- **시작:** 매 에피소드 실제 타이틀 화면의 버튼을 클릭해 게임에 들어간다. 상태를 주입하지 않는다.
- 게임들은 마우스 입력이 같으면 결과가 같다(난수가 없거나 시계로 고정). 그래서 greedy 평가는 매번 같은 판이 되므로,
  학습 중 평가는 고정한 torch seed로 행동을 **샘플링**한 8판이다(`eval_policy='sampled'`).
- 최고 모델은 모두 PPO(512 MLP, 128 환경, rollout 32, lr 1e-4, γ 0.99)이고 [`checkpoints/<id>/best.pt`](../../checkpoints)에 있다.
- Ruffle web과의 일치는 `tools/benchmark/verify_kflash_ruffle.py`로 프레임마다 게임 상태 한 줄을 비교해 확인한다.
  각 게임 README의 영상은 `tools/benchmark/record_kflash_ruffle.py`가 원본 SWF를 Ruffle web에서 실행해 녹화한 것이다.

| 위치 | 역할 |
|---|---|
| [`games/kflash/engine/`](../../games/kflash/engine) | 공용 AVM1 엔진 |
| [`games/kflash/env_core.cjs`](../../games/kflash/env_core.cjs) · [`runtime.py`](../../games/kflash/runtime.py) | 공용 환경 틀 · 게임 목록(`GAMES`)과 Node worker |
| `games/<id>/game.cjs`, `bot.cjs` | 게임별 MDP와 참고 봇 |
| [`env.py`](env.py) · [`config.py`](config.py) · [`evaluate.py`](evaluate.py) | 배치 환경 · 설정 · 평가 |

```powershell
flashgame-rl train --game <id> --algorithm ppo --total-timesteps 10240000
python -m tools.benchmark.verify_kflash_ruffle --help   # Ruffle 대조
python -m tools.benchmark.record_kflash_ruffle --help   # 원본 게임 녹화
```

## 게임 추가하기

1. `games/<id>/game.cjs`에 관측·행동·보상·종료를 정의하고 [`games/kflash/runtime.py`](../../games/kflash/runtime.py)의 `GAMES`에 등록한다.
2. `bot.cjs`로 끝까지 진행되는지 확인하고, `verify_kflash_ruffle.py`로 Ruffle web과 프레임별로 맞춰 본다.
3. 원본 SWF는 `games/<id>/assets/`에 두고 저장소에는 넣지 않는다.

## 더 보기

- [여섯 게임 진행 현황](../../docs/plans/kflash_korean_games_status_20261109.md)
- [환경 전체 구조](../README.md)
