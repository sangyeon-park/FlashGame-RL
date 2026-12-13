# QWOP Flash 원작 학습 환경

게임 `qwop`의 `flash` version이다 (`--game qwop --version flash`, `resolve_config('qwop', version='flash')`, `gym.make('FlashGameRL/QWOP-v0', version='flash')`; 내부 ID `qwop/flash`). 예전 ID `qwop-flash`로 저장한 checkpoint도 그대로 읽힌다. `backend=ruffle`은 **원본 SWF의 ActionScript Box2D를 Ruffle 0.6.0-stable에서 실행**한다. `backend=direct`는 여기서 추출한 물리·게임 제어 코드를 Node와 Windows CRT 수학 함수로 직접 실행한다. LYiHub의 비공개 DLL이나 HTML5 Box2D를 사용하지 않는다. Adobe Flash Player 자체와의 실행 동일성을 검증한 것은 아니다.

직접 실행의 지형·허들·착지·장기 검증과 실제 from-scratch 학습은 [완성 검증 기록](../comparisons/qwop_flash_direct_training_20261020.md)에 정리했다. backend 기본값은 기존 호환성을 위해 ruffle이며, 새 고속 학습은 direct를 명시한다.

원본 URL: <https://www.foddy.net/athletics.swf>

SHA-256: `7ee17224e0e3377f79c5ffc49e8a95f66e700bcba6a427ea79b8b8d108d70e1f`.

## Ruffle 실행 방식과 원작 보존 범위

`games/qwop/flash/build.py`가 원본을 받고 FFDec로 다음 연결부를 생성한다.

- 원본 `wck.Athletics.everyFrame` 게임 제어와 신체·바닥·허들·관절 심볼, 접촉 콜백을 사용한다.
- `wck.World`, `wck.Body`, `wck.Joint`의 프레임 이벤트 이름을 바꾸어 자동 벽시계 진행을 막고, 학습기가 요청한 한 프레임만 원본 이벤트 디스패치로 실행한다.
- Ruffle의 원본 자동 방송 순서는 **World의 Body/Joint/물리 이벤트 → Athletics 제어**였다. 이 순서를 동일하게 유지한다. 키 입력의 물리적 효과에는 원작의 한 프레임 지연이 포함된다.
- 원본 Box2D 클래스 74개는 수정하지 않았다. 빌드 결과를 다시 추출한 74개 클래스가 원본의 추출 소스와 전부 일치했다.
- 학습에서는 시작 대기·음향·결과 패널 표시를 생략한다. 모터 비활성화와 게임 종료 처리는 보존한다.
- 각 에피소드는 새로운 원본 `DemoView1`/Box2D world로 시작한다. 초기 심볼의 표시 행렬을 그대로 사용한다. 수치 상태를 주입하지 않는다.

Ruffle은 전환하지 않는 별도 Windows desktop에서 실행한다. 개인 브라우저·화면·입력을 사용하지 않는다. 통신은 프로세스별 localhost 소켓이고, 다른 URL 열기와 다른 TCP 접속은 거부한다. 환경이 닫히면 소유한 프로세스와 desktop을 해제한다.

## 관측·행동·보상

- Q/W/O/P 4비트 마스크 16개, action repeat 1.
- 원본의 `timeStep=0.04`, solver iterations 5, 30Hz nominal 경기 시간.
- 신체·관절·접촉·카메라·상태의 288개 원시 채널을 내보내고 HTML5 최고기록과 같은 이름·순서·정규화로 253개 채널을 선택한다.
- Flash 관절 이름을 HTML5 관측의 같은 신체 관절에 대응시킨다. Flash는 허들에 접근할 때 실제 신체를 생성하므로 생성 전 허들 신체·관절 채널은 0이다. HTML5의 먼 허들이 처음부터 존재하는 상태와 관측 분포가 다르다.
- 원작 Flash는 비활성 스프링 관절에도 매우 큰 `motorSpeed` 내부 값을 둔다. 요청한 관측 정규화를 유지하므로 해당 캐시 채널은 큰 값으로 관측될 수 있다. 입력을 임의로 clamp하거나 추가 LayerNorm을 켜지 않는다. 이는 HTML5와의 관측 분포 차이이며 동일한 학습 성능을 보장하지 않는다.
- 보상은 HTML5 최고기록의 `humanoid+speed`: `height × upright × control × clip(COM_speed / 3, 0, 1)^2`. 높이 기준 1.3m, 속도 baseline 0, control margin ratio 1, 별도 시간 비용 0.
- 질량가중 COM 속도를 nominal 경기 시간의 m/s로 환산하는 계수 `.04 × 30 / 10`도 유지한다.
- 원작의 `GameEnded` 플래그와 학습 과제의 7,500프레임 제한으로 종료한다. 점프 구간에서 넘어져 `GameOver`와 `JumpLanded`가 함께 켜져도 `GameEnded`는 켜지지 않는 원본 분기를 보존한다. 과제의 프레임 제한은 finite-task termination이며 bootstrap하지 않는다.
- same-step autoreset 직전 `final_obs`, 누적 return, 프레임, 거리, 성공 상태를 보존한다. 비활성 행은 물리·시간을 진행하지 않고 보상 0을 반환한다.

## HTML5 최고기록 설정 복제

기준: `runs/qwop/ppo_speed_20261016_retry_square0_s2_seed2`, `best_fast.pt`의 깨끗한 착지 41.2초(1,236프레임). 해당 기록은 한 greedy episode의 기록이며 성공 확률이 아니다.

```text
253 → Linear(512) → ReLU → Linear(512) → ReLU ┬→ Linear(16): policy logits
                                            └→ Linear(1): value
```

총 파라미터 401,425개, 공유 trunk, LayerNorm 없음.

| 설정 | 값 |
|---|---|
| 알고리즘 / seed | PPO / 2 |
| optimizer | AdamW, lr=1e-4, eps=1e-8, weight decay=0 |
| 환경 / rollout | 128 / 32, batch=4096 |
| minibatch / epochs | 32 / 2 |
| gamma / GAE lambda | 0.99 / 0.95 |
| policy clip / value clip | 0.2 / 사용 |
| entropy / value coefficient | 0.01 / 0.5 |
| advantage normalization | 사용 |
| gradient norm cap | 10 |
| lr annealing / SIGReg | 사용 안 함 / 0 |
| 실행 | CPU, Torch 1 thread, Ruffle 6 processes |
| 평가 / plasticity interval | 100 / 10 updates |
| 예산 | 29,999,104 physical frames, 7,324 updates |

모델·optimizer는 새로 초기화한다. seed 2의 초기 모델 SHA-256은 기존 HTML5 실행과 정확히 같은 `c9d9e928172ff7338cd5e0e797aa578a9c8399ff7df722739dec8c606e420e28`임을 확인한다. 기존 학습된 가중치를 가져오는 실험은 아니다.

`experiments.qwop.flash.study`는 코드·SWF·에뮬레이터를 별도 폴더에 고정하고, 128환경 × 32스텝의 실제 PPO 업데이트를 수행하는 preflight를 폐기한 뒤 동일 seed로 본 학습을 새로 시작한다. 기존 PPO learner와 optimizer 구현을 재사용한다.

Windows Job Object는 새 실험의 프로세스 수와 commit을 제한한다. 시스템 메모리 압력 시 기존 MemoryGate 기준으로 다음 rollout을 기다린다. Flash 실험용 중복 실행 mutex는 별도로 두며, 다른 게임 실험을 종료하지 않는다.

## 검증

`python -m games.qwop.flash.validate --output measurements/qwop_flash_validation_20261020`:

- O 고정 56프레임, QO/WP 교대 67프레임, seed123 무작위 입력 64프레임에서 원본 ENTER_FRAME 방송 실행과 동기식 환경의 **모든 288개 float32 관측이 정확히 일치**했다.
- 서로 다른 입력을 받는 3개 world 중 한 행과 단독 world의 75프레임 궤적이 정확히 일치했다.
- fresh reset, 벽시계 대기 중 진행 없음, active mask를 확인했다.
- 유한 행동열과 Ruffle에서의 검증이다. Adobe 런타임 또는 모든 가능한 행동열에 대한 증명은 아니다.

128환경/6프로세스로 O 입력 64 step을 실행한 초기 측정은 약 1,645 physical frames/s였다. PPO 업데이트·평가·reset 빈도와 다른 작업 부하를 포함한 본 학습 처리량은 별도로 기록한다.

## 사용

```powershell
python -m games.qwop.flash.build
python -m unittest tests.test_qwop_flash -q
python -m games.qwop.flash.validate --output measurements/NEW_VALIDATION
python -m experiments.qwop.flash.study --prepare
# 수치/기믹 검증을 통과한 직접 실행 backend에서 새 모델로 시작:
python -m experiments.qwop.flash.study --prepare --backend direct
python -m runtime.study --manifest measurements/NEW_STUDY/manifest.json
```

prepare는 새 폴더만 사용하고, 기존 실험을 resume하거나 덮어쓰지 않는다. 원본 SWF·추출 소스·생성 SWF는 로컬 자산이며 Git에서 제외한다. FFDec와 로컬 Ruffle 실행 파일이 필요하다.

새 checkout에서 direct backend를 사용하려면 추가로 `python -m games.qwop.flash.transpile_physics`와 `python -m games.qwop.flash.extract_geometry`로 물리 코드와 geometry를 생성하고, Koffi 3.3.3의 설치 파일을 `games/qwop/flash/assets/koffi/`에 준비해야 한다. 이 로컬 의존성과 생성 자산은 wheel에 포함하지 않는다. 이후 수치·기믹 검증을 통과한 증거를 준비해야 study의 validation gate를 통과할 수 있다.

출력은 `runs/qwop/flash/.../`(이 구조 전의 실행은 `runs/qwop-flash/`)의 `config.json`, `status.json`, TensorBoard, return 기준 `best.pt`, 모든 평가 episode가 성공했을 때의 속도 기준 `best_fast.pt`, `latest.pt`, `final.pt`이다. 학습 중 최대 몸통 거리는 `environment_training.max_training_torso_distance_m`, greedy 평가 기록은 `latest_eval`/`best_fast_eval`에 별도로 저장한다. 종료 후 best/best_fast/final을 새 world에서 독립적으로 다시 평가한다.
