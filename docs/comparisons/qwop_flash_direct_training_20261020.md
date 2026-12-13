# Flash QWOP 고속 환경 검증과 from-scratch 학습

최종 사용자 지시에 따라 **체크포인트를 사용하지 않고 처음부터 학습**한다. 환경은 원본 SWF에서 추출한 Box2D·게임 제어 코드를 직접 실행하는 `qwop-flash`, `backend=direct`다. 기존 학습 결과와 소스는 별도로 보존했다.

## 실행

- 실험: `measurements/qwop_flash_direct_scratch_20261020_015501/manifest.json`
- 결과: `runs/qwop-flash/ppo_html5_record_seed2_direct_scratch_20261020_015501/`
- 시작: 2026-10-20 01:56 KST, seed 2, 새 모델·새 AdamW, 진행 스텝 0.
- 초기 모델 SHA-256: `c9d9e928172ff7338cd5e0e797aa578a9c8399ff7df722739dec8c606e420e28`. 기존 HTML5 기록 실험의 **학습 전 초기화**와 같다. 학습된 가중치는 가져오지 않았다.
- 첫 저장본: 4,096프레임, iteration 1, AdamW step 64. 이는 epochs 2 × minibatches 32의 첫 업데이트와 일치한다. 가중치가 초기 상태에서 바뀌었고 전부 유한했다.
- `startup_audit.json`에 from-scratch 여부, 설정 동일성, 초기/첫 업데이트 모델 해시와 worker 명령행을 기록했다. `first_update.pt`도 검증용으로 보존했다.
- 128환경 × 32스텝의 preflight 업데이트는 폐기한 뒤 seed를 다시 설정해 본 학습을 시작했다. 기존 Ruffle 실험과 이 preflight의 학습 지표가 모두 정확히 같았다: `ruffle_preflight_comparison.json`.

초기에 준비했던 체크포인트 이전 실험 `qwop_flash_direct_transfer_20261020_015404`는 **실행하지 않았으며**, `study_status.json`에 `superseded_before_launch`로 표시했다. 이후 생성한 위 scratch 실험이 실제 실행이다.

```text
253 → Linear(512) → ReLU → Linear(512) → ReLU ┬→ Linear(16): policy
                                            └→ Linear(1): value
```

401,425 parameters, LayerNorm 없음. PPO/AdamW `lr=1e-4`, `eps=1e-8`, weight decay 0, 128환경, rollout 32, minibatches 32, epochs 2, gamma .99, GAE .95, clip .2, value clipping/advantage normalization 사용, entropy .01, value coefficient .5, gradient cap 10. Annealing/SIGReg 없음. CPU Torch 1 thread, Node workers 6. 100 updates마다 평가, episode cap 7,500프레임, 총 **29,999,104프레임**. 보상과 253개 관측은 HTML5 최고기록 설정을 그대로 유지한다.

## 원본 보존을 위해 구현한 부분

공식 SWF SHA-256은 `7ee17224e0e3377f79c5ffc49e8a95f66e700bcba6a427ea79b8b8d108d70e1f`다. 다른 Box2D 버전으로 교체하지 않고, 여기서 추출한 ActionScript 클래스 74개를 변환했다.

- 최초 도형·질량·충돌 필터·마찰·관절 앵커를 원본 실행에서 읽었다. 신체 표시 갱신 → 관절 갱신 → 물리 `Step(.04,5)` → 게임 제어 순서와 한 프레임의 입력 지연을 보존했다.
- 지형 교체 시 원본이 두 번 호출하는 CreateBody와, 남는 빈 신체를 보존했다. 원본의 `seg1.DestroyShape(seg2.shape)` 호출도 그대로 반영했다.
- 50m 허들은 접근 시점에 원본 크기·질량·필터·앵커로 생성한다. 원작에서 자동 프레임 콜백이 등록되지 않은 허들 관절을 임의로 갱신하지 않는다.
- 기존 관측 브리지가 허들 관절을 읽을 때 wrapper의 빈 필드만 보던 문제는 실제 Box2D joint의 userData를 찾도록 보완했다. 물리 상태를 바꾸는 수정은 아니다.
- 100m 판정은 몸통 x가 아니라 **발의 접촉 위치**를 사용한다. 몸통이 99.75m여도 발이 목표 지점에 닿아 성공할 수 있는 원본 동작을 재현했다.
- 점프 구간에서 넘어지면 `JumpLanded=true`, `GameOver=true`지만 `GameEnded`가 켜지지 않는 원본 분기도 보존했다. 이 경우 깨끗한 착지로 취급하지 않으며 원작 종료 플래그 또는 과제의 프레임 제한을 따른다.

## 장기 수치 동일성

V8의 sin/cos/atan2/exp는 Windows Ruffle의 함수와 마지막 자릿수에서 다른 경우가 있었다. 이 오차가 긴 접촉 궤적에서 커지는 문제를 확인했다. 따라서 Windows Ruffle과 같은 **Universal CRT 함수**를 Koffi 3.3.3으로 호출한다. Flash의 float32 표시 행렬, 정수 twip 변환, nearest-even 반올림 및 AVM2 Math.round도 구현했다.

Ruffle의 고정 버전 소스: [Math 구현](https://github.com/ruffle-rs/ruffle/blob/cac5c99ce4a17e606f4ee3090389bb878f852055/core/src/avm2/globals/math.rs), [표시 행렬](https://github.com/ruffle-rs/ruffle/blob/cac5c99ce4a17e606f4ee3090389bb878f852055/render/src/matrix.rs), [좌표 변환](https://github.com/ruffle-rs/ruffle/blob/cac5c99ce4a17e606f4ee3090389bb878f852055/core/src/display_object.rs). DLL 호출 방식은 [Koffi 문서](https://koffi.dev/load)를 따른다.

실행 시 Node는 v24.19.0이고, Koffi·생성 물리 코드·geometry를 frozen source에 포함했다. Windows `ucrtbase.dll`은 시스템 DLL을 사용한다. 이 결과는 해당 로컬 런타임을 기준으로 한다.

## 검증 결과

통합 검증 판정: `measurements/qwop_flash_direct_ready_20261020.json`.

| 검증 | 결과 |
|---|---|
| 수학 함수 | 입력 10,016개 × sin/cos/atan2/exp/sqrt: 원본과 binary64 비트 차이 0 |
| 시작부터의 장기 궤적 | 키 마스크 0/2/8/10/14 및 seed6 무작위, 총 40,131프레임. 각 최대 7,500프레임. 288개 float32 관측과 9개 통계의 비트 차이 0 |
| 짧은 행동열 | 35개, 4,488프레임의 관측·보상 값 정확히 일치 |
| 지형 재생성 | 상태 이동 후 controller 호출로 120m 이상까지 36회 교체. 신체·관절 개수와 관측 일치 |
| 허들 접근·충돌 | 준비한 위치·속도에서 실제 원본 물리로 충돌. 모든 관측·보상·종료 프레임 일치 |
| 정상 착지 | 100m 근처 준비 상태에서 깨끗한 착지, 성공과 종료 프레임 일치 |
| 착지 주변 실패 | 목표 구간 전 시작, 점프 후 머리 접촉 등. 특이한 비종료 분기까지 관측·보상·종료 상태 일치 |
| 기존 학습 정책 | 시작 상태에서 253차원 입력을 통한 greedy 70프레임. 양쪽 선택 행동과 관측·보상·종료 일치. 환경 검증에만 사용 |
| 자동 테스트 | 19개 통과. 독립 world, reset, inactive mask, final observation, timeout, checkpoint·optimizer 및 기존 extension 회귀 포함 |
| 실제 PPO preflight | 동일 초기화·128환경·4,096프레임에서 기존 Ruffle 실험과 모든 학습 지표 일치 |

장기 궤적 파일은 `measurements/qwop_flash_long_exact_20261020/`, 기믹 검증은 `measurements/qwop_flash_mechanics_native_math_20261020/`에 있다. 각 `.npz`에 양쪽 관측과 통계를 보관했다.

**지형·허들·착지 검증은 명시적 상태 주입 사례다. 처음부터 학습 정책으로 100m를 완주한 기록이 아니다.** 시작 상태 장기 검증과 이 사례들을 구분했다. 유한 궤적에서의 검증이며, 모든 가능한 상태나 Adobe Flash Player에서의 완전 동일성을 증명한 것은 아니다.

## 학습 처리량과 기록

최종 수치 보존을 적용한 실제 PPO의 초기 처리량은 약 2,800–3,000 physical frames/s였다. 기존 Ruffle 학습의 약 950–1,000 frames/s와 비교하면 약 3배다. 초기 추정 잔여 시간은 약 3시간 수준이며 평가·reset·다른 작업 부하에 따라 달라진다. 초기 시제품의 제한된 환경 측정에서 나온 15.8배를 전체 학습 배수로 사용하지 않는다.

진행은 결과 폴더의 `status.json`에 기록한다. `environment_training.max_training_torso_distance_m`는 학습 중 최대 몸통 거리, `latest_eval`/`best_fast_eval`은 별도의 greedy 평가다. 완료 시 best/best_fast/final을 독립 평가한다. 게임 시간은 nominal 30Hz로 환산한다.

```powershell
python -m experiments.qwop.flash.study --prepare --backend direct
python -m runtime.study --manifest measurements/NEW_SCRATCH/manifest.json
```

prepare는 기존 출력 폴더를 덮어쓰지 않으며 from scratch로 시작한다. 로컬 원본 자산·변환된 물리 코드·Koffi Windows binding이 필요하다. 실행한 실험의 frozen source에는 이 의존성과 해시가 보존되어 있다.
