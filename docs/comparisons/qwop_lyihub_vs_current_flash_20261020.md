# 현재 Flash 환경과 LYiHub 공개 환경의 동일성 검증

2026-10-20. **동일하지 않다.** 학습 MDP의 관측·보상·시간 제한이 다르고, 공개 DLL API와 현재 Flash에 같은 원본 시작 행동열을 재생해 물리 전이·실패 결과도 다름을 직접 확인했다.

## 비교 대상과 재현

- LYiHub/QWOP_rl_training_public HEAD: `a8b29747c03e297f115975f60b8ba11157a1634f`. 현재 원격 HEAD와 조사용 checkout HEAD가 같음을 재확인했다.
- 배포 DLL SHA256: `7e4efccb76fd157321bb9e41bbf643ad501e37c205aed0198fb60b89159964be`.
- DLL 위치: 기존 조사용 checkout `C:\Users\tkddu\AppData\Local\Temp\qwop-lyihub-review-20261020\bin\running_physics.dll`.
- 현재 Flash: `games/qwop_flash/fast_scene.cjs`/`DirectRunner`, 원본 Flash에서 추출한 물리·controller. 기존 Ruffle/native-loop parity와 별개로 LYiHub DLL과 비교한다.
- DLL은 공개 `rg_create`, `rg_reset(classic_100m)`, `rg_step`, `rg_read_frame`, `rg_destroy`만 호출했다. DLL 수정·분해·내부 분석은 하지 않았다.
- 두 환경 모두 각자의 원래 초기 상태로 시작하고 같은 QWOP 마스크를 입력했다. DLL 관측에 공개된 torso/head/양발 위치·각도·속도와 게임 플래그를 프레임별 수집했다.
- DLL 위치는 reference units/400, Flash 위치는 physics units/10으로 race metres에 대응시켰다. 각도는 도, velocity는 원래 physics units로 맞췄다. 이것은 policy 입력 벡터를 같은 것으로 만드는 작업이 아니다.
- 코드: `measurements/qwop_lyihub_vs_flash_20261020/compare.py`. 전체 측정: 같은 폴더 `comparison.json`.

## 1. 물리·실행 결과: 반례 확인

최대 300프레임, 또는 각 환경의 실패/완주까지의 고정 행동열. '없음'은 해당 구간에서 failure flag가 관측되지 않았다는 뜻이며 안정성 보장이 아니다.

| 행동열 | 현재 원본 Flash 첫 실패 | LYiHub DLL 첫 실패 |
|---|---:|---:|
| Q 유지 | 63프레임 | 300프레임 내 없음 |
| O 유지 | 56프레임 | 58프레임 |
| Q+O 유지 | 43프레임 | 300프레임 내 없음 |
| Q+O / W+P를 10프레임씩 교대 | 67프레임 | 300프레임 내 없음 |
| seed123 무작위 | 64프레임 | 64프레임 |

무작위 입력에서 실패 프레임이 우연히 같아도 그 전의 body 궤적은 다르다. 10개 행동열을 측정했다. 입력 없음에서도 torso 위치 차이가 두 번째 프레임부터 0.1mm를 넘고, 300프레임 공통 구간의 최대 torso 좌표 성분 차이는 약 0.1265m였다. 이 차이는 순수 solver 차이만을 뜻하지 않으며 시작 자세/파라미터 차이가 함께 포함된다.

### 실제 최고 모델의 행동열 교차 재생

기존 V=3.0 Flash best_fast의 원래 시작부터 생성한 1,534개 행동을 재생했다. 모델을 DLL의 다른 관측 벡터로 실행한 것이 아니라, 저장된 행동 tape를 양쪽에 그대로 넣었다.

| 실행 환경 | 결과 |
|---|---|
| 현재 Flash | 1,534프레임, 51.1333초, torso 100.53587m, clean landing |
| LYiHub classic_100m DLL | 257프레임, 8.5667초에 failure, torso 4.80452m |

이것은 두 환경이 같은 행동열에 같은 결과를 내는 시스템이 아니라는 직접 반례다. DLL에서 재학습한 정책의 상한이나 성공 확률에 관한 실험은 아니다.

### 초기 상태와 입력 적용 위상

초기 위치는 Flash 배치를 매우 가깝게 따른다. torso reference x/y는 DLL 101/-77.050003, 현재 Flash 약101/-77.050000이다. 하지만 torso 방향은 DLL -71.680000도, Flash -71.676543도, head는 DLL 3.320000도, Flash 3.322844도다. 시작 score도 DLL은 .3, 현재 raw Flash 시작 관측은 0이다. 초기 유사성은 exact equivalence가 아니다.

같은 초기화에서 DLL은 첫 rg_step부터 키에 따라 body 결과가 달라진다. 현재 Flash의 첫 물리 스텝은 새 키와 무관하고 이후 controller에서 새 키를 설정한다. 공개 API 위상의 차이를 확인할 수 있지만 DLL 내부의 정확한 호출 순서나 파라미터를 이 결과만으로 복원하지 않는다.

## 2. RL 환경 정의도 다름

| 항목 | 현재 Flash 학습 환경 | LYiHub classic_100m |
|---|---|---|
| 물리 backend | 원본 SWF 추출 코드 + Node/Windows CRT; Ruffle와 유한 parity 검증 | 배포 running_physics.dll, 핵심 구현 비공개 |
| 행동 | 4-bit QWOP, 16개, 1 action=1 step | 동일한 공개 행동 계약 |
| dt / 명목 경기 시간 | .04 / frames÷30 | 공개 ABI 문서상 동일 |
| 관측 | raw288 중253, 신체·관절·접촉·상태, html5_motor_scale_v1 | 12body×5+8=68, 신체 x/y/angle/vx/vy와 점수·시간·거리·플래그 |
| 관측 스케일 | body/joint별 정규화, angle/pi, velocity/20 등 | body x를view_target상대 /40, y/40, angle radians, physics velocity |
| 보상 | height×upright×control×clip(COMspeed/V,0,1)^2, V3 및V2.5 실험 | 양의 최고진행 증가분(누적100상한), 실패/timeout -10, 착지 시120-time bonus |
| 시간 제한 | 7,500프레임 = 명목250초 | 120초 = 명목3,600프레임 |
| 종료·truncation | 원본 GameEnded + task cap, cap도terminated | failed 또는jump_landed로done, 시간 초과는별도truncated |
| 큰 코스 구조 | 원본50m허들/100m착지 | classic규칙상50m허들/100m착지 |

관측과 보상이 다르므로 같은 정책 가중치를 입력만 연결해 바로 비교할 수도 없고, raw return 크기나 해당 사이트 기록을 현재 Flash 기록으로 대체할 수도 없다.

## 근거 소스

- [공개 ABI](https://github.com/LYiHub/QWOP_rl_training_public/blob/a8b29747c03e297f115975f60b8ba11157a1634f/docs/physics-backend-abi.md): DLL 소유 영역, QWOP mask, 시간·좌표 계약.
- [training_env.cpp](https://github.com/LYiHub/QWOP_rl_training_public/blob/a8b29747c03e297f115975f60b8ba11157a1634f/src/training_env.cpp): 68차원 관측과 스케일, done/truncated.
- [reward_profiles.cpp](https://github.com/LYiHub/QWOP_rl_training_public/blob/a8b29747c03e297f115975f60b8ba11157a1634f/src/reward_profiles.cpp): 진행 증가분/실패/착지 보상.
- [course_rules.cpp](https://github.com/LYiHub/QWOP_rl_training_public/blob/a8b29747c03e297f115975f60b8ba11157a1634f/src/course_rules.cpp): 50m허들과120초.
- README의 동일 물리 보장은 배포 DLL과 제작자 사이트 run.lyihub.com 사이의 계약이며, 원본 foddy.net SWF와의 동일성 보장이 아니다.

이전 `qwop_lyihub_physics_review_20261020.md`에서는 DLL과 HTML5를 비교하고 Flash는 정적 배치만 확인했다. 이번에는 **현재 Flash와 DLL을 직접 동적 비교해 동일하지 않음을 확인**했다. DLL 내부 소스가 없으므로 어떤 관절·형상·solver 설정이 얼마씩 다른지는 아직 특정하지 않았다. 기존 엔진·정책·학습 실행에는 변경이 없다.
