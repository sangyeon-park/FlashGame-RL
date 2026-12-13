# FlashGame-RL과 qwop-python 비교

분석 기준: 2026-10-14, bicrick/qwop-python의 main commit `0105698b0c9100878b3b08b63365c23efdebe46a`(2026-09-10). 외부 코드를 읽고 속도 버퍼의 산술만 별도 재현했다. 패키지 설치, 외부 물리 실행, 기록 모델 재평가는 수행하지 않았다. 우리 기준은 현재 run task와 최근 hidden512/lr1e-4/gamma.99 PPO·PQN 실험이다.

## MDP

| 항목 | FlashGame-RL | qwop-python |
|---|---|---|
| 물리 | 원본 QWOP.min.js/float64 Box2D, Chrome 기본 | PyBox2D로 bodies/joints/control/contact 재구현 |
| 초기 상태 | 원본 start world | settle_spawn 기본 true: 무입력 8~20 update 후 속도와 시계를 0으로 만듦 |
| hurdle | 원본 포함 | 기본 false; 선택적으로 활성화 가능 |
| 관측 | 253 float32, native ABI 288 | 60 float32 |
| 내용 | 몸체14×6=84, 관절12×11=132, 접촉28, 기타9 | 신체12×5: worldCenter x,y,angle,vx,vy |
| 위치 | torso x 절대, 다른 x는 torso 상대 | 모든 x 절대 |
| 정규화 | 필드별 나눗셈 | affine 후 [-1,1] clipping |
| 행동 | 16, Q1/W2/O4/P8 비트마스크 | 16 또는9, combinations 순서 |
| 최근 PPO action repeat | 1 | 기본 train_ppo.yml은4, 기록 계열은2 |
| 성공 | 원본 정상 착지 이벤트 | jump_landed and not fallen |
| horizon | 7500 frames=250초, task terminated | 기본 PPO 5000 decisions×4; 기록 계열2000×2, 외부 TimeLimit truncated |

양쪽 모두 물리 dt=.04와 게임 시간 1/30을 구별한다. 상대 reward에는 추가로 protocol time=HUD/10이 있다. 상대 문서도 PyBox2D와 JS Box2D의 전이 차이를 인정하므로 같은 게임이라는 이유로 전이 동등성을 단정할 수 없다.

상대 관측은 각속도, 관절, 접촉, time, reward buffer, gait phase를 포함하지 않는다. 특히 보상에서 distance history와 wrapper phase를 사용하므로 관측만으로 reward를 결정할 수 없다. 이를 포함한 augmented simulator state와 policy observation을 구분해야 한다. 우리253차원 역시 원본 solver 내부 상태 전체를 직렬화한 완전 Markov state임을 증명한 것은 아니다.

상대 정규화: x=(x-520)/530, y=y/10, angle=angle/6, vx=(vx-20)/40, vy=(vy-17.5)/42.5 후 clip. 정지 vx=0이 -0.5이고 우리는0이다. 같은 관측 명칭도 수치 의미가 다르다.

행동 번호도 다르다. 우리3=QW, 상대3=O; 우리9=QP, 상대9=WP. 상대 full 순서는 none,Q,W,O,P,QW,QO,QP,WO,WP,OP,QWO,QWP,QOP,WOP,QWOP. 저장된 action sequence를 그대로 이식하면 다른 키를 누른다.

## 보상

우리 run은 매 frame `r=Rh*Ru*Rc*Rm`, [0,1]. H=1.3m head 중심, V=100/45.530=2.196354m/s. Rh는 높이 Gaussian tolerance, Ru는 -sin(torso angle), Rc는6개 motor 실제 torque/cap으로 .8~1, Rm=(1+5clip(COM_v/V,0,1))/6. COM은 신체12개 질량 가중, nominal30Hz 환산이다. 별도 progress/time/terminal 보너스는 없다. 자세가 좋으면 정지에서도 양의 보상이 있고 V를 넘으면 속도 항이 포화한다.

상대 base 실제 식:

```text
r = distance_mult * Δscore + speed_mult * velocity_protocol
    - time_mult * dt_protocol / frames_per_step + terminal_bonus
dt_protocol = frames_per_step / 300
terminal_bonus = +success_reward or -failure_cost
```

기본 env.yml: distance10, speed.2, time10, success50, failure10. score는 round(torso.worldCenter.x)/10로 0.1m 단위다. time 항은 decision당 -1/30이며 repeat가 커지면 frame당 시간 비용이 약해진다. reward velocity의 protocol scale은 nominal m/s의 약10배를 의도한다.

이상화한 숫자 예: repeat1, nominal2m/s, score 양자화를 무시하고 정상 속도 버퍼를 가정하면 Δd=2/30, protocol velocity20이어서 r=4.6333. 우리 height/upright/control이1이면 v2에서 .9255다. 정지 시 상대 base는 -.0333, 우리는1/6. 이는 수식 비교이며 실제 보행 궤적을 측정한 값은 아니다.

기록 관련 earlysurv config는 speed_mult=0이며 다음 shaping을 더한다.

- FlexibleGaitImitationWrapper: upright torso height≥1.15일 때 QP↔WO 교대; hold/switch bonus .04/.12, ideal half .65초, switch window .28~.85초, 양쪽 thigh/오래 같은 방향/기어가기 등에 penalty. 내부 beat/age를 기억하되 관측은 늘리지 않는다.
- EarlySurvivalWrapper: 최초5/10/20m 통과 각각+2, 10m 이전 비성공 종료-8. 실제 코드는 fall만 아니라 짧은 timeout에도 적용될 수 있다.

상대1.15는 torso 높이의 gait gate이며 우리1.3은 head 높이 reward 포화 기준이다. 같은 변수로 비교하지 않는다. 기본/이 기록 설정에는 우리 V 같은 목표 속도 포화가 없다. 다른 optional velocity wrappers를 전체 기본으로 간주하지 않는다.

상대도 엄밀한 최소 완주 시간 목적은 아니다. speed/shaping 없이 repeat2로 정확히100m 완주한다면 이상화한 return은1050-.5*T_HUD. 50초와60초 차이는5인데, 착지 거리1m 차이는10이다. overshoot와 gait bonus가 시간 차이를 덮을 수 있다.

## 주석과 실제 속도 버퍼의 불일치

qwop_env.py는 buffer<100이면 append로 oldest→newest를 저장한다. 가득 차면 pop() 후 insert(0,newest). 그런데 full reward 계산은 buf[0]-buf[1]을99 decision dt로 나눈다. 두 번째 full update부터 buf[1]은 바로 직전 newest라서 한 step 이동량/99 step 시간이 된다. 100번째 표본 자체는 오래된 순서인데 full branch를 써 부호도 잘못된다.

같은 list 연산과 velocity 식만 재현한 결과: nominal2m/s, repeat1, 거리i/15, expected protocol speed20.

| 표본 | 계산 velocity |
|---|---:|
|99|20|
|100|-.20202|
|101|20.20202|
|102 이후|.20202|

100개 표본 평균이라는 주석과 다르다. rolling speed_mps도 같은 endpoint 문제를 받는다. 기록 config는 speed_mult=0이라 base speed reward 항은 꺼져 있다. 다른 speed_mps 기반 wrapper/eval의 영향은 개별 설정마다 확인해야 한다. 물리 실행이나 기록 모델 재평가 결과가 아니라 고정 commit의 코드·산술 검증이다.

## PPO 설정

| 항목 | 우리 최근 PPO | 상대 기본 YAML | 상대 earlysurv YAML 선언 |
|---|---:|---:|---:|
|timesteps|약3000만|10만|추가800만 continuation|
|envs|128|1|4|
|rollout/env|32|2048|2048|
|rollout transitions|4096|2048|8192|
|minibatch|128|32|64|
|epochs|2|10|10|
|lr|.0001|.001|.0003|
|gamma|.99|.9|.99|
|GAE lambda|.95|.98|.95|
|clip|.2|.4|.2|
|entropy coef|.01|.001|.01|
|vf coef|.5|.5|.5|
|grad clip|10|3|.5|
|repeat|1|4|2|
|cap decisions|7500|5000|2000|

주의 사항: continuation YAML의 값을 실제 기록 모델 hyperparameter로 확정하면 안 된다. init_model의 load branch는 alg.load(path,env=venv)만 호출하고 learner_kwargs/lr/seed를 넘기지 않는다. 선언은 zip 설정을 덮어쓰지 않는다. 환경 wrapper는 적용되지만 실제 rollout/epochs/lr/gamma/model은 zip에서 온다. 기록118M 모델은 공개 data/saved_models에 없고 expert_dqnfd.zip만 있으므로 실제 전체 설정은 확인 불가다.

repeat1 gamma.99의 nominal e-fold는3.32초, repeat2 .99는6.63초, repeat4 .9는1.27초다. 같은 gamma라도 동일 frame 할인율이 아니다. rollout 길이는 우리1.067초/env, 기록 YAML136.53초/env로 terminal coverage와 bootstrap 조건도 다르다.

## 알고리즘·모델

우리 QWOP 지원: PPO/PQN/SAC/FlashSAC-discrete/FastTD3-keys. PQN은 epsilon-greedy, Q(lambda) rollout update이며 replay/target network가 없다. 상대는 SB3 PPO/A2C/DQN, sb3-contrib QRDQN/RecurrentPPO, PPO5 success-filter 변형과 별도 BC. QRDQN은 quantile distributional DQN이므로 PQN과 다르다. 기록은 PPO flex gait+early survival이며 BC나 QRDQN 기록이라는 근거는 없다.

우리 최근 PPO:253→공유512 ReLU→512 ReLU→actor16/V1; 선택적 LN은 각 Linear와 ReLU 사이. parameter401425, LN 사용403473. PyTorch nn.Linear 기본 초기화, AdamW(weight_decay0,eps1e-8). Value loss clipping 사용.

상대 fresh MlpPolicy는 policy_kwargs를 지정하지 않아 SB3 v2.1 기본 policy/value 각각60→64→64 Tanh→16/1. Flatten만 공유하며 두 learned MLP는 분리, LN 없음, orthogonal 초기화, Adam eps1e-5,16action일 때17233 parameter. Value clipping 기본 None. 버전이 엄격히 고정되지 않아 실제 설치 버전도 필요하다. BC 도구는32×32를 만들 수 있지만 다른 흐름이다. continuation은 zip 구조를 상속하므로 기록 artifact가 반드시64×64라는 결론은 불가하다.

## 기록과 저장

WINNING_RECIPE는 browser HUD45.167초, checkpoint counter118,000,000, repeat2, settle_spawn, deterministic=false를 명시한다. 여러 stochastic 브라우저 episode에서 빠른 한 번을 보존한 작성자 기록이다. 이번에 독립 재생·영상 검증·Speedrun 인증 확인을 하지 않았다.

우리는 original-start greedy 평가, best는return, best_fast는정상 착지 최소시간이다. 상대 train_sb3는 일정 간격 checkpoint와 final을 저장하며 같은 정기 greedy best_fast 선택 루프는 없다. 별도 evaluate 도구에서 시간을 평가·정렬한다.

빠른 이유를 분리하려면 시작 상태, hurdle, 행동 encoding, repeat/discount timebase, 관측60/253, reward/gait prior, fresh/continuation 예산, greedy/stochastic 평가 규칙을 맞춰야 한다. 45.167초와 우리47.8초만으로 architecture나 알고리즘의 우열을 판단할 수 없다. 읽기 분석만 수행했으며 현재 학습과 설정은 변경하지 않았다.

## 출처

- [고정 commit](https://github.com/bicrick/qwop-python/tree/0105698b0c9100878b3b08b63365c23efdebe46a)
- [환경·보상](https://github.com/bicrick/qwop-python/blob/0105698b0c9100878b3b08b63365c23efdebe46a/qwop_python/qwop_env.py)
- [관측](https://github.com/bicrick/qwop-python/blob/0105698b0c9100878b3b08b63365c23efdebe46a/qwop_python/observations.py)
- [기본 PPO](https://github.com/bicrick/qwop-python/blob/0105698b0c9100878b3b08b63365c23efdebe46a/config/train_ppo.yml)
- [기록 관련 YAML](https://github.com/bicrick/qwop-python/blob/0105698b0c9100878b3b08b63365c23efdebe46a/config/train_ppo_gait_fps2stride_earlysurv.yml)
- [모델 load·학습](https://github.com/bicrick/qwop-python/blob/0105698b0c9100878b3b08b63365c23efdebe46a/qwop_python/tools/train_sb3.py)
- [기록 조건](https://github.com/bicrick/qwop-python/blob/0105698b0c9100878b3b08b63365c23efdebe46a/docs/wr-hunt/WINNING_RECIPE.md)
- [시간·전이 차이](https://github.com/bicrick/qwop-python/blob/0105698b0c9100878b3b08b63365c23efdebe46a/doc/TRANSFER_AND_METRICS.md)
- [SB3 v2.1 모델](https://github.com/DLR-RM/stable-baselines3/blob/v2.1.0/stable_baselines3/common/policies.py)
- 로컬: envs/qwop/html/state.py, reward.js, models/mlp.py, heads.py, algorithms/ppo.py, pqn.py와 각 run config.json.
