# −0.01 보상, 128환경 ×32프레임 재실험

사용자 요청(2026-10-22): 직전 실험을128×32로 다시 실행하고 보고.
이번128×32는 **num_envs=128, num_steps=32**를 뜻한다.
이전 실험의250×125를 유지하거나32×128로 뒤집지 않는다.

## 실제 설정

| 항목 | 직전 실험 | 이번 실험 |
|---|---:|---:|
| 물리환경/오른쪽 학습 스트림 |250|128|
| num_steps |125|32|
| batch |31,250|4,096|
| num_minibatches |250|32|
| 미니배치 크기 |125|128|
| epochs |2|2|
| optimizer steps/rollout |500|64|
| 총 rollout |960|7,324|
| 실제 학습/물리 전이 |30,000,000|29,999,104|
| 총 optimizer steps |480,000|468,736|
| seed |4|5(새 초기화)|
| 중간 평가 간격 |100rollout=3,125,000전이|763rollout=3,125,248전이|
| 표현 진단 간격 |10rollout=312,500전이|76rollout=311,296전이|

명목 예산30,000,000에서 완전한4,096전이 rollout만 수집한다.
896전이는 사용하지 않으며, 예산의 나누어떨어짐 때문에batch를 바꾸지 않는다.
미니배치 크기를 이전125와 가깝게 유지하도록128로 정했다.
평가/진단을 기존100/10rollout마다 하면 호출이 약7.6배 증가하므로,
실제 전이 수 기준 간격이 거의 같도록763/76으로 명시적으로 조정한다.

단일 오른쪽 actor-critic:

```text
36 transport columns -> 오른쪽 side tag 검사/제외
35 -> Linear512 -> ReLU -> Linear512 -> ReLU
                                      +-> Linear18: categorical policy
                                      +-> Linear1: value
```

파라미터290,835. AdamW lr0.0001 고정, eps1e-8, weight_decay0.
gamma0.99, GAE lambda0.95, clip0.2, clip_vloss=True,
norm_adv=True, ent_coef0.01, vf_coef0.5, max_grad_norm10.
LayerNorm/SIGReg 없음. CPU, Torch1thread.

## 유지하는 게임/보상 규칙

- 오른쪽만 학습. 왼쪽은13개 DuckLL 설정 중 환경 생성 때 균등 추출해 고정.
- 커리큘럼 없음. 프로필이13종 모두 포함됐는지 준비 단계에서 검사.
- 매 학습 랠리 공 x를 정수[20,432]에서 랜덤 추출, 기존 시작 y/v/선수 위치 유지.
- 행동 후 공 중심x>216이고 비종료 프레임이면-0.01. x216은 제외.
- 종료 프레임은 승리+1, 패배/시간초과-1만 적용. 랠리 제한1,800물리프레임.
- 평가: 기존과 같은 original-start greedy15점경기, 오른쪽 only.
  중간26경기로best선택, 완료 후best/final 각각260경기로 확장 평가.
  이260경기에는 중간26경기가 포함된다. 완전히 새로운 평가seed검증은 아니다.

새seed5이므로 가중치·시작 상태·환경별 난이도 배정도 달라진다.
한번의 재실험이며 단일요인 다중seed 인과 비교라고 주장하지 않는다.
기존seed4의best/final과모든동결자료는 보존한다.

## 실행/검증

`python -m experiments.pikachu.court_penalty_128x32`로 실제모델과환경을
생성하고, 소스/Node/설정을 동결해manifest를 만든다.
준비 포인터는 `measurements/pikachu_prepared_right_duckll_courtpenalty01_128x32.json`.
기존hidden WMI supervisor와12GiB bounded process job을 재사용한다.
실제128×32,512폭모델로1rollout·64optimizer steps 사전검증 후 폐기하고,
같은seed로 다시 초기화해 본 학습을 시작한다.
준비/사전검증/본학습 초기모델해시와 실제실행 config가 일치해야 한다.
29,999,104전이와최종평가후중지하며 자동연장/재학습하지 않는다.

## 시작 확인

2026-10-22 15:35:40+09:00 hidden supervisor 실행.
그룹: `measurements/pikachu_ppo_right_duckll_courtpenalty01_128x32_20261022_153450`.
출력: `runs/pikachu-volleyball/ppo_right_duckll_courtpenalty01_128x3230m_fixedenv_randomx_seed5_20261022_153450`.
보상 회귀테스트4개 통과(11.455초). 실제128×32/512폭모델의
4,096전이·64optimizer steps 사전검증 통과 후 폐기.
15:36:04 기준 본학습28,672전이, reward frame counter도28,672로 일치.
비종료 우리코트16,231프레임에서비용-162.31이 적용됐다.
실제 config는 직전과 비교해환경수/num_steps/미니배치개수,
명시된평가·진단간격과seed만다르고env config는완전히동일하다.
755개동결소스해시와준비/사전검증/본학습초기모델해시가일치했다.
초기모델: `59efe57886fa8fa3949b249d50a950ba54906935b7d4d756add901710fb90cf5`.
그룹의 `startup_check.json`에검증결과저장. 성능결과는아직없다.
