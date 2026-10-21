# 피카츄배구 PPO 파이프라인 점검 — 2026-10-18

## 범위와 결론

실제 실행 경로를 기준으로 환경 생성 → JS 물리/봇 → 관측/행동 → 보상과
autoreset → rollout → GAE → PPO → 평가 → 저장 → 보호 런처를 확인했다.
이 점검은 무결점 증명이 아니며 DuckLL 13설정 통과 증거도 아니다.

현재 실행은 `measurements/pikachu_ppo_matchstate_20261018_121703`이다.
모델은 처음부터 초기화한 36→512 ReLU→512 ReLU→정책18/가치1이고,
상한 49,971,200 학습자 전이, phase 1 커리큘럼 직접 대전이다.
phase 2의 공개 모델 확보·호환·승리 기준 검증은 아직 남아 있다.

## 확인한 경로

- `games/pikachu_volleyball/{fetch.py,runtime.py,simulator.mjs,duckll_ui.mjs,duckll_matches.mjs,duckll_rallies.mjs}`
- 원본/DuckLL provenance와 `duckll_levels.json`, DuckLL 물리의 프레임 처리·벽 경계·선수/서브 초기화
- `envs/pikachu_volleyball/{__init__.py,config.py,state.py,reward.py,env.py,duckll.py,selfplay.py,opponents.py}`
- `envs/{registry.py,interfaces.py}`, `algorithms/{registry.py,ppo.py}`
- `models/{registry.py,mlp.py,heads.py}`, `configs/schema.py`
- `training/{extensions.py,optimizers.py,metrics.py,progress.py,checkpoints.py}`
- `runtime/{study.py,rollout_study.py,snapshot.py,paths.py}`

## 수학·데이터 흐름

- 수집 배열 `(128 steps,256 learner streams,36 features)`의 각 열에 독립 GAE를
  계산한 다음에만 펼친다. phase 1에서는 봇 행동/보상을 학습 데이터로 넣지 않는다.
- 일반 GAE는 `δ=r+γ V(next)*(1-terminal)-V(now)`,
  `A=δ+γλ*(1-terminal-or-truncated)*A_next`다. native truncation은 final_obs로
  bootstrap하고 경계를 끊는다. 이 게임의 1800프레임 제한은 terminal 실점이므로
  bootstrap하지 않는다. rollout 끝의 미완료 랠리는 현재 next_obs 가치로 bootstrap한다.
- PPO는 저장한 행동·old logprob·old value를 고정하고 ratio clipping, value clipping,
  entropy, minibatch advantage 정규화, gradient clipping을 적용한다.
  γ=.999, λ=.99, 32,768샘플/rollout, 미니배치128×256개×2epochs다.
- terminal의 final_obs와 autoreset 이후 obs는 별도 복사본이며 코트가 바뀌는 경계에서
  마지막 상태의 코트 정보를 보존한다. 양쪽 최신 self-play도 같은 원칙이다.
- 원작 한 프레임 순서는 공/월드 이동·착지 판단 → 예상 착지점 → 좌/우 선수 이동·봇
  입력 → 선수와 공 충돌이다. 래퍼가 이 순서를 재구현하지 않고 원본 함수를 호출한다.

## 수정 사항과 영향

1. **학습/평가의 선수 상태 분포 차이: 현재 실행에 반영됨.**
   이전 단일 랠리 학습은 매 득점 후 선수와 봇을 재생성했다. 전체 경기 평가는 기존
   객체를 유지하고 원본 new-round 초기화만 한다. 체크포인트 19,660,800의 L4
   진단에서 동일 초기 seed/RNG 유지 조건으로 선수 재생성 여부만 바꾸자 왼쪽 성적이
   0/4에서 4/4로 바뀌었다. 오른쪽은 양쪽 모두 0/4였다.
   새 옵션 `duckll_match_training=true`는 15점 경기 동안 선수·봇·RNG·상대를 유지하고
   득점자가 서브한다. 경기 종료/시간초과 때만 새 경기·상대와 교대 코트를 배정한다.
   GAE와 보상 경계는 매 랠리 terminal 그대로다. 현재 성능 향상 여부는 평가로 확인해야 한다.
2. **일반 train 진입점 NumPy 시드 누락: 작업 트리에 수정함.**
   Torch/환경 시드만 정하고 PPO minibatch shuffle에 쓰는 전역 NumPy RNG는
   호출자 상태에 의존했다. 이제 config.seed로 함께 설정한다.
   현재 실행은 보호 파이프라인이 이미 NumPy를 재시드하므로 이 결함의 영향을 받지 않는다.
3. **체크포인트 직접 덮어쓰기: 작업 트리에 수정함.**
   generic runner는 torch.save로 best/latest/final 파일을 직접 썼다. 외부 읽기 또는
   쓰기 중 오류 때 부분 파일 노출 위험이 있었다. 임시 파일 완성 후 원자적으로
   교체하고 실패 시 기존 파일을 보존하도록 변경했다. 모델 수학은 바뀌지 않는다.
   현재 frozen 실행에는 소스를 주입하지 않는다. 다음 fresh 실행부터 적용한다.

## 유지한 동작과 남은 가설

- 원작 공의 좌우 벽 범위는 `[20,432]`로 대칭이 아니다. 봇 서브 동작 수도 좌10/우8로
  다르다. canonical 반전은 공유 학습을 돕지만 게임을 대칭으로 만들지 않는다.
  실제 코트의 ±1 관측은 유지한다. 고정 affine 정규화는 clipping하지 않는다.
- 원본/DuckLL 파일은 수정하지 않는다. 커리큘럼은 매 랠리 결과를 기록하되 상대
  재선택은 경기 경계에서만 한다. 학습 승률 70%는 실제 경기 통과 판정이 아니다.
- 봇의 비공개 전술 상태와 RNG는 관측에 모두 들어 있지 않다. 현재 feedforward 36차원
  정책이 완전한 Markov 상태를 받는다고 주장하지 않는다. 필요하면 이력/모델을 분석한다.
- 확률적 행동만으로 해결된다는 가설은 지지되지 않았다. 같은 고정 모델의 26경기에서
  greedy 6승, sampled 3승이었다. 이 작은 표본을 일반적인 성공 확률로 해석하지 않는다.
- 현재 PPO/평가 코드에서 좌우 GAE 혼합, 부호 역전, reset 관측 bootstrap,
  평가 RNG의 학습 RNG 오염, 혼합 프로필의 월드 간 RNG 간섭 증거는 발견하지 못했다.
- 상태 유지 후에도 실력이 정체되면 오른쪽 수비/탐색, 보상 신호의 희소성, 학습 상대
  배분과 모델 표현을 분석한다. 검증 없이 특정 하이퍼파라미터가 원인이라고 단정하지 않는다.

## 검증

`measurements/pikachu_pipeline_audit_test.log`: **62 tests, 81.225s, OK**.

- CleanRL 기준 GAE·PPO 업데이트 수치 비교와 terminal/truncation 회귀
- 물리/입력·좌우 반전·고정 관측 정규화·최종 관측 보존
- DuckLL 13설정과 UI 프리셋, 혼합 월드·독립 RNG, serial/batch 평가 결과 일치
- 이어지는 학습 랠리와 원본 15점 경기의 프레임별 관측 일치
- 득실점·시간초과 보상, 경기 중 코트 유지와 경기 경계 교대
- 양쪽 최신 정책 self-play의 독립 GAE·행동·terminal 처리
- 실제 PPO 업데이트·저장·모델 복원·평가 연결
- 신규: 외부 NumPy RNG 상태가 달라도 같은 seed 학습의 최종 가중치가 정확히 일치
- 신규: 저장 도중 읽기는 기존 완성 파일을 보고, 쓰기 실패도 기존 파일을 보존

실험 완료는 학습 status뿐 아니라 study 완료, launcher exit0, best/final 각260경기
감사로 판정한다. phase 1 통과는 전체13설정·양쪽·서브 교차와 held-out seed에서
검증한 뒤에 판단하며, 통과 후에만 phase 2로 이동한다.
