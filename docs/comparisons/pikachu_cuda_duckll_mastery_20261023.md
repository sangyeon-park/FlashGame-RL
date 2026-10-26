# GPU DuckLL 단계별 PPO 실험 — 2026-10-23

사용자 요청: 제안한16384환경×128스텝 PPO 설정으로 새 학습을 시작하고,
최근 CPU DuckLL 실험처럼 한 단계의 평가 기준을 통과하면 다음 단계로 진행한다.
DuckLL GPU 이식·검증을 먼저 수행하는 방안을 사용자가 선택했다.

## 모델과 최종 설정

오른쪽 전용35입력→256ReLU→256ReLU→정책18/가치1,79,891파라미터.
전송 관측36열 중 마지막 physical-side 태그는+1인지 검증 후 네트워크 입력에서 제외한다.
새seed9, 기존 모델/optimizer/RNG 이전 없음. CPUseed8 실험과는 별개의 실험이다.

| 항목 | 값 |
|---|---:|
| num_envs / num_steps | 16384 /128 |
| rollout batch | 2,097,152 |
| num_minibatches / minibatch size |64 /32,768 |
| update_epochs / 최대optimizer steps |2 /128 |
| AdamW LR / eps / weight decay |.00025 /1e-8 /0 |
| gamma / GAE lambda |.99 /.95 |
| target KL |.01 |
| max gradient norm |1.0 |
| policy/value clipping |.2 /enabled |
| entropy / value coefficient |.01 /.5 |
| advantage normalization |enabled |
| LayerNorm / LR annealing |off /off |
| 평가 주기 |매rollout,2,097,152전이 |

target KL은 epoch 마지막 minibatch의 approximate KL로 나머지 epoch를 중단하는
기존 구현이다. adaptive LR이 아니며 한epoch64optimizer steps 내부에서 즉시 멈추지 않는다.
네트워크·보상·gamma도 이전 CPUseed8과 다르므로 GPU 전환만의 인과 비교는 아니다.

## 상대·승급·종료 조건

순서: L0→L3→L1→L7→L6→L2→L5→L4→L10→L9→L8→L10+serve→L8+serve.
현재단계20개의15점경기에서13승이상·timeout0을2회연속기록하면 다음 단계로 간다.
현재상대75%,이전통과상대25%복습. 복습 가중치는.05+(1-평가승률)^2.
새 상대는 자연스러운 rally reset에서만 적용하고 진행 중 rally를 강제로 바꾸지 않는다.
모든 단계 통과 뒤에는13종을 같은 약점 가중치로 복습하며 영구 제외하지 않는다.

보상은 득점+1/실점-1/1800프레임timeout-1,비종료0.
학습 시작 분포는 원래 서브 공x±12,선수x±4 범위,코트전체 공x랜덤은 사용하지 않는다.
매평가에는13종×20경기,각초기선공10경기씩,총260경기를 원래 시작에서 greedy로 수행한다.
평가는 항상 수정하지 않은 pinned JavaScript/DuckLL CPU 엔진이다.

전체13단계의승급을완료해야최종인증을시도한다. 같은가중치가 선택seed10001의260경기전승,
새확인seed(20001부터시도마다증가)의260경기전승을모두만족해야종료한다.
best/final을재로딩해각각260경기재감사한뒤정상종료한다. 고정30M예산으로멈추지않는다.
달성 시간/가능성을 보장하지 않으며 오류시 자동 재시작·설정변경·self-play 이전은 하지 않는다.

## CUDA 이식과 검증

원본DuckLL commit21e32c13becec2a55fe24082d8720667b894cd76,
physics.js SHA25632e96c1b2804b56b074e002579e1f1b243964b004b93366007b6184121787f4f.
원본 파일은 수정하지 않았다. generator는 고정hash의JS AST만 받아 CUDA함수를 생성하며
지원하지 않는 문법은 오류로 거부한다. JavaScript 수치 연산을double로 유지하고
bitwise 연산의int변환과평가순서를명시적으로보존한다.

World는96개의double(768bytes),물리/AI/reset RNG는세계별분리상태다.
원본의최대1000프레임예측과첫34경로의6방향강타예측을lazy경로로재계산한다.
이후경로에서마지막predict배열을재사용하는원본동작도보존한다.
전체예측배열을세계마다저장하지않아16384세계의메모리사용을줄인다.
학습rollout/GAE/PPO/bot action/reset은CUDA에있고,로그·checkpoint·원본평가는CPU작업이다.

13종·양코트·양서브의12,143개전이를고정JS와대조했다. 자연발생2,715전이와
접촉/공중상태주입9,428전이를포함한다. 물리·상대숨은상태·물리/AI RNG·raw관측·종료event는
정확히일치하고정규화관측은float32허용오차로검사한다. canonical action 반전도독립대조한다.
유한한검증이며모든상태의형식적동치증명이나학습성공증거가아니다.
전체CPU/GPU스케줄의난수소비는서로다르므로같은global seed의전체경험일치를주장하지않는다.

기존피카츄회귀82개통과후canonical adapter와단계건너뛰기방지검증을추가했다.
GPU테스트의가짜평가기는수명주기검증용이며실제전승결과로보고하지않는다.
실제최대크기사전학습은2,097,152전이/128optimizer steps,5.97초,약351k전이/초,
PyTorchpeak571,396,608bytes였다. 이는초기L0의단일사전검증이며정기JS평가/저장시간을제외한다.
사전업데이트는폐기하고본학습은동일seed9초기가중치로재초기화한다.

실험포인터:`measurements/pikachu_cuda_mastery_prepared.json`.
준비그룹:`measurements/pikachu_cuda_duckll_mastery_seed9_20261023_145509`.
실행결과:`runs/pikachu-volleyball/ppo_cuda_right_duckll_mastery_16384x128_seed9_20261023_145509`.
재생성개발도구는esprima4.0.1을사용하며학습런타임에는추가Python의존성이없다.

## 본학습 시작 확인

2026-10-23 15:00:59 KST hidden WMI supervisor시작.
source782개hash와실제config/초기모델hash를검증했다.
최종동결소스사전검증6.71초/약312.5k전이초,업데이트폐기후초기화.
실제첫rollout2,097,152전이/128optimizer steps완료,원본JS260경기평가진행을확인했다.
launch PID476000,pipeline PID10324,12GiBjob/GPUallocator50%,stderr0.
초기hash`021e82146d92a547ce73092b6cf3a67cb6465fbcce985136f90c6958a54f95c8`. 상세증거는group/startup_check.json과learning.jsonl.
정기보고automation은새로만들지않았고,단계진행은학습프로세스가자동으로처리한다.
