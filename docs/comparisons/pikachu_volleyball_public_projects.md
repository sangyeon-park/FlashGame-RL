# 피카츄 배구 강화학습 참고 프로젝트

확인일: 2026-10-17. 공개 코드와 문서를 확인한 프로젝트 중 학습 설계·실험·게임 연동에 참고할 만한 것만 추렸다.

각 프로젝트의 관측·행동·보상·종료, 알고리즘, 평가 결과와 구현상 주의점은 [상세 비교 문서](pikachu_volleyball_public_projects_detailed.md)에 정리했다.

추가 검토: [관측 변수·20차원 축소 재검토](pikachu_volleyball_observation_analysis.md), [학습 상대·self-play·정책 풀 상세 분석](pikachu_volleyball_training_opponents.md).

| 프로젝트 | 학습 방식·핵심 특징 | 참고할 부분 |
| --- | --- | --- |
| [hankluo6/Pikachu-VolleyBall-RL](https://github.com/hankluo6/Pikachu-VolleyBall-RL) | Python Gym 환경에서 PPO·ES와 각각의 self-play를 비교. 고정 submodule의 Random판은 공을 중앙에서 무작위 속도로 시작한다. PPO self-play는 과거 정책 풀, ES self-play는 ±noise 후보 간 대전을 사용한다. | 알고리즘 비교, 내장 AI 상대 학습과 self-play의 차이. [실험 결과](https://github.com/hankluo6/Pikachu-VolleyBall-RL/blob/master/TRAINING.md) |
| [v-ade-r/Pikachu-Volleyball-AI-RL](https://github.com/v-ade-r/Pikachu-Volleyball-AI-RL) | PPO 리그 학습. 70차원 관측·13행동, 좌우 관측 반전, 과거 상대 우선순위 샘플링, 초기 중간 보상의 점진적 제거를 구현했다. | 상대 선택과 보상 커리큘럼. [학습 코드](https://github.com/v-ade-r/Pikachu-Volleyball-AI-RL/blob/main/train.py) |
| [helpingstar/pika-zoo](https://github.com/helpingstar/pika-zoo) | 두 플레이어를 제어할 수 있는 PettingZoo 환경. 35차원 상태·18행동과 행동 단순화·관측 정규화 등의 래퍼를 제공한다. | 양쪽 제어 API와 self-play 환경 설계. 학습 완료 모델보다 환경 구현이 중심이다. |
| [Lyusungwon/Alphachu](https://github.com/Lyusungwon/apex_dqn_pytorch) | 실제 EXE의 화면을 전처리해 4프레임을 CNN에 입력하고 Ape-X DQN으로 학습한다. 여러 Actor의 경험 수집과 Learner를 분리한다. | 이미지 관측, 분산 수집, 우선순위 경험 재생. 상태 벡터 기반 PPO와는 실행 비용·조건이 다르다. |
| [LucaPalumbo/pikachu-volleyball-RL](https://github.com/LucaPalumbo/pikachu-volleyball-RL) | Python 물리 엔진·Gymnasium에서 PPO 학습. 17차원 상태와 여러 중간 보상을 사용하며, 별도의 self-play 코드와 웹 추론 연결을 제공한다. | 보상 설계와 WebSocket 기반 브라우저 연동. [환경·보상 코드](https://github.com/LucaPalumbo/pikachu-volleyball-RL/blob/main/src/AI/environment.py) |

## 게임 엔진·평가 상대

- [gorisanson/pikachu-volleyball](https://github.com/gorisanson/pikachu-volleyball): 원작을 역공학한 JavaScript 게임. 현재 우리 headless 학습 환경의 물리 엔진 기반이다.
- [DuckLL/pikachu-volleyball](https://github.com/DuckLL/pikachu-volleyball): 강화된 규칙 기반 AI. 현재 우리 실험의 13설정 평가 상대다. 강화학습으로 만든 정책은 아니다.

## 비교할 때 주의할 점

- 프로젝트마다 물리 엔진, 관측·행동, 보상, 에피소드 종료 조건과 상대가 달라 공개 점수·승률을 직접 비교할 수 없다.
- 공개 스크립트의 설정과 배포 모델의 실제 학습 이력은 구분해야 한다. 위 프로젝트의 결과를 우리 DuckLL 13설정 성적으로 해석할 수 없다.
