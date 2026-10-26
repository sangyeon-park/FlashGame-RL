# 오른쪽 단일 PPO 대 환경별 고정 DuckLL — 2026-10-22

사용자 요청: 오른쪽을 우리 agent로 학습하고 왼쪽 DuckLL은 환경 생성 시 무작위로
정한다. 규칙은 직전 실험과 동일하게 유지한다. 각 물리 환경의 DuckLL13 설정을
생성자에서 균등 추출하고 그 환경의 모든 랠리 리셋과 명시적 재시드에서도 고정한다.
커리큘럼, 상대 정책 학습, 이전 모델 가중치 이식은 사용하지 않는다.

```text
왼쪽: 각 환경 생성 시 정한 DuckLL 규칙봇
오른쪽: 정규화35특징 → 512 ReLU → 512 ReLU → 정책18 / 가치1
```

`model=pikachu_right_court`: 단일290,835파라미터 모델이며 actor/critic이 은닉층을
공유한다. 환경은36열 관측을 전달하고 마지막 실제 코트+1은 오른쪽 입력인지
검증하는 데만 쓴다. 네트워크 첫 층에는35특징만 들어간다. 왼쪽 입력은 오류로
거부하여 미학습 왼쪽 모델의 평가 성적이 합쳐지지 않게 한다.

| 항목 | 이번 실행 |
|---|---|
| 초기화 | fresh seed3, checkpoint/optimizer/RNG 이전 없음 |
| PPO | gamma=.99, GAE lambda=.95 |
| optimizer | AdamW lr=.0001고정, eps1e-8, weight decay0 |
| 수집 | 250환경 × 125프레임 =31,250전이/rollout |
| 업데이트 | minibatch125, 2epochs, 500optimizer steps/rollout |
| 전체 예산 | 정확히30,000,000오른쪽 전이, 960rollouts |
| 기타 PPO | clip=.2, value clip사용, entropy=.01, value계수=.5, maxgrad10 |
| 모델 | ReLU, 고정 관측 정규화, no LayerNorm, no SIGReg |
| 공 시작 | 매 랠리 x정수20~432균등 추출; y0/vx0/vy1, 과거 좌표도 새 시작점 |
| 선수 시작 | 왼쪽36/오른쪽396, jitter없음 |
| 학습 에피소드 | 직전처럼1랠리; 득점+1/실점-1/진행0/timeout-1 |
| 랠리 제한 | 1,800물리프레임(원작25FPS환산72초), terminal실패 |
| 상대 배정 | DuckLL13 중 환경 생성 시 고정, 설정별 환경 수를manifest에 보존 |
| 계산 | CPU, Torch1thread |

직전에는250학습 스트림이125물리세계의좌우각각이었고 오른쪽은총15M전이를 받았다.
이번에는250개 모두 오른쪽 학습 스트림이므로 물리세계250개, 물리프레임총30M이며
오른쪽이30M전이를 받는다. 전체batch/미니배치/epochs를 유지하지만 오른쪽의
총 경험이2배라는 비교 조건 차이는 남는다. 봇 데이터는 PPO에 넣지 않는다.

학습용 DuckLL 선수·봇 객체는 직전1랠리 학습과 같이 매 랠리 재생성한다. **고정되는
것은 환경별 DuckLL 설정**이다. 봇의 모든 내부 RNG 상태를 영구 고정한다는 뜻은 아니다.
원본/DuckLL physics와 RNG파일은 수정하지 않고 학습 래퍼에서 공 시작만 바꾼다.

평가는 오른쪽 코트만 사용한다. 매100rollout(3,125,000전이)마다13설정×최초서브2종
=26경기, 원작 시작 조건의15점 선승이다. 종료 후best/final 각각260경기를 평가한다.
설정당20경기이며 처음 서브는 좌우10경기씩이다. 기존 양코트260경기와 좌우 구성이
다르므로 전체승률을 그대로 같은 시험으로 비교하지 않는다. 상대별 오른쪽 결과를 비교한다.

검증:

- `measurements/pikachu_right_duckll_test_20261022.log`:4개/19.387초, OK.
- `measurements/pikachu_right_duckll_regression_20261022.log`:44개/61.850초, OK.
- 고정 프로필의 부분리셋/전체리셋/재시드 보존, 같은seed 재현, 실제 랜덤 공 시작,
  오른쪽 단일모델 갱신/저장/복원, 오른쪽만 양서브 평가, 기존 좌우 평가 회귀를 확인했다.

실행 준비: `python -m experiments.pikachu.right_duckll`.
준비 포인터는 `measurements/pikachu_prepared_right_duckll.json`이다.
소스/설정을 동결하고 전체rollout 사전 검증을 폐기한 뒤 다시seed를 설정해 시작한다.
WMI hidden supervisor가 Codex상속job 밖에서 실행하며, 기존12GiB job/mutex를 쓴다.
30M과최종감사후종료하고자동연장/재학습하지않는다. 이전실험과아티팩트는보존한다.
