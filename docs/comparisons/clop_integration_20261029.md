# CLOP Flash 연결 검증 — 2026-10-29

공식 CLOP SWF를 다운로드하고 원본 Nape 물리를 동기식 Ruffle 환경으로 연결했다. 환경 ID `clop`, Gymnasium ID `FlashGameRL/CLOP-v0`, 관측 358차원, H/J/K/L 행동 16개이다. 기존 PPO/PQN과 일반 학습·평가 CLI를 사용한다. 자세한 기믹·관측·보상·종료 계약은 [MDP 문서](../mdp/clop.md)에 있다.

이 결과는 원본 엔진 실행과 학습 연결의 검증이다. 고속 독립 Nape 포트나 원래 시작점부터의 완주 정책을 완성한 결과는 아니다. 긴 본 학습은 시작하지 않았다.

## 출처와 엔진 보존

- 공식 URL: <https://www.foddy.net/legacy/CLOP.swf>
- 원본 SHA-256: `d99b9109f1c9a18573c9593d6b330db15708faa1367ff3b97a0af80aa30c2bc0`
- 학습 SWF SHA-256: `fbfd9535add5aae2680bfb1c38965dadac83f4adf158ec2dc8f3afc7a056b645`
- `games/clop/assets/provenance.json`에 빌드 소스와 SWF 해시를 저장했다.
- 생성 SWF를 다시 추출한 Nape 계열 및 PhysicsData/Effector 288개 클래스가 원본 추출 소스와 전부 같았다.
- Horse의 update/reach/calculateAngles, PlayState.update, FlxGame.step/update 6개 메서드 본문도 공백 정규화 후 일치했다. AVM2 명령 바이트 자체가 같다는 판정은 아니다.

원본의 `8 × space.step(1/480,17,7)`과 물리 → Horse 입력 제어 순서를 유지했다. Flixel 표시 시간은 업데이트당 0.016초, 물리 시간은 1/60초로 구분했다. 목표 도착의 결과 패널 지연은 도착 플래그로 바꾸고 자동 재시작은 학습기에 맡겼다.

## 유한 궤적과 환경 수명 검증

명령:

```powershell
python -m games.clop.validate --output measurements/clop_validation_20261029 --frames 96
```

근거는 `measurements/clop_validation_20261029/validation.json`, `original_update_parity.npz`이다.

| 검사 | 결과 |
|---|---|
| 행동열 | 0–15 각 고정 마스크 16열 + seed123 무작위 4열 |
| 길이 | 각 96업데이트, 총 1,920전이 |
| 비교 | 원본 FlxGame.step/update 경로 대 동기식 PlayState.update 경로 |
| 관측·통계 | 매 전이의 358개 float32 관측과 보상·종료·프레임·return·거리·점수·성공·속도 전부 정확히 일치 |
| 독립 world | 배치 행과 별도 단일 world의 궤적 일치 |
| inactive 행 | 관측·시간·입력 진행 없음, 보상 0 |
| reset | 새 초기 관측 일치 |
| same-step autoreset | 제한 8업데이트의 마지막 관측 및 통계를 초기화 전 값으로 보존 |
| 시간 제한 | 게임 종료와 구분되는 truncation |
| 벽시계 정지 | 요청하지 않은 동안 물리 진행 없음 |

위 96업데이트 행동열들은 게임의 자연 사망·도착까지 도달한 검사가 아니다. Adobe Flash Player와의 비교나 전체 게임의 모든 행동열 동등성 증명으로 확대하지 않는다.

## 기믹 분기 검증

`python -m games.clop.validate_mechanics --output measurements/clop_validation_20261029/mechanics.json`으로 별도 검증 SWF를 생성했다. 학습용 SWF에는 주입 명령을 넣지 않았다.

| 별도 상태 주입 fixture | 다음 원본 업데이트의 결과 |
|---|---|
| body2.x = -7610 | 원본 목표 분기 실행, terminated=True, success=True |
| body2 = (-5000,600) | 원본 추락 분기 실행, terminated=True, success=False |
| 전방 카운터=100, 연속 전방 입력=6 후 H 누름 | Lame Mode 활성화, 뒤쪽 8개 모터만 비활성화 |
| 종료 world를 reset 없이 다시 진행 | 명시적 오류로 거부 |

이 fixture들은 도착 위치나 카운터를 주입한 검사이며 원래 시작점에서 완주하거나 해당 모드를 해제한 플레이 결과가 아니다.

## 실제 PPO/PQN 연결 시험

두 알고리즘 모두 seed 1, CPU/Torch 1 thread, 새 모델·optimizer로 시작했다. 각 64 physical updates, 2개 환경 × 16 rollout steps × 2 updates이다. 환경 제한·평가 제한은 검증용 16업데이트이며 기본 과제의 18,000업데이트와 구분한다. 원작 전체를 학습할 수 있는 예산으로 해석하지 않는다.

PPO의 실제 모델:

```text
358 → Linear(64) → ReLU → Linear(64) → ReLU ┬→ Linear(16) policy
                                           └→ Linear(1) value
28,241 parameters; shared trunk; LayerNorm off
```

PQN의 실제 모델:

```text
358 → Linear(64) → LayerNorm → ReLU → Linear(64) → LayerNorm → ReLU → Linear(16) Q
28,432 parameters
```

공통 설정은 AdamW, lr=2.5e-4, weight decay=0, γ=.99, minibatch 2, epochs 2, hidden 64, eval interval 1, gradient cap 10, lr annealing off, SIGReg 0이다. PPO는 GAE λ=.95, clip=.2, entropy=.01, value coefficient=.5이다. PQN은 Q(λ)=.65, epsilon 1.0→.01, exploration fraction .1이다. 정확한 resolved 설정과 모델 출력은 각 실행의 `config.json`, `startup_summary.txt`에 있다.

| 검사 | PPO | PQN |
|---|---|---|
| 실행 | `runs/clop/ppo_smoke_20261029` | `runs/clop/pqn_smoke_20261029` |
| 상태 | completed, 64 steps, 2 updates | completed, 64 steps, 2 updates |
| LayerNorm | 없음 | 사용 |
| 학습 전후 모델 해시 | 다름 | 다름 |
| 체크포인트 | best/latest/final 저장 | best/latest/final 저장 |
| 저장 모델 독립 재평가 | 저장된 평가 수치와 일치 | 저장된 평가 수치와 일치 |
| 걸린 시간 | 약 29.30초 | 약 28.79초 |

걸린 시간에는 생성·초기화·평가 등이 포함되며 궤적 검증도 동시에 실행 중이었다. 순수 엔진 처리량이나 큰 배치의 예상 속도로 쓰면 안 된다. 현재 Ruffle 실행은 느려서 대규모 본 학습 전에 속도와 메모리를 따로 측정해야 한다.

근거: `measurements/clop_smoke_20261029/summary.json`, 각 알고리즘의 `*_evaluation.json`, 실행 폴더의 TensorBoard 및 checkpoints. 짧은 시험의 성공률은 0이며 정책의 완주 성능을 검증하지 않았다.

## 회귀 검사와 패키징

- CLOP 계약 검사 4개와 기존 extension 검사 7개: 통과.
- CLOP 검사와 QWOP Flash·환경 수명 검사 묶음 10개: 통과. CLOP 중복을 제외하면 총 17개 관련 검사이다.
- Python 문법 검사와 `git diff --check`: 통과.
- 실제 wheel 307개 항목을 검사했다. CLOP Python/ActionScript bridge/config 파일이 들어 있고, 다운로드된 CLOP 자산과 LYiHub vendor 파일은 없다. 근거: `measurements/clop_package_20261029/validation.json`.

기존 게임·학습 결과를 옮기거나 이어 학습하지 않았다. 이 변경은 로컬 작업이며 이 요청에서 commit/push를 실행하지 않았다.
