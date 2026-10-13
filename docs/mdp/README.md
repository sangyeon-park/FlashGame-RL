# 게임별 MDP 설명

이 문서는 **현재 실행 코드**를 기준으로 작성했다. 각 문서에서 수식, 변수의 의미, 관측 인덱스, 실제 초기 상태의 행동열을 함께 읽을 수 있다.

| 게임 | 문서 | 관측 | 행동 | 기본 학습 보상 |
|---|---|---:|---|---|
| 황새 걷기 | [walk-the-stork](walk-the-stork.md) | 3 | 왼쪽/없음/오른쪽 | 생존 +0.01, 사망 -1 |
| 고군분투 | [struggling](struggling.md) | 167 | 버튼 뗌/누름 | 생존 +0.01, 사망 -1 |
| QWOP | [qwop](qwop.md) | 288; curriculum 289 | Q/W/O/P 16조합 | 진행량 + 종료 시 completion_distance 정산 |

MDP는 `M=(S,A,P,R,ρ₀,종료 규칙)`으로 읽으면 된다. `S`는 다음 상황을 결정하는 내부 상태, `A`는 가능한 행동, `P`는 다음 상태를 만드는 규칙, `R`은 학습 보상, `ρ₀`는 시작 상태다. 에이전트는 전체 `S` 대신 관측 `o=f(S)`를 받는다. 전체 simulator가 MDP여도 압축 관측이 모든 상태를 담는다는 보장은 별도다. 할인율 `γ`는 게임 물리가 아니라 learner 설정이며 현재 PPO/PQN 기본값은 0.99다.

문서의 **실측 예시**는 화면을 조작한 기록이 아니라 현재 로컬 simulator를 원래 reset 상태에서 실행한 데이터다. [examples](examples/)의 JSON에는 생략하지 않은 관측 전체, 인덱스 이름, 설정, 행동, 보상, 종료, 소스 hash가 있다. 표시용 소수 반올림과 원본 float32 값은 구분한다. **계산 예시**와 **상태 주입 예시**는 별도로 표시한다.

재생성:

```powershell
python -m tools.benchmark.export_mdp_examples
```

세 API의 reset·종료 관측 계약은 [API](../API.md), 새 구성 요소 구현은 [확장 안내](../EXTENDING.md)를 참조한다.
