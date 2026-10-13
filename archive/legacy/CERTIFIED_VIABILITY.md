# 무제한 플레이 인증기 개발 상태

## 현재 구현

게임 물리는 이전/현재 각도만으로 다음과 같이 정확히 표현된다.

```text
b_next = wrap360((2 + q/300)*b_current - b_previous + action*q)
```

`certified_viability.py`는 `Fraction` 구간 연산으로 사각 셀 전체가 안전한지
검사한다. `certified_markov.py`는 동역학 방향을 따라 기울어진 볼록 다각형을
wrap 경계별로 정확히 자르고, 각 조각의 전체 상이 선언한 후속 셀 안에
포함되는지 검사한다. 표본점 검사나 부동소수점 허용 오차는 사용하지 않는다.

휴대 가능한 JSON 인증서는 셀 꼭짓점과 `q`, 행동, 후속 셀을 데이터로만
담는다. `verify_markov_certificate()`가 이 데이터를 독립적으로 재검증한다.

`build_finite_markov_tube.py`는 실제 시작점 주위의 작은 유리수 다각형을
축 정렬 사각형으로 다시 감싸지 않고 정확한 선형상 그대로 전달한다. 따라서
후보 생성 코드와 검증 코드는 분리되며, 저장된 JSON만으로 모든 edge를 다시
검사할 수 있다.

`build_backward_markov_tube.py`는 마지막 안전 사각형을 고정 행동열의 wrap
분기를 따라 역전파하여 그 행동열이 보장하는 최대 볼록 시작영역을 계산한다.
`build_branching_markov_tube.py`는 여기서 더 나아가 매 프레임 세 행동과 가능한
wrap 분기를 모두 생성하고, 포함되는 중복 셀을 제거한 뒤 폭 제한 안에서
Markov DAG를 만든다. 폭 제한은 안전한 셀만 버리므로 거짓 실패는 만들 수
있지만 거짓 안전 판정을 만들지는 않는다.

## 현재 결과의 의미

10도 균일 격자는 실제 시작점 `(-1,0)` 주위의 셀을 2 update까지 인증하지만
4 update 역전파에서는 셀이 모두 사라진다. 이것은 게임 경로가 4 frame에서
끝난다는 뜻이 아니다. 면적 보존이면서 한 방향으로 팽창하는 선형상을 매번
축 정렬 사각형으로 감싸면서 생기는 과대근사 때문이다.

고정된 `q=90`에는 같은 격자에서 286개 셀의 제어 불변집합이 남는다.
`q=360`에서는 남지 않는다. 실제 게임의 `q`는 계속 증가하므로 두 결과는
인증기 진단일 뿐 무제한 플레이 증명이 아니다.

고정 행동열의 64프레임 역방향 tube는 시작점에서 면적 약 `89.62 deg²`,
최소 경계거리 약 `0.1713°`인 영역을 인증했다. 행동과 wrap 분기를 분할한
폭 64의 32프레임 Markov DAG는 1,921개 edge를 모두 통과했고, 시작점을
포함하는 가장 큰 셀의 면적은 약 `624.43 deg²`, 최소 경계거리는 약
`1.19°`였다. 따라서 앞선 균일 격자의 4프레임 소실은 실제 생존 한계가 아니라
셀 모양과 분기 표현의 문제였음이 확인됐다.

`q=360*k` 앞뒤 9프레임을 폭 32로 비교한 결과, 영점 평형 주변의 인증 셀은
`k=1,2,4,8` 모두 존재했지만 빠르게 수축했다.

```text
k                 1          2           4           8
면적(deg²)        2.5596     0.09124     0.001388    1.008e-5
영점-경계 거리    0.006192   2.229e-4    3.199e-6    2.328e-8
```

따라서 영점 주변에 고정 폭의 강인 불변집합이 있다는 방식으로는 모든 `k`를
처리할 수 없다. 다음 증명은 `k`에 따라 수축하는 시간가변 셀의 크기와 실제
시작 경로가 그 셀에 접근하는 속도를 함께 다뤄야 한다.

## 무제한 판정을 위해 남은 조건

유한 JSON edge를 많이 만드는 것만으로는 충분하지 않다. 다음 두 항목을 모두
증명해야 한다.

1. 실제 시작점이 시간에 따라 변하는 인증 셀 사슬에 들어간다.
2. 모든 정수 `k`에 대해 행동 차이가 사라지는 `q=360*k` 전후를 통과시키는
   동일한 귀납 규칙이 존재한다.

다음 구현 목표는 기존 MPC가 만든 경로에서 동역학의 안정/불안정 방향에 맞춘
다각형 후보를 만들고, 실패 반례가 나온 면만 분할하는 CEGAR 방식의 Markov
partition 생성기다. 생성기는 후보만 만들며 최종 판정은 현재의 정확 검증기가
담당한다.

## 실행

```powershell
conda run -n walk-the-stork python analyze_certified_viability.py
conda run -n walk-the-stork python build_finite_markov_tube.py --horizon 64
conda run -n walk-the-stork python build_backward_markov_tube.py --horizon 64
conda run -n walk-the-stork python build_branching_markov_tube.py --horizon 32 --width 128
conda run -n walk-the-stork python analyze_collapse_windows.py --multipliers '1,2,4,8' --half-frames 4 --width 32
conda run -n walk-the-stork python -m unittest test_certified_markov.py test_certified_viability.py test_finite_markov_tube.py test_backward_markov_tube.py test_branching_markov_tube.py test_infinite_survival.py
```

개발 보고서는
`measurements/infinite_survival/certified_viability_development.json`에 저장된다.
