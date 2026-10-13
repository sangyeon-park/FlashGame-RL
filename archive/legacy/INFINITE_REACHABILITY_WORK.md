# 원래 시작점의 무한 생존 판정: 현재 작업

## 판정할 명제

정확한 유리수 물리에서 첫 행동의 `q_0=501/500`, 시작 각도쌍은
`(b_{-1},b_0)=(-1,0)`이다. `q_t=(501+t)/500`이고 행동은
`a_t∈{-1,0,1}`이다.

```text
(x,y) -> (y, wrap360((2+q_t/300)*y-x+a_t*q_t))
안전 각도: -110 <= y <= 80
```

목표는 이 시작점에서 모든 유한 시각에 안전한 행동열이 존재하는지 판정하는
것이다. 부동소수점 MPC 경로와 상태 주입 실험은 후보를 찾는 자료이지 이
명제의 정확한 도달성 증거가 아니다.

## 구현한 두 종류의 유한 인증

- `certified_markov.verify_finite_markov_tube()`는 내부 근사 인증서의
  시작점 포함, 모든 시간층의 간선, 정확한 `q_t`, 다음 시간층 연결,
  전체 셀의 안전성을 확인한다. 성공하면 지정한 유한 horizon의
  생존을 증명한다. `verify_markov_certificate()`의 개별 간선 검사만으로
  이 조건을 대체하지 않는다.
- `certified_outer_reachability.py`는 폐구간 격자 셀의 *가능한* 다음
  셀을 모두 보존하는 외부 근사다. 저장된 인증서의 누락 셀을 별도
  반복으로 재검사한다. 시작점이 첫 층에서 빠지면 그 horizon의 모든
  행동열이 실패함을 증명한다. 시작점이 남으면 결과는 미판정이다.
  이 도구에는 폭 제한이나 표본점 판정이 없다.

현재 회귀 검사에서는 q=360의 `(80,80)`을 한 업데이트 불가능으로
인증했다. 인증서는 `measurements/infinite_survival/outer_q360_80_80_h1_s10.json`에
있다. 원래 시작점은 10도 격자·16업데이트 외부 근사에 남는다.
첫 층의 193셀이 여러 horizon에서 유지되어, 이 해상도만 늘리는
방법은 판정력이 낮다. 이는 무한 생존의 근거가 아니다.

`exact_backward_viability.py`는 별도로 모든 행동·래핑 가지의
정확 다각형 역상을 만들고 접점·선분도 보존한다. 4업데이트의
시작 조각 450개는 포함 제거 후 186개가 된다. 이는 소멸 인증에
필요한 **외부를 빠뜨리지 않는** 국소 연산이지만, 한 취약 구간
전체를 다룰 압축 정리는 아직 없다.

`compact_q1080_reachability.py`는 행동과 래핑을 정수 `u_n`
하나로 합쳐 합동조건과 선형 점화식으로 모든 경로를 표현한다.
q=1080 중심의 생존 조건은 `m=-2,-1,0,1`의 네 유리수 띠다.
이 정확한 표현의 변수·제약식 개수는 지평선에 선형이지만,
식의 충족 가능성을
아직 판정하지 못했으므로 도달 집합과 패배 영역의 분리 증명은
아니다. 첫 업데이트의 두 실제 후속 상태를 볼록 병합하면 영점이
포함되므로, 단순한 볼록 외부 근사는 소멸 인증에 사용할 수 없다.

더 강하게, 기존의 정확 경로가 `q=360` 직후 도달한 각도쌍은
두 좌표 모두 `(-1/500,0)` 안에 있다. 0이 격자선인 폭
`s≥1/500` 균일 폐격자는 이 도달점과 영점을 같은 셀에 넣는다.
영점은 영원히 안전하므로 이 격자의 완전 역방향 외부 근사는
**어떤 지평선에서도 원래 시작점을 제거할 수 없다.**
`certified_grid_alias_obstruction.py`는 기존 정확 경로의 해시와
역산한 정수 부등식을 확인한다. 실제 소멸 여부와 무관한
추상화 한계이므로, 앞으로는 적응 분할이나 더 강한 산술 표현이
필요하다.

`audit_exact_action_prefix.py`로 처음부터의 실제 게임 로그 행동을
정확한 유리수 물리에서 다시 실행했다. 같은 행동열은 **534업데이트**
안전했지만 535번째에는 정확 각도가 약 `83.491°`로 안전 상한을
넘었다. 로그의 같은 프레임 부동소수점 각도는 약 `-15.566°`였다.
534개 행동의 원래 시작점 도달 증거는
`measurements/infinite_survival/true_start_exact_prefix_534.json`에
저장했고 독립 검증했다. 이 차이 때문에 148만 프레임 부동소수점
모델 경로를 정확 실수 경로의 유한 prefix로 그대로 옮길 수 없다.
실패 직전의 534번째 행동을 `+1`에서 `-1`로 바꾸고, 이후에는
정확한 다음 각도 여유가 가장 큰 행동을 고르면 원래 시작점에서
**3,000업데이트**까지 안전하다. 이 행동열도
`true_start_exact_prefix_3000.json`에 저장해 독립 검증했다.
큰 유리수 종점은 16진 정수 분자·분모로 보관하며, 검증기는 해시가
아닌 실제 정수의 정확한 일치를 검사한다. 이 역시 유한 증거다.

### 첫 q=360 중심까지의 정확 도달

`exact_integer_walk.py`는 각도쌍을 공통 분모 `150000^n`의 정수로
표현하고 래핑과 안전 부등식을 정수로 검사한다. 기존 3,000프레임
유리수 인증서와 종점이 일치한다. 독립적인
`verify_exact_action_prefix_integer()`도 모든 행동을 처음부터 다시
실행한다. 짧은 경로에 대해서는 기존 `Fraction` 검증기와 결과가
일치하는지 검사했다.

1단계 여유 탐욕 선택은 137,880프레임에서 끝났다. 정확 분기와
`plan_exact_chunks.py`의 다중 프레임 후보 탐색을 사용해 경로를
연장했다. 수치 정밀도는 후보 제안에만 사용하고, 채택한 각 행동은
정수 전이로 확인했다. 안전 구간 폭이 360도보다 작으므로 저장된
행동을 사용해 `trim_exact_prefix.py`로 유일한 안전 이전 상태를
역산할 수 있다. 이를 이용해 막힌 경로의 100~500프레임 전부터
다시 탐색했다.

최종 행동열은 원래 시작점에서 **179,504업데이트**까지 안전하다.
`q=360`은 179,500번째 업데이트이며, 그 뒤 4업데이트까지 포함한다.
저장된 [인증서](measurements/infinite_survival/true_start_exact_prefix_q360_plus4.json)를
독립 정수 검증기로 처음부터 재생해 `ok=true`를 확인했다.
179,500번째 업데이트 직후 각도쌍은 약
`(-0.00104701666°, -0.00155777040°)`, 마지막 각도쌍은 약
`(-0.00012104737°, 0.00025604942°)`다. 이 수치는 표시용 근삿값이고
인증은 정수 분자·분모로 수행한다.
179,496번째 직후 각도쌍은 약 `(-0.00031475°, -0.00281386°)`다.
따라서 179,496번째 직전의 현재 각도 `-0.00031475°`는 앞서 인증한
영점 상자 반폭 `6^(-9)≈0.0000000992°`보다 크다. 실제 통과 경로는
그 단순한 국소 상자 진입 정리로 설명되지 않는다.

따라서 **첫 제어 붕괴 중심은 원래 시작점에서 정확하게 통과 가능**하다.
이는 두 번째 중심 `q=720`이나 모든 `k`에 대한 도달성, 무한 생존을
증명하지 않는다. 첫 중심에 도달한 경로를 알려진 비영 무입력 불변곡선에
들어간 경로로 취급할 수도 없다.

### 두 번째 중심과 한 주기 집합 전이

같은 정확 정수 물리에서 행동열을 더 연장해 **359,504업데이트**까지
안전한 [원래 시작점 인증서](measurements/infinite_survival/true_start_exact_prefix_q720_plus4.json)를
얻었다. `q=720`은 359,500번째 업데이트다. 전체 행동열을 별도
정수 검증기로 처음부터 재생해 `ok=true`를 확인했다. 359,495번째
직후 진입 각도쌍은 약 `(-38.6690°, -96.0659°)`이고,
359,504번째 직후는 약 `(-0.4403°, -5.6171°)`다. 둘 다 표시용
근삿값이며 안전 판정은 정확 정수로 했다.

두 중심 직전의 **실제로 도달한 단일 상태**에서 9업데이트 동안 가능한
행동열을 완전 열거했다. 첫 중심에는 `3^9=19,683`개가 모두 안전했고,
두 번째에는 7,533개가 안전했다. 인증서는 각각
`reached_q360_safe_suffixes_9.json`, `reached_q720_safe_suffixes_9.json`이다.
이는 고정된 진입 상태의 모든 9단계 행동열이며, 같은 시각에 원래
시작점에서 도달 가능한 모든 상태의 집합은 아니다.

`certified_reached_cycle_transfer.py`는 179,504번째 상태를 중심으로
반폭 `1/(2·10^6·6^180000)`인 상자가, 인증된 행동열을 따라 다음
180,000업데이트 동안 안전함을 정확하게 확인한다.
명목 경로의 매 업데이트 안전 여유는 최소 `10^-6`도이고 각도쌍의
최대 노름 오차 증폭은 업데이트당 6 이하이므로 성립한다. 결과는
`reached_q360_to_q720_cycle_tube.json`에 있다. 중심점은 원래
시작점에서 도달했지만 **상자의 다른 점들의 도달성은 주장하지 않는다.**
이 작은 집합의 한 주기 안전성은 증명됐으나, 같은 형식의 집합이
모든 `k`에서 다음 집합으로 연결된다는 귀납 조건은 아직 없다.
실제로 두 상자 중심의 같은 위상 종점은 각각 약
`(-0.000121°, 0.000256°)`와 `(-0.4403°, -5.6171°)`로 달라,
첫 중심의 영점 부근 상자를 그대로 반복하는 포함 관계는 성립하지 않는다.

### 외부 근사의 정밀도와 한계

두 중심 직전의 9업데이트를 10도 폐격자 외부 근사로 검사하면,
초기층 361칸 중 첫 중심에는 191칸, 두 번째에는 255칸이 남는다.
두 번째 중심의 5도 격자에서는 1,444칸 중 858칸이 남는다.
인증서를 독립 검증하고 실제 도달 진입점의 격자 칸도 정확 정수
비교로 확인했으며 모두 남았다. `q=360k` 바로 그 한 업데이트에서는
세 행동이 같은 각도를 만들므로, 별도의 정확한 1도 격자 전수
분류기를 구현했다. 첫 중심에는 36,100칸 중 18,660칸,
두 번째에는 15,185칸을 안전 행동이 불가능한 칸으로 제외한다.
실제 도달 상태가 든 칸은 두 경우 모두 남는다.

이 결과는 국소 외부 근사의 배제력이 해상도에 따라 증가함을 보여준다.
그러나 이미 511,600업데이트의 생존 행동열이 있으므로 원래 시작점의
불가능성을 보이는 유한 배제 길이는 **최소 511,601업데이트**여야 한다.
국소 창에서 일부 칸이 제외됐다는 사실만으로 그 길이의 모든 시작
경로를 배제할 수 없다. 장거리 완전 외부 근사를 위해서는 시간층과
랩핑 분기를 압축하는 방식이 필요하다.

### q=720 이후의 경로와 보장 구간

기존 q=720 직후 경로의 종점에서 각도 여유를 탐욕적으로 최대화하면
359,507번째에 막힌다. 이는 그 정책의 실패이며 전체 분기의 소멸이 아니다.
359,470번째의 정확 도달 상태로 돌아가 짧은 수치 분기 탐색에서 미래
300업데이트를 내다보고 100~150업데이트만 확정하는 방식을 사용했다.
확정한 모든 행동은 `exact_integer_walk.State`의 정수 전이로 검사했다.
수치 탐색에는 선택적으로 MPFR을 쓰지만, MPFR 결과 자체는 인증이 아니다.

이렇게 얻은 [402,100업데이트 경로](measurements/infinite_survival/true_start_exact_prefix_q805_plus100.json)는
기존 독립 검증된 q=720 인증서와 처음 달라지는 행동부터 별도 정수
검증기 `verify_rebased_exact_prefix.py`로 확인했다. 그 뒤 q의 360도
나머지가 `[85,275]`에 있는 동안에는 모든 안전 상태에 적어도 한 안전
행동이 있다. 이 정리를 402,100번째 도달 상태에 적용하면
**497,000업데이트까지의 유한 생존이 수학적으로 보장**된다.
그 행동열을 실제로 계산한 인증서가
`measurements/infinite_survival/true_start_exact_prefix_q995.json`이다.
q=720 인증서에서 첫 분기점 이후 137,529업데이트를 독립 재생해
종점까지 일치함을 확인했다.

이 범위는 전체 주기의 취약 구간을 덮지 않는다. q=995 바로 뒤의
한 [탐욕 경로](measurements/infinite_survival/true_start_exact_prefix_q995_plus398.json)는
497,398업데이트까지 안전한 뒤 막혔다. 이 398업데이트도 검증된
q=995 인증서의 종점에서 독립 재생했다. 어느 단일 경로의 막힘도
원래 시작점에서의 유한 소멸을 뜻하지 않는다. 따라서 무한 생존의
가능/불가능 판정은 여전히 미해결이다. 유한 소멸을 보이려면
511,601업데이트 이상에서 *모든* 경로를 배제해야 하며, 가능성을
보이려면 모든 미래의 q=360k 취약 구간을 잇는 귀납 조건이 필요하다.

별도의 receding beam 분기는 q=995 인증서에서 출발해
[511,600업데이트](measurements/infinite_survival/true_start_exact_prefix_q1024_point2.json)까지
안전하다. 후보 생성에 MPFR을 썼으나 채택한 행동 14,600개는 모두
정확 정수 전이로 검사했고, 이전에 독립 검증된 q=995 인증서의 SHA-256을
고정해 다시 재생했다. 이 결과도 유한 길이의 단일 경로이며 세 번째
`q=1080` 중심이나 다음 주기의 진입 집합을 증명하지 않는다.

`certified_uniform_induction.py`는 시간 `t`에 대한 유리 다항식 경계의
유한 셀 집합을 받아, 각 셀의 행동과 후속 셀 포함을 **모든 정수
`t>=t0`**에 대해 보수적으로 검증한다. 계수를 `t=t0+s`로 바꿨을 때
관련 부등식의 계수가 모두 음이 아니어야 통과하므로 거짓 양성은
내지 않지만 유효한 후보를 거부할 수 있다. 영점 `(0,0)`의 무입력
불변집합 인증서는 통과했고, 검증기는 `true_start_infinite_survival_proven=false`
라고 판정한다. 이 첫 형식은 시각의 180,000업데이트 주기에 따라
셀 구조가 바뀌는 정책을 표현하지 못한다. 그런 규칙이 필요한지와
실제 시작점에서의 진입 가능성이 다음 핵심 연구 대상이다.

## 한 주기 전체가 필요한 이유

`q mod 360`이 **`[85,275]`**인 구간에는 모든 안전 상태에서 다음
한 업데이트의 안전 행동이 존재한다. 세 행동의 다음 각도는 원 위에서
`q mod 360` 간격으로 놓이고 안전 호의 길이는 190도다. 세 점 사이
최대 빈 호가 190도 이하일 필요충분조건이 이 구간이다. 기존
`[86,274]`는 1도 경계 여유를 요구할 때의 구간이다. 그 밖의 연속한
170 q 단위는 **85,000업데이트**에 해당한다. 기존 `q=360k` 주변 9업데이트
다각형은 이 공백의 일부만 검사한다. 무한 가능성 증명에는 원래
시작점에서 도달한 집합, 공백 전체의 연결, 다음 주기로 이어지는
`모든 k`에 대한 귀납 조건이 모두 필요하다.

이 `[85,275]` 범위는 **안전 사각형 전체**에 대한 1단계 보장으로는
정확하다. 범위 밖에서는 세 후보점 사이에 190도보다 긴 빈 호가 있어
세 행동이 모두 불안전한 기준 위상이 존재한다. 한편 안전 사각형에서
`(2+q/300)y-x`의 값은 길이가 360도보다 긴 연속 구간을 채우므로,
그 위상에 해당하는 안전 상태쌍도 존재한다. 따라서 취약 구간에서는
전체 안전 사각형을 불변 집합으로 삼을 수 없고, 원래 시작점에서
실제로 도달하는 더 작은 집합을 추적해야 한다.

### 85,000업데이트 공백의 전 `k` 조건부 정리

`q=360k-85` 업데이트 직후부터 `q=360k+85`까지는 정확히
85,000업데이트다. 모든 `k>=1`에 대해 `B(k)=2k+4`라 두고,
공백 시작 상태가 `|x|,|y|<=B(k)^(-85000)`을 만족한다고 가정하자.
행동 0을 계속 택하면 `j`번째 뒤의 최대 각도는
`B(k)^(j-85000)` 이하이다. 실제 한 단계 증폭 상계
`3+q/300`은 이 공백에서 최대 `6k/5+197/60`이고
`B(k)-(6k/5+197/60)=4k/5+43/60>0`이다. 따라서
모든 각도는 1도 이내이고, 래핑 없이 85,000업데이트를 안전하게
통과한다. [인증서](measurements/infinite_survival/all_k_full_gap_zero_bridge.json)는
`certified_full_gap_bridge.py`가 기호 부등식으로 검사한다.

이 정리는 **원래 시작점의 상자 진입을 보이지 않는다.** 출구의
1도 상자 전체를 다음 주기의 작은 진입 상자로 보내는 일도 불가능하다.
실제로 인증된 497,000번째 `q=995=360·3-85` 종점은 두 각도 성분의
절댓값이 모두 1도보다 크므로 이 영점 진입 상자 밖에 있다.
쉬운 구간의 95,000업데이트 동안 행동열은 최대 `3^95000`개다.
각 고정 행동열의 안전 전이는 안전 사각형에서 단사이고 행렬식이 1이므로,
다음 진입 상자 반폭 `B(k+1)^(-85000)`의 역상 면적은 최대
`4 B(k+1)^(-170000)`이다. 모든 행동열의 역상 면적 합도
`4·3^95000·B(k+1)^(-170000)<4`로 출구 상자의 면적 4보다
작다. 그러므로 출구 상자의 모든 점을 회복시키는 형태의 귀납법은
성립할 수 없다. **도달한 특정 점 또는 더 얇은 집합**을 다음 진입
집합으로 연결하는 정리가 여전히 필요하다. 이 면적 논증은 작은
진입 상자의 실제 이미지까지 회복 불가능하다고 말하지 않는다.

### 다른 방향: 끝점 최대원리와 전 `k` 안정 띠

취약 구간의 `H=85000`개 무입력·무래핑 각도를 `u_j`라 두면
`u_j=c_j u_(j-1)-u_(j-2)`, `c_j=2+(360k-85+j/500)/300>2`이다.
내부의 양의 최댓값 `M`이 양 끝 `u_0,u_H`와 0보다 크다면
`c_(j+1) M=u_(j-1)+u_(j+1)≤2M`이라는 모순이 생긴다. 음의 최솟값에도
같은 논증을 적용한다. 따라서 **시작 각도와 마지막 무래핑 각도가
안전하면 중간 85,000개 각도도 모두 안전**하다. 이전 각도 역시 시작
안전 사각형 안에 두면, 이 구간의 정확한 무입력·무래핑 생존 집합은

```text
x,y ∈ [-110,80],       A_H(k)y-B_H(k)x ∈ [-110,80]
A_-1=0, A_0=1, B_-1=-1, B_0=0,
C_j=c_j C_(j-1)-C_(j-2).
```

이렇게 85,000개 중간 안전 부등식을 시작 상태에 대한 끝점 부등식
하나로 줄였다. 더 구체적으로 `w_H=0,w_(H-1)=1`,
`w_(j-2)=c_jw_(j-1)-w_j`라 두면 `r_k=w_-1/w_0`인 안정 방향이
있다. 모든 `k>=1`에서
`|y|≤1/(k+2)`, `|x-r_k y|≤(2k+4)^(-85000)`인 **띠 전체**가
행동 0으로 취약 구간을 통과한다. 띠 면적은
`4(2k+4)^(-85000)/(k+2)`로 기존 영점 상자보다
`(2k+4)^85000/(k+2)`배 크다. [기호 인증서](measurements/infinite_survival/all_k_stable_strip_bridge.json)는
`certified_stable_strip_bridge.py`로 검사하며, 짧은 유리수 예제에서
끝점 판정을 직접 재생했다.

기존에 도달한 `q=995` 종점은 정확 분수 비교로
`-56<x<-55`, `-42<y<-41`이다. 이 위상의 안정 방향은
`r_3>c_1-1>4`이므로 `x-r_3y>108`이다. 따라서 **그 특정
도달점은 새 안정 띠에도 들어가지 않는다.** 이는 다른 행동 분기의
진입 가능성을 배제하지 않는다.

같은 최대원리는 **이미 확인한 임의의 행동·래핑 경로** 주변에도
적용된다. 명목 경로의 안전 여유가 적어도 `μ`이고, 같은 분기의
시작·끝 각도 오차가 각각 `μ` 이내면, 오차의 동차 점화식 때문에
중간 오차도 모두 `μ` 이내다. 이는 기존의 매 단계 Lipschitz 곱으로
축소한 정사각형보다 나은 끝점 제약의 기울어진 tube를 준다.
기존의 179,504→359,504업데이트 경로와 이미 검증된 여유
`μ=10^-6`에 이 원리를 적용한 [끝점 tube 인증서](measurements/infinite_survival/reached_q360_to_q720_endpoint_tube.json)도
추가했다. 시작 각도 오차 `d_0`, 이전 각도 오차 `d_-1`에 대해
`|d_0|≤μ`, `|A_180000 d_0-B_180000 d_-1|≤μ`이면 같은 행동열을
안전하게 실행한다. 이 집합은 기존 Lipschitz 정사각형을 포함한다.
이 인증서는 이전 유한 전이 보고서의 SHA-256을
고정해 그 보고서가 이미 검증됐다는 조건 아래 새 최대원리만 검사한다.
그러나 이 tube 속 임의의 점이 원래 시작점에서 **도달 가능**하다는
뜻은 아니다. 실제 도달 가능한 점과 다음 주기 안정 띠의 교차를
전 `k`에 대해 입증해야 무한 귀납이 완성된다.
원래 시작점에서 `n`업데이트 후의 정확 도달 상태는 최대 `3^n`개인
유한 집합이다. 따라서 양의 면적을 가진 두 안전 tube가 겹친다는
사실만으로는 그 교집합에 도달 상태가 있다고 추론할 수 없다.
다음 인증은 tube 간 포함만이 아니라 **행동열로 생성된 도달점의
존재**를 직접 증명해야 한다.

### 큰 `k`의 중심도 일률적으로 쉬워지지는 않는다

`k=150000m`, `m>=1`인 중심을 보자. 중심 직전 업데이트는
`q=360k-1/500`이고, 중심의 계수는 `c=2+6k/5=180000m+2`다.
두 업데이트 전 안전 상태를 `(x,y)=(-150/c,0)`으로 잡으면 첫 행동
`a∈{-1,0,1}`의 결과는 `z=150/c-a/500`으로 모두 안전하다.
중심에서는 어떤 두 번째 행동도 `360k`의 배수만 더하므로 결과는
`wrap360(cz)=150-a/250`이며 모두 안전 상한 80을 넘는다.
따라서 **무한히 많은 중심에서 안전 상태의 모든 2업데이트 행동열이
실패한다.** 큰 `k`의 증폭만으로 안전 사각형 전체의 2단계 제어를
보장하는 전략은 성립하지 않는다.
[전 `m` 인증서](measurements/infinite_survival/all_m_center_resonance.json)는
`certified_center_resonance.py`가 유리수 부등식으로 검사한다.
구성한 상태가 원래 시작점에서 도달 가능하다는 주장은 아니며,
원래 시작점의 소멸을 뜻하지도 않는다.

더 강하게 `m=12r+1`인 무한 부분수열에서는 상태를 모든 `r`에
같은 `(-1/1200,0)`으로 잡을 수 있다. 이때 중심 출력은
`150+1/600-a/250`도로 역시 모두 불안전하다. 분모 1200은
모델의 공통 분모 150000을 나눈다. 뒤에 얻은 3진 불변량을
적용하면 `(-150/c,0)`과 `(-1/1200,0)` 두 정확 반례 상태는
모두 원래 시작점에서 도달 **불가능**하다. 다만 주변의 열린
2단계 실패 영역에는 분모의 3진 차수가 임의로 큰 유리수가
있으므로, 이 정확한 두 점을 배제해도 영역 전체는 배제되지 않는다.
전 `m≥1`에서 `C=180000m+2`와
`|x+150/C|≤34/C`, `|y|≤34/C²`로 정의한 양의 면적 상자
전체도 2단계 안에 패배함을 `certified_resonant_dead_box.py`로
인증했다. 이후 `certified_dead_box_history_filter.py`로 그 상자 전체에
안전한 즉시 이전 상태가 없음을 증명했다. 따라서 원래 시작점의
안전 도달 집합과 이 상자는 서로소다. `-90/C` 중심의 다른 작은
필패 상자는 안전한 즉시 이전 상태를 갖지만, 그 상자의 원래 시작점
도달성은 판정하지 않았다. 새 귀납 구조와 증명은
[ALL_FUTURE_INDUCTION.md](ALL_FUTURE_INDUCTION.md)에 정리했다.

`benchmark_adaptive_recovery.py --trace-collapse-window 0.05`는 모델
실행 중 취약 중심 근처의 상태와 행동을 기록한다.
`analyze_cycle_entries.py`는 기록된 진입 각도쌍을 영점 `(0,0)`을
중심으로 만든 국소 다각형과 비교한다. 실제 체크포인트에서 시작한
q≈720의 짧은 모델 진단에서는 q≈719.992, frame359496의 근사
각도쌍이 `(-88.886,-25.527)`이었고 영점 중심 9업데이트 tube에
들지 않았다. 이 비교는 부동소수점 진단으로, 정확 도달성 판정이
아니다. 특히 영점 부근 인증서만 확장하는 전략이 현재 MPC 경로를
다룬다고 가정하면 안 된다. 같은 9개 행동을 반올림해 고른 유리수
진입점에서 `build_candidate_markov_tube.py`로 역방향 tube를 만들었다.
`candidate_q720_frame359496_h9.json`의 9개 간선은 정확 검증을
통과했고, 시작 면적은 약 0.0516도², 선택한 점에서 경계까지 거리는
약 2.68e-5도다. **이 유리수 점의 실제 시작점 도달성은 미증명이다.**

영점 중심 9업데이트 tube를 `k=16`에도 시험해 288개 간선을 검증했다.
가장 큰 영점 포함 시작 셀 면적은 약 4.25e-8도², 영점의 최소
경계거리는 약 1.09e-10도였다. 이는 앞선 `k=1,2,4,8`의 수축
경향을 더 확인한 유한 사례이며 `모든 k`의 정리가 아니다.

별도로 `certified_all_k_local_bridge.py`는 **모든 정수 `k>=1`**에
대한 작은 국소 bridge를 기호 부등식으로 인증한다. `q=360k`의 4프레임
전부터 4프레임 후까지 9번의 무입력 업데이트를 대상으로,
`B(k)=2k+4`와 시작 상자
`|b_previous|,|b_current| <= B(k)^(-9)`를 둔다. 각 단계의 최대
상태 크기는 `B(k)`배 이내이고 9단계 뒤에도 1도 이내이므로 래핑 없이
안전하다. 인증서는 `all_k_zero_local_bridge.json`이다. 이 정리는
국소 폭이 `k`에 따라 줄어드는 명시적 보장이다. **원래 시작점에서
상자로 들어가는 경로와 주기 사이 85,000업데이트는 증명하지 않는다.**

## 남은 증명 조건

`q=1080` 직전 도달 집합과 중심 안전 집합의 정확한 교차 문제는
`compact_q1080_reachability.py`에 합동식 정수 제어와 네 유리수
다각형 목표로 표현했다. 합동식 입력은 원래 행동·래핑을 정확히
보존하고 제약식 수는 539,499업데이트에 비례한다. 네 식의
교차는 이제 모두 **SAT**로 결정했다. `verify_q1080_four_strips.py`가
원래 시작점에서 분기한 네 정확 행동열을 공통 종점과 각 100행동
접미부로 나누어 독립 재생한다. 따라서 q=1080 중심에서 완전 전멸은
불가능하며, 유한 전멸 시점이 있다면 539,501프레임 이후다.
네 목표 다각형의 총면적은 `134095/7` 제곱도로
안전 사각형 면적의 약 53.06%이고, 3진 Wronskian 필요조건은
각 다각형 안에서도 만족 가능하다. 이후 시점의 무한 여부 판정에는
전체 도달 집합의 배제 인증 또는 전 주기 연결 귀납 증명이 필요하다.

그 뒤 원래 시작점의 정확 경로를 `q=1165`까지 이어 별도 재생했고,
`q mod 360∈[85,275]`의 전 상태 안전 행동 정리로 `q=1355`까지의
생존 가능성을 보장했다. 그 구간의 95,000행동을 실제 계산해
독립 재생한 정확 종점에서 다음 취약 구간을 탐색했다. 좁은 beam
경로는 중심 직전에 막혔지만, 더 이른 도달점에서 분기를 넓힌
경로는 `q=1440`인 719,500프레임까지 살아남았다. 마지막
42,500행동도 별도 재생했다. 따라서 유한 전멸 지평선이 존재한다면
719,501프레임 이후다. 어떤 지평선에서도 모든 **안전 상태**가
실패할 수는 없다. 영점 `(0,0)`이 무입력으로 계속 안전하기 때문이다.
원래 시작점의 전체 도달 집합에 한정한 전멸 여부는 미해결이다.

**가능성 증명:** 정확한 시작점에서 도달하는 유한 prefix와, 이후
모든 시각에 대한 유리수 상태 집합/행동의 귀납 규칙을 만들고 각각
독립 검증한다. 한 주기 전이 전체를 포함해야 한다.

**불가능성 증명:** 완전한 외부 근사가 시작점을 유한 horizon에서
제외하거나, 모든 가능한 무한 switching 경로를 배제하는 산술·동역학
정리를 증명한다. 기존 폭 제한 내부 근사의 소멸은 사용할 수 없다.

현재 알려진 무입력 불변곡선의 비영 각도 부분에 대한 도달 불가능
논증은 [NIST DLMF 10.10.1](https://dlmf.nist.gov/10.10)과
[Zhou 정리 2](https://arxiv.org/abs/0911.1929)를 바탕으로 한다.
이 논증은 다른 switching 집합을 배제하지 않는다. 영점 평형의
원래 시작점 도달성은 별도의 3진 불변량으로 **모든 유한 시점에서
배제**했다. `certified_origin_inaccessibility.py`는 동차 점화식의
3진 수렴해를 구성하고, 원래 시작점의 Wronskian이 모든 행동열에서
3진 단위임을 증명한다. 더 강하게 첫 업데이트 이후 연속 두 각도는
동시에 3진 정수가 될 수 없다. 이 정리는 영점 이외의 비영 상태나
switching 경로를 배제하지 않는다.

따라서 **원래 시작점의 무한 생존 여부는 계속 미해결**이다.

## 실행

```powershell
python -m unittest test_certified_outer_reachability test_certified_markov test_branching_markov_tube -v
python certified_outer_reachability.py --horizon 16 --step 10
python benchmark_adaptive_recovery.py measurements/manual_from_start/20260922_150019/extension_checkpoint_359473.json --target-q 720.05 --trace-collapse-window 0.05
python analyze_cycle_entries.py measurements/adaptive_recovery_model/<새 실행>/summary.json
python build_candidate_markov_tube.py measurements/adaptive_recovery_model/<새 실행>/summary.json --frame 359496 --horizon 9 --output measurements/infinite_survival/candidate.json
python verify_reachability_certificate.py measurements/infinite_survival/candidate.json
python audit_exact_action_prefix.py measurements/runs/20260920_232532_182489/states.csv --max-frames 1000 --output measurements/infinite_survival/true_start_prefix.json
python verify_reachability_certificate.py measurements/infinite_survival/true_start_prefix.json
python extend_exact_action_prefix.py measurements/infinite_survival/true_start_exact_prefix_534.json --branch-frame 534 --branch-action -1 --target-frames 3000 --output measurements/infinite_survival/true_start_exact_prefix_3000.json
python verify_reachability_certificate.py measurements/infinite_survival/true_start_exact_prefix_3000.json
python -m unittest test_exact_integer_walk -v
python verify_reachability_certificate.py measurements/infinite_survival/true_start_exact_prefix_q360_plus4.json
python verify_reachability_certificate.py measurements/infinite_survival/true_start_exact_prefix_q720_plus4.json
python verify_rebased_exact_prefix.py measurements/infinite_survival/true_start_exact_prefix_q805_plus100.json
python verify_rebased_exact_prefix.py measurements/infinite_survival/true_start_exact_prefix_q995.json
python verify_rebased_exact_prefix.py measurements/infinite_survival/true_start_exact_prefix_q995_plus398.json --base measurements/infinite_survival/true_start_exact_prefix_q995.json --base-sha256 6319a71afcdd3f6b3ad60723d5e679afbca79a464769ac77b461ed8b42d8b0fe
python verify_rebased_exact_prefix.py measurements/infinite_survival/true_start_exact_prefix_q1024_point2.json --base measurements/infinite_survival/true_start_exact_prefix_q995.json --base-sha256 6319a71afcdd3f6b3ad60723d5e679afbca79a464769ac77b461ed8b42d8b0fe
python -m unittest test_receding_exact_beam test_verify_rebased_exact_prefix -v
python verify_exact_collapse_suffixes.py measurements/infinite_survival/reached_q720_safe_suffixes_9.json measurements/infinite_survival/true_start_exact_prefix_q720_plus4.json
python verify_reached_cycle_transfer.py measurements/infinite_survival/reached_q360_to_q720_cycle_tube.json measurements/infinite_survival/true_start_exact_prefix_q360_plus4.json measurements/infinite_survival/true_start_exact_prefix_q720_plus4.json
python certified_collapse_one_step_outer.py --q 720 --step 1 --output measurements/infinite_survival/outer_q720_h1_s1.json --source measurements/infinite_survival/true_start_exact_prefix_q720_plus4.json
python verify_reachability_certificate.py measurements/infinite_survival/outer_q720_h1_s1.json
python verify_reachability_certificate.py measurements/infinite_survival/zero_uniform_induction.json
python verify_reachability_certificate.py measurements/infinite_survival/all_k_zero_local_bridge.json
python certified_full_gap_bridge.py measurements/infinite_survival/all_k_full_gap_zero_bridge.json
python verify_reachability_certificate.py measurements/infinite_survival/all_k_stable_strip_bridge.json
python verify_reachability_certificate.py measurements/infinite_survival/all_m_center_resonance.json
python verify_reachability_certificate.py measurements/infinite_survival/all_time_origin_inaccessibility.json
python certified_grid_alias_obstruction.py measurements/infinite_survival/uniform_grid_origin_alias.json measurements/infinite_survival/true_start_exact_prefix_q360_plus4.json
python verify_reachability_certificate.py measurements/infinite_survival/all_m_two_step_dead_box.json
python certified_endpoint_tube_transfer.py measurements/infinite_survival/reached_q360_to_q720_endpoint_tube.json measurements/infinite_survival/reached_q360_to_q720_cycle_tube.json
```

외부 근사 인증서를 저장하려면 `certified_outer_reachability.py`에
`--output <파일명>`을 지정한다. 저장 파일은
`verify_outer_certificate()`로 다시 검증한다.
