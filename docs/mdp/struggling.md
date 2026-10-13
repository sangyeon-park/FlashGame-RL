# 고군분투: 버튼의 상태, 점프, 로프, 지형 큐

**수정 위치:** [state.py](../../envs/struggling/state.py) · [reward.py](../../envs/struggling/reward.py) · [편집 예시](../../envs/README.md). 아래 관측 표와 수치는 기본 정의를 설명한다.

고군분투 일반 모드의 생존·엔딩 진입 task다. 환경 ID는 `struggling`, Gymnasium ID는 `FlashGameRL/Struggling-v0`다. [simulator](../../games/struggling/simulator/engine.py)는 SWF에서 추출한 규칙과 지도 자료를 사용하며 [환경](../../envs/struggling/env.py)은 167차원 관측과 보상을 만든다.

## 1. 무엇을 상태로 보는가

```text
s = (y,dy,mode,character,rope,pose, button,click,
     tx,ty,rotation, speed,level,count,nextway,
     block_types[6],block_x[6], queue[27],queue_length)
```

| 변수 | 쉬운 해석 | 시작 값 |
|---|---|---|
| y, dy | 고양이 높이와 점프/로프 속도 | 365, 0 |
| mode | run/jump/shoot/rope/spin | run=0 |
| character | 움직임 콜백: off/run/일반 탄도/회전 탄도 | run=1 |
| rope | 로프 콜백: off/shooting/attached | off=0 |
| pose, rotation | 포즈와 표시 회전; 동전 판정도 사용 | run=0, 0도 |
| button | 이전 프레임에 실제로 눌린 버튼 상태 | false |
| click | 게임 내부의 누름 플래그 | false |
| tx, ty | 로프 끝 좌표 | 0, 0 |
| speed, level, count | 지형 속도, 레벨, 레벨 내 생성 수 | 15, 0, 0 |
| nextway | 다음 블록 생성까지의 스크롤 위상 | 0 |
| 활성 지형 | 종류·x 좌표 각각 6개 | 종류 모두 2, x=[0,150,300,450,600,750] |
| queue | 이미 추첨했지만 아직 생성하지 않은 지도 조각 | 모두 0; 길이 0 |

좌표는 픽셀 단위이며 **y가 작을수록 위**다. 고양이의 x는 200으로 고정되고 지형이 왼쪽으로 움직인다. 일반 탄도에서 양의 dy는 `y-=dy`로 상승하지만 attached 로프에서는 `y+=dy`다. 같은 dy라는 이름만으로 부호 의미를 섞지 않는다.

생존 전이에는 지도 큐가 중요하다. 화면에 보이는 여섯 블록만 같아도 큐가 다르면 다음 지형이 다를 수 있다. `mode=jump`인 상태에서도 `character=2/3`에 따라 중력이 다르므로 mode만으로 충분하지 않다.

원본 초기화는 결정적이다. 큐가 빌 때 지도 패턴을 추첨하는 부분은 확률 전이이며 simulator가 자체 NumPy RNG를 가진다. seed는 이 추첨을 재현하지만 같은 seed의 원본 Ruffle 난수열까지 복제하는 것은 아니다. 완전한 **seeded 실행 snapshot**에는 RNG 상태도 포함한다. 선택한 패턴은 현재 큐에 저장된다.

프레임 제한을 사용한다면 frames를 상태에 추가한다. 점수·동전을 재현하려면 [CoinScore](../../games/struggling/simulator/score.py)의 동전 좌표/템플릿/수집 여부/그룹 보너스/RNG도 추가해야 한다. 이 정보는 생존 관측 167차원에 들어 있지 않다. 따라서 현재 관측을 **점수 최대화까지 완전 관측인 MDP**라고 부르지 않는다.

## 2. 행동은 클릭 횟수가 아니라 누름 상태

`A=Discrete(2)`: 0은 뗀 상태, 1은 누른 상태다. 매 프레임 다음 상태를 지정한다.

| 이전 button | 행동 | 발생 이벤트 | 효과 |
|---:|---:|---|---|
| 0 | 1 | 새 mouseDown | run이면 점프; jump이면 로프 발사 |
| 1 | 1 | 없음 | 계속 누름; 새 발사는 없음 |
| 1 | 0 | mouseUp | click=false |
| 0 | 0 | 없음 | 계속 뗌 |

착지하면 `click=false`로 초기화될 수 있지만 실제 `button=true`는 남는다. 다시 점프하려면 **0을 보내서 뗀 뒤 1**을 보내야 한다. 공중에서 `1,1`을 보내는 것으로 점프와 줄 발사가 연달아 발생하지 않는다.

## 3. 한 프레임의 전이 순서

**입력 → 지형/동전 → 캐릭터 → 로프** 순서다. 1 step은 30fps 게임의 1프레임이다.

1. 버튼 edge를 계산한다. run의 새 누름은 `dy=30,character=2,mode=jump`. jump의 새 누름은 `mode=shoot,rope=shooting,tx=212.5,ty=y-54.4`.
2. `nextway+=speed`, 각 `block_x-=speed`. `nextway>=150`이면 큐에서 종류 하나를 꺼내 오른쪽에 생성한다. 빈 큐면 먼저 새 패턴을 추첨한다. 동전도 이동·생성·수집한다.
3. 캐릭터 콜백을 실행한다. 달리는 캐릭터 아래에 바닥이 없으면 사망. 탄도 캐릭터는 아래 수식을 적용하고 착지/추락을 판정한다.
4. 프레임 시작의 로프 콜백을 실행한다. 발사 중인 로프가 이번 프레임 부착되어도 attached 운동을 같은 프레임에 또 실행하지 않는다.

레벨이 올라가는 프레임의 기존 지형은 이전 speed로 이동하지만, 이후 attached 로프는 증가한 speed로 이동한다.

일반 점프와 회전 점프:

```text
일반: 시작 dy=30; gravity=3.5
회전: 시작 dy=45; gravity=5.25
if dy > -20: dy -= gravity
y -= dy
```

`dy<=-20` 이후에는 더 감속하지 않는다. 마지막 감속이 -20보다 작은 값으로 내려갈 수 있으므로 -20으로 clamp하는 식이 아니다. `dy<0`이면 하강, `y>=365`이며 바닥과 겹치면 착지 후 run으로 복귀한다. 하강 중 `y>470`이면 사망한다.

바닥은 종류 2 또는 4의 블록이며 캐릭터 폭과 블록 폭, y 범위의 겹침을 검사한다. 구체적으로 `x+100>=198`, `x-100<=202`, `y+2.05>=353.3`, `y-1.95<=403.3`가 같은 블록에서 성립해야 한다. 단순히 y=365에 도착하면 무조건 착지하는 것이 아니다.

로프 발사 중에는 **이전 ty>0**일 때 `tx+=45,ty-=35` 후 종류 3의 건물과 끝점 충돌을 검사한다. 건물 x 범위 `[block_x-110,block_x+100]`, y 범위 `[85,135]`에 들어가면 부착하고 `ty=125,dy=15,character=off`가 된다. 일정 조건에서 tx도 보정한다.

부착 중에는 이전 `y>550` 사망 검사 → `tx-=speed` → 다음 회전 계산 → click에 따른 dy → 높이 이탈 → y 이동 → 회전/tx 이탈 순이다.

```text
rotation = wrap_degrees(degrees(atan2(ty-(y-55.95), tx-214.3)) + 70)
click=True  and dy>-30: dy-=3.5
click=False and dy< 30: dy+=3.5
y += dy
```

누르면서 `y<175`, 혹은 회전 `<-70도`, 혹은 `tx<70`이면 spin으로 이탈한다. spin은 `dy=45`의 회전 탄도를 사용한다. 세부 분기 순서는 simulator를 따른다.

## 4. 지형·난수·클리어

블록 종류는 0 패딩, 1 빈 지형/갭, 2 바닥, 3 로프를 걸 수 있는 건물, 4 엔딩이다. 한 블록 생성 때 `count`가 증가하고 레벨 0–5의 한도 `[50,100,150,200,250,300]`에 도달하면 다음 레벨로 간다. 레벨별 속도는 `[15,18,21,23,25,27,27]`이다.

빈 큐에서 쉬운 패턴 선택 확률은 레벨 0–5에 `[75,50,40,10,30,0]%`이며 선택한 패턴 표 안에서는 균등 추첨한다. 레벨 6에서는 이미 이어 붙인 엔딩 큐를 사용한다. 확률 상수와 전체 패턴은 [추출 JSON](../../games/struggling/assets/struggling.json)의 `easy_pattern_percent_by_game_level`, `map_patterns`다.

레벨 6 진입 때 남은 큐 뒤에 `[2]*10+[4]+[2]*6`을 붙인다. **4번 블록을 생성한 프레임**에 `success=True`로 종료한다. 고양이가 화면의 엔딩 지점까지 이동하거나 엔딩 애니메이션이 끝날 때까지 기다리는 정의는 아니다.

## 5. 167차원 관측을 읽는 법

| 인덱스 | 내용 | 표현 |
|---|---|---|
| 0–10 | y,dy,tx,ty,speed,level,count,nextway,button,click,rotation | 아래 스케일 |
| 11–15 | mode | run/jump/shoot/rope/spin one-hot |
| 16–19 | character | off/run/일반 탄도/회전 탄도 one-hot |
| 20–22 | rope | off/shooting/attached one-hot |
| 23–27 | pose | run/jump/shoot/rope/spin one-hot |
| 28–57 | 활성 블록 6개 | 종류1–4 one-hot 4값 + x 1값, 블록당 5 |
| 58–165 | queue 27개 | 종류1–4 one-hot; 0 패딩은 모두 0 |
| 166 | queue_length | /27 |

연속값 스케일:

```text
[(y-365)/365, dy/45, (tx-200)/640, ty/480,
 speed/27, level/6, count/LIMITS[level], nextway/150,
 button, click, rotation/180]
block_x 관측 = (block_x-200)/150
```

관측은 float32, 물리는 기본 NumPy float64이며 clip하지 않는다. Torch tensor를 CUDA에 반환해도 고군분투 물리를 GPU에서 수행하는 것은 아니다.

## 6. 실제 점프와 발사 예

[전체 JSON](examples/struggling.json)은 원래 reset, seed 27, 행동 `[1,1,0,1,1,0]`이다. 처음 여섯 프레임은 새 지형 추첨 전이므로 난수 차이가 없다.

| 프레임 | 행동/이벤트 | mode | y | dy | tx | ty |
|---:|---|---|---:|---:|---:|---:|
| 0 | reset | run | 365 | 0 | 0 | 0 |
| 1 | 1, 새 누름 | jump | 338.5 | 26.5 | 0 | 0 |
| 2 | 1, 유지 | jump | 315.5 | 23 | 0 | 0 |
| 3 | 0, 뗌 | jump | 296 | 19.5 | 0 | 0 |
| 4 | 1, 다시 누름 | shoot | 280 | 16 | 257.5 | 206.6 |
| 5 | 1, 유지 | shoot | 267.5 | 12.5 | 302.5 | 171.6 |
| 6 | 0, 뗌 | shoot | 258.5 | 9 | 347.5 | 136.6 |

첫 점프는 `30-3.5=26.5`, `365-26.5=338.5`다. 관측 앞부분은 `[-0.07260274,0.58888888,-0.3125,0,0.55555558,0,0,0.1,...]`이다. `-0.3125`는 비활성 로프의 tx=0을 스케일한 값으로, 음수라고 오류가 아니다. mode는 `[0,1,0,0,0]`, character는 `[0,0,1,0]`다.

발사 프레임은 이전 y=296으로 끝점을 만들어 `ty=241.6`; 같은 프레임의 로프 콜백이 35를 빼므로 반환 ty는 206.6이다. 이 순서를 반대로 하면 실제 데이터와 다르다.

## 7. 보상과 종료의 의미

`reward=-1 if dead else +0.01`. 동전 수집·거리·로프 발사 보너스는 없다. 성공 프레임 역시 +0.01이며 별도의 클리어 보너스를 더하지 않는다. 사망 또는 엔딩 생성은 `terminated=True`. 선택적 `max_episode_steps`에 도달했지만 사망/성공하지 않았다면 `truncated=True`다.

예를 들어 생존 9프레임 후 사망하면 return=`9*0.01-1=-0.91`. 100프레임 동안 살다가 엔딩 생성으로 성공했다면 100번의 +0.01을 합해 1이다. 이는 설명용 계산이며 위 여섯 프레임 trace에는 종료가 없다.

coin score는 `episode_score`로 보고하며 return과 다르다. queue가 담긴 생존 상태의 충분성 분석과 점수 상태의 완전성을 혼동하지 않는다. 기존 146/145차원 축소 후보는 이번 관측에 적용하지 않았으며 현재 입력은 167차원 그대로다.

## 8. 사용 예와 재현 범위

```python
import flashgame_rl
env = flashgame_rl.make('struggling')
obs, _ = env.reset(seed=27)
for action in [1,1,0,1]:
    obs, reward, terminated, truncated, info = env.step(action)
env.close()
```

scalar는 종료 후 명시적으로 reset한다. vector는 종료 행을 same-step reset하고 `final_obs`/mask로 이전 episode의 마지막 관측을 제공한다. 물리 순서와 규칙을 보존한 simulator이며 모든 가능한 원본 SWF 궤적의 동등성을 증명한 문서는 아니다. 현재 기준 비교 자료는 [migration validation](../migration/IMPLEMENTATION.md)에 있다.
