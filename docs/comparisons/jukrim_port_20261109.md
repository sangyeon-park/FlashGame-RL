# 죽림고수 포팅·검증 (2026-11-09)

## 1. 게임과 원본

- **게임:** 죽림고수 (NHN 한게임 플래시 게임; 원형의 대나무 숲 링 안에서 사방에서 날아오는 화살을 방향키로 피한다).
  - 화살에 닿으면 끝나고, 기록은 버틴 시간(1/100초)이다.
  - 화면: 타이틀(게임시작/게임방법) → 플레이 → 결과 팝업(처음으로/다시하기).
  - 마우스로는 메뉴 버튼만 누르고, 플레이는 키보드(←↑→↓)로 한다.
- **원본 출처:**
  - 본체: gamegogo `https://gamegogo.co.kr/cdn/죽림고수.swf` (게시판 `game_hangame` 31번).
    - 받은 파일은 ZWS(LZMA)였다: 357,825 bytes, MD5 `e32190f7162daa651e818098eb1831cd`, SHA-256 `08773bc1ce20653b07bc6709a53bbcdf4fdfff805e08da7a59107fed44f282a6`.
    - 이것을 `games/jukrim/assets/original/jukrim_gamegogo_zws.swf`로 보관했다.
    - 엔진은 LZMA를 풀지 않으므로 Python `lzma`(FORMAT_ALONE)로 그대로 해제한 FWS를 쓴다: `games/jukrim/assets/Jukrim.swf`, 447,058 bytes(헤더의 길이와 같음), SHA-256 `9c5d9112caca7a9f0bf6f5b1d5cdb2b3849a3bf6f5682a4d6a6af35127b16151`.
    - 해제는 무손실이고, Ruffle도 같은 바이트를 해제해서 실행한다.
  - 리소스: 본체가 ImportAssets 태그 10개로 한게임 서버의 `http://images.hangame.co.kr/static/flash/flashgame/game/lang/gosu_RES.swf`에서 그림을 가져온다(타이틀·설명·결과 배경, 로고, 게임시작/게임방법/처음으로/다시하기 버튼).
    - 이 주소는 2026-11-09에도 살아 있어서(HTTP 200) 그대로 받았다: 447,699 bytes, CWS SWF7, MD5 `a9e91b2db377c3d4f2592eb6444dc145`, SHA-256 `761654ee1f016fa1fda069d338dddf4f4b4a3069596b3e1c220777a565b22e4d`.
    - 저장 위치는 `games/jukrim/assets/original/hangame/gosu_RES.swf`다.
    - 이 파일이 없으면 Ruffle은 미리 읽기를 멈추고 흰 화면만 보인다.
  - SWF7, 30 fps, 550×450, 루트 1프레임이다.
  - 모든 코드는 AS2 클래스(DoInitAction)이고, 제어 흐름 평탄화·문자열 암호화로 난독화돼 있다.
  - `games/jukrim/assets/`는 git/wheel에서 제외한다.

## 2. 이 게임으로 추가한 엔진 기능 (`games/kflash/engine`, 모두 Ruffle cac5c99에서 옮김)

| 영역 | 내용 |
|---|---|
| 액션 위치 | `activation.rs run_actions`: 액션 블록은 무비 데이터 전체를 보는 리더로 실행되고 점프도 무비 기준이다. 난독화 코드가 블록 앞쪽 바이트로 점프해 그대로 실행하므로, 블록을 무비 데이터의 뷰로 두고 위치를 무비 오프셋으로 다룬다. 블록 끝 이상으로 가면 암묵적 return, 무비 밖은 무비 끝으로 클램프한다 |
| DoInitAction | `movie_clip.rs preload → do_init_action`: 루트의 `#initclip` 블록을 첫 프레임 전에 태그 순서대로, 루트 타임라인 범위에서 실행한다(앞에 undefined 하나를 푸시) |
| AS2 클래스 | `Extends`, `NewMethod`, `InstanceOf`, `CastOp`, `ImplementsOp`(인터페이스), `super` 객체(`super_object.rs`, 메서드 깊이 추적), 생성자 깊이 1, `__constructor__`, `__proto__`를 실제 프로토타입으로 |
| 속성 | `addProperty` 게터/세터(`search_prototype`, 세터 탐색), `__resolve`, `ASSetPropFlags`(버전 숨김 비트 포함), 엔진 쪽 읽기는 게터를 부르지 않는 `peekProp` |
| 클래스 등록 | `Object.registerClass` + `construct_as_avm1_object`: 스크립트 생성은 즉시, 타임라인 생성은 construct 액션에서 생성자를 실행한다. 클래스 키는 캐릭터의 `exported_name`이다(가져온 캐릭터는 가져온 이름) |
| ImportAssets | `import_assets` + `load_asset_movie` + `export_assets`: 가져온 무비의 export를 가져온 쪽 id로 등록하고, 각 캐릭터는 자기 무비 라이브러리에서 자식·글꼴을 찾는다. 로컬 사본은 `loadImport(url)`로 받는다 |
| 키보드 | `handle_input_event` KeyDown/KeyUp: 키 상태, 모든 클립의 keyDown/keyUp 클립 이벤트, `Key` 리스너(NotifyListeners 액션), `Key.getCode`/`getAscii`/상수 |
| 브로드캐스터 | `AsBroadcaster`(initialize/addListener/removeListener/broadcastMessage); `Key`·`Mouse`·`Stage` 초기화. Mouse 리스너도 마우스 이벤트마다 알린다 |
| 타이머 | `setInterval`/`setTimeout`/`clearInterval`(`timer.rs`). Rust std `BinaryHeap`을 그대로 옮겨(`binary_heap.cjs`) 같은 시각에 도는 타이머의 순서까지 같게 했다 |
| 시계 | 페이지 시계: 틱마다 1000/fps+0.00001 ms. `getTimer()`는 시작 이후 시간에 바쁜 루프 보정(`action_get_time`)을 더한 값이다. `new Date()`는 `dateMode` 'clock'이면 페이지 시계, 'pinned'면 고정값(기존 게임)이다. `random()`은 'clock'이면 첫 호출 때 그 시각으로 시드한다(`avm_rng.rs`) |
| 기타 | `Date`(로컬 시간대 UTC+9), `Function.call`/`apply`(this 기본값 _global, 깊이 1), `parseInt`, `toggleHighQuality`, SWF4 문자 연산(`ord`/`chr`/`mb*`) |

- 실행 중 없는 함수·메서드·클래스·URL 로드를 알리는 `KFLASH_TRACE_MISSING=1`(`=2`면 정의 안 된 변수 읽기까지)로 빠진 것을 찾아 하나씩 옮겼다.
  남은 보고는 게임 자체가 정의하지 않은 두 이름뿐이다(`__get__status`, `onDraw`, Ruffle에서도 undefined).
- 바뀐 뒤에도 라면가게·고향만두·눈빛보내기의 저장된 Ruffle 트레이스와 모두 같다(`tests.test_ramen`, `test_mandu`, `test_nunbit`).

### 시계와 실행 시작점

이 게임의 경과 시간 카운터와 점수는 NHN `SecurityNumberLight`다.
- 이 클래스는 값을 바꿀 때마다 `|getTimer() − Date.getTime() + nGetTimer|`가 16ms 넘게 변하면 스피드핵으로 보고 새 값을 버린다.
- 기존 기준 페이지처럼 `new Date()`를 고정하면, 브라우저에서와 달리 모든 갱신이 버려져 시간·점수가 0에 머문다. 그래서 이 게임은 페이지 시계로 날짜를 흘린다(`rlPinDate=false`, `dateMode 'clock'`).
- 그러면 Ruffle이 첫 프레임 전에 쓴 틱 수(본체·리소스 10개 내려받기와 바이트 단위 스트리밍 미리 읽기)가 `getTimer`·`Date`·타이머 위상에 들어간다.
  - `ruffle_mouse.py`는 첫 프레임 전까지 틱마다 60ms를 실제로 기다려 내려받기가 틱 사이에 끝나게 한다.
  - 첫 줄의 `getTimer()`에서 시작 틱 수를 재서 엔진에 같은 값(`launchTicks`)을 준다.
  - 측정값은 6회 중 5회 10틱, 1회 11틱이었다. 학습 환경은 10틱을 쓴다(`games/jukrim/game.cjs LAUNCH_TICKS`).

## 3. Ruffle web 0.6.0과의 일치 검증

- 하네스 SWF는 다른 게임과 같은 방식이다(추적 클립 하나와 프레임마다 `fscommand`).
- 프레임마다 135개 필드를 기록한다:
  - `getTimer()`, 게임 상태, 레벨, 목숨, 암호화된 점수.
  - 플레이어의 Verlet 위치·이전 위치·`_x/_y`·프레임.
  - 경과 시간 카운터의 데이터와 스피드핵 값 2개.
  - 화살 60개 슬롯(`arrow_mc0..59`)의 위치. 화살 이름은 재사용되므로 0~59가 화면의 모든 화살을 덮는다.
- 입력은 실제 키보드·마우스 이벤트다. Ruffle에는 플레이어 요소에 `KeyboardEvent`, 캔버스에 `PointerEvent`로 넣는다.
- 가져온 리소스는 페이지 라우트로 로컬 사본을 내준다(`RuffleSession(remote_files=…)`). 다른 외부 요청은 막는다.

| 에피소드 (`measurements/jukrim_parity_20261109/`) | 기록 프레임 | 입력 이벤트 | 버틴 시간 | 시작 틱 | 결과 |
|---|---|---|---|---|---|
| 봇, 시드 1 (`bot_s1b`) | 340 | 220 | 9.07초 | 10 | 꼬리 60프레임까지 전부 같음 |
| 봇 + 무작위 30% (`bot_jitter03_s2`) | 281 | 193 | 7.10초 | 10 | 전부 같음 |
| 봇 + 무작위 10% (`bot_jitter01_s4`) | 292 | 203 | 7.47초 | 11 | 전부 같음 |
| 무작위 100% (`random_s3`) | 117 | 47 | 1.63초 | 10 | 전부 같음 |
| 무작위 100% (`random_s5`) | 111 | 38 | 1.43초 | 10 | 전부 같음 |

- 처음 대조에서 죽는 프레임이 갈렸다. 원인은 엔진이 클래스를 캐릭터의 자기 id로 찾던 것이었다. 가져온 `@Logo`(리소스 id 11)가 본체의 id 11(`Arrow`)로 잘못 등록돼 타이틀의 로고가 화살처럼 날아와 플레이어를 맞혔다.
  Ruffle처럼 캐릭터에 export 이름을 붙이도록 고친 뒤 모두 같아졌다.
- 이 게임은 `random()`을 상수 난독화 키에만 쓰는 것으로 보인다. 같은 입력이면 시드(페이지 시계)와 관계없이 화살 패턴이 같았다.

## 4. MDP (`games/jukrim/game.cjs`, `envs/kflash/`, `FlashGameRL/Jukrim-v0`)

- **시작:** 타이틀의 게임시작 버튼(275, 203)을 실제 클릭으로 누르고 플레이 상태(`GM._status` 1)에서 시작한다.
- **행동 9개:** 방향키 조합(없음, 상/하/좌/우, 대각선 4개)을 2프레임 동안 누른다. 바뀐 키만 keyUp/keyDown을 보낸다.
- **관측 80차원:**
  - 플레이어의 위치·속도(Verlet 차이), 경과 프레임, 레벨. 속도는 [-2, 2]로 자른다(2026-11-16): 경기장 가장자리에서 게임이 `oldpos`를 수천 px 밖으로 옮겨, 자르기 전에는 이 값이 수만까지 튀었다. 그 전에 학습한 체크포인트는 가장자리에서 입력이 달라진다.
  - 가장 가까운 화살 12개 × 6(존재, 상대 위치, 속도, 거리).
  - 화살 수, 중심에서의 거리.
  - 모두 게터를 부르지 않고 저장값만 읽는다.
- **보상:** 버틴 시간(초) 증가분, 맞으면 −1. 점수는 버틴 시간(초)이고, 게임 자체 기록(1/100초)도 `record`로 함께 남긴다.
- **종료:** 게임 상태가 플레이가 아니게 되면(맞음) 끝난다. 결정 5,000회에서 자른다.
- **참고 봇** (`games/jukrim/bot.cjs`):
  - 4프레임 뒤 화살 위치에서 역제곱으로 밀려나고, 약하게 중심으로 끌린다.
  - 7~9초를 버틴다. 가만히 있으면 1.7초, 무작위는 1.4~1.6초다.
- **속도:** 무작위 정책 CPU 1초당 약 190결정(약 400프레임)이다. 에피소드가 짧아 리셋(타이틀까지 약 45프레임 + 클래스 정의)의 비중이 크다.

## 5. 학습

`experiments/kflash_sequence.py --game jukrim`: 다른 게임과 같은 PPO 설정(128 env, rollout 32, lr 1e-4, 512 MLP, γ 0.99),
10,240,000 스텝, 워커 10개. `measurements/jukrim_20261109_191251`, `runs/jukrim/ppo_20261109_191251`
(2.9시간, 약 990스텝/초, 학습 에피소드 121,261판, 학습 중 최고 18.1초).

| 평가 시점 | 평균 버틴 시간 (8판, 샘플링) | 평균 반환 | 평균 결정 수 |
|---|---|---|---|
| 4,096,000 스텝 | 5.4초 | 4.38 | 81 |
| 8,192,000 스텝 | 10.1초 | 9.07 | 151 |
| 10,240,000 스텝 (마지막 = 최고 모델) | 10.1초 (6.0~13.6초) | 9.08 | 151 |

- 이 게임에는 클리어가 없어(맞을 때까지 버팀) 성공률은 늘 0이고, 최고 모델은 평균 버틴 시간으로 고른다.
- 참고 봇(7~9초)보다 평균 1~3초 더 버틴다. 다만 8M 스텝 이후로는 거의 늘지 않았다.
- **정책 에피소드의 Ruffle 대조** (`measurements/jukrim_policy_parity_20261109`, `best.pt`, 2026-11-10):
  - 3판 모두 꼬리까지 엔진과 Ruffle 기록이 전부 같다.

    | 판 | Ruffle 시작 틱 | 결과 |
    |---|---|---|
    | 탐욕 10003 | 학습과 같은 10 (두 번째 시도) | 12.5초 |
    | 샘플링 10002/2 | 11 | 12.4초 |
    | 샘플링 10001/1 | 11 | 7.3초 |

    - 10002/2와 10001/1은 Ruffle이 계속 11에 떠서, 그 시작 틱으로 다시 만든 에피소드를 대조했다.
    - 2026-11-09에는 두 판 모두 시작 틱 10에서도 같았다(10.4초, 13.8초). 영상도 10002/2의 시작 틱 10 판이다.
  - **시작 틱(Ruffle이 첫 프레임 전에 쓴 틱 수):**
    - 이 컴퓨터에서 브라우저가 무비와 한게임 리소스를 읽는 사정에 따라 10~12로 바뀐다.
    - 틱 사이 대기(1초까지), 화면 캡처, 오디오 캡처, 해상도와는 관계가 없었다. CPU가 한가할 때도 11이 이어진 적이 있다.
    - 시작 틱이 다르면 `getTimer`·`Date`·타이머 위상이 달라져서, 같은 입력이 다른 판을 만든다. 그 경우에도 같은 시작 틱의 엔진과는 같다.
  - **대조 도구:**
    - `verify_kflash_ruffle.py`는 학습 환경의 시작 틱(`runtime.py launch_ticks`)이 나올 때까지 3번 시도한다.
    - 안 나오면 가장 많이 나온 시작 틱으로 같은 정책 에피소드를 엔진에서 다시 만든다(`KFLASH_LAUNCH_TICKS`). 그런 다음 그 틱이 나올 때까지(최대 8번) 대조한다. `report.json`의 `regenerated_for_launch`에 남는다.
    - 녹화 도구도 같은 방식이다.
- **원본 영상** (`tools/benchmark/record_kflash_ruffle.py`): `measurements/jukrim_video_20261109/best_10002_s2/jukrim_original.mp4`.
  - 16초, 13.8초를 버틴 판이다. Ruffle이 시작 틱 10으로 시작했고, 녹화한 실행이 엔진과 끝까지 같다.
  - 화살이 많이 겹치면 Ruffle 믹서 출력이 1을 넘는다(최대 8.7). 그래서 0.7%의 샘플이 브라우저 출력처럼 ±1에서 잘린다.

## 6. 남은 것

