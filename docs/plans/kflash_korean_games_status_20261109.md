# 한국 플래시 게임 6종 포팅 현황과 남은 일 (2026-11-09, 저녁 갱신)

요청: 슈의 라면가게 → 고향만두 → 눈빛보내기 → 죽림고수 → 레모네이드 팔기 → 고기굽기를 기존 게임들(Dad 'n Me, Fancy Pants)과
같은 방식으로 하나씩 포팅한다. 같은 방식이란 다음과 같다.
- 원본 SWF 바이트코드를 헤드리스 엔진에서 그대로 돌린다.
- Ruffle web 0.6.0과 프레임 단위로 일치를 확인한다.
- 학습 환경(관측·행동·보상)·테스트·문서를 붙인다.

## 1. 진행 요약

| # | 게임 | 원본 | 엔진·Ruffle 일치 | 환경·테스트 | 문서 | 학습 |
|---|---|---|---|---|---|---|
| 1 | 슈의 라면가게 (`ramen`) | SWF6, 플래시아크 | 완료 (4개 에피소드 전부 같음) | 완료 (`tests/test_ramen.py`) | `docs/comparisons/ramen_port_20261109.md` | PPO 완료: 평가 승리율 1.0, 평균 15,000원 |
| 2 | 고향만두 (`mandu`) | SWF6, 플래시아크 | 완료 (4개 에피소드 전부 같음) | 완료 (`tests/test_mandu.py`) | `docs/comparisons/mandu_port_20261109.md` | PPO 완료: 8.19M 스텝부터 평가 성공률 1.0 |
| 3 | 눈빛보내기 1 (`nunbit`) | SWF8, gamegogo | 완료 (5개 에피소드, 에피소드 끝까지 전부 같음) | 완료 (`tests/test_nunbit.py`) | `docs/comparisons/nunbit_port_20261109.md` | PPO 완료: 최고 모델 성공률 1.0, 평균 117,323점 (정책 3판 Ruffle 대조 같음) |
| 4 | 죽림고수 (`jukrim`) | SWF7(ZWS), gamegogo + 한게임 리소스 | 완료 (5개 에피소드, 꼬리까지 전부 같음) | 완료 (`tests/test_jukrim.py`) | `docs/comparisons/jukrim_port_20261109.md` | PPO 완료: 평균 10.1초 버팀 (참고 봇 7~9초) |
| 5 | 레모네이드 팔기 (`lemonade`) | SWF4, gamegogo (선형 이야기) | 완료 (4개 에피소드, 꼬리까지 전부 같음; 스트림 사운드 동기 틱 허용) | 완료 (`tests/test_lemonade.py`) | `docs/comparisons/lemonade_port_20261109.md` | 성공: 8판 모두 이야기 끝(14점, 261결정), 정책 3판 Ruffle 대조 같음 |
| 6 | 줌마의 고기굽기 (`gogi`) | SWF4, gamegogo | 완료 (5개 에피소드, 꼬리까지 전부 같음) | 완료 (`tests/test_gogi.py`) | `docs/comparisons/gogi_port_20261109.md` | 성공(5차, 보상 v4): 평가 8판 모두 클리어, 평균 52,798점; 정책 3판 Ruffle 대조 같음 |

엔진 공통 테스트: `tests/test_kflash_engine.py`(문자열·숫자·불리언 내장 함수, 문자열 인코딩), SWF4 규칙은 `tests/test_gogi.py`. 일곱 파일 28개 테스트가 모두 통과한다.

## 2. 만든 것

### 2.1 공용 엔진·도구 `games/kflash/`
- `engine/`: Fancy Pants 엔진의 사본을 확장했다. 원래 엔진들은 건드리지 않았다. 지금까지 Ruffle cac5c99에서 옮긴 것:
  - SWF 버전별 의미론, 마우스 입력 전체(버튼·픽킹·드래그·rollOver 등), 정적 텍스트 hit test.
  - (눈빛보내기) `String` 클래스 전체·박싱 `length`, `Number()`/`Boolean()` 함수 호출, SWF6+ UTF-8 / SWF5 이하 Windows-1252 문자열(`strings.cjs`), `updateAfterEvent`.
  - (죽림고수) 아래를 옮겼다. 자세한 것은 죽림고수 문서 2절.
    - 무비 데이터 기준 액션 위치(블록 밖 점프), DoInitAction.
    - AS2 클래스 연산과 `super`, `addProperty`·`__resolve`·`ASSetPropFlags`·`__proto__`, `Object.registerClass`.
    - ImportAssets(로컬 사본), 키보드 입력과 `Key`/`Mouse` 리스너, `AsBroadcaster`.
    - `setInterval`(std BinaryHeap 순서까지), 페이지 시계 `getTimer`/`Date`/첫 사용 시 난수 시드, `Function.apply`, `parseInt` 등.
  - (눈빛보내기 정책 대조) `duplicateMovieClip`/CloneSprite.
  - (고기굽기) SWF4 규칙: 경로 해석(`this`·`_root`·`:`·`.`), `_root`/`_global` 경로 속성의 버전, 불리언 `1`/`0`, `#ERROR#` 나눗셈, `as_swf4_variable`, 크기·회전 캐시 없음. 자세한 것은 고기굽기 문서 2절.
  - 결과를 바꾸지 않는 속도 최적화.
- 진단: `KFLASH_TRACE_MISSING=1`(없는 함수·메서드·클래스·URL 로드), `=2`(정의 안 된 변수 읽기까지).
- `harness.cjs`(`['#getTimer']` 필드 지원, SWF5 이하는 루트 2프레임의 타임라인 기록 클립과 SWF4 명령), `run_engine.cjs`(키 이벤트, `launchTicks`, 가져오기 파일, `dateMode`).
- `ruffle_mouse.py`:
  - 키보드 이벤트, `remote_files`(가져올 리소스의 로컬 사본), `pin_date`.
  - 첫 프레임 전 `load_wait_ms`와 시작 틱 측정.
- `capture_clock.js`(`rlKey`, `rlPinDate`).
- `env_core.cjs`(`keyDown`/`keyUp`, 게임 모듈의 `loadImport`·`launchTicks`·`dateMode`), `runtime.py`(`GAMES`), `envs/kflash/`.
- `tools/benchmark/verify_kflash_ruffle.py`:
  - Ruffle을 먼저 돌려 시작 틱을 재고 엔진에 같은 값을 준다.
  - 판정은 `identical_through_episode`(에피소드 끝까지), 꼬리까지 같은지는 `identical`로 함께 기록한다.
- `experiments/kflash_sequence.py --game <id>`: 같은 PPO 설정으로 학습한다.

### 2.2 게임별
- 라면가게: 행동 14(대기, 재료 5종 집기, 냄비 4개 넣기, 냄비 4개 서빙 드래그), 관측 86, 보상 = 점수/1000 + 승리 2 + 재료 퍼텐셜 차이. 참고 봇 21,000원 승리.
- 고향만두: 행동 17(대기, 위/아래 줄 7칸씩, 다음, 이전), 관측 59, 보상 = 끝날 때 맞은 부분/3 + 성공 1.
- 눈빛보내기:
  - 행동 12(버튼 떼기, 주인공 기준 포인터 5단계, 가까운 남학생 1~3 조준+누르기, 연타, 계단), 관측 96(하트 2개 포함), 보상 = 점수/1000.
  - 참고 봇 19,857~25,281점, 무작위는 1,700~4,800점.
- 죽림고수:
  - 행동 9(방향키 조합을 2프레임), 관측 80(플레이어와 가까운 화살 12개), 보상 = 버틴 초 − 맞으면 1.
  - 참고 봇 7~9초, 무작위 1.4~1.6초.
- 고기굽기:
  - 행동 21(대기, 조각 1~10을 불판 자리로/접시로 드래그), 관측 169(슬롯 10개 × 16).
  - 보상 v4 = 점수/500 + 잘 익힌 조각을 내면 1 − 0.25 × 잃은 아이템 + 새 열 조각마다 2 + 클리어 5 + 0.2 × 익은 면 수 변화(`m ≤ 2`인 조각만; v1~v3은 고기굽기 문서 7절).
  - 참고 봇 443,100점 클리어, 무작위는 15~26결정 안에 아이템을 다 잃는다(0점).
- 레모네이드 팔기:
  - 행동 2(대기, 화면의 다음 버튼 누르기), 관측 23, 보상 = 지난 장면 수 증가분(+ 이야기 끝 1, 최대 14).
  - 참고 봇 263결정 14점. 버튼이 보이자마자 누르면 마지막 장면에서 처음으로 돌아간다(−13).

## 3. 실행 중인 작업
- 없음. 여섯 게임 모두 학습까지 마쳤다.
- 고기굽기는 다섯 번째 학습에서 클리어했다(고기굽기 문서 7절).
  - 1차(v1): 대기만 하는 정책으로 굳었다.
  - 2차(v2): 두 조각(60점)에서 멈췄다.
  - 3차(v2, 이어서): 일곱 조각(560점)을 낸 뒤, 탄 세 조각을 내지 않아(아이템 −1) 다음 열 조각이 오지 않았다.
  - 4차(v3, 이어서): 그대로 560점이었다. 조각을 거듭 뒤집어 `m`을 2 넘게 올리면 익은 면 포텐셜을 챙길 수 있었다.
  - 5차(v4, 4차에서 이어서): 평가 8판 모두 클리어(평균 52,798점)했다. 같은 v4로 처음부터 학습한 쪽은 275점에 그쳤다.

## 4. 남은 일

### 4.1 레모네이드 팔기 — 결정됨
- 사용자 결정(2026-11-09): "다음 버튼 누르기" 환경으로 만든다. 포팅·대조·테스트·문서를 마쳤다(`docs/comparisons/lemonade_port_20261109.md`).
- PPO 학습도 끝났다(39분, 평가 8판 모두 14점). 정책 3판 대조와 정책 영상도 엔진과 같다(레모네이드 문서 6절).

### 4.2 공통
- 학습: 여섯 게임 모두 끝났다. 고기굽기 정책은 샘플링으로만 클리어한다(argmax 판은 1,100점).
- 정책 에피소드의 Ruffle 대조(2026-11-09~10): 여섯 게임 모두 각 3판이 엔진과 같다(각 게임 문서).
  - 죽림고수는 Ruffle 시작 틱이 이 컴퓨터에서 10~12로 바뀐다. 학습과 다른 틱이 이어지면, 대조 도구가 그 틱으로 정책 에피소드를 다시 만들어 대조한다.
- 원본 게임 영상: `tools/benchmark/record_kflash_ruffle.py`(2026-11-09).
  - 대조와 같은 Ruffle web 실행에서 틱마다 캔버스(PNG, 기본 2배 해상도)와 Ruffle 믹서 출력(PCM)을 받아 MP4로 묶는다. 같은 실행의 기록을 엔진과 프레임마다 맞춰 본다.
  - 그림·애니메이션·사운드·게임 논리는 원본 그대로다. 기록 클립은 그림이 없다.
  - 결과는 `measurements/<id>_video_2026110x/`에 둔다. 녹화한 8편 모두 에피소드 끝까지 엔진과 같았다.

| 게임 | 영상 | 길이 | 내용 |
|---|---|---|---|
| 라면가게 | `ramen_video_20261109/best_10001_s1/ramen_original.mp4` | 1:44 | PPO best, 15,000원 승리 |
| 고향만두 | `mandu_video_20261109/best_10001_s1/mandu_original.mp4` | 0:21 | PPO best, 성공 엔딩 |
| 눈빛보내기 | `nunbit_video_20261109/best_10001_s1/nunbit_original.mp4` | 2:03 | PPO best, 116,827점 |
| 죽림고수 | `jukrim_video_20261109/best_10002_s2/jukrim_original.mp4` | 0:16 | PPO best, 13.8초 |
| 레모네이드 팔기 | `lemonade_video_20261109/bot_s1/lemonade_original.mp4` | 2:11 | 참고 봇, 이야기 끝 |
| 레모네이드 팔기 | `lemonade_video_20261110/best_10001_s1/lemonade_original.mp4` | 2:09 | 학습한 정책(샘플링), 이야기 끝 |
| 고기굽기 | `gogi_video_20261109/bot_s1/gogi_original.mp4` | 4:38 | 참고 봇, 443,100점 클리어 |
| 고기굽기 | `gogi_video_20261110/best_10001_s1/gogi_original.mp4` | 3:18 | 학습한 정책(샘플링), 42,380점 클리어 |
- 눈빛보내기의 에피소드 뒤 `onSoundComplete` 장면 전환(소리 길이 모델링): 에피소드 밖이라 하지 않았다.
- 엔진의 미구현 중 실행 중에 걸리면 오류를 내는 것: `Try`/`Throw`/`With`, keyPress 버튼, 다른 버전의 ImportAssets, 같은 시각 타이머 이외의 `getTimer` 바쁜 루프 지연.
  미구현인데 조용한 것: `setMask`(마스크 픽킹), `LoadVars`, 사운드, SWF4의 `Infinity`/`NaN` 전역(Ruffle은 undefined).
  `duplicateMovieClip`은 타임라인 클립만 된다(스크립트로 만든 빈 클립·텍스트 필드·그린 내용 복제는 오류).
- 커밋: 고기굽기까지의 포팅은 main에 커밋했다(`6a2f7a6`). 학습 결과 문서는 아직 커밋하지 않았다.

## 5. 확인할 때 쓰는 명령

```
python -m unittest tests.test_kflash_engine tests.test_ramen tests.test_mandu tests.test_nunbit tests.test_jukrim tests.test_gogi tests.test_lemonade
python -m tools.benchmark.verify_kflash_ruffle --game <id> --bot [--jitter 0.3 --bot-seed 2 --seed 5] --output measurements/<id>_parity_X
python -m experiments.kflash_sequence --game <id> --prepare --workers 10      (그 다음 --manifest <경로>)
python -m experiments.kflash_sequence --game <id> --prepare --workers 10 --init-from runs/<id>/.../best.pt      (가중치를 이어받아 학습)
KFLASH_TRACE_MISSING=1 node games/<id>/bot.cjs                                  (빠진 내장 함수 찾기)
```
(`FLASHGAME_NODE`에 Node 경로, Python은 `walk-the-stork` conda 환경.)
