# Dad 'n Me 포팅·학습 인계 문서 (2026-11-01)

## 2026-11-03 08:00 KST — 최종: 실험 7 (시작부 사다리)

- 최종 정책: `runs/dadnme/ppo_combo_v5_len0.5_clear30_prefix1_ladder_horse_warm_20261103_064500/best.pt` (12,288,000). 아래 06:40 절의 정책에서 `--prefix-ladder`를 더해 이어 학습했다.
- greedy 10시드 8/10 클리어(203–227초). 10판 모두 8계열(나이프 루프 포함)을 썼다. 유효 계열 수 7.4–7.8. 저글만 0이다.
- 영상: `measurements/dadnme_v5_ladder_best_ten_20261103/dadnme_clear_original.mp4` (시드 10009, 206.1초, trace 일치). 미리보기 `dadnme_clear_preview.mp4`.
- 08:40까지 실험 8(`--juggle-start`)을 7.45M 돌렸지만 저글은 0이었다. 최종 정책은 실험 7 그대로다.
- 08:38–08:59 실험 9(시작부 보상 2배)도 저글 0이었다(3.8M). 학습 성공률은 0.73–0.95였다.
- 커밋하지 않았다.

## 2026-11-03 06:40 KST — combo_v5 자율 실험 8시간 결과

- 실험 6개(한 번에 하나씩)와 근거는 `docs/plans/dadnme_combo_variety_reward.md`의 "2026-11-03 자율 실험 기록"에 있다.
- 최종 정책: `runs/dadnme/ppo_combo_v5_len0.5_clear30_prefix1_horse_warm_20261103_044917/best.pt` (12,288,000).
  - 설정: combo_v5, 보너스 2.0, 순환 9, 길이 가중 0.5, 클리어 보너스 30, 7입력 시작부 보상 1.0(순환 적용), 말 관측.
  - 계보: 실험 1(새 정책 10M) → 실험 2(이어서 8.19M) → 실험 3(4.1M) → 실험 6b(12.29M). 이어 학습할 때마다 optimizer는 새로 만들었다.
- greedy 10시드 8/10 클리어. 클리어한 판은 모두 7계열을 썼다(유효 계열 수 6.5–6.9). v4는 2.1이었다.
- 영상: 시드 10003 (`measurements/dadnme_v5_best_ten_20261103/`).
- 새 옵션(기본값이면 이전 v5와 같음): `combo_length_weight`, `combo_clear_bonus`, `combo_boss_scale`, `combo_boss_hurt`, `combo_prefix_bonus`. `experiments.dadnme_combo`의 같은 이름 플래그로 지정한다.
- 학습 로그에 `combo/*` TensorBoard 태그(학습 에피소드별 계열 횟수, 유효 계열 수, 보너스, 성공)를 추가했다(`training/extensions.py`).
- 중단한 실험(3, 4, 5, 6)은 각 measurements 폴더의 `stopped_by_agent.json`에 이유가 있다. 실험 1의 queue failed는 단계 수 기록 문제다.
- 커밋하지 않았다.

## 2026-11-02 23:05 KST — combo_v5 구현 (본학습 전)

- 사용자 지시: 빠른 클리어보다 콤보 다양성을 우선한다.
- v4 실패 분석, v5 규칙, 검증은 `docs/plans/dadnme_combo_variety_reward.md` 맨 위 절에 있다.
- v5 요약: 유효 체인(인식된 계열, 10hp 이상)마다 `2.0 × min(gap, 9)/9`를 준다. gap은 그 계열의 직전 유효 체인 이후 유효 체인 수다. 관측 389차원.
- best 선택: 클리어율 → 체크포인트 → 처치 → 유효 계열 수(exp 엔트로피) → 결정 수.
- 단위 검사와 smoke는 통과했다. 본학습은 아직 시작하지 않았다. 커밋도 하지 않았다.

## 2026-11-02 18:10 KST — combo_v4 구현 (본학습 전)

- 콤보 다양성이 실패한 원인 분석과 v4 설계를 `docs/plans/dadnme_combo_variety_reward.md` 맨 위 절에 정리했다.
  - 원인: v3 보너스는 피해에 비례하는데, 대시S 공중이 지상 콤보보다 같은 상태에서 피해를 약 2.4배 낸다.
  - v4 보상: 체크포인트 구간마다 계열의 첫 체인에 고정 보너스 0.5를 준다. 구간당 3계열까지 받고, 같은 계열은 구간이 바뀔 때마다 ×0.75로 감쇠한다.
- 네이티브 테스트, unittest 14개, smoke가 모두 통과했다.
- 본학습 완료 (21:08). 처음부터 학습했고 30M 전이, 9,006초가 걸렸다.
  - manifest: `measurements/dadnme_combo_v4_horse_20261102_183753/`
  - 출력: `runs/dadnme/ppo_combo_v4_horse_20261102_183753/`
- best.pt는 28,672,000 전이 시점이다.
  - 시드 10001, 10002 모두 클리어했다. 결정 수는 3,918과 4,398이고, 평균 4,158로 v3 최종 4,181.5보다 조금 빠르다.
  - 콤보 보너스는 4.08이다. 사용 계열은 대시S 공중, 밟기(10–21회), 어퍼컷(10001에서 2회)이다.
- final.pt(29,999,104)는 클리어 50%다. 10001은 시간 초과, 10002는 4,135결정에 클리어했다.
- 학습 중 탐험: 에피소드 5,056개 중 3,217개를 클리어했다. 평균 coverage는 0.34, 평균 보너스는 3.88이다.
- 지상 A/S 연타 계열과 대시A는 평가 정책에 끝내 나오지 않았다.
- 시드 10001–10010 greedy 평가: 8/10 클리어. 10004와 10006은 20,000결정 시간 초과였다.
- 최단 클리어는 시드 10010: 3,743결정, 166.4초, 보너스 4.59.
  - 콤보: 대시S 공중 34, 어퍼컷 2, 밟기 15.
- 원본 Ruffle로 녹화했고, 7,902프레임 trace가 JS 참조와 일치했다.
  - 산출물: `measurements/dadnme_v4_best_ten_20261102/`
  - 원본: `dadnme_clear_original.mp4`
  - 압축본: `dadnme_clear_preview.mp4`

## 2026-11-02 17:15 KST — 말+combo_v3 best 녹화

- `runs/dadnme/ppo_combo_v3_horse_20261102_003321/best.pt` (29,999,104)를 시드 10001–10010 greedy 평가: 8/10 클리어
  (10006은 체크포인트 10에서 사망, 10009는 체크포인트 3에서 20,000결정 초과).
- 최단 클리어는 시드 10007: 3,597결정, 159.9초. 이전 최단 기록은 166.0초였다.
  원본 Ruffle에서 녹화했고, 7,610프레임 trace가 JS 참조와 일치했다.
- 산출물: `measurements/dadnme_horse_best_ten_20261102/`
  - 원본: `dadnme_clear_original.mp4`
  - 압축 미리보기: `dadnme_clear_preview.mp4`
- 재현 명령: `python -m tools.benchmark.eval_dadnme_ten --policy ... --output ... --global-step N`
  다음에 `record_dadnme_ruffle --output ...`를 실행한다.

## 2026-11-02 00:28 KST — 흔들말을 적으로 표시하고 이어 학습

**원인**

- combo_v3를 고정 시드로 평가하면 체크포인트 1에서 계속 멈췄다.
- 체크포인트 1의 처치 목표는 4인데, 처음 나오는 적은 3명뿐이다.
- 4번째 적은 흔들말(objectN, `rider=3`)에 숨어 있다. 말을 3번 쳐야 `f_PunchHorse`가 `f_HorseKid`를 불러 그 적이 나온다.
- 기존 관측에는 이 적이 없었고, 말을 쳐도 보상이 없었다.
- 그래서 평가에서 정책은 오른쪽 아래 구석(SE 61%)에 붙어 시간 제한까지 기다렸다. 확률적으로 행동을 뽑을 때만 우연히 말을 쳤다.
- 원본 스크립트 전체를 확인했다. 숨은 적이 나오는 장치는 이 말 하나뿐이다.

**변경** (`DadConfig.horse_enemy`, native 전용, 기본값 False라서 기존 동작은 bit 단위로 같음)

- **관측:** 아이를 태운 채 현재 이동 범위 안에 있는 말을 적 슬롯에 넣는다.
  - 살아 있음 = 1, 체력 = 남은 타격 수/3, 나머지 칸은 0이다.
  - 살아 있는 적 수 칸에도 1명으로 센다.
  - 관측 차원은 380 그대로다.
- **보상:** 말의 `rider`가 1 줄 때마다 0.1을 준다(적에게 20hp 피해를 준 것과 같음). 말 하나에서 최대 0.3이다.
- **조회 방식:** `rider` 이름은 상수 문자열 표에서만 찾아서 게임 상태를 건드리지 않는다.
- **검증:** 테스트 14개가 통과했다.
  - 기존 최단 클리어 입력을 넣었을 때 말 옵션을 켜고 끈 두 경우의 게임 통계가 매 결정 bit 단위로 같았다.
  - 보상 차이는 정확히 0.3이었다.
  - 관측이 달라진 곳은 적 슬롯과 살아 있는 적 수 칸뿐이었다.
- **재학습 없이 확인한 효과:** combo_v3 `latest.pt`(24,576,000)에 말 관측만 켜고 고정 시드 6개(10001~10006)로 평가했다. 클리어가 0/6에서 4/6으로 올랐다.

**현재 학습: 처음부터 새로 (00:33 KST)**

- 처음에는 이전 가중치에서 이어 학습했다. 사용자 요청으로 그 학습을 중지하고 처음부터 다시 시작했다.
- 실행: `python -m experiments.dadnme_combo --horse`
- 설정: combo_v3, horse_enemy, 관측 380차원, PPO 29,999,104전이(약 2시간 25분). 이전 실행과 같은 learner 설정이다.
- manifest: `measurements/dadnme_combo_v3_horse_20261102_003321/manifest.json`
- 출력: `runs/dadnme/ppo_combo_v3_horse_20261102_003321/`
- 이어 학습 옵션도 남겨 두었다. `--init-from <ckpt> --total-timesteps N`으로 쓰며, 내부적으로 `training/extensions.py`의 `train(init_from=)`을 호출한다. 가중치만 불러오고 옵티마이저와 스텝 수는 새로 시작한다.

**삭제 (사용자 요청, Windows 휴지통으로 이동)**

- `runs/dadnme`: combo_v2, combo_v3, horse 이어 학습, 모든 smoke 실행.
- `measurements`: 위 실행들의 그룹 폴더와 `dadnme_smoke_*`.
- 따라서 위 21:00·21:44 절과 아래 13:25 절이 가리키는 combo_v2/v3/smoke 경로는 이제 없다. 휴지통을 비우기 전까지는 복원할 수 있다.
- 남긴 것:
  - 첫 PPO/PQN 실행(`ppo_native_*`, `pqn_native_*`, `measurements/dadnme_native_20261101_132522`). 이 manifest는 하이퍼파라미터 출처로 쓰인다.
  - `dadnme_best_ten`(정책, 영상, 테스트 입력), `dadnme_clear`, `dadnme_combo_probe` 등 검증 자료.

## 2026-11-01 21:44 KST — combo_v3로 교체

- 아래 21:00 절의 combo_v2 PPO는 사용자 지시로 13,586,432전이에서 **중단**했다. 중단 기록은 `stopped_by_user.json`에 있다. 따라서 queue 상태가 failed인 것은 정상이다.
- 현재 학습은 combo_v3 PPO다.
  - manifest: `measurements/dadnme_combo_v3_20261101_214434/manifest.json`
  - 출력: `runs/dadnme/ppo_combo_v3_20261101_214434/`
  - 관측 380차원. PID는 그룹 폴더의 `queue_status.json`과 `child.json`에서 확인한다.
- 설계, 근거, 검증은 `docs/plans/dadnme_combo_variety_reward.md` 맨 위 절에 정리했다. best 선택식도 바꿨다(클리어 → 체크포인트 → 처치 → coverage → 속도).

## 최신 인계: 2026-11-01 21:00 KST (이 절을 먼저 읽을 것)

사용자는 "현재까지 진행한걸 문서로 남겨줘. 다음 에이전트에게 부탁할게. 너의 역할은 여기까지야"라고 요청했다. 이번 에이전트는 문서 인계 후 종료한다. **진행 중인 PPO 학습은 중단하지 않았고, 감독 프로세스가 계속 실행한다.** 새 에이전트는 먼저 현재 파일/PID를 확인하고 사용자의 후속 지시에 따라 이어간다. 커밋/푸시는 요청받지 않았으며 전혀 수행하지 않았다.

### 1. 지금 실행 중인 학습 — 이전 PPO/PQN 캠페인과 구분

- manifest: `D:\RL-walk-the-stork\measurements\dadnme_combo_v2_20261101_202916\manifest.json`
- 그룹 폴더: `measurements/dadnme_combo_v2_20261101_202916/`
- 출력 폴더: `runs/dadnme/ppo_combo_v2_20261101_202916/`
- 같은 그룹의 `queue_status.json`, `child.json`, `ppo.stdout.log`, `ppo.stderr.log`, `supervisor.stdout.log`, `supervisor.stderr.log` 확인.
- 출력의 `status.json`, `config.json`, `best.pt`, `latest.pt` 확인. 완료하면 `final.pt`가 생기고 queue가completed로 바뀐다.
- 21:00:36 KST 직접 확인: supervisor PID **32744**, PPO child PID **45592**, 둘 다 생존. queue/state 모두running. PPO stderr 0 bytes, supervisor stderr도 출력 없음.
- 당시 **6,012,928 / 29,999,104전이 (약20.04%)**, elapsed1835.0초. 이 숫자는 인계 당시 스냅샷이며 이후 진행은status를 다시 읽어야 한다.
- 전체 status/queue/child 스냅샷은 같은 그룹 `handoff_snapshot.json`에 저장했다(저장 순간에는 위 숫자보다 약간 증가할 수 있다).
- **새로운 PPO만** 실행 중이다. PQN을 후속 큐에 넣지 않았다. 이전 PPO/PQN은 모두 완료된 별도 캠페인이다.
- 이전 30분 보고 자동화는 예전 캠페인 완료 후 삭제된 상태이며 이번 실행에서 재생성하지 않았다. 자동으로 다음 보고가 온다고 약속하지 말 것.

### 2. 현재 성능 — 학습 중 탐험과 고정 시드 greedy를 혼동하지 말 것

- 6,012,928스텝 status의 학습 완료315에피소드 중 성공0. 학습 중 최고checkpoint8.
- 학습 중 완료 에피소드 평균combo coverage0.566843(9계열 중 평균약5.10계열), 평균추가보상1.390608. 이 값은 탐험 입력을 사용하는 학습 에피소드 누적 평균이며 greedy 정책 성능이 아니다.
- **최신/최고 고정 시드 평가 시점은4,096,000스텝**이다. 시드10001/10002 각각20,000결정 시간제한, 평균checkpoint0,0처치,클리어율0%,완료콤보0종,추가보상0,기본/총반환약-9.788702.
- 이를6,012,928스텝의 현재평가라고 표시하지 말 것. 다음 정규평가는8,192,000전이(1000업데이트 간격) 예정.
- 첫greedy평가는 진전이 없었다. 아직 새 보상의 효과나 성공을 입증한 것은 아니다. 탐험 상태에서 다양성 지표가 높다고 greedy도 다양해졌다고 결론내리지 말 것.

### 3. 새 보상/관측 구현

사용자가 한 공중 콤보만 반복하는 플레이가 재미없다며 다양성 보상을 요청했고, 콤보 목록과 사용 횟수/비율 observation을 제안했다. `1-softmax(사용비율)`은 두 콤보 반복으로 계속 보상을 얻는 문제가 있어, 계열별로 고정 예산을 배정하고 횟수에 따라 감쇠하는 설계에 동의했다.

- `reward_mode=combo_v2`, 판정버전 `native_accepted_chain_damage_v1`, 현재native만 지원. CPU/CUDA로 이 모드를 고르면 명시적으로 거부한다. 기존 `base_v1`은256차원/기본보상을 유지한다.
- 고정레지스트리9종(순서중요): `aas_slam`, `asa_knife`, `aaaasss_juggle`, `aaas_punch_loop`, `aaasasa_knife_loop`, `dash_s_air`, `uppercut`, `stomp`, `dash_a_slam`.
- AAAS/AAASS는 같은 계열이다. 단타A/S, 대시자체충돌, 잡기타격/잡기던지기/물체던지기는 이번 보너스에서 제외했다. 특히 지연 투사체 피해 귀속은 미구현.
- 원본 `f_Punch`에서 실제 수락된 동작을 추적하고, 플레이어 `f_PunchHit` 내부 `f_Damage`에서 적 체력이 줄었을 때만 완료 후보를 잡는다. 키 누르기나 현재애니메이션+프레임체력차이만으로 인정하지 않는다.
- 같은 연속 공격 체인에서 가장 긴 명중 완료 후보 하나만 선택한다. 접두콤보·중간동작·다수 적 명중·공중S 반복을 중복 집계하지 않는다. `f_PunchReset`,90프레임 새 수락공격 없음, 에피소드종료/시간제한에서 확정한다. 한 지속적인 무한연속기는 체인이 끝날 때 한 번만 집계될 수 있다.
- 보너스: `B/K*(1-beta)*beta**n_l`, B=3,K=9,beta=0.5. n_l은그계열의이전성공횟수. 한계열누적최대1/3,두계열2/3,전체3. 체크포인트진행은예산을초기화하지않는다.
- 새 관측은**372차원**: 기존256 + 횟수/비율/예산21 + 최근12동작7종one-hot84 + 완료후보9종/없음10 + 마지막수락공격이후시간1.
- 기존256차원 체크포인트와 호환되지 않는다. 새 정책을 처음부터 학습하고 있으며 구best를재개하지않았다.
- best선택은고정2시드 클리어율→coverage→제한된기본반환값 순서. score=`10000*clear_rate+100*coverage+clip(base_return,-100,100)/100`. 총보상하나만으로고르지않는다.

주요 파일:

- `games/dadnme/combo_reward.py`: 독립 보상계산/레지스트리/특징상수.
- `games/dadnme/native/combo_events.h`: 실제판정,직접피해귀속,체인후보,확정/감쇠보상.
- `native/engine.h`, `vm.h`, `env.h`, `host.cpp`, `names.cjs`, 생성된`names.h`: 계측상태/호출훅/관측/보상/C ABI.
- `games/dadnme/native_runtime.py`: 새크기버퍼와추가통계,reset/autoreset보존.
- `envs/dadnme/config.py`, `__init__.py`, `env.py`, `evaluate.py`: 모드선택/차원/지표/평가.
- `experiments/dadnme_combo.py`: 이전PPO설정을복사해새PPO전용manifest생성. 실행은기존`experiments.dadnme_sequence` supervisor사용.
- 상세설계/검증: `docs/comparisons/dadnme_combo_20261101.md`, `docs/plans/dadnme_combo_variety_reward.md`.

### 4. 검증과 한계

- `python -m unittest tests.test_dadnme_combo_reward tests.test_dadnme -q`:13개통과.
- `tests/native_dadnme_combo.cpp`: production C++ matcher의9계열/별칭,접두중복,헛공격,다수피해,공중연타,예산상한검사통과.
- 기존최단클리어정책(seed10002,3734결정)을구/신native에서전체재생: 매결정기존256차원게임상태bit동일,기본보상+새보너스일치,두실행모두38처치클리어. 새보너스0.6614583,공중37체인/밟기6체인(2/9계열).
- probe원본은 `measurements/dadnme_combo_probe_20261102/replay_probe.json` (폴더이름은20261102이지만이세션검증자료이며현재일자는20261101).
- PPO smoke256전이완료: `measurements/dadnme_smoke_combo_v2_20261101_202808/manifest.json`. 모델입력372,평가/체크포인트저장정상. smoke평가128결정은학습성능근거가아님.
- matcher테스트는모든9콤보를실제브라우저입력으로각각시연한검증은아니다. key열과실제수락동작은다를수있다. 긴콤보도중적이먼저죽으면마무리명중보너스를못받을수있다.
- 추가보너스최대3이기본반환약50에비해작고,gamma0.99라두강한기술이여전히유리할수있다. 새학습결과를보고판단할것. 실행중설정을임의로바꾸거나재시작하지말것.

### 5. 학습 설정과 실행 환경

- 같은 학습용SWF SHA256 `7c53c5df5da6908d402b3b31f361fd6e96ce5ed621f8b9ce13232df3183788d0`.
- 이전PPO와같은목표29,999,104전이,128환경,rollout32,6native분할워커,학습률1e-4,512MLP,gamma0.99,learner시드2. 환경물리는CPU native,신경망은CUDA.
- 평가시드10001/10002,최대20,000결정,1000업데이트마다평가. PPO만학습.
- Python: `C:\Users\tkddu\miniconda3\envs\walk-the-stork\python.exe`.
- Node/환경변수FLASHGAME_NODE: `C:\Users\tkddu\.cache\codex-runtimes\codex-primary-runtime\dependencies\node\bin\node.exe`.
- compiler: `.proof-deps/clop-native/w64devkit/w64devkit/bin/g++.exe`. native_runtime.prepare가소스mtime에따라program/DLL을재생성한다. 실행중같은DLL교체/원본코드변경은피할것.
- Windows PowerShell,루트D:\RL-walk-the-stork. 한국어문서는Python에서UTF-8로명시해읽을것(cp949기본값오류주의).
- Git변경은전부미커밋. 이전포팅부터많은파일이untracked인상태이며이번작업만이라고오인하거나삭제하지말것.

### 6. 앞선 조사/결과와 중요한 게임 파일 차이

- 기존PPO/PQN은각29,999,104전이완료. 예전PPO 최고정책28,672,000시점고정사본은 `measurements/dadnme_best_ten_20261101/policy.pt`.
- 구정책seed10001~10010평가8/10클리어,최단seed10002의실제제어165.9556초/38처치. 최종영상은 `measurements/dadnme_best_ten_20261101/dadnme_clear_original.mp4`(인트로/엔딩포함175.2초,45fps). 원본Ruffle믹서의PCM을게임시계에맞춘소리이며실시간장치녹음은아님.
- `https://vidkidz.tistory.com/605`는WAFlash45fps설정. 사이트SWF와학습용SWF는압축해제후에도다른빌드이며카메라코드가다르다. 정확한빌드제작자/수정이력은불명.
- 사이트SWF SHA256 `164467fe4bee04719525d2f2390c2060a0a641ac11495b7e6365ae493ad5cb0d`.
- 같은빠른S콤보550프레임검사에서는4조합(두SWF×Ruffle/WAFlash)의물리상태일치,110프레임약2.44초공중유지. 이부분일치로전체게임동등성을주장하면안된다.
- 구최단영상전체입력7,884프레임재생: 학습용은WAFlash에서도38처치클리어/기존Ruffle완전일치. 사이트SWF는WAFlash/Ruffle모두8처치미클리어/두실행기전프레임일치. 적위치359프레임,캐릭터402프레임부터학습용과차이. 따라서실행기보다게임파일차이가결과를바꾼다.
- 이는저장된입력1회재생이며사이트상태를보는정책의10회재평가가아니다. 사이트클리어율0%나구8/10이사이트에도적용된다고주장하지말것. 이번새PPO도사이트용SWF로학습한것이아니다.
- 상세: `docs/comparisons/dadnme_site_full_replay_20261101.md`, `dadnme_waflash_versions_20261101.md`, `dadnme_vidkidz_fps_20261101.md`, `dadnme_flight_input_20261101.md`, `dadnme_best_ten_20261101.md`.
- 전체입력재생/비교도구: `tools/benchmark/replay_dadnme_site.py`, `analyze_dadnme_site_replay.py`. 근거 `measurements/dadnme_site_full_20261101/`.

### 7. 다음 에이전트의 이어받기 순서

1. 위현재manifest/queue/child/status/stderr와실제PID를재확인한다. 아래예전13:25현황의manifest를현재학습으로착각하지말것.
2. 사용자새지시가없으면진행중학습/설정/코드를바꾸거나재시작·커밋하지않는다.현재평가가없거나오래됐어도그대로명시한다.
3. 정규평가에서클리어율/처치/원래보상과콤보별횟수/coverage/추가보상을함께확인한다.학습중탐험성과와greedy평가를구분한다.
4. 완료는status와queue의completed,목표스텝,final.pt,stderr/PID상태를함께확인한다.실패시먼저원인과기록을읽고임의재시작하지않는다.
5. 결과재생/비교가요청되면372차원정책과해당보상모드를사용한다.구영상도구는입력재생에는쓸수있지만구256차원평가스크립트를그대로새checkpoint에적용하지않는다.

## 0. 후속 작업 현황 (2026-11-01 13:25 KST)

**아래 1~7절은 최초 인계 당시 기록이다. 현재 상태는 이 절과 비교 문서를 우선한다.**

- `native/env.h`, 호스트 ctypes 백엔드, CUDA NVRTC 백엔드 구현 완료.
- JS/CPU 10,000스텝, JS/CUDA 3,000스텝 및 각각 랜덤 350스텝에서
  관측·보상·통계·입력 로그 완전 일치. 봇은 checkpoint 1까지 진행했다.
- 이번 CPU 입력의 원본 Ruffle 재생 1,947 trace 프레임 완전 일치.
- Node/CPU에서 같은 81,920전이 PPO 학습의 최종 가중치도 완전 일치.
- 긴 에피소드에서 문자열 저장 공간이 소진되는 문제를 수정했다.
  A, S, A+S, 오른쪽+A+S 각 20,000스텝을 오류 없이 종료했다.
- CUDA 과도한 인라인 컴파일과 학습 워커의 CUDA context 연결 문제 수정.
  수정 후 CPU 및 CUDA에서 PPO/PQN 시험 학습 각각 81,920전이 정상 완료.
- 최종 환경 처리량: Node 2,413/s, C++ CPU 9,382/s, CUDA 2,253/s.
  PPO 실효 속도: Node 1,358/s, C++ CPU 3,113/s, CUDA 965/s.
  **환경은 C++ CPU(`native`, 워커 6개), 신경망은 CUDA GPU로 선택했다.**
- 기본 `DadConfig`와 `configs/games/dadnme_env.json`도 native/워커 6개로 변경.
- 명시적인 `reset(seed=...)`가 에피소드 RNG를 실제로 되감도록 세 백엔드에 적용했다.
- 관련 기존 unittest 23개와 Dad 전용 다중 워커/리셋 비교 1개 통과.
- 모든 변경은 미커밋 상태다. 사용자가 커밋을 요청하지 않았다.

본학습:

- 실행기: `experiments/dadnme_sequence.py`.
- manifest: `measurements/dadnme_native_20261101_132522/manifest.json`.
- 순차 실행 상태: 같은 폴더의 `queue_status.json`, `child.json`.
- PPO: `runs/dadnme/ppo_native_20261101_132522/`.
- PQN: `runs/dadnme/pqn_native_20261101_132522/` (PPO 정상 완료 후 시작).
- 각 29,999,104 전이. 기존 QWOP 최고 하이퍼파라미터를 유지하고 평가 간격만
  1,000 업데이트로 늘렸다. 평가 시드 10001/10002, 최대 20,000스텝.
- 최초 supervisor PID 33004. 이후에는 파일의 실제 PID와 프로세스를 확인한다.

남은 작업은 본학습 상태 확인/완료와 두 알고리즘 성능 보고다.
아래 첫 클리어 영상 후속 검증에서 성공 궤적 하나의 후반·보스 및 엔딩을 원본
Ruffle과 검증했다. 정지 방향을 포함한 **36행동**이라는 점은
기존 사용자 예시 32행동과의 차이로 최종 보고에 명시한다.

상세 근거: `docs/comparisons/dadnme_backends_20261101.md`.
측정 원본: `measurements/dadnme_20261101/`, `measurements/dadnme_smoke_*`.

### 첫 클리어 영상 작업의 후속 검증 (2026-11-01)

12,288,000전이 PPO 체크포인트의 시드 10002를 재현했다. 5,117결정,
38처치, 조작 구간 227.422초에 엔딩으로 들어간다. 정책 사본과 입력은
`measurements/dadnme_clear_20261101/`에 고정했다.

이 에피소드 전체의 JS/C++ CPU 관측·보상·통계·마스크가 비트 단위로 일치했고,
원본 Ruffle의 시작~엔딩 10,380 trace 프레임도 JS 기준 실행과 완전히 일치했다.
따라서 **이 성공 궤적의 후반·보스 구간은 원본과 일치함을 확인했다.**
다른 경로 전체에 대한 검증은 여전히 별개다.

영상 파일은 `measurements/dadnme_clear_20261101/dadnme_clear_original.mp4`,
최종 녹화 보고서는 같은 폴더의 `recording.json`이다. 영상 저장이 완료됐는지는
그 보고서와 실제 MP4를 확인한다. 방법과 근거는
`docs/comparisons/dadnme_clear_video_20261101.md`에 기록했다.
본학습은 별도로 계속 실행 중이다.

### 본학습 완료 및 최고 정책 10회 평가 (2026-11-01 후속)

위 기록 이후 PPO/PQN 모두 29,999,104전이를 정상 완료했다.
각 runs 폴더의 `status.json`, `final.pt`, `best.pt`와 캠페인의 완료 상태를 확인했다.
30분 진행 보고 자동화는 두 학습 완료 후 삭제했다.

사용자 요청으로 PPO의 최고 보상 정책(`best.pt`, 28,672,000전이)을 고정해
시드 10001~10010에서 10회 greedy 평가했다. **8회 클리어(80%)**,
실패 2회는 checkpoint 10에서 37처치 후 사망했다. 가장 빠른 성공은
시드 10002, 3,734결정/7,468실행 프레임, **165.956초**, 38처치다.
이 10개 시드에는 정책 선택에 사용했던 10001/10002도 포함된다.

측정 및 최단 영상 폴더: `measurements/dadnme_best_ten_20261101/`.
정책 사본 `policy.pt`, 10개 전체 결과 `evaluation.json`, 에피소드별 입력
`episode_*.json`, 최단 영상 `dadnme_clear_original.mp4`, 녹화 검증
`recording.json`을 확인한다. 최단 궤적의 JS/C++ 관측·보상·통계·입력은 비트 단위로
일치했다. 상세 결과는 `docs/comparisons/dadnme_best_ten_20261101.md`에 있다.

## 1. 사용자 요청 (원문 요지)

> 학습이 끝나면, Dad n' Me 라는 플래시게임을 같은 방식으로 포팅해서 ppo와 pqn으로 학습시키자. 이 때 보상함수는 너가 게임을 파악한 후에 빠른 시간안에 클리어할 수 있게 적절하게 설계해봐. state도 마찬가지야. action은 a,s, up, down, left, right인데, 의미 있는 조합만 사용하도록 하자. (e.g. left+right가 들어간 조합 같은 의미없는건 제외, 즉 8방향에 a,s 이므로 32개로 줄일 수 있음). 포팅할 때 우선 cpu로 동작하도록 포팅한 후 마찬가지로 gpu에서만 학습시킬 수 있도록 동일한 물리를 가지고 포팅해봐. 그 뒤 학습 속도를 비교한 후 더 빠른 방법을 선택해.

사용자는 아래 계획을 승인했습니다("그 계획으로 진행"):

Ruffle 기준 하네스 → CPU 포팅(비트 단위 일치) → state/action/reward 설계 → GPU 포팅과 속도 비교 → PPO 다음 PQN 학습

지켜야 할 규칙은 세 가지입니다.

- 녹화는 실제 게임과 같아야 합니다(소리·이펙트·물리 모두). 메모리 `game-recording-rules`를 참고하세요.
- 답변은 한국어로 합니다.
- 커밋은 사용자가 "커밋해"라고 할 때만 합니다. 현재 Dad 'n Me 작업은 전부 커밋되지 않았습니다.

## 2. 현재 상태

| 단계 | 상태 | 근거 |
|---|---|---|
| Ruffle 기준 하네스 | 완료 | `games/dadnme/harness.cjs`, `ruffle_trace.py` |
| CPU 포팅 (Node, JS) | 완료·검증 | 봇 입력 5,900프레임이 Ruffle web 0.6.0과 trace 완전 일치 |
| MDP 설계 + Python 환경 등록 | 완료 (JS) | `env_core.cjs`, `envs/dadnme/*`, PPO 스모크 81,920스텝 정상 |
| C++ 엔진 (호스트/CUDA 공용 소스) | 코어 완료·검증 | `native/trace_test.exe` 출력이 JS·Ruffle 검증 trace와 5,900프레임 일치 |
| C++ MDP 층 (`native/env.h`) | **미작성** | 현재 `#include "player.h"`만 있음 |
| C++ 호스트 배치 백엔드 (ctypes DLL) | **미작성** | `host.cpp`에는 trace용 main과 몇 개 export만 있음 |
| CUDA 커널 (NVRTC) | **미작성** | 같은 헤더를 `__CUDACC__`로 컴파일하도록 설계함 |
| 속도 비교 → 백엔드 선택 | 미실시 | |
| PPO 다음 PQN 본학습 | 미실시 | |
| 학습 결과 영상 (Ruffle 원본) | 미실시 | |

측정된 속도는 다음과 같습니다.

- Node 엔진: 1코어 약 1,800프레임/s.
- Node 배치 환경: 128 env, 워커 10~12개에서 약 2,700스텝/s (action_repeat 2).
- PPO 학습 루프 포함 실효 속도: 약 1,170스텝/s.
- C++ 호스트(trace 생성 포함): 6,000프레임에 1.45초, 약 4,100프레임/s/코어.

하드웨어는 i5-10400(6코어/12스레드)과 GTX 1660 SUPER 6GB입니다.

## 3. 파일 지도 (`games/dadnme/`)

- `assets/DadNMe.swf`: 원본 SWF. sha256은 `7c53c5df…88d0`이고 `.gitignore` 대상입니다(`/games/dadnme/assets/`).
- `assets/original/scripts`: FFDec로 export한 AS1 소스. 게임 로직은 `DefineSprite_1741/frame_1/DoAction.as`에 있습니다.

JS 엔진 (Ruffle cac5c99 소스를 그대로 옮긴 헤드리스 AVM1 플레이어):

- `swf.cjs`: SWF 파서.
- `avm1_values.cjs`: 값 변환.
- `flash.cjs`: 행렬(f32+twips)과 표시 객체.
- `movieclip.cjs`: 타임라인, goto 되감기, 지연 제거.
- `avm.cjs`: 인터프리터.
- `player.cjs`: 프레임 루프, 액션 큐, 내장 객체, Flash AvmRng.
- `libm.cjs`: Rust libm atan2 (+ CLOP sin/cos).
- Ruffle 소스는 `.proof-deps/ruffle-cac5c99/`에 있습니다.

하네스:

- `harness.cjs`의 variant는 세 가지입니다.
  - `ruffle`: random()을 AS1 AvmRng로 바이트코드 치환하고, `_global.Key`를 교체합니다. `Key.isDown`이 READ_ONLY이기 때문입니다.
  - `native`: trace만 넣습니다.
  - `env`: 학습용 시작 경로이며 trace가 없습니다.
- 공통 동작: 스트리밍 로딩이 끝나면 루트 3프레임(level1)으로 들어갑니다. 레벨 프레임 j의 입력은 `masks[j]`입니다.
- `swf_write.cjs`: 바이트코드 재작성기, SWF 직렬화기, 어셈블러.
- `run_engine.cjs`: 엔진으로 trace를 생성합니다.
- `ruffle_trace.py`: Ruffle web(헤드리스 Chrome, frameRate 300)에서 trace를 수집합니다.

MDP:

- `env_core.cjs`: `DadGame` 클래스. 관측 256차원, 행동 36개, 보상, `maskLog`(Ruffle 재생용)를 담당합니다.
- `worker.cjs`: Node stdin/stdout 배치 프로토콜.
- `runtime.py`: `DadRunner`.
- `envs/dadnme/`: config, env(`DadBatch`), evaluate, `__init__`(`DadGame` 등록).
- `envs/registry.py`에 등록 2줄이 추가됐습니다.
- `configs/games/dadnme_env.json`.

C++ 엔진 (`native/`):

- `build_program.cjs`: harness SWF를 평면 int32 이미지로 변환합니다. `node native/build_program.cjs env|native`를 실행하면 `assets/native/program_*.bin`이 생성됩니다.
- `names.cjs` → `names.h`: 고정 문자열 ID.
- 헤더 포함 순서: `core.h`(libm, 정수/반올림) → `engine.h`(이미지, 값, 문자열, 숫자↔문자열) → `objects.h` → `display.h`(깊이 목록은 (key, child) 쌍) → `timeline.h` → `vm.h` → `interp.h` → `exec.h` → `runtime.h`(내장 객체, 전역) → `player.h`(메모리 레이아웃, 프레임 루프, GC) → `env.h`.
- `host.cpp`: 빌드 방법은 아래와 같습니다.

  ```bash
  export PATH=/d/RL-walk-the-stork/.proof-deps/clop-native/w64devkit/w64devkit/bin:$PATH
  ```

  ```bash
  g++ -O2 -std=c++17 -ffp-contract=off -fno-fast-math -DDAD_TRACE_MAIN -o trace_test.exe host.cpp
  ```

## 4. 검증 절차 (엔진을 바꿀 때마다 실행)

경로는 다음과 같습니다.

- Node: `C:\Users\tkddu\.cache\codex-runtimes\codex-primary-runtime\dependencies\node\bin\node.exe`. 실행할 때 `FLASHGAME_NODE`를 이 경로로 설정합니다.
- Python: `C:\Users\tkddu\miniconda3\envs\walk-the-stork\python.exe`.

절차:

1. 봇 입력을 만듭니다. 원본은 scratchpad의 `bot.cjs`였으므로 다시 만들어야 합니다. 동작 방식은 이렇습니다.
   - native harness SWF를 엔진으로 돌립니다.
   - 가장 가까운 kidN에게 다가가서 A/S를 연타합니다.
   - 키 마스크는 `masks[rlTick+1]`에 기록하고 JSON으로 저장합니다.
   - 이 봇은 체크포인트 3까지 진행했습니다.
2. 하네스 SWF를 만듭니다.

   ```bash
   node harness.cjs assets/DadNMe.swf OUT_ruffle.swf ruffle 12345 masks.json
   ```

   같은 명령에서 variant만 `native`로 바꾼 SWF도 만듭니다.
3. 엔진의 두 모드를 비교합니다. 다음 두 명령의 출력이 같아야 합니다.

   ```bash
   node run_engine.cjs OUT_ruffle.swf N 12345 masks.json ruffle
   ```

   ```bash
   node run_engine.cjs OUT_native.swf N 12345 masks.json native
   ```

4. Ruffle 결과와 비교합니다. 엔진 출력과 같아야 합니다.

   ```bash
   python -m games.dadnme.ruffle_trace OUT_ruffle.swf N out.txt --frame-rate 300
   ```

5. C++를 비교합니다. 엔진 native 출력과 같아야 합니다.

   ```bash
   native/trace_test.exe assets/native/program_native.bin N 12345 masks.json
   ```

Ruffle이 커버하지 못하는 구간(체크포인트 4 이후, 보스, Sunchips)은 학습된 정책의 에피소드로 Ruffle과 같은 방법으로 재검증해야 합니다. 재검증할 입력은 `DadBatch.masks(env)`로 꺼낼 수 있습니다.

## 5. MDP 설계 (env_core.cjs, C++로 똑같이 옮길 것)

**행동 (36개)**

- 구성: 방향 9개 × 버튼 4개.
  - 방향: 없음, N, NE, E, SE, S, SW, W, NW.
  - 버튼: 없음, A, S, A+S.
- 마스크 비트: A=1, S=2, left=4, up=8, right=16, down=32.
- action_repeat는 2이며, 게임은 45fps입니다.
- 사용자는 32개(8방향×4)를 말했습니다. 하지만 정지 상태(제자리 공격·대기)가 의미 있다고 판단해 36개로 했습니다. **최종 보고 때 이 차이를 명시해야 합니다.** 사용자가 32를 원하면 정지를 빼면 됩니다.

**에피소드**

- reset할 때 시드별 Player를 새로 만들고, dude1이 생길 때까지 마스크 0으로 인트로를 돌립니다(약 148프레임).
- 종료 조건:
  - 루트 프레임 5(ending) → 성공.
  - dude 사망(alive==false 또는 health≤0) 또는 루트 프레임 6 → 실패.
- 최대 길이: max_steps 20,000.

**보상 (`REWARD`)**

| 항목 | 계수 |
|---|---|
| 체크포인트 증가 | +1.0 |
| 처치 (적 alive true→false) | +0.25 |
| 가한 피해 (hp당) | +0.005 |
| 카메라 최대 스크롤 진전 (px당) | +0.0005 |
| 받은 피해 (hp당) | −0.005 |
| 스텝당 | −0.0005 |
| 사망 | −1 |
| 클리어 | +5 |

**관측 (256차원)**

| 그룹 | 차원 | 내용 |
|---|---|---|
| 전역 | 10 | 체크포인트, 남은 처치 수, 콤보, 좌우 한계까지 거리, go 화살표, 생존 적 수, 보스 여부, 시간 |
| 아빠(dude) | 66 | 위치, 방향, 체력, rage, 상태 플래그, 펀치 그룹/번호, 아이템, 대시 타이머, 애니메이션 레이블 one-hot 38 + 레이블 내 진행도 |
| 적 6슬롯 × 27 | 162 | 상대 위치, 체력, 플래그, 보스(name 100/101), kid_type, 레이블 그룹 one-hot 10 |
| 물건 3슬롯 × 6 | 18 | 위치, 소유자, 종류 |

정렬 순서는 (생존 우선, 거리, uid)입니다.

게임 구조:

- 진행: `f_KidDie`에서 kills가 kills_goal에 도달하면 checkpoint가 증가하고, `f_Scroll`이 다음 그룹을 생성합니다.
- checkpoint 10에서 Sunchips(kidN, name=101, 체력 400)가 나오고, 처치하면 ending입니다.

## 6. 남은 작업 (순서대로)

1. **`native/env.h`**: env_core.cjs의 DadGame(reset, step, measure, observation, stats)을 C++로 옮깁니다.
   - 레이블 분류는 이미지의 `labelFrames`, `labelClass` 섹션을 쓰면 됩니다. 섹션 이름은 build_program.cjs에 있습니다.
   - 학습용 이미지는 `program_env.bin`입니다(trace 없음). 훈련 Caps는 작게 잡습니다. host.cpp의 검증용 Caps는 trace 문자열 때문에 아주 큽니다.
   - 검증: 같은 시드와 같은 행동열에서 JS DadGame과 obs·보상·통계가 완전히 같아야 합니다(비교 스크립트를 작성).
2. **호스트 백엔드**: host.cpp에 배치 C ABI를 추가합니다(create/reset/step, obs/stats 버퍼). 그다음 `games/dadnme/native_runtime.py`(ctypes)와 `DadConfig.backend='native'`를 만듭니다.
   - 스레드: Python ThreadPool로 DLL 호출을 env 슬라이스별로 병렬화합니다. ctypes는 GIL을 해제합니다.
3. **CUDA 백엔드**:
   - NVRTC로 `#include` 체인을 컴파일하고, 환경 1개 = 스레드 1개로 둡니다. 옵션은 `-fmad=false`입니다.
   - 런처는 `games/pikachu_volleyball/cuda_runtime.py`와 `games/clop/gpu_runtime.py`의 패턴을 재사용합니다.
   - 재귀(인터프리터, 타임라인)가 있으므로 스택 한도를 키웁니다.
   - 환경당 메모리는 `envLayout`으로 계산합니다(수 MB 수준).
   - 주의할 점:
     - core.h는 NVRTC에서 `trunc/fmod/sqrt/floor` 내장을 씁니다.
     - `GotoCmd cmds[512]`와 `doomed[1024]` 같은 큰 스택 배열은 GPU에서 문제가 되므로 env 아레나로 옮겨야 합니다.
     - remPio2의 큰 인자는 fail로 처리합니다.
   - GPU 결과가 CPU와 같은지 trace나 obs 비교로 검증합니다.
4. **속도 비교**: Node, C++ 호스트, CUDA의 env 처리량과 PPO 실효 처리량을 측정하고, 더 빠른 쪽을 선택합니다. CLOP 선례에서는 GPU 인터프리터가 CPU보다 약 95배 느렸습니다(`docs/comparisons/clop_full_gpu_20261030.md`). 측정 결과와 선택 근거는 docs/comparisons에 기록합니다.
5. **학습**:
   - `experiments/clop_sequence.py`를 본뜬 `experiments/dadnme_sequence.py`를 만들어 PPO 다음 PQN을 순차 실행합니다. 하이퍼파라미터는 `measurements/clop_web_speed2_20261031_173011/manifest.json`의 jobs(QWOP 최고 설정)와 같게 합니다.
   - 총 스텝은 사용자와 정하거나 CLOP과 같은 약 3,000만 스텝으로 합니다.
   - eval_interval은 크게 잡습니다. 평가 1회가 2 에피소드 × 최대 20k스텝이기 때문입니다.
   - PPO 스모크 출력 `runs/dadnme/smoke_ppo_20261101`은 삭제해도 됩니다.
6. **보고와 영상**:
   - 체크포인트, 처치 수, 클리어율, 클리어 시간을 보고합니다.
   - 영상은 Ruffle 원본으로 녹화합니다. 정책 에피소드의 `maskLog`를 `ruffle` variant 하네스로 재생하고, 녹화 방식은 `tools/benchmark/record_clop_ruffle.py`를 따릅니다(메모리 `clop-recording-method`). 소리는 원본 SWF 사운드로 재구성하고, 재구성이라는 사실을 사용자에게 알립니다.

## 7. 함정 (이미 겪은 것)

- SWF6은 식별자의 대소문자를 구분하지 않습니다. 예를 들어 `f_SpawnSunchips`는 `f_SpawnSunChips`와 같은 함수입니다.
- Ruffle 쪽 특성:
  - `Key.isDown`과 Math 메서드는 READ_ONLY입니다.
  - 무비클립 값은 경로 기반 참조(ClipRef)이며, 캐시는 약한 참조입니다.
  - 액션 큐는 우선순위 3단계입니다.
  - 새 클립은 실행 목록의 맨 앞에 붙습니다.
  - goto 되감기 시 배치 명령을 병합합니다. 병합된 명령에는 기본 행렬, 색 변환, ratio가 적용됩니다.
  - 제거가 지연될 때 깊이 맵의 키를 다시 매기지 않습니다.
- Ruffle web은 SWF를 스트리밍으로 로딩합니다. 그래서 하네스는 `_framesloaded >= 6`이 된 뒤에 레벨로 들어갑니다.
- Python `write_text`로 trace를 저장할 때는 `newline='\n'`을 지정해야 합니다. C++ 출력은 `_setmode(_O_BINARY)`로 씁니다. 그렇지 않으면 CRLF 때문에 diff가 실패합니다.
- g++가 `as`를 찾으려면 w64devkit bin이 PATH에 있어야 합니다.
- 생성된 이름 식별자 규칙: `[`는 `_5b_`로 바뀝니다(예: `N__5b_type_20_Object_5d_`).
