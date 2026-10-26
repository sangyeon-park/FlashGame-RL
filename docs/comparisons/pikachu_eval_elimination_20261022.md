# 평가에서 클리어한 DuckLL 난이도를 학습에서 영구 제외

2026-10-22 사용자 요청에 따른 설정/구현. 구현검증후별도시작요청에따라20:25새학습을시작했다.
완료된seed5 실험과동결소스·체크포인트는 수정하거나재개하지 않았다.

## 규칙

- 새모드: `duckll_sampling="eval_elimination"`.
- 처음에는기존처럼13개DuckLL설정을환경생성시균등추출해환경별로고정한다.
- 주기적평가에서해당설정을 **왼쪽선공/오른쪽선공모두승리**하면클리어한다.
  현재eval_episodes=2이므로설정당2경기전승이다.
  하나라도패배·시간초과이거나평가기록이불완전하면제외하지않는다.
  eval_episodes를20으로정하면양선공10경기씩총20경기전승이기준이된다.
- 해당난이도는이후의추출대상에서영구제외한다. 나중에평가에서져도재추가하지않는다.
- 평가가끝난순간진행중인학습랠리를인위적으로끊지는않는다.
  제외된설정이배정된환경만다음자연스러운랠리종료/리셋때
  남은난이도중하나를균등추출해다시고정배정한다.
  클리어되지않은설정의환경은그대로유지한다.
- 따라서제외는즉시샘플링풀에반영되지만기존랠리에서는최대해당랠리가끝날때까지
  클리어상대와진행할수있다. 진행중전이를버리거나가짜terminal을만들지않는다.
- 평가는제외난이도를포함한13종전체를계속검사한다.
- L번호의순서를강제하지않고실제클리어한설정만뺀다. 예를들어L7을먼저이기면
  L7이먼저제외될수있다. L8과L8+serve도서로별개다.
- 13종을전부클리어하면새상대를추출하지않고정상조기종료한다.
  최종체크포인트저장과best/final확장평가는기존파이프라인에서계속수행한다.

## 적용 범위와 기존 설정

이모드는동일한고정코트에서DuckLL학습/평가를수행하는1랠리학습에적용한다.
현재새설정은오른쪽코트,128환경×32프레임(batch4096), 미니배치128×32,
epochs2, lr.0001, gamma.99, lambda.95, 비종료우리코트-.01을유지한다.
매학습랠리공x랜덤시작규칙도유지한다.
중간평가는763rollout(3,125,248전이)마다13종×2경기다.
기존fixed_env_uniform/uniform/기존curriculum모드는변경하지않았다.

재사용환경설정파일:
`configs/games/pikachu_volleyball_right_eval_elimination_env.json`.
다음실험준비진입점:
`python -m experiments.pikachu.eval_elimination_128x32`.
이는seed6모델·환경을검사하고동결실행자료만만드는준비단계이며학습실행은별도다.
명목30m예산중완전한rollout기준29,999,104전이 또는전체클리어시종료한다.

## 기록

- `status.json`/체크포인트 `environment_training.evaluation_elimination`:
  active_profiles, cleared_profiles, 남은난이도별다음추출확률,
  pending_reassignment_count, all_cleared, 제외시점history.
- `sampling_history.jsonl`: 평가마다새로제외한난이도·전체제외목록·남은목록·전이수.
- TensorBoard: `curriculum/active_profiles`, `curriculum/cleared_profiles`.
- 전체클리어시 `stop_reason="all_duckll_profiles_cleared"`.

평가결과는상대선택을명시적으로조절한다. 평가궤적을PPO학습버퍼에넣지는않는다.
완료된기존실험결과를읽어서초기제외목록으로사용하지않는다.
체크포인트에는제외상태를기록하지만기존Pikachu재개불가정책을바꾸지는않았다.
제외가영구적이므로이미이긴난이도에대한망각방지rehearsal은없다.

## 검증

새기능테스트6개통과(5.399초):

- 양선공전승, 불완전평가/timeout제외금지, 학습랠리승수만으로제외하지않음.
- 중간평가시물리상태/랠리보존, 자연리셋시클리어된환경만재배정.
- 영구제외와남은풀의추출확률, all-cleared빈풀처리, 기존fixed모드보존.
- 실제PPO루프에서평가callback반영·로그·체크포인트저장.
- 모든난이도클리어후추가rollout없이정상종료및final저장.

기능테스트의평가결과는의도적으로mock해전이/종료경로를검증했다.
학습환경/물리/PPO업데이트/체크포인트는실제로실행했다.
이는새모드의실제대규모학습성공을주장하는결과가아니다.
피카츄전체회귀48개통과(21.803초).
공통학습기확장/환경생명주기/체크포인트/DuckLL회귀22개도통과(48.773초),
총70개테스트통과. 공유코드검증로그는
`measurements/pikachu_eval_elimination_shared_tests_20261022.log`.
로그: `measurements/pikachu_eval_elimination_tests_20261022.log`,
`measurements/pikachu_eval_elimination_regression_20261022.log`.

## 새 학습 시작 확인

사용자 추가요청으로2026-10-22 20:25:44+09:00새seed6학습을시작했다.
그룹: `measurements/pikachu_ppo_right_duckll_courtpenalty01_128x32_eval_elimination_20261022_202451`.
출력: `runs/pikachu-volleyball/ppo_right_duckll_courtpenalty01_128x32_eval_elimination30m_fixedenv_randomx_seed6_20261022_202451`.
실제128×32/512폭모델의4,096전이·64optimizer steps사전검증통과후폐기했다.
20:26:04기준본학습24,576전이,13개난이도모두활성·제외목록은비어있다.
본학습reward frame counter도24,576이며우리코트13,740프레임에-137.40비용이적용됐다.
직전seed5와비교한실행config차이는seed6과eval_elimination sampling모드뿐이다.
757개동결소스해시와pinned Node해시,준비/사전검증/본학습초기모델해시를확인했다.
초기모델해시: `bcadbe2187582c8a7c0e9f9fb0c9d2e0b2b8567b2052eb8d074e5eb4ce059a7f`.
그룹 `startup_check.json`에실행동일성검증결과저장. 아직성능평가전이다.
