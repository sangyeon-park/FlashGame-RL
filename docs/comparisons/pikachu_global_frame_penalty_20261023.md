# 공통 비종료 프레임 -0.01, 난이도 평가 제외 PPO

2026-10-23 사용자 요청: 공 위치와 관계없는프레임당-.01보상으로학습,
30분마다진행보고. 이전seed6동결실험은수정/재개하지않고새seed7로시작한다.

## 보상과 유지 설정

- 모든비종료물리프레임: **-.01**, 공의코트위치와무관.
- 종료프레임: 승리+1, 패배/시간초과-1만적용; 추가시간비용없음.
- own_court_penalty=0, frame_penalty=.01. 두비용동시활성화는설정검증에서거부.
- 학습관측/물리/랜덤공x시작/원래선수위치/1,800프레임랠리제한유지.
- 오른쪽단일학습자, 왼쪽DuckLL13. 환경별고정배정후평가클리어시영구제외.
- 설정당15점경기양선공2전2승시제외; 진행중랠리가끝나면남은풀에서재배정.
- 128환경×32프레임=batch4096, minibatch128×32, epochs2.
- AdamW lr.0001고정, eps1e-8, wd0, gamma.99, GAE lambda.95,
  clip.2, clip_vloss/norm_adv유지, entropy.01, vf.5, gradclip10.
- CPU1thread, noLayerNorm/SIGReg. 새seed7, 체크포인트/optimizer이어받기없음.
- 모델35→512ReLU→512ReLU→policy18/value1,290,835파라미터.
- 중간평가763rollout=3,125,248전이, 진단76rollout=311,296전이.
- 7,324rollout=29,999,104전이또는전난이도클리어시종료.
- 전체13종평가유지, best/final각260경기확장평가. 기존26선택경기와seed중복유지.

비용이모든비종료프레임에붙고gamma.99일때, T프레임패배/timeout의
G0=-1, 승리는G0=-1+2*.99^(T-1)이다. 늦은승리신호는여전히작다.
이관계가실제학습성공을보장하지않는다.

## 기록과실행

비용성분은 `reward_statistics.frame_penalty_sum`에별도로기록하고,
기존court_penalty_sum은0이어야한다. 누적nonterminal_frames에-.01을곱한값이
frame_penalty_sum과일치해야한다. episode_return은전체무할인누적값이다.
진행률/최근및best승패·timeout/남은및제외난이도를30분마다이채팅에보고한다.
최종평가·정상종료코드까지확인한뒤완료보고하고정기보고를중지한다.
오류시임의재시작·추가학습없이보고한다.

준비진입점: `python -m experiments.pikachu.frame_penalty_elimination_128x32`.
준비포인터: `measurements/pikachu_prepared_right_duckll_framepenalty01_128x32_eval_elimination.json`.
기존hidden WMI supervisor/12GiB bounded job, 소스동결/Node고정/폐기되는사전검증을유지한다.

새보상테스트4개통과(12.940초): 코트/중앙무관-.01, win/loss/timeout±1유지,
물리동일성, autoreset누적리턴, 실제PPO업데이트/체크포인트/무shaping경기평가.
로그: `measurements/pikachu_frame_penalty_tests_20261023.log`.

## 실제 시작/예약 보고 확인

피카츄전체회귀52개통과(25.579초).
2026-10-23 01:08:18+09:00새seed7학습시작.
그룹: `measurements/pikachu_ppo_right_duckll_framepenalty01_128x32_eval_elimination_20261023_010724`.
출력: `runs/pikachu-volleyball/ppo_right_duckll_framepenalty01_128x32_eval_elimination30m_fixedenv_randomx_seed7_20261023_010724`.
실제4,096전이·64optimizer steps사전검증통과후폐기하고fresh초기화해본학습시작.
01:08:58기준65,536전이,비종료64,245프레임,공통시간비용-642.45,
코트비용0.0.13개난이도모두활성. 실행설정차이는seed와시간비용종류뿐이다.
758개동결소스·고정Node해시·준비/사전검증/본학습초기모델해시모두검증했다.
초기모델: `de41534916e3061795d4e29c11bab101e6ddd735c6cdb3d1492378b500547ccd`.
현재채팅의30분heartbeat자동보고id30을ACTIVE로생성하고실제파일에서
interval30분과대상thread `01a15e51-0707-7071-a75f-49ccb0493e77`을확인했다.
다른채팅의기존ppo-10은PAUSED상태로유지했다. 그룹 `monitor.json`에예약id저장.
