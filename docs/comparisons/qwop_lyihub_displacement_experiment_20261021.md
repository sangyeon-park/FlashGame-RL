# LYiHub 물리 + 위치 차분 속도·수직성 보상 실험

2026-10-21 사용자는 정확한 COM·모터 토크·지면 높이 telemetry가 없는 현재 DLL에서, 속도를 전진 위치 차분으로 계산하고 높이·토크 보상은1로 고정하는 대안을 명시적으로 승인했다. 이번에는 그 단순화 task로 **LYiHub에서만 새 PPO를 처음부터 학습**한다. 이전 native task 실험, HTML5/Flash 실험, checkpoint는 보존했다.

## 실제 실행하는 보상

원본68차원 관측의25번은 `(torso_x-view_target_x)/40`,63번은 `(40000-view_target_x)/40`다.400reference units=1race metre이므로 연속 몸통 위치는

`x_t = 100 + (raw[25]-raw[63])/10` (m)

이다. native의0.1m 반올림 score, 최고 도달 거리, 몸통 원시 velocity, COM velocity는 이 보상에 사용하지 않는다. 실제 한 번의 native step 전후 위치로

`v_t = 30*(x_after-x_before)`

`reward_t = clip((1-sin(torso_angle_after))/1.9,0,1) * clip(v_t/3,0,1)^2`

를 계산한다. 높이항과토크항은각각1이다. 후퇴/정지는속도항0,3m/s 이상이면속도항1이다. 수직성은 기존식 그대로이며 몸통 angle은radian이다. 추가 smoothing, 점수 증가분, native 실패-10, native 착지 bonus, 시간 penalty는 없다. 모든요인은물리step 이후상태를 사용하며, 매step합산 보상이다.

## 물리·종료·관측

- 원본DLL commit `a8b29747c03e297f115975f60b8ba11157a1634f`, SHA256 `7e4efccb76fd157321bb9e41bbf643ad501e37c205aed0198fb60b89159964be` 그대로다. 공개 C++/Python source와배포파일30개hash도 유지됐다.
- 원본 `classic_100m` 물리를 쓰며 원본실패 또는착지flag에서종료한다. 원본120초는공개 task wrapper 제한이므로 이번task에서는무시한다. DLL을수정하지않고 같은핸들을 계속step해 **7500frame=명목250초**에서자체truncated 처리한다.
- 원본wrapper의success는120초이후False가되므로 이번task의성공은native종료이며failed가아니고자체250초제한전인경우로판정한다. episode당한번reset한다.
- 자체timeout의critic미래가치는0이다. `TensorEnv.bootstrap_termination()`가backend경계를전달하도록 명시적으로연결했다. 직접backend검사뿐아니라 실제public tensor wrapper로7500step timeout경계를검증했다. 기존초기수정에서는상속된기본메서드가위임을가려wrapper경계를누락했으며이번통합테스트에서발견해수정했다. 물리보고용terminated/truncated는유지한다.
- `physical_units_v1` 고정68차원정규화를유지한다. 이전실험과같이시간입력은120으로나누며,250초시점약2.083이된다. 이것은클리핑없는고정스케일이므로진행자체를120초에제한하지않는다.
- reset이후첫보상은새episode초기위치에서계산한다. 이전episode끝위치와reset위치를차분해가짜속도를만들지않는다. 비활성행은물리step/보상/속도모두0으로처리한다.

이보상은사용자가승인한 **몸통위치차분 대체 보상**이며, 질량가중COM과실제torque를쓰는기존완전한humanoid+speed와동일하다고주장하지않는다. HTML5/Flash에이번보상을적용해재학습하지는않았다.

## 검증

독립핸들의원본DLL공개 `rg_create/reset/step/read_frame/destroy`를참조로20개행동case **14,572물리frame**을대조했다. 고정16조합,교대,난수,이전정규화ReLU최고정책행동열2195frame,실제7500frame W유지timeout을포함한다. 원본failed/jump_landed/score/sim_time을대조했고 native보상을재사용하지않음을확인했다.

원본공개절대torso좌표와관측에서복원한좌표의최대오차는 **7.3243e-6m**,그차분속도오차최대 **.0004309m/s**,동일식보상차이최대 **.0001248**이었다. float32 상대좌표포장에의한미세오차로서반올림된0.1m score차분과구분한다. 이를0오차라고표현하지않는다. DLL내부를수정하거나역공학하지않았다.

태스크/원래계약/저장·재평가/plasticity/fastest checkpoint **24테스트** 통과.7500step tensor wrapper의zero timeout bootstrap과reset후속도검사도포함한다. 추가기존public extension/lifecycle 회귀 **9테스트** 통과. `measurements/qwop_lyihub_displacement_validation_20261021/validation.json`, `tests.log`, `adapter_regressions.log`에보존했다.

## 학습 설정과 실행

```text
68 normalized observations → Linear512 → ReLU → Linear512 → ReLU
                                           ├─ policy16
                                           └─ value1
```

306,705parameters, LayerNormfalse, 새seed2 모델·optimizer, resume없음이다. 이전완료normalized/ReLU run과 **learner35개필드가모두같다**. AdamW1e-4, gamma.99, GAE lambda.95,128환경×32step,32minibatch×2epoch, clip.2, entropy coefficient.01, max_grad_norm10,29,999,104물리frame이다. 초기tensor SHA256은seed2재생성결과 `e34ef8f54b62b59fcd156e76262a73df506b2036e56fe5794f45a9f5d4a7fb5a`로일치하며이전checkpoint를불러와학습하지않는다.

- 권위manifest: `measurements/qwop_lyihub_displacement_scratch_20261021_004752/manifest.json`
- 출력: `runs/qwop-lyihub/ppo_displacement_v3_seed2_scratch_20261021_004752`
- 본학습시작:2026-10-21 **00:49:02 KST**.
- 초기launcher223732/pipeline223408. WMI숨김launcher가상속도구job밖에있고실제명령행과동결source748개hash를확인했다. PID값은시작당시값이다.
- 초기policyentropy2.770813,최대행동확률7.102%,preflight입력최대절댓값1.71372. preflight4096step update통과후폐기하고seed2로새agent/optimizer를만들었다.
- `startup_audit.json`에서35개learner필드/초기hash/oldcheckpointhash/actualPID/source동결hash를검사했다.100update checkpoint409600step의optimizer누적6400회가맞았고resume0이다. 감사용사본은`startup_checkpoint.pt`다.
- `preflight.json`, `launch_status.json`, `study_status.json`, `status.json`,TensorBoard를보존한다. best는return기준,best_fast는전원성공평가중최단완주시간기준,final은마지막모델이다. 이번run은최상위종료플래그와DLL시간기준metadata수정을포함한다.

30분마다한국어로진행/ETA·최근greedy·best_fast·학습중최대torso거리와native점수·진단·오류를분리해보고하도록기존automation을이manifest로ACTIVE갱신했다. 종료시독립best/best_fast(있을때)/final평가와hash,launcherexit0/studycompleted를확인한다. reward가달라진이전native실험과rawreturn을직접비교하지않고단일seed의평가를일반성공확률로해석하지않는다. 완료후자동추가학습/resume은없다.
