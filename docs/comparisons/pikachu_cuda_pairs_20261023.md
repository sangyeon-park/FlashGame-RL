# GPU 평가·10iteration주기·양선공2경기승급 — 2026-10-23

사용자 요청으로 정기 평가를 GPU로 옮기고 평가 주기를10iteration으로 바꿨다.
승급은현재난이도에서왼쪽선공한경기와오른쪽선공한경기를모두이기는조건이다.
각경기는기존과같은15점경기다. 13/20승과두번연속통과조건은제거했다.
사용자는진행중학습을버려도된다고명시했으므로seed9를이어받지않고새seed10으로시작한다.
기존seed9는50,331,648전이/25iteration에서요청한중단파일을확인해checkpoint를저장하고종료했다.
이전source/모델/평가기록은보존하지만새학습에가중치·optimizer·RNG를이전하지않는다.

## 유지한 PPO와 학습 환경

오른쪽전용35입력→256ReLU→256ReLU→정책18/가치1,79,891파라미터.
num_envs16384,num_steps128,batch2,097,152,minibatch32,768,64minibatches,epochs2.
AdamWlr.00025,eps1e-8,weight_decay0,gamma.99,lambda.95,clip.2,
entropy.01,valuecoef.5,max_grad_norm1,target_kl.01,LayerNormoff,LRannealingoff.
순수승패/timeout보상과원래서브주변ballx±12/playerx±4 jitter를유지한다.

## 한 사이클

1. GPU에서16384×128전이를수집하고GAE/PPO업데이트를수행한다.
2. iteration10,20,30,...에서만현재난이도2경기를greedy평가한다.
3. 정책추론·물리·DuckLLAI·점수·랠리초기화는모두CUDA다. 완료여부scalar만32프레임마다확인한다.
4. 왼쪽/오른쪽선공각1경기모두15점승리,loss0/timeout0이면다음난이도로즉시이동한다.
5. 다음랠리부터75%현재상대·25%이전상대복습을적용한다. 진행중랠리를강제로초기화하지않는다.

순서:L0→L3→L1→L7→L6→L2→L5→L4→L10→L9→L8→L10+serve→L8+serve.
정기평가때다른12난이도의260경기를같이실행하지않는다.
13단계통과뒤에는10iteration마다전체260경기를GPU평가한다.
최종종료는기존처럼동일가중치가seed10001의260경기와새확인seed의260경기에서
모두전승한뒤best/final재로딩GPU260경기감사도통과하는것이다. 이후self-play로넘어가지않는다.

## 결과 파일의 의미

`stage_evaluations.jsonl`과`latest_stage_eval`:현재난이도2경기결과.
`best_stage.pt`:단계진행/해당단계결과기준체크포인트이며전체13종best가아니다.
`stage_Lx_passed.pt`:해당단계2/2승급가중치.
`latest.pt`:가장최근평가가중치.
`evaluations.jsonl`,`best_eval`,`best.pt`:전단계통과후의전체260경기평가/선택결과.
260경기평가전에는전체최고승률을표시하지않는다.

## 검증 범위

새full-match커널은단일랠리학습커널과분리돼있다.
득점후원본의player/ball initializeForNewRound를따라AI기억·serve상태·물리/AI RNG·ballhistory를보존한다.
종료한경기는추가step호출에도변하지않고timeout에서가짜득점/승리를만들지않는다.
원본Node와13종×양선공26개15점경기를동일행동으로실행해매프레임raw/정규화관측,
점수·전체프레임·랠리수·승자·timeout을대조한다. 이전12,143개단일전이대조도유지한다.
이는유한검증이며모든상태동치증명은아니다. GPU/CPU신경망의부동소수점차이와
새seed의학습경험차이까지동일하다고주장하지않는다.

새스케줄수명주기테스트는작은실제CUDA PPO로21iteration을돌리고,
가짜평가기호출이iteration10/20에서만발생하며L0→L3→L1로움직이는지검사한다.
가짜평가기테스트는실제학습승급증거가아니다.

중단된seed9모델을검증용으로만평가한L3두경기CUDA실측은약2.63초였다.
이는이전CPU260경기와평가량도다르므로GPU단독가속비로해석하지않는다.
실제새seed10평가속도와승급은새실험의로그로구분한다.

## 실행 기록

2026-10-23 16:06:32 KST hidden WMI로새supervisor를시작했다.
group:`measurements/pikachu_cuda_duckll_pairs_seed10_20261023_160346`.
output:`runs/pikachu-volleyball/ppo_cuda_right_duckll_pairs_16384x128_seed10_20261023_160346`.
새초기모델hash:`01a32939ebc89299a783a76806c2d190e65ec9dc2cfa718801cd706eeb86a299`.
이전seed9초기/학습가중치를이어받지않았다. 실제크기사전PPO업데이트2,097,152전이/128steps,
5.75초를검증후폐기하고동일seed10초기가중치로본학습을초기화했다.
원본대조26개15점목표경기에서14,464전이를대조했고회귀87개와추가스케줄통합테스트1개가통과했다.

첫실제GPU평가는iteration10/global_step20,971,520에서정확히2경기만실행됐다.
L0결과0승2패/timeout0,0.559초.승급없이L0학습을계속함을확인했다.
실제config/초기hash/source전체hash/PID신원검증통과,stderr0.
