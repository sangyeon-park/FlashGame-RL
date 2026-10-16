"""Read-only interim comparison at the last common evaluation step."""
from pathlib import Path
import json
import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[2]
RUNS={'PPO + LN':'ppo_run_h512_lr1e4_gamma099_layernorm_seed1','PPO':'ppo_after_pqn_20261014_run_seed1','PQN':'pqn_20261013_234724_368130'}
COLORS={'PPO + LN':'#16a34a','PPO':'#ea580c','PQN':'#2563eb'}
current=json.loads((ROOT/'runs/qwop'/RUNS['PPO + LN']/'status.json').read_text(encoding='utf8'))
cutoff=current['latest_eval']['global_step']
phase = 'final' if current['state'] == 'completed' else 'interim'
OUT=ROOT/'runs/qwop/comparisons'/f'ppo_layernorm_{phase}_{cutoff}'
OUT.mkdir(parents=True,exist_ok=True)
data={};summary={'cutoff':cutoff,'current_status':current,'runs':{}}
for label,name in RUNS.items():
 root=ROOT/'runs/qwop'/name
 a=EventAccumulator(str(root/'tensorboard'),size_guidance={'scalars':0});a.Reload()
 data[label]={tag:[dict(step=e.step,value=e.value) for e in a.Scalars(tag) if e.step<=cutoff] for tag in a.Tags()['scalars']}
 d=data[label];ev=d['eval/clear_rate'];times=d.get('eval/finish_time_seconds',[])
 config=json.loads((root/'config.json').read_text(encoding='utf8'))['config']
 x={'config':config,'evaluations':len(ev),'successful_evaluations':sum(e['value']==1 for e in ev),'first_clean':next((e['step'] for e in ev if e['value']==1),None),'fastest':min(times,key=lambda e:e['value']) if times else None,'last':{tag:points[-1] for tag,points in d.items() if points},'windows':[]}
 for lo,hi in [(0,5e6),(5e6,10e6),(10e6,15e6),(15e6,20e6),(20e6,cutoff)]:
  win=[e for e in ev if lo<e['step']<=hi];ts=[e['value'] for e in times if lo<e['step']<=hi]
  x['windows'].append(dict(lo=lo,hi=hi,successes=sum(e['value']==1 for e in win),evaluations=len(win),median_finish=float(np.median(ts)) if ts else None))
 x['recent_medians']={tag:float(np.median([e['value'] for e in points if cutoff-5_000_000<e['step']<=cutoff])) for tag,points in d.items() if any(cutoff-5_000_000<e['step']<=cutoff for e in points)}
 summary['runs'][label]=x
(OUT/'scalars.json').write_text(json.dumps(data),encoding='utf8')
(OUT/'summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding='utf8')
plt.rcParams.update({'font.family':'Malgun Gothic','axes.unicode_minus':False,'axes.grid':True,'grid.alpha':.2,'font.size':10})
fig,axes=plt.subplots(3,2,figsize=(14,12),constrained_layout=True)
fig.suptitle(f"PPO LayerNorm {'최종' if phase == 'final' else '중간'} 비교 — 동일한 {cutoff/1e6:.2f}M step까지",fontsize=17)
for ax,tag,title,smooth in zip(axes.flat,['eval/finish_time_seconds','train/recent_clear_rate','plasticity/dormant_neuron_ratio','plasticity/effective_rank','train/policy_entropy','train/approx_kl'],['정상 착지 완주 시간 (실패 평가는 제외)','학습 최근 50 episode 완주 비율','최근 관측 256개에서 dormant 비율','특이값 합 99%를 설명하는 rank','PPO 정책 엔트로피','PPO approximate KL'],[1,50,1,1,50,50]):
 for label in RUNS:
  rows=data[label].get(tag,[])
  if not rows:continue
  x=np.array([e['step']/1e6 for e in rows]);y=np.array([e['value'] for e in rows])
  if tag=='eval/finish_time_seconds':ax.scatter(x,y,color=COLORS[label],s=22,label=label)
  else:
   if smooth>1:
    ax.plot(x,y,color=COLORS[label],alpha=.1,lw=.6);y=np.convolve(y,np.ones(smooth)/smooth,'valid');x=x[smooth-1:]
   ax.plot(x,y,color=COLORS[label],label=label,lw=1.6)
 ax.set_title(title);ax.set_xlabel('학습 step (백만)');ax.set_xlim(0,cutoff/1e6);ax.legend()
fig.savefig(OUT/'comparison.png',dpi=150);fig.savefig(OUT/'comparison.svg');plt.close(fig)
for label,x in summary['runs'].items():
 print(label,json.dumps({k:x[k] for k in ['evaluations','successful_evaluations','first_clean','fastest','windows']}))
 print('last',json.dumps({k:v for k,v in x['last'].items() if k in ['plasticity/dormant_neuron_ratio','plasticity/effective_rank','plasticity/average_unit_sign_entropy','eval/distance_m','eval/ep_return','eval/mean_step_reward','train/recent_clear_rate']}))
 print('median',json.dumps({k:v for k,v in x['recent_medians'].items() if k in ['train/policy_entropy','train/approx_kl','train/clip_fraction','train/explained_variance','train/value_loss']}))
print(OUT)
