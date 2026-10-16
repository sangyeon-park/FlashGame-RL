"""Export complete TensorBoard scalars and reproducible comparison figures."""
from pathlib import Path
import csv
import json
import hashlib
import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/"runs/qwop/comparisons/pqn_ppo_20261014"
OUT.mkdir(parents=True,exist_ok=True)
RUNS={"PQN":"pqn_20261013_234724_368130","PPO":"ppo_after_pqn_20261014_run_seed1"}
COLORS={"PQN":"#2563eb","PPO":"#ea580c"}
plt.rcParams.update({"font.family":"Malgun Gothic","axes.unicode_minus":False,"font.size":10,"axes.grid":True,"grid.alpha":.2,"axes.spines.top":False,"axes.spines.right":False})
data={}; summary={}
for label,name in RUNS.items():
    root=ROOT/"runs/qwop"/name
    acc=EventAccumulator(str(root/"tensorboard"),size_guidance={"scalars":0});acc.Reload()
    data[label]={tag:[dict(step=e.step,value=e.value,wall_time=e.wall_time) for e in acc.Scalars(tag)] for tag in acc.Tags()["scalars"]}
    s=json.loads((root/"status.json").read_text(encoding="utf8"))
    evaluations=data[label]["eval/clear_rate"]
    clean=[e for e in evaluations if e["value"]==1]
    fastest=min(data[label]["eval/finish_time_seconds"],key=lambda e:e["value"])
    summary[label]={"run":str(root),"status":s,"config":json.loads((root/"config.json").read_text(encoding="utf8"))["config"],"evaluation_count":len(evaluations),"clean_evaluations":len(clean),"first_clean":clean[0] if clean else None,"fastest_logged":fastest,"best_fast":json.loads((root/"best_fast.json").read_text(encoding="utf8")),"event_hashes":{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (root/"tensorboard").glob("events*")},"late_medians":{tag:float(np.median([e["value"] for e in points if e["step"]>=25_000_000])) for tag,points in data[label].items() if any(e["step"]>=25_000_000 for e in points)}}
    summary[label]["windows"]=[]
    for lo in range(0,30_000_000,5_000_000):
        ev=[e for e in evaluations if lo<e["step"]<=lo+5_000_000]
        times=[e["value"] for e in data[label]["eval/finish_time_seconds"] if lo<e["step"]<=lo+5_000_000]
        summary[label]["windows"].append(dict(start=lo,end=lo+5_000_000,eval_count=len(ev),clean_count=sum(e["value"]==1 for e in ev),median_finish_seconds=float(np.median(times)) if times else None))
(OUT/"scalars.json").write_text(json.dumps(data),encoding="utf8")
(OUT/"summary.json").write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding="utf8")
with (OUT/"scalars.csv").open("w",encoding="utf-8-sig",newline="") as f:
    w=csv.writer(f);w.writerow(["algorithm","tag","step","value","wall_time"])
    for label,tags in data.items():
        for tag,points in tags.items():
            w.writerows((label,tag,e["step"],e["value"],e["wall_time"]) for e in points)

def curve(ax,tag,smooth=1,percent=False,labels=RUNS):
    for label in labels:
        rows=data[label].get(tag,[])
        if not rows:continue
        x=np.array([e["step"]/1e6 for e in rows]);y=np.array([e["value"] for e in rows])*(100 if percent else 1)
        if smooth>1 and len(y)>=smooth:
            ax.plot(x,y,color=COLORS[label],alpha=.1,lw=.6)
            y=np.convolve(y,np.ones(smooth)/smooth,"valid");x=x[smooth-1:]
        ax.plot(x,y,color=COLORS[label],label=label,lw=1.7)
    ax.legend(loc="best");ax.set_xlabel("학습 step (백만)");ax.set_xlim(0,30)

def figure(title):
    fig,axes=plt.subplots(3,2,figsize=(14,12),constrained_layout=True)
    fig.suptitle(title,fontsize=17,fontweight="bold")
    return fig,axes.flatten()

def save(fig,name):
    fig.savefig(OUT/(name+".png"),dpi=160);fig.savefig(OUT/(name+".svg"));plt.close(fig)

fig,a=figure("QWOP: PQN vs PPO — 평가 성능과 학습 진행")
curve(a[0],"eval/ep_return");a[0].set(title="평가 리턴: 큰 값이 빠른 완주를 의미하지 않음",ylabel="에피소드 보상 합")
for label in RUNS:
    rows=data[label]["eval/finish_time_seconds"]
    a[1].scatter([e["step"]/1e6 for e in rows],[e["value"] for e in rows],color=COLORS[label],s=20,label=label)
a[1].set(title="정상 완주 시간: 성공 평가만 표시",ylabel="초 (종료 프레임 / 30)",xlabel="학습 step (백만)",xlim=(0,30));a[1].legend()
curve(a[2],"eval/mean_step_reward");a[2].set(title="평가 프레임당 평균 보상",ylabel="보상 / frame")
curve(a[3],"eval/distance_m");a[3].set(title="평가 종료 시 몸통 거리",ylabel="m");a[3].axhline(100,color="#64748b",ls="--",lw=1)
curve(a[4],"train/recent_clear_rate",smooth=50,percent=True);a[4].set(title="학습 최근 50개 종료 에피소드의 정상 완주 비율",ylabel="% (추가로 50 rollout 이동평균)",ylim=(0,100))
curve(a[5],"train/timesteps_per_second",smooth=50);a[5].set(title="누적 처리 속도: 학습·평가 시간 포함",ylabel="steps / s")
save(fig,"performance")

fig,a=figure("QWOP: PQN vs PPO — 표현과 활성화 진단")
for ax,tag,title,percent in zip(a,["plasticity/dormant_neuron_ratio","plasticity/effective_rank","plasticity/dormant_neuron_ratio_layer_1","plasticity/dormant_neuron_ratio_layer_2","plasticity/average_unit_sign_entropy","plasticity/weight_norm_critic"],["전체 dormant neuron 비율 (표본에서 활성화 0)","특이값 합 99%를 설명하는 rank","첫 번째 hidden layer dormant 비율","두 번째 hidden layer dormant 비율","양수/비양수 활성화 부호 엔트로피","출력 head의 weight norm (역할이 다름)"],[True,False,True,True,False,False]):
    curve(ax,tag,percent=percent);ax.set_title(title)
    ax.set_ylabel("%" if percent else "rank (표본 256개)" if "rank" in tag else "bits" if "entropy" in tag else "L2 norm")
a[5].text(.02,.04,"PQN: Q head / PPO: V head. 절대 크기 우열 비교 불가",transform=a[5].transAxes,fontsize=9)
save(fig,"representation")

fig,a=figure("QWOP — 알고리즘별 최적화 지표 (직접적인 loss 크기 비교는 제외)")
curve(a[0],"train/td_loss",smooth=50,labels=["PQN"]);a[0].set(title="PQN: TD loss",ylabel="loss (50 rollout 이동평균)")
curve(a[1],"train/value_loss",smooth=50,labels=["PPO"]);a[1].set(title="PPO: value loss",ylabel="loss (50 rollout 이동평균)")
curve(a[2],"train/policy_entropy",smooth=50,labels=["PPO"]);a[2].set(title="PPO: 정책 엔트로피",ylabel="nats")
curve(a[3],"train/explained_variance",smooth=50,labels=["PPO"]);a[3].set(title="PPO: value explained variance",ylabel="1에 가까울수록 target 설명력이 높음")
curve(a[4],"train/approx_kl",smooth=50,labels=["PPO"]);a[4].set(title="PPO: approximate KL",ylabel="정책 업데이트 변화량")
curve(a[5],"train/clip_fraction",smooth=50,percent=True,labels=["PPO"]);a[5].set(title="PPO: clip fraction",ylabel="%")
save(fig,"optimization")
for k,s in summary.items():
 print(k,json.dumps({key:s[key] for key in ["evaluation_count","clean_evaluations","first_clean","fastest_logged","windows"]}))
 print("late median",json.dumps({k:v for k,v in s["late_medians"].items() if k in ["plasticity/dormant_neuron_ratio","plasticity/effective_rank","train/policy_entropy","train/approx_kl","train/clip_fraction","train/explained_variance","train/td_loss","train/value_loss"]}))
print(OUT)
