"""Exercise public CLI training/save/evaluation for every supported pairing."""
import json
from pathlib import Path
import subprocess
import sys
from runtime.paths import PROJECT_ROOT


def main():
    base=PROJECT_ROOT/'docs/migration/validation/smoke';base.mkdir(parents=True,exist_ok=True)
    report=[]
    for game,algorithm in [(g,a) for g in ('walk-the-stork','struggling','qwop') for a in ('pqn','ppo')]+[('qwop',a) for a in ('sac','flashsac_discrete','fasttd3_keys')]:
        name=game+'_'+algorithm;output=base/name
        command=[sys.executable,'-m','flashgame_rl','train','--game',game,'--algorithm',algorithm,
                 '--total-timesteps','16','--num-envs','2','--seed','7','--device','cpu','--output',str(output)]
        if algorithm in ('pqn','ppo'):
            command+=['--num-steps','4','--num-minibatches','2','--update-epochs','1','--hidden-size','16','--baseline-episodes','1']
        else:
            command+=['--buffer-size','64','--batch-size','4','--learning-starts','4','--eval-interval-frames','1000']
            if algorithm=='sac':command+=['--hidden-size','16','--target-network-frequency','8']
            else:command+=['--actor-hidden','16','--critic-hidden','16','--num-blocks','1','--num-atoms','11','--collect-frames','2']
        if game=='qwop':command+=['--qwop-workers','1','--qwop-worker-mode','thread']
        done=output/'results.json'
        if not done.exists():
            with (base/(name+'.train.log')).open('w',encoding='utf8') as log:
                result=subprocess.run(command,cwd=PROJECT_ROOT,stdout=log,stderr=log,timeout=180)
            if result.returncode:raise RuntimeError(f'{name} training failed; see {name}.train.log')
        state=json.loads(done.read_text(encoding='utf8'))
        if state['state']!='completed' or state['global_step']!=16 or not (output/'final.pt').is_file():
            raise RuntimeError(f'{name} did not produce a completed 16-frame checkpoint')
        evaluate=[sys.executable,'-m','flashgame_rl','evaluate',str(output/'final.pt'),
                  '--output',str(base/(name+'.evaluation.json')),'--eval-episodes','1']
        if game=='qwop':evaluate+=['--qwop-workers','1','--qwop-worker-mode','thread']
        with (base/(name+'.evaluate.log')).open('w',encoding='utf8') as log:
            result=subprocess.run(evaluate,cwd=PROJECT_ROOT,stdout=log,stderr=log,timeout=180)
        if result.returncode:raise RuntimeError(f'{name} evaluation failed; see evaluate.log')
        report.append(dict(game=game,algorithm=algorithm,frames=16,updates=state.get('updates'),
                           training_command=command,evaluation_command=evaluate,state='passed'))
        (base/'report.json').write_text(json.dumps(report,indent=2),encoding='utf8')
        print('Passed',name,flush=True)
    print('All nine supported pairings trained, saved and evaluated',flush=True)


if __name__=='__main__':main()
