"""Read-only best/final Flash policy comparison on a native best-policy trajectory."""

from runtime.paths import PROJECT_ROOT, resource_path
import argparse
import hashlib
from pathlib import Path
from statistics import mean, median
import torch
from configs.schema import EnvConfig
from algorithms.off_policy import FastConfig, build_fast_actor
from training.evaluators.qwop import evaluate_qwop
from runtime.memory import MemoryGate, read, write


def diagnose(path):
    manifest=read(path);group=Path(manifest['group']);out=Path(manifest['jobs'][0]['output'])
    result=read(out/'results.json');launch=read(group/'launch_status.json')
    if result['state']!='completed' or launch.get('exit_code')!=0:
        raise ValueError('Only a normally completed run can be diagnosed')
    config=FastConfig(**manifest['fast_offpolicy_config'])
    if config.algorithm!='flashsac_discrete' or result.get('best_eval') is None:
        raise ValueError('Requires completed FlashSAC with an eligible best checkpoint')
    if manifest['jobs'][0]['env_config']['eval_episodes']!=1:
        raise ValueError('This frame-level diagnostic requires a single native evaluation world')
    torch.set_num_threads(1)
    MemoryGate(group/'policy_divergence_memory_gate.json').wait()
    models=[];hashes={}
    for name in ['best','final']:
        checkpoint=out/(name+'.pt');model=build_fast_actor(config)
        model.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=False)['model_state_dict'])
        model.eval();models.append(model);hashes[name]=hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    best,final=models;rows=[]
    def capture(module,inputs,output):
        with torch.no_grad():
            other=final(inputs[0]);best_top=output.topk(2,dim=1);final_top=other.topk(2,dim=1)
            rows.append(dict(frame=len(rows)+1,best_mask=int(best_top.indices[0,0]),final_mask=int(final_top.indices[0,0]),
                best_logit_margin=float(best_top.values[0,0]-best_top.values[0,1]),
                final_logit_margin=float(final_top.values[0,0]-final_top.values[0,1]),
                logit_difference_rms=float((output-other).square().mean().sqrt())))
    handle=best.register_forward_hook(capture)
    try:
        evaluated=evaluate_qwop(best,EnvConfig(**manifest['jobs'][0]['env_config']))
    finally:handle.remove()
    recheck=read(group/'best_recheck.json')
    for key in ['frames','clear_rate','terminated','truncated','action_counts']:
        if evaluated[key]!=recheck[key]:raise RuntimeError(f'Native best replay changed: {key}')
    differing=[x for x in rows if x['best_mask']!=x['final_mask']]
    report=dict(state='completed',checkpoint_sha256=hashes,best_native_replay=evaluated,
        first_divergence=differing[0] if differing else None,
        action_disagreement_fraction_on_best_trajectory=len(differing)/len(rows),
        best_logit_margin_mean=mean(x['best_logit_margin'] for x in rows),
        best_logit_margin_median=median(x['best_logit_margin'] for x in rows),
        best_fraction_logit_margin_under_point01=mean(x['best_logit_margin']<.01 for x in rows),
        final_logit_margin_mean_on_best_trajectory=mean(x['final_logit_margin'] for x in rows),
        logit_difference_rms_mean=mean(x['logit_difference_rms'] for x in rows),
        qualification='Final actions are counterfactual choices on actual best-policy observations; after the first differing action they are not the actual final-policy trajectory. No state injection or learning. This does not identify a unique cause or establish perturbation robustness.')
    write(group/'policy_divergence.json',report)
    write(group/'policy_divergence_trace.json',rows)
    print({k:report[k] for k in ['first_divergence','action_disagreement_fraction_on_best_trajectory','best_logit_margin_mean','logit_difference_rms_mean']})
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--manifest',type=Path,required=True)
    diagnose(parser.parse_args().manifest)
