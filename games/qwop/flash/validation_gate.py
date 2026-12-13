"""Require completed parity/regression evidence before a backend migration."""
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np
from runtime.paths import PROJECT_ROOT


def build(output):
    base=PROJECT_ROOT/'measurements'
    locations=dict(long=base/'qwop_flash_long_exact_20261020',mechanics=base/'qwop_flash_mechanics_native_math_20261020',
        short=base/'qwop_flash_short_native_math_20261020',policy=base/'qwop_flash_policy_native_math_20261020',math=base/'qwop_flash_math_20261020')
    reports={key:json.loads((p/('parity.json' if key=='short' else 'report.json')).read_text(encoding='utf-8')) for key,p in locations.items()}
    long={k:v for k,v in reports['long'].items() if k.startswith('original_start_')}
    assert len(long)==6
    assert sum(r['frames'] for r in long.values())==40131
    for r in long.values():assert r['max_abs']==0 and r['reward_max_abs']==0 and r['states_exact'] and r['end_frames_exact']
    bit_mismatches=0
    for p in locations['long'].glob('original*.npz'):
        z=np.load(p)
        for left,right in [('native','direct'),('native_stats','direct_stats')]:bit_mismatches+=int(np.count_nonzero(z[left].view('u4')!=z[right].view('u4')))
    assert bit_mismatches==0
    assert reports['mechanics']['terrain']['passed'] and len(reports['mechanics']['terrain']['checks'])==36
    for name,r in reports['mechanics'].items():
        if name!='terrain':assert r['max_abs']==0 and r['reward_max_abs']==0 and r['states_exact'] and r['end_frames_exact']
    assert reports['mechanics']['hurdle_impact']['hurdle_contact']
    assert reports['mechanics']['landing_100m']['native_final'][6]==1
    assert reports['mechanics']['fallen_after_jump']['forced_head_contact_after_jump']
    assert reports['mechanics']['fallen_after_jump']['native_final'][1]==0
    assert len(reports['short'])==35 and all(r['exact'] and r['reward_max_abs']==0 for r in reports['short'].values())
    assert reports['policy']['same_actions'] and reports['policy']['max_abs']==0 and reports['policy']['end_frames_exact']
    assert all(n==0 for n in reports['math']['native'].values())
    tests=base/'qwop_flash_direct_final_regression_20261020.log';text=tests.read_text(encoding='utf-8')
    assert 'Ran 19 tests' in text and text.rstrip().endswith('OK')
    root=PROJECT_ROOT/'games/qwop/flash'
    files=[p for p in root.glob('*.py')]+[p for p in root.glob('*.cjs')]+[root/'bridge.as']
    files += [root/'assets'/name for name in ['plain_physics.cjs','plain_physics_manifest.json','flash_geometry.json','flash_generated_geometry.json','athletics.swf']]
    files += [p for p in (root/'assets/koffi').rglob('*') if p.is_file()]
    files += [PROJECT_ROOT/p for p in ['envs/qwop/flash/config.py','envs/qwop/flash/env.py','envs/qwop/flash/evaluate.py',
        'training/extensions.py','training/checkpoints.py','algorithms/ppo.py','training/optimizers.py','models/heads.py',
        'configs/schema.py','experiments/qwop/flash/transfer.py','runtime/study.py']]
    hashes={p.relative_to(PROJECT_ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    result=dict(passed=True,original_start_long_frames=40131,original_start_long_bit_mismatches=bit_mismatches,
        short_cases=35,short_frames=4488,terrain_recycles=36,mechanic_fixtures='explicit state injection, not policy clears',
        tests=19,reports={k:str(p) for k,p in locations.items()},test_log=str(tests),source_hashes=hashes,
        scope='Finite exact float32 observation/statistics parity against Ruffle on this Windows runtime; not a proof for all possible trajectories or Adobe Player')
    output=Path(output);output.parent.mkdir(parents=True,exist_ok=True);output.write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k!='source_hashes'},indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);build(p.parse_args().output)
