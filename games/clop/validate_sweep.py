"""Golden SWF observations/stats plus an independently recorded learned policy."""
import json
from pathlib import Path
import numpy as np
from .direct_runtime import DirectRunner

def validate(output):
 out=Path(output);out.mkdir(parents=True,exist_ok=True);report={}
 p=np.load('measurements/clop_validation_20261029/original_update_parity.npz');r=DirectRunner(20,limit=97,autoreset=False);rng=np.random.default_rng(123)
 try:
  for i in range(96):
   _,f,_=r.step(np.r_[np.arange(16),rng.integers(0,16,4)]);np.testing.assert_array_equal(f,p['observations'][i])
  report['swf_observations']=1920
 finally:r.close()
 p=np.load('measurements/clop_direct_long_20261030/parity.npz');r=DirectRunner(4,limit=512,autoreset=False);rng=np.random.default_rng(77)
 try:
  for i in range(512):
   _,f,s=r.step(np.array([3 if i//8%2 else 12,15,rng.integers(16),0]));np.testing.assert_array_equal(f,p['observations'][i]);np.testing.assert_array_equal(s,p['stats'][i])
  report['swf_observations_and_stats']=2048
 finally:r.close()
 folder=Path('measurements/clop_ppo_pqn_20261030_015107/result_analysis');evals=json.loads((folder/'independent_evaluation.json').read_text())
 for name in ['best','latest']:
  tape=np.load(folder/(name+'_trajectory.npz'))['trajectory'];r=DirectRunner(1,autoreset=False);total=0.
  try:
   for row in tape:
    _,f,s=r.step(np.array([int(row[1])],dtype=np.int64));total+=float(s[0,0])
    assert total==row[2];assert float(f[0,342])*8000==row[3];assert float(f[0,10])*480==row[4]
   assert s[0,1]==1 and s[0,7]==0;assert float(s[0,6])==evals[name]['reproduced']['game_score']
   report[name+'_learned_frames']=len(tape)
  finally:r.close()
 report['passed']=True;(out/'parity.json').write_text(json.dumps(report,indent=2));print(report,flush=True)

if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser();p.add_argument('--output',required=True);a=p.parse_args();validate(a.output)
