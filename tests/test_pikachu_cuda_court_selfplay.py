"""Fresh dual PPO, GPU-only selfplay collection and26->260 stop protocol."""
from dataclasses import replace
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import torch

from configs.schema import PPOConfig
from envs.pikachu_volleyball.config import PikachuConfig
from experiments.pikachu.cuda_court_selfplay import make_agents,SelfplayWorlds,evaluate_pair,all_won,train
from models.registry import build_model
from runtime.model_hash import model_hash


def manifest_for(root):
    configs={};hashes={};evaluations={}
    for side,seed in [('left',11),('right',10)]:
        cfg=PPOConfig(model='pikachu_'+side+'_court',observation_dim=36,action_dim=18,num_envs=4,num_steps=4,
            num_minibatches=2,update_epochs=1,hidden_size=16,eval_interval=10,plasticity_interval=10,seed=seed)
        configs[side]=cfg.to_dict();torch.manual_seed(seed);hashes[side]=model_hash(build_model(cfg.to_dict()))
        evaluations[side]=PikachuConfig(backend='cuda',opponent='duckll13',duckll_sampling='cuda_mastery',
            learner_side=side,eval_learner_side=side,eval_max_steps=0).to_dict()
    return dict(group=str(root/'group'),jobs=[dict(output=str(root/'output'))],configs=configs,
        evaluation_configs=evaluations,initial_model_sha256=hashes,trajectory_seed=11,training_max_rally_frames=2)


def fake_result(config,*,seed,initial_serve=None,lose=False):
    from envs.pikachu_volleyball.mastery import VIDEO_ORDER
    count=config.eval_episodes
    rows=[dict(opponent=p,side=config.learner_side,initial_serve=('left','right')[initial_serve if count==1 else i%2],
        seed=seed+i,win=True,loss=False,timeout=False,completed=True,points_for=15,points_against=0)
        for p in VIDEO_ORDER for i in range(count)]
    if lose:rows[0].update(win=False,loss=True,points_for=0,points_against=15)
    return dict(episodes=rows,matches=len(rows),wins=len(rows)-int(lose),losses=int(lose),timeouts=0)


@unittest.skipUnless(torch.cuda.is_available(),'CUDA required')
class CurrentCourtSelfplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)

    def test_both_initializations_are_fresh_and_update_from_opposite_policy_only(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);m=manifest_for(root);agents=make_agents(m);env=SelfplayWorlds(m)
            try:
                self.assertTrue(all(not a.optimizer.state for a in agents.values()))
                self.assertNotEqual(model_hash(agents['left'].model),model_hash(agents['right'].model))
                obs=env.reset();self.assertTrue((obs[::2,35]==-1).all());self.assertTrue((obs[1::2,35]==1).all())
                raw=env.physics.raw
                self.assertTrue(((raw[:,0,0]>=32)&(raw[:,0,0]<=40)).all())
                self.assertTrue(((raw[:,1,0]>=392)&(raw[:,1,0]<=400)).all())
                self.assertTrue(((abs(raw[:,0,26]-56)<=12)|(abs(raw[:,0,26]-376)<=12)).all())
                with mock.patch('games.pikachu_volleyball.duckll_cuda_simulator.DuckLLCudaSimulator',side_effect=AssertionError('No DuckLL training')):
                    obs,totals=env.collect(agents,obs)
                    for i,(side,a) in enumerate(agents.items()):
                        a.learn(a.compute_returns(obs[i::2]));self.assertNotEqual(model_hash(a.model),m['initial_model_sha256'][side])
                        self.assertTrue(a.obs_buf.is_cuda);self.assertTrue((a.obs_buf[:,:,35]==(-1 if side=='left' else 1)).all())
                self.assertEqual(totals[3].item(),8.)
                torch.testing.assert_close(agents['left'].rewards_buf,agents['right'].rewards_buf)
                self.assertTrue((agents['left'].rewards_buf[1::2]==-1).all())
            finally:env.close()

    def test_single_serve_screening_count_and_balanced_final(self):
        with tempfile.TemporaryDirectory() as folder:
            m=manifest_for(Path(folder));agents=make_agents(m);calls=[]
            def evaluator(model,config,**kwargs):calls.append((config.learner_side,kwargs.get('initial_serve')));return fake_result(config,**kwargs)
            pair=evaluate_pair(agents,m,matches_per_profile=1,seed=1,serve_parity=0,evaluator=evaluator)
            self.assertTrue(all_won(pair,1));self.assertEqual(pair['matches'],26);self.assertEqual(calls,[('left',0),('right',1)])
            calls.clear();evaluate_pair(agents,m,matches_per_profile=1,seed=1,serve_parity=1,evaluator=evaluator)
            self.assertEqual(calls,[('left',1),('right',0)])
            full=evaluate_pair(agents,m,matches_per_profile=10,seed=2,evaluator=evaluator)
            self.assertTrue(all_won(full,10));self.assertEqual(full['matches'],260)
            full['episodes'][0]['side']='right'
            with self.assertRaises(ValueError):all_won(full,10)

    def test_ten_iteration_gate_failed_full_sweep_continues_selfplay_then_stops(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);m=manifest_for(root);(root/'group').mkdir();calls=[];full_round=0
            def evaluator(model,config,*,seed,initial_serve=None):
                nonlocal full_round
                if config.eval_episodes==10 and config.learner_side=='left':full_round+=1
                calls.append((config.eval_episodes,config.learner_side,model_hash(model)))
                return fake_result(config,seed=seed,initial_serve=initial_serve,
                    lose=config.eval_episodes==10 and config.learner_side=='right' and full_round==1)
            with contextlib.redirect_stdout(io.StringIO()),mock.patch(
                    'games.pikachu_volleyball.duckll_cuda_simulator.DuckLLCudaSimulator',side_effect=AssertionError('No training bot')):
                self.assertEqual(train(m,evaluator=evaluator,max_updates_for_test=21),0)
            out=root/'output';s=json.loads((out/'status.json').read_text());self.assertEqual(s['iteration'],20)
            self.assertEqual(s['global_step'],20*4*4*2);self.assertEqual(s['physical_frames'],20*4*4)
            small=[json.loads(x) for x in (out/'evaluations26.jsonl').read_text().splitlines()]
            self.assertEqual([x['iteration'] for x in small],[10,20]);self.assertEqual([x['matches'] for x in small],[26,26])
            full=[json.loads(x) for x in (out/'evaluations260.jsonl').read_text().splitlines()]
            self.assertEqual([x['wins'] for x in full],[259,260])
            for start in (0,4):
                self.assertEqual(calls[start][2],calls[start+2][2]);self.assertEqual(calls[start+1][2],calls[start+3][2])
            init=json.loads((out/'initialization_audit.json').read_text());self.assertTrue(init['from_scratch'])
            self.assertEqual(init['optimizer_state_entries'],dict(left=0,right=0))
            self.assertTrue((out/'goal_certificate.json').exists())
            for side in ('left','right'):
                checkpoint=torch.load(out/('final_'+side+'.pt'),weights_only=False)
                self.assertEqual(checkpoint['config'],m['configs'][side]);self.assertTrue(checkpoint['optimizer_state_dict']['state'])

    def test_actual_gpu_single_match_evaluator_and_preflight_is_discarded(self):
        from envs.pikachu_volleyball.evaluate_cuda import evaluate_cuda
        class Neutral(torch.nn.Module):
            def forward(self,x):return torch.zeros((len(x),18),device=x.device)
        config=PikachuConfig(backend='cuda',opponent='duckll13',duckll_sampling='cuda_mastery',
            learner_side='left',eval_learner_side='left',eval_episodes=1,eval_max_steps=1)
        result=evaluate_cuda(Neutral(),config,profiles=['L0'],initial_serve=1)
        self.assertEqual(result['matches'],1);self.assertEqual(result['episodes'][0]['initial_serve'],'right')
        with self.assertRaises(ValueError):evaluate_cuda(Neutral(),config,profiles=['L0'])
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);m=manifest_for(root);(root/'group').mkdir();r=train(m,preflight=True)
            self.assertTrue(r['passed'] and r['discarded'] and r['buffers_on_cuda']);self.assertFalse((root/'output').exists())
            agents=make_agents(m);self.assertTrue(all(not a.optimizer.state for a in agents.values()))


if __name__=='__main__':unittest.main()
