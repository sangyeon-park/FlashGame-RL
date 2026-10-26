"""Full-match reset parity and the requested two-serve advancement rule."""
import os
import shutil
import unittest
from dataclasses import replace

import numpy as np
import torch

from envs.pikachu_volleyball.evaluate_cuda import evaluate_cuda,stage_pair_passed
from envs.pikachu_volleyball.duckll_cuda import CudaMasteryDuckLLBatch
from envs.pikachu_volleyball.state import actions_to_world,observations
from games.pikachu_volleyball.duckll_cuda_simulator import DuckLLCudaSimulator
from games.pikachu_volleyball.runtime import NodeSimulator
from tests.test_pikachu_mastery import evaluation,settings
from tests.test_pikachu_duckll_cuda import envconfig


def pair(wins=2):
    value=evaluation();value['episodes']=[dict(r) for r in value['episodes'][:2]]
    for i,r in enumerate(value['episodes']):
        r.update(win=i<wins,loss=i>=wins,points_for=15 if i<wins else 0,points_against=0 if i<wins else 15)
    value.update(matches=2,wins=wins,losses=2-wins,timeouts=0)
    return value


class PairTests(unittest.TestCase):
    def test_exact_pair_and_malformed_matches(self):
        self.assertTrue(stage_pair_passed(pair(),'L0'));self.assertFalse(stage_pair_passed(pair(1),'L0'))
        for kind in ('serve','profile','score','missing'):
            value=pair()
            if kind=='serve':value['episodes'][1]['initial_serve']='left'
            if kind=='profile':value['episodes'][1]['opponent']='L3'
            if kind=='score':value['episodes'][1]['points_for']=1
            if kind=='missing':value['episodes'].pop()
            with self.subTest(kind=kind),self.assertRaises(ValueError):stage_pair_passed(value,'L0')


@unittest.skipUnless(torch.cuda.is_available(),'CUDA required')
class CudaEvaluationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)

    def test_full_match_new_round_memory_and_scores_match_pinned_node(self):
        self._full_match_parity(1)

    def test_left_full_matches_match_pinned_node(self):
        self._full_match_parity(0)

    def _full_match_parity(self,side):
        if not (os.environ.get('FLASHGAME_NODE') or shutil.which('node')):self.skipTest('Node required')
        profiles=[f'L{i}' for i in range(11)]+['L10+serve','L8+serve'];names=[p for p in profiles for _ in range(2)]
        n=len(names);seeds=np.arange(11001,11001+n);serves=np.arange(n)%2;sides=np.full(n,side,dtype=np.int64)
        sim=DuckLLCudaSimulator(n,'cuda',side=side,limit=120,autoreset=False,jitter=False)
        obs=sim.reset_matches(seeds,np.repeat(np.arange(13),2),serves)
        runtime=NodeSimulator(n,120,module='duckll_matches.mjs',options=dict(profiles=names,winning_score=15))
        try:
            result=runtime.call(op='reset',seeds=seeds.tolist(),sides=sides.tolist(),serves=serves.tolist())
            rng=np.random.default_rng(17)
            for frame in range(3481):
                actions=rng.integers(18,size=n)
                obs,stats=sim.step_matches(torch.as_tensor(actions,device='cuda'),winning_score=15)
                result=runtime.call(op='step',actions=actions_to_world(actions,sides).tolist())
                np.testing.assert_array_equal(sim.raw.cpu().numpy(),np.array(result['observations']))
                expected=np.array([[*r['scores'],r['frames'],r['rallies'],r['done'],r['timeout'],r['winner']] for r in result['matches']])
                np.testing.assert_array_equal(stats.cpu().numpy()[:,:7],expected)
                np.testing.assert_allclose(obs.cpu().numpy(),observations(np.array(result['observations']),sides),rtol=1e-6,atol=3e-7)
                if all(r['done'] for r in result['matches']):break
            else:self.fail('Score/timeout bound exceeded')
            self.assertGreater(sum(r['rallies'] for r in result['matches']),26)
            frozen=stats.clone();sim.step_matches(torch.zeros(n,dtype=torch.long,device='cuda'),winning_score=15)
            torch.testing.assert_close(sim.match_stats,frozen)
            print('Full-match CUDA/JS frames:',frame+1,'world transitions:',sum(r['frames'] for r in result['matches']),flush=True)
        finally:runtime.close()

    def test_two_serve_gate_advances_immediately_without_reset_or_repeat(self):
        cfg=settings();cfg.update(pass_wins=2,pass_streak=1)
        env=CudaMasteryDuckLLBatch(envconfig(),4,'cuda',seed=27,settings=cfg)
        try:
            env.reset(seed=27);state=env.physics.state.clone()
            self.assertFalse(env.on_stage_evaluation(pair(1),global_step=1)['passed']);self.assertEqual(env.passed,[])
            self.assertTrue(env.on_stage_evaluation(pair(),global_step=2)['passed']);self.assertEqual(env.passed,['L0'])
            self.assertEqual(env.stage_index,1);torch.testing.assert_close(env.physics.state,state)
        finally:env.close()

    def test_gpu_evaluator_covers_pair_and_full_sweep_without_fabricating_timeout_wins(self):
        from models.pikachu import PikachuRightCourt
        cfg=replace(envconfig(),eval_episodes=2,eval_max_steps=2)
        model=PikachuRightCourt(16).cuda()
        result=evaluate_cuda(model,cfg,profiles=['L3'],seed=29)
        self.assertEqual(result['matches'],2);self.assertEqual(result['timeouts'],2)
        self.assertFalse(stage_pair_passed(result,'L3'));self.assertEqual(result['evaluation_backend'],'cuda')
        full=evaluate_cuda(model,replace(cfg,eval_episodes=20),seed=29)
        self.assertEqual(full['matches'],260);self.assertEqual(full['timeouts'],260);self.assertEqual(full['wins'],0)

    def test_training_evaluates_every_ten_iterations_and_advances_after_one_pair(self):
        import contextlib,io,json,tempfile
        from pathlib import Path
        from configs.schema import PPOConfig
        from experiments.pikachu.mastery import run_training
        from models.registry import build_model
        from runtime.model_hash import model_hash
        cfg=PPOConfig(model='pikachu_right_court',observation_dim=36,action_dim=18,num_envs=4,num_steps=4,
            hidden_size=16,num_minibatches=2,update_epochs=1,eval_interval=10,seed=31)
        gate=settings();gate.update(pass_wins=2,pass_streak=1)
        calls=[]
        def evaluator(model,config,*,seed,profiles):
            calls.append((config.eval_episodes,list(profiles)));value=pair()
            for row in value['episodes']:row['opponent']=profiles[0]
            return value
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);group=root/'group';group.mkdir();torch.manual_seed(31)
            manifest=dict(device='cuda',evaluation_mode='cuda_stage_pairs',require_all_stage_gates=True,group=str(group),
                initial_model_sha256=model_hash(build_model(cfg.to_dict())),mastery_settings=gate,
                goal=dict(required_win_rate=1.,step_budget=None),jobs=[dict(output=str(root/'output'),
                    config=cfg.to_dict(),env_config=envconfig(max_rally_frames=2).to_dict())])
            with contextlib.redirect_stdout(io.StringIO()),self.assertRaisesRegex(RuntimeError,'Test-only'):
                run_training(manifest,evaluator=evaluator,max_updates_for_test=21)
            self.assertEqual(calls,[(2,['L0']),(2,['L3'])])
            records=[json.loads(x) for x in (root/'output/stage_evaluations.jsonl').read_text().splitlines()]
            self.assertEqual([r['evaluation']['global_step'] for r in records],[160,320])
            self.assertEqual(records[-1]['curriculum']['stage'],'L1')
            self.assertFalse((root/'output/final.pt').exists())
            self.assertTrue((root/'output/stage_L0_passed.pt').exists())
            self.assertTrue((root/'output/stage_L3_passed.pt').exists())


if __name__=='__main__':unittest.main()
