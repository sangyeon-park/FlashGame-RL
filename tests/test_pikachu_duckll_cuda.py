"""Pinned DuckLL parity, reset distributions, stage routing and actual CUDA PPO."""
import contextlib
from dataclasses import replace
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

import numpy as np
import torch

from configs.schema import PPOConfig
from envs.pikachu_volleyball.config import PikachuConfig
from envs.pikachu_volleyball.duckll_cuda import CudaMasteryDuckLLBatch
from games.pikachu_volleyball.duckll_cuda_simulator import DuckLLCudaSimulator
from tests.test_pikachu_mastery import evaluation,settings

ROOT=Path(__file__).resolve().parents[1]
COLS=list(range(81))+[86,87]+list(range(89,96))


def envconfig(**kw):
    return PikachuConfig(backend='cuda',opponent='duckll13',learner_side='right',eval_learner_side='right',
        eval_episodes=20,eval_batch_profiles=True,duckll_sampling='cuda_mastery',**kw)


@unittest.skipUnless(torch.cuda.is_available(),'CUDA required')
class DuckLLCudaTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)

    def test_pinned_js_transitions_raw_observations_and_hidden_ai_rng(self):
        node=os.environ.get('FLASHGAME_NODE') or shutil.which('node')
        if not node:self.skipTest('Pinned Node required')
        fixture=json.loads(subprocess.run([node,str(ROOT/'tests/reference/pikachu_duckll_cuda_transitions.mjs')],
            capture_output=True,text=True,check=True,timeout=90).stdout)
        rows=fixture['rows'];self.assertGreater(len(rows),12000)
        sim=DuckLLCudaSimulator(len(rows),'cuda',autoreset=False,jitter=False)
        sim.state.copy_(torch.tensor([r['before'] for r in rows],device='cuda'))
        actions=[[r['action'],-1] if r['before'][92]==0 else [-1,r['action']] for r in rows]
        out=sim.step(actions,[int(r['before'][93]) for r in rows],physical=True)
        np.testing.assert_array_equal(sim.state.cpu().numpy()[:,COLS],np.array([r['after'] for r in rows])[:,COLS])
        np.testing.assert_array_equal(sim.raw.cpu().numpy(),np.array([r['raw'] for r in rows]))
        np.testing.assert_array_equal(out[-1].cpu().numpy(),np.array([r['event'] for r in rows]))
        from envs.pikachu_volleyball.state import observations,MIRROR_ACTIONS
        canonical=DuckLLCudaSimulator(len(rows),'cuda',autoreset=False,jitter=False)
        canonical.state.copy_(torch.tensor([r['before'] for r in rows],device='cuda'))
        actions=[r['action'] if r['before'][92]==0 else int(MIRROR_ACTIONS[r['action']]) for r in rows]
        normal=canonical.step(actions,[int(r['before'][93]) for r in rows])
        np.testing.assert_array_equal(canonical.state.cpu().numpy()[:,COLS],sim.state.cpu().numpy()[:,COLS])
        expected=observations(np.array([r['raw'] for r in rows]),np.array([int(r['before'][92]) for r in rows]))
        np.testing.assert_allclose(normal[1].cpu().numpy(),expected,rtol=1e-6,atol=3e-7)
        for side in (0,1):
            starts=[r for r in fixture['starts'] if r['side']==side]
            reset=DuckLLCudaSimulator(len(starts),'cuda',side=side,autoreset=False,jitter=False)
            reset.reset([r['seed'] for r in starts],[r['level'] for r in starts],[r['serve'] for r in starts])
            np.testing.assert_array_equal(reset.state.cpu().numpy()[:,COLS],np.array([r['state'] for r in starts])[:,COLS])
        print('DuckLL CUDA/JS exact transitions:',len(rows),flush=True)

    def test_jitter_timeout_autoreset_reproducibility_and_local_rng(self):
        env=CudaMasteryDuckLLBatch(envconfig(max_rally_frames=2),128,'cuda',seed=19,settings=settings())
        try:
            rng=torch.cuda.get_rng_state().clone();obs=env.reset(seed=19);raw=env.raw_observations
            self.assertTrue(((raw[:,0]>=392)&(raw[:,0]<=400)).all())
            self.assertTrue(((raw[:,13]>=32)&(raw[:,13]<=40)).all())
            self.assertTrue(((abs(raw[:,26]-56)<=12)|(abs(raw[:,26]-376)<=12)).all())
            torch.testing.assert_close(raw[:,26],raw[:,28]);torch.testing.assert_close(raw[:,26],raw[:,30])
            actions=torch.zeros(128,dtype=torch.long,device='cuda')
            self.assertTrue((env.step(actions).rewards==0).all());end=env.step(actions)
            self.assertTrue(end.terminated.all());self.assertTrue(end.task_timeouts.all());self.assertTrue((end.rewards==-1).all())
            saved=end.final_obs.clone();env.step(actions);torch.testing.assert_close(saved,end.final_obs)
            torch.testing.assert_close(env.reset(seed=19),obs);torch.testing.assert_close(rng,torch.cuda.get_rng_state())
        finally:env.close()

    def test_stage_gate_weights_and_no_mid_rally_reassignment(self):
        env=CudaMasteryDuckLLBatch(envconfig(),512,'cuda',seed=20,settings=settings())
        try:
            env.reset(seed=20);state=env.physics.state.clone()
            env.on_evaluation(evaluation({'L0':13}),global_step=1)
            env.on_evaluation(evaluation({'L0':13}),global_step=2)
            self.assertEqual(env.passed,['L0']);self.assertEqual(env.stage_index,1)
            torch.testing.assert_close(env.physics.state,state)
            weights=env.weights.cpu().numpy();self.assertAlmostEqual(weights[0],.25);self.assertAlmostEqual(weights[3],.75)
            draws=env._choose().cpu().tolist();self.assertEqual(set(draws),{0,3})
            env.on_evaluation(evaluation(0),global_step=3);self.assertEqual(env.stage_streak,0)
        finally:env.close()

    def test_cuda_rollout_gae_and_actual_ppo_weight_update(self):
        from algorithms.ppo import PPOAgent
        cfg=PPOConfig(model='pikachu_right_court',observation_dim=36,action_dim=18,num_envs=8,num_steps=8,
            hidden_size=32,num_minibatches=2,update_epochs=2,target_kl=.01,max_grad_norm=1.)
        env=CudaMasteryDuckLLBatch(envconfig(max_rally_frames=4),8,'cuda',seed=21,settings=settings())
        try:
            agent=PPOAgent(cfg,'cuda');obs=env.reset(seed=21);before=[p.clone() for p in agent.model.parameters()]
            for t in range(8):
                r=env.step(agent.act(t,obs));agent.record_outcomes(t,r.rewards,r.terminated,r.truncated,r.final_obs);obs=r.obs
            target=agent.compute_returns(obs);self.assertTrue(all(x.is_cuda for x in target));agent.learn(target)
            self.assertTrue(any(not torch.equal(a,b) for a,b in zip(before,agent.model.parameters())))
            self.assertTrue(all(t.is_cuda for k,t in vars(agent).items() if k.endswith('_buf') and isinstance(t,torch.Tensor)))
        finally:env.close()

    def test_cuda_runner_certification_and_frozen_audits_with_mock_evaluator(self):
        from experiments.pikachu.mastery import run_training
        from models.registry import build_model
        from runtime.model_hash import model_hash
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);group=root/'group';group.mkdir()
            cfg=PPOConfig(model='pikachu_right_court',observation_dim=36,action_dim=18,num_envs=4,num_steps=4,
                hidden_size=16,num_minibatches=2,update_epochs=1,eval_interval=1,seed=22)
            torch.manual_seed(22);initial=model_hash(build_model(cfg.to_dict()))
            manifest=dict(device='cuda',group=str(group),initial_model_sha256=initial,mastery_settings=settings(),
                goal=dict(required_win_rate=1.,step_budget=None),jobs=[dict(output=str(root/'output'),config=cfg.to_dict(),env_config=envconfig().to_dict())])
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(run_training(manifest,evaluator=lambda *a,**k:evaluation(),max_updates_for_test=1),0)
            self.assertTrue((root/'output/goal_certificate.json').exists())
            self.assertTrue((root/'output/best_duckll260.json').exists())
            self.assertTrue((root/'output/final_duckll260.json').exists())

    def test_sweep_cannot_skip_unfinished_stage_gates(self):
        from experiments.pikachu.mastery import run_training
        from models.registry import build_model
        from runtime.model_hash import model_hash
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);group=root/'group';group.mkdir()
            cfg=PPOConfig(model='pikachu_right_court',observation_dim=36,action_dim=18,num_envs=4,num_steps=4,
                hidden_size=16,num_minibatches=2,update_epochs=1,eval_interval=1,seed=23)
            torch.manual_seed(23);initial=model_hash(build_model(cfg.to_dict()))
            manifest=dict(device='cuda',require_all_stage_gates=True,group=str(group),initial_model_sha256=initial,
                mastery_settings=settings(),goal=dict(required_win_rate=1.,step_budget=None),
                jobs=[dict(output=str(root/'output'),config=cfg.to_dict(),env_config=envconfig().to_dict())])
            with contextlib.redirect_stdout(io.StringIO()),self.assertRaisesRegex(RuntimeError,'Test-only'):
                run_training(manifest,evaluator=lambda *a,**k:evaluation(),max_updates_for_test=1)
            self.assertFalse((root/'output/final.pt').exists())
            self.assertFalse((root/'output/goal_certificate.json').exists())


if __name__=='__main__':unittest.main()
