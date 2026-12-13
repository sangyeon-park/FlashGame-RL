"""Real CUDA vs independent pinned JS fixtures, boundaries and PPO residency."""
from runtime.paths import node_executable
from dataclasses import replace
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

import numpy as np
import torch

from configs.schema import PPOConfig
from envs.pikachu_volleyball.config import PikachuConfig
from envs.pikachu_volleyball.state import MIRROR_ACTIONS, observations
from envs.registry import make_tensor_env
from games.pikachu_volleyball.cuda_simulator import CudaSimulator

ROOT=Path(__file__).resolve().parents[1]


class ConfigurationTests(unittest.TestCase):
    def test_default_and_old_checkpoint_configuration(self):
        self.assertEqual(PikachuConfig().backend,'node')
        old=PikachuConfig().to_dict();old.pop('backend')
        self.assertEqual(PikachuConfig(**old).backend,'node')
        with self.assertRaisesRegex(ValueError,'same fixed'):
            PikachuConfig(backend='cuda',opponent='duckll13').validate()
        with self.assertRaisesRegex(ValueError,'node or cuda'):
            PikachuConfig(backend='other').validate()


@unittest.skipUnless(torch.cuda.is_available(),'CUDA required')
class CudaTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_original_js_transitions_and_all_future_relevant_hidden_state(self):
        if not node_executable(): self.skipTest('Node reference required')
        result=subprocess.run([node_executable() or 'node',str(ROOT/'tests/reference/pikachu_cuda_transitions.mjs')],
                              capture_output=True,text=True,timeout=60,check=True)
        fixture=json.loads(result.stdout)
        rows=fixture['transitions'];n=len(rows)
        self.assertGreater(n,5000)
        sim=CudaSimulator(n,'cuda',streams=2,limit=300,autoreset=False)
        before=torch.tensor([r['before']+[0]*48 for r in rows],dtype=torch.int32,device='cuda')
        sim.state.copy_(before)
        out=sim.step(torch.tensor([r['actions'] for r in rows],device='cuda'),physical=True)
        expected=np.array([r['after'] for r in rows],dtype=np.int32)
        np.testing.assert_array_equal(sim.state[:,:48].cpu().numpy(),expected)
        np.testing.assert_array_equal(sim.raw.cpu().numpy(),np.array([r['raw'] for r in rows]))
        np.testing.assert_array_equal(out[-1].cpu().numpy(),np.array([r['event'] for r in rows]))
        sides=np.tile([0,1],n)
        reference=observations(np.array([r['raw'] for r in rows]).reshape(-1,35),sides)
        np.testing.assert_allclose(out[1].cpu().numpy(),reference,atol=2e-7,rtol=1e-6)
        # Independent reset checks include original RNG draws, jitter and random ball history.
        for jitter in (False,True):
            for random_ball in (False,True):
                starts=[r for r in fixture['starts'] if r['jitter']==jitter and r['randomBall']==random_ball]
                reset=CudaSimulator(len(starts),'cuda',streams=2,jitter=jitter,random_ball_x=random_ball)
                reset.reset([r['seed'] for r in starts],[r['serve'] for r in starts])
                np.testing.assert_array_equal(reset.raw.cpu().numpy(),np.array([r['raw'] for r in starts]))
                actual=reset.state[:,:48].cpu().numpy()
                # resetRng and assigned court differ; physical state/RNG/previous keys must match.
                cols=list(range(40))+[41,42,43,44]
                np.testing.assert_array_equal(actual[:,cols],np.array([r['state'] for r in starts])[:,cols])
        self.transitions_checked=n
        print(f'CUDA/JS exact internal-state transition matches: {n}',flush=True)

    def test_timeout_autoreset_snapshots_reproducibility_and_local_rng(self):
        cfg=PikachuConfig(backend='cuda',opponent='current_selfplay',max_rally_frames=1,random_ball_x=True)
        env=make_tensor_env('pikachu-volleyball',8,'cuda',config=cfg)
        try:
            cpu_rng=torch.get_rng_state().clone();gpu_rng=torch.cuda.get_rng_state().clone()
            first=env.reset(seed=17)
            result=env.step(torch.zeros(8,dtype=torch.long,device='cuda'))
            self.assertTrue(result.terminated.all());self.assertFalse(result.truncated.any())
            self.assertTrue(result.task_timeouts.all());self.assertTrue((result.rewards==-1).all())
            self.assertEqual(result.episode_frames.tolist(),[1]*8)
            torch.testing.assert_close(result.final_obs[:,35],first[:,35])
            saved=result.final_obs.clone()
            env.step(torch.ones(8,dtype=torch.long,device='cuda'))
            torch.testing.assert_close(result.final_obs,saved)
            torch.testing.assert_close(env.reset(seed=17),first)
            torch.testing.assert_close(torch.get_rng_state(),cpu_rng)
            torch.testing.assert_close(torch.cuda.get_rng_state(),gpu_rng)
            self.assertTrue((first[::2,35]==-1).all());self.assertTrue((first[1::2,35]==1).all())
            self.assertTrue((env.raw_observations[:,0,26]>=20).all())
            self.assertTrue((env.raw_observations[:,0,26]<=432).all())
        finally: env.close();env.close()
        with self.assertRaisesRegex(RuntimeError,'closed'):env.step(torch.zeros(8,device='cuda'))

    def test_single_stream_side_alternation_and_no_autoreset(self):
        cfg=PikachuConfig(backend='cuda',opponent='builtin',max_rally_frames=1)
        env=make_tensor_env('pikachu-volleyball',4,'cuda',config=cfg)
        try:
            before=env.reset(seed=42)
            result=env.step(torch.zeros(4,dtype=torch.long,device='cuda'))
            torch.testing.assert_close(result.final_obs[:,-1],before[:,-1])
            torch.testing.assert_close(result.obs[:,-1],-before[:,-1])
        finally:env.close()
        env=make_tensor_env('pikachu-volleyball',2,'cuda',config=cfg,autoreset=False)
        try:
            env.reset(seed=1);out=env.step(torch.zeros(2,dtype=torch.long,device='cuda'))
            torch.testing.assert_close(out.obs,out.final_obs)
            with self.assertRaisesRegex(RuntimeError,'Reset'):env.step(torch.zeros(2,dtype=torch.long,device='cuda'))
        finally:env.close()

    def test_pool_frozen_policy_routing_and_snapshot_lifetime(self):
        class TowardNet(torch.nn.Module):
            def __init__(self):super().__init__();self.bias=torch.nn.Parameter(torch.tensor(0.))
            def forward(self,x):
                logits=torch.full((len(x),18),-1000.,device=x.device)+self.bias
                logits[:,3]=1000.+self.bias
                return logits
        cfg=PikachuConfig(backend='cuda',builtin_probability=0,latest_probability=1,
                          pool_size=1,snapshot_interval=1)
        env=make_tensor_env('pikachu-volleyball',4,'cuda',config=cfg)
        try:
            model=TowardNet().cuda();env.update_training_policy(model,0)
            env.reset(seed=1);old=env.pool.models[0]
            env.update_training_policy(model,1)
            self.assertIn(0,env.pool.models)
            self.assertIs(env.pool.models[0],old)
            self.assertTrue((env.pool.assignments==0).all())
            env.step(torch.full((4,),3,dtype=torch.long,device='cuda'))
            torch.testing.assert_close(env.raw_observations[:,0,0],torch.full((4,),42.,device='cuda'))
            torch.testing.assert_close(env.raw_observations[:,0,13],torch.full((4,),390.,device='cuda'))
            self.assertFalse(any(p.requires_grad for p in old.parameters()))
        finally:env.close()

    def test_actual_ppo_rollout_buffers_and_update_on_cuda(self):
        from algorithms.ppo import PPOAgent
        cfg=PikachuConfig(backend='cuda',opponent='current_selfplay',max_rally_frames=20)
        env=make_tensor_env('pikachu-volleyball',8,'cuda',config=cfg)
        try:
            config=replace(PPOConfig(),num_envs=8,num_steps=8,num_minibatches=2,
                           update_epochs=1,hidden_size=32,observation_dim=36,action_dim=18)
            agent=PPOAgent(config,'cuda');obs=env.reset(seed=4)
            initial=[p.detach().clone() for p in agent.model.parameters()]
            for t in range(8):
                result=env.step(agent.act(t,obs))
                agent.record_outcomes(t,result.rewards,result.terminated,result.truncated,result.final_obs)
                obs=result.obs
            targets=agent.compute_returns(obs)
            self.assertTrue(all(x.device.type=='cuda' for x in targets))
            loss,_=agent.learn(targets)
            self.assertTrue(np.isfinite(loss))
            self.assertTrue(any(not torch.equal(a,b) for a,b in zip(initial,agent.model.parameters())))
            self.assertTrue(all(v.device.type=='cuda' for k,v in vars(agent).items()
                                if k.endswith('_buf') and isinstance(v,torch.Tensor)))
        finally:env.close()

    def test_generic_trainer_saves_and_evaluates_cuda_checkpoint_on_original_js(self):
        from training.extensions import train
        from training.checkpoints import checkpoint_env_config
        config=replace(PPOConfig(),num_envs=4,num_steps=4,num_minibatches=2,
                       update_epochs=1,hidden_size=16,eval_interval=1,seed=9)
        env=PikachuConfig(backend='cuda',opponent='current_selfplay',max_rally_frames=4,
                          eval_opponent='builtin',eval_episodes=1,eval_max_steps=5)
        with tempfile.TemporaryDirectory() as directory:
            output=Path(directory)/'run'
            result=train(config,env,16,output,'cuda')
            checkpoint=torch.load(output/'final.pt',map_location='cpu',weights_only=False)
            self.assertEqual(result['global_step'],16)
            self.assertEqual(checkpoint_env_config(checkpoint).backend,'cuda')
            self.assertEqual(checkpoint['environment_training']['backend'],'cuda')
            self.assertEqual(len(checkpoint['eval']['episodes']),4)
            self.assertTrue((output/'best.pt').exists())

    def test_nondefault_stream_launches_follow_pytorch_stream_order(self):
        stream=torch.cuda.Stream()
        config=PikachuConfig(backend='cuda',opponent='current_selfplay')
        with torch.cuda.stream(stream):
            env=make_tensor_env('pikachu-volleyball',4,'cuda',config=config)
            try:
                env.reset(seed=8)
                result=env.step(torch.full((4,),3,dtype=torch.long,device='cuda'))
                raw=env.raw_observations.clone()
            finally:env.close()
        stream.synchronize()
        torch.testing.assert_close(raw[:,0,0].cpu(),torch.full((2,),42.))
        torch.testing.assert_close(raw[:,0,13].cpu(),torch.full((2,),390.))
        self.assertEqual(result.obs.device.type,'cuda')


if __name__=='__main__':unittest.main()
