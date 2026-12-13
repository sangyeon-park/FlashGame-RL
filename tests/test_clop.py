"""CLOP registration/ABI and training contracts without a desktop dependency."""
from runtime.paths import node_executable
from dataclasses import replace
import os
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import torch

from envs.clop.config import ClopConfig
from envs.clop.state import FEATURES


class FakeRunner:
    instances = []

    def __init__(self, count, *, limit, autoreset):
        self.count, self.limit, self.autoreset = count, limit, autoreset
        self.initial = np.zeros((count, 358), dtype=np.float32)
        self.frame = np.zeros(count, dtype=int)
        self.closed = False
        self.instances.append(self)

    def reset(self):
        self.frame[:] = 0
        return self.initial.copy()

    def step(self, actions, active):
        active = np.asarray(active, dtype=bool)
        self.frame += active
        stats = np.zeros((self.count, 9), dtype=np.float32)
        stats[:, 0] = active
        stats[:, 2] = (self.frame >= self.limit) & active
        stats[:, 3] = self.frame
        stats[:, 4] = self.frame
        final = np.repeat(self.frame[:, None], 358, axis=1).astype(np.float32)
        obs = final.copy()
        if self.autoreset:
            done = stats[:, 2] != 0
            self.frame[done] = 0
            obs[done] = 0
        return obs, final, stats

    def close(self):
        self.closed = True


class ClopTests(unittest.TestCase):
    def test_registration_and_learner_capabilities(self):
        from envs.registry import game_spec, resolve_config
        from algorithms.registry import algorithm_definition
        spec = game_spec('clop')
        self.assertEqual((spec.observation_dim, spec.action_dim, spec.render_fps), (358, 16, 60))
        self.assertEqual(len(FEATURES), len(set(FEATURES)))
        self.assertEqual(len(FEATURES), spec.observation_dim)
        self.assertEqual(resolve_config(spec.gym_id).to_dict(), ClopConfig().to_dict())
        for name in ('ppo', 'pqn'):
            self.assertTrue(algorithm_definition(name).supports('clop'))
        self.assertFalse(algorithm_definition('sac').supports('clop'))

    def test_configuration_rejects_silent_mechanics_changes(self):
        for changes in ({'action_repeat': 2}, {'workers': True}, {'workers': 0},
                        {'max_episode_steps': 1.5}, {'reward_mode': 'unknown'},
                        {'reward_mode': 'speed_squared'}, {'reward_mode': 'speed_squared', 'target_speed': 0.},
                        {'target_speed': .1}, {'reward_mode': 'speed_squared', 'target_speed': .1, 'backend': 'cuda-nape'}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                replace(ClopConfig(), **changes).validate()

    def test_native_default_preserves_old_checkpoint_backend(self):
        from envs.registry import resolve_config
        self.assertEqual(resolve_config('clop').backend,'native')
        self.assertEqual(resolve_config('clop','configs/games/clop_env.json').backend,'native')
        self.assertEqual(resolve_config('clop','configs/games/clop_direct_env.json').backend,'direct')
        self.assertEqual(resolve_config('clop',{'game':'clop'}).backend,'ruffle')
        self.assertEqual(resolve_config('clop',{'game':'clop','backend':'direct-cuda-controls'}).backend,'direct-cuda-controls')
        self.assertEqual(resolve_config('clop',backend='cuda-nape').backend,'cuda-nape')
        self.assertEqual(resolve_config('clop',backend='native').backend,'native')
        with self.assertRaises(ValueError):resolve_config('clop',backend='cuda')

    def test_sharding_preserves_terminal_snapshots_inactive_rows_and_cleanup(self):
        from envs.registry import make_tensor_env
        FakeRunner.instances.clear()
        with patch('envs.clop.env.ClopRunner', FakeRunner):
            env = make_tensor_env('clop', 3, workers=2, max_episode_steps=2,backend='ruffle')
            try:
                env.reset()
                first = env.step(torch.tensor([0, 1, 2]), active_mask=[True, False, True])
                last = env.step(torch.tensor([0, 1, 2]), active_mask=[True, False, True])
                self.assertEqual(last.episode_frames.tolist(), [2, 0, 2])
                self.assertEqual(last.transition_frames.tolist(), [1, 0, 1])
                self.assertEqual(last.truncated.tolist(), [True, False, True])
                self.assertEqual(last.terminated.tolist(), [False, False, False])
                self.assertEqual(last.episode_returns.tolist(), [2, 0, 2])
                torch.testing.assert_close(last.obs, torch.zeros_like(last.obs))
                self.assertEqual(last.final_obs[:, 0].tolist(), [2, 0, 2])
                self.assertEqual(first.final_obs[:, 0].tolist(), [1, 0, 1])
                self.assertFalse(env.bootstrap_termination(last).any())
            finally:
                env.close()
                env.close()
        self.assertEqual(sorted(r.count for r in FakeRunner.instances), [1, 2])
        self.assertTrue(all(r.closed for r in FakeRunner.instances))

    def test_speed_squared_reward_and_episode_returns(self):
        from envs.registry import make_tensor_env
        FakeRunner.instances.clear()
        # FakeRunner reports one progress unit per active update.
        with patch('envs.clop.env.ClopRunner', FakeRunner):
            env = make_tensor_env('clop', 2, workers=1, max_episode_steps=2, backend='ruffle',
                                  reward_mode='speed_squared', target_speed=2.)
            try:
                env.reset()
                first = env.step(torch.tensor([0, 1]), active_mask=[True, False])
                last = env.step(torch.tensor([0, 1]), active_mask=[True, False])
                after = env.step(torch.tensor([0, 1]), active_mask=[True, True])
                self.assertEqual(first.rewards.tolist(), [.25, 0.])
                self.assertEqual(last.episode_returns.tolist(), [.5, 0.])
                self.assertEqual(last.truncated.tolist(), [True, False])
                self.assertEqual(after.episode_returns.tolist(), [.25, .25])
            finally:
                env.close()

    def test_runtime_rejects_invalid_masks_before_transport(self):
        from games.clop.runtime import ClopRunner
        runner = ClopRunner.__new__(ClopRunner)
        runner.num_envs = 2
        for actions, active in (([16, 0], None), ([.5, 0], None), ([0], None), ([0, 1], [1, 2])):
            with self.subTest(actions=actions, active=active), self.assertRaises(ValueError):
                runner.step(actions, active)


@unittest.skipUnless((Path(__file__).resolve().parents[1]/'games/clop/assets/direct_provenance.json').exists(),
    'Local pinned CLOP direct assets are required')
class ClopDirectTests(unittest.TestCase):
    def test_sweep_preserves_original_ordered_collision_candidates(self):
        import subprocess,shutil
        subprocess.run([node_executable(),str(Path(__file__).parent/'reference/clop_sweep.cjs')],
                       check=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=90)

    def test_disposal_releases_global_nape_registrations_and_heap(self):
        import subprocess,tempfile,json,shutil
        script=Path(__file__).parent/'reference/clop_lifetime.cjs'
        with tempfile.TemporaryDirectory() as temporary:
            report=Path(temporary)/'lifetime.json'
            subprocess.run([node_executable(),'--expose-gc','--max-old-space-size=256',str(script),'600','2',str(report)],
                           check=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=120)
            result=json.loads(report.read_text())
            self.assertTrue(result['passed'])
            self.assertEqual(result['initial'],result['final'])

    def test_actual_direct_freeze_final_snapshot_and_reset(self):
        from envs.registry import make_tensor_env
        env=make_tensor_env('clop',3,backend='direct',workers=2,max_episode_steps=3)
        try:
            initial=env.reset()
            with self.assertRaises(ValueError):env.step(torch.tensor([0,16,1]))
            first=env.step(torch.tensor([1,2,4]),active_mask=[True,False,True])
            second=env.step(torch.tensor([1,2,4]),active_mask=[True,False,True])
            saved=second.final_obs.clone()
            last=env.step(torch.tensor([1,2,4]),active_mask=[True,False,True])
            self.assertEqual(first.episode_frames.tolist(),[1,0,1])
            self.assertEqual(last.truncated.tolist(),[True,False,True])
            self.assertEqual(last.terminated.tolist(),[False]*3)
            torch.testing.assert_close(last.obs,initial,rtol=0,atol=0)
            torch.testing.assert_close(second.final_obs,saved,rtol=0,atol=0)
            self.assertFalse(torch.equal(last.obs[0],last.final_obs[0]))
            torch.testing.assert_close(env.reset(),initial,rtol=0,atol=0)
        finally:env.close();env.close()

    @unittest.skipUnless(os.environ.get('CLOP_TEST_CUDA')=='1' and torch.cuda.is_available(),
        'Set CLOP_TEST_CUDA=1 to validate the experimental CUDA controller')
    def test_actual_aggregated_cuda_controller_matches_cpu(self):
        from envs.registry import make_tensor_env
        cpu=make_tensor_env('clop',4,backend='direct',workers=2,max_episode_steps=4)
        gpu=make_tensor_env('clop',4,backend='direct-cuda-controls',workers=2,max_episode_steps=4)
        try:
            torch.testing.assert_close(cpu.reset(),gpu.reset(),rtol=0,atol=0)
            for frame in range(8):
                actions=torch.tensor([(frame+i)%16 for i in range(4)])
                x=cpu.step(actions,active_mask=[True,False,True,True])
                y=gpu.step(actions,active_mask=[True,False,True,True])
                for key in ('obs','rewards','terminated','truncated','final_obs','episode_frames','episode_returns'):
                    torch.testing.assert_close(getattr(x,key),getattr(y,key),rtol=0,atol=0)
        finally:cpu.close();gpu.close()


@unittest.skipUnless(os.environ.get('CLOP_TEST_FULL_CUDA')=='1' and torch.cuda.is_available(),
    'Set CLOP_TEST_FULL_CUDA=1 for the slow complete Nape CUDA validation')
class ClopFullCudaTests(unittest.TestCase):
    def test_full_physics_freeze_time_limit_final_snapshot_and_repeated_reset(self):
        from envs.registry import make_tensor_env
        cpu=make_tensor_env('clop',3,backend='direct',workers=1,max_episode_steps=2)
        gpu=make_tensor_env('clop',3,backend='cuda-nape',device='cuda',max_episode_steps=2)
        try:
            torch.testing.assert_close(cpu.reset().cpu(),gpu.reset().cpu(),rtol=0,atol=0)
            self.assertEqual(gpu.training_metadata()['worker_pids'],[])
            first=None
            for frame in range(4):
                actions=torch.tensor([3,15,12]);active=[True,False,True]
                x=cpu.step(actions,active_mask=active)
                with patch('games.clop.direct_runtime.DirectRunner.step',side_effect=AssertionError('CPU physics fallback')):
                    y=gpu.step(actions,active_mask=active)
                for key in ('obs','rewards','terminated','truncated','final_obs','episode_frames','episode_returns','episode_distance','episode_score'):
                    torch.testing.assert_close(getattr(x,key).cpu(),getattr(y,key).cpu(),rtol=0,atol=0)
                if frame==0:first=y.final_obs.clone()
                if frame==1:
                    self.assertEqual(y.truncated.cpu().tolist(),[True,False,True])
                    self.assertFalse(torch.equal(y.obs[0],y.final_obs[0]))
                if frame==2:torch.testing.assert_close(first,y.final_obs,rtol=0,atol=0)
            # Reactivate the frozen world after other worlds have repeatedly
            # collected temporary objects and reset their own GPU heaps.
            for actions in (torch.tensor([3,15,12]),torch.tensor([0,0,0])):
                x=cpu.step(actions)
                y=gpu.step(actions)
                for key in ('obs','rewards','terminated','truncated','final_obs','episode_frames','episode_returns'):
                    torch.testing.assert_close(getattr(x,key).cpu(),getattr(y,key).cpu(),rtol=0,atol=0)
            torch.testing.assert_close(cpu.reset().cpu(),gpu.reset().cpu(),rtol=0,atol=0)
        finally:cpu.close();gpu.close();gpu.close()


@unittest.skipUnless((Path(__file__).resolve().parents[1]/'games/clop/assets/native/build_provenance.json').exists(),
    'Local native CLOP build is required')
class ClopNativeTests(unittest.TestCase):
    def test_native_worker_matches_direct_bitwise(self):
        from games.clop.validate_native import compare
        # Short limits force truncation resets; inactive rows must stay frozen in both engines.
        report=compare(4,240,90,seed=11,inactive=.1)
        self.assertTrue(report['passed'],report.get('first_mismatch'))
        self.assertGreater(report['completed_episodes'],0)

    def test_native_batch_registers_backend_and_closes(self):
        from envs.registry import make_tensor_env
        env=make_tensor_env('clop',3,backend='native',workers=2,max_episode_steps=2)
        try:
            env.reset()
            pids=env.training_metadata()['worker_pids']
            self.assertEqual(len(pids),2)
            env.step(torch.tensor([3,15,12]),active_mask=[True,False,True])
            last=env.step(torch.tensor([3,15,12]),active_mask=[True,False,True])
            self.assertEqual(last.truncated.tolist(),[True,False,True])
            self.assertIn('native C++',env.training_metadata()['physics'])
        finally:env.close();env.close()


if __name__ == '__main__':
    unittest.main()
