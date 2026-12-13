"""Physics parity, episode boundaries, side conditioning and real PPO plumbing."""
from runtime.paths import node_executable
from dataclasses import replace
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

import gymnasium as gym
from gymnasium.utils.env_checker import check_env
import numpy as np
import torch
import flashgame_rl
from configs.schema import PPOConfig
from envs.pikachu_volleyball.config import PikachuConfig
from envs.pikachu_volleyball.state import LOW,HIGH,observations,actions_to_world
from games.pikachu_volleyball.fetch import verify_assets

ROOT = Path(__file__).resolve().parents[1]


class StateTests(unittest.TestCase):
    def test_fixed_affine_normalization_and_explicit_side_without_clipping(self):
        raw = np.stack([LOW,HIGH,2*HIGH-LOW])
        obs = observations(raw,np.array([0,0,0]))
        np.testing.assert_allclose(obs[:2,:35],np.stack([-np.ones(35),np.ones(35)]))
        np.testing.assert_allclose(obs[2,:35],3.)
        np.testing.assert_array_equal(obs[:,-1],[-1,-1,-1])
        self.assertEqual(obs.dtype,np.float32)

    def test_mirrored_physical_states_share_canonical_features_but_keep_actual_side(self):
        left=np.array([60,200,-3,1,2,3,4,0,0,1,0,0,1,
                       350,180,5,-1,1,2,3,0,1,0,0,0,0,
                       80,90,70,100,60,110,-10,8,1],dtype=np.float32)
        right=left.copy()
        for index in (0,13,26,28,30):right[index]=432-right[index]
        for index in (3,16,32):right[index]=-right[index]
        raw=np.stack([left,right]);before=raw.copy()
        obs=observations(raw,np.array([0,1]))
        np.testing.assert_array_equal(obs[0,:35],obs[1,:35])
        np.testing.assert_array_equal(obs[:,-1],[-1,1])
        np.testing.assert_array_equal(raw,before)
        # Original right-wall x=432 reflects to x=0, outside the reference low.
        raw[1,26]=432
        self.assertLess(observations(raw,[0,1])[1,26],-1.)

    def test_all_directional_actions_reflect_only_horizontal_input(self):
        actions=np.arange(18)
        reflected=actions_to_world(actions,np.ones(18,dtype=np.int64))
        np.testing.assert_array_equal(actions_to_world(actions,np.zeros(18)),actions)
        np.testing.assert_array_equal(actions_to_world(reflected,np.ones(18)),actions)
        # Independent key triples in the documented action order.
        keys=np.array([[0,0,0],[0,0,1],[0,-1,0],[1,0,0],[-1,0,0],[0,1,0],
                       [1,-1,0],[-1,-1,0],[1,1,0],[-1,1,0],[0,-1,1],[1,0,1],
                       [-1,0,1],[0,1,1],[1,-1,1],[-1,-1,1],[1,1,1],[-1,1,1]])
        np.testing.assert_array_equal(keys[reflected],keys*np.array([-1,1,1]))
        np.testing.assert_array_equal(actions_to_world(np.array([-1,-1]),[0,1]),[-1,-1])

    def test_checkpoint_records_policy_frame_and_rejects_legacy_absolute_inputs(self):
        from training.checkpoints import checkpoint_env_config
        config=PikachuConfig()
        self.assertFalse(config.initial_jitter)
        restored=checkpoint_env_config(dict(env_config=config.to_dict()))
        self.assertEqual(restored.policy_frame,'canonical_left_v1')
        legacy=config.to_dict();legacy.pop('policy_frame')
        with self.assertRaisesRegex(ValueError,'legacy absolute-coordinate'):
            checkpoint_env_config(dict(env_config=legacy))


class PikachuTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        if not node_executable(): raise unittest.SkipTest('Node.js not installed')
        try: verify_assets()
        except FileNotFoundError as error: raise unittest.SkipTest(str(error))

    def test_default_reset_preserves_original_positions_in_all_side_serve_cells(self):
        from envs.registry import resolve_config
        configured=resolve_config('pikachu-volleyball',ROOT/'configs/games/pikachu_volleyball_env.json')
        self.assertFalse(configured.initial_jitter)
        env=flashgame_rl.make_tensor_env('pikachu-volleyball',4,config=PikachuConfig(opponent='random'))
        try:
            obs=env.reset(seed=42).numpy()
            raw=env.raw_observations[:,0]
            np.testing.assert_array_equal(raw[:,0],36)
            np.testing.assert_array_equal(raw[:,13],396)
            np.testing.assert_array_equal(raw[:,[1,14]],244)
            np.testing.assert_array_equal(raw[:,26],[56,56,376,376])
            np.testing.assert_array_equal(raw[:,27],0)
            np.testing.assert_array_equal(raw[:,32],0)
            np.testing.assert_array_equal(raw[:,33],1)
            decoded=(obs[:,:35]+1)*(HIGH-LOW)/2+LOW
            np.testing.assert_allclose(decoded[:,0],36,atol=1e-5)
            np.testing.assert_allclose(decoded[:,13],396,atol=1e-5)
            np.testing.assert_allclose(decoded[:,26],[56,376,376,56],atol=1e-5)
        finally:env.close()

    def test_learner_and_frozen_opponent_actions_both_use_canonical_directions(self):
        class TowardNet(torch.nn.Module):
            def forward(self,obs):
                logits=torch.full((len(obs),18),-1000.,device=obs.device)
                logits[:,3]=1000. # Canonical RIGHT, toward the net from either court.
                return logits
        config=PikachuConfig(builtin_probability=0,latest_probability=1)
        env=flashgame_rl.make_tensor_env('pikachu-volleyball',2,config=config)
        try:
            env.update_training_policy(TowardNet(),0)
            env.reset(seed=42)
            out=env.step(torch.tensor([3,3]))
            # Actual left/right move in opposite physical directions.
            np.testing.assert_array_equal(env.raw_observations[:,0,0],[42,42])
            np.testing.assert_array_equal(env.raw_observations[:,0,13],[390,390])
            expected=(42-LOW[0])/(HIGH[0]-LOW[0])*2-1
            np.testing.assert_allclose(out.obs[:,0],expected,atol=1e-7)
        finally:env.close()

    def test_upstream_parity_for_both_serves_and_held_power_keys(self):
        result = subprocess.run([node_executable() or 'node',str(ROOT/'tests/reference/pikachu_wrapper_parity.mjs')],
            capture_output=True,text=True,timeout=30)
        self.assertEqual(result.returncode,0,result.stderr)
        report=json.loads(result.stdout)
        self.assertTrue(report['parity'])
        self.assertGreater(report['frames'],500)
        self.assertEqual(report['rallies'],16)

    def test_gym_contract_seed_and_closed_process(self):
        env = flashgame_rl.make('pikachu-volleyball')
        try:
            check_env(env,skip_render_check=True)
            env.reset(seed=123)
            process=env.core.runtime.process
        finally: env.close()
        self.assertIsNotNone(process.poll())
        env.close()

    def test_scalar_vector_same_seed_action_trace_and_final_observation(self):
        config=PikachuConfig(opponent='builtin',initial_jitter=False,max_rally_frames=80)
        scalar=flashgame_rl.make('pikachu-volleyball',config=config)
        vector=flashgame_rl.make_vector('pikachu-volleyball',1,config=config)
        try:
            obs,_=scalar.reset(seed=17); batch,_=vector.reset(seed=17)
            np.testing.assert_array_equal(obs,batch[0])
            for action in np.random.default_rng(4).integers(18,size=79):
                a,r,t,x,info=scalar.step(int(action))
                b,br,bt,bx,bi=vector.step(np.array([action]))
                np.testing.assert_array_equal(a,bi['final_obs'][0] if t or x else b[0])
                self.assertEqual(r,float(br[0]));self.assertEqual(t,bool(bt[0]))
                if t or x: break
        finally: scalar.close();vector.close()

    def test_timeout_absorbing_loss_autoreset_retains_old_side_and_statistics(self):
        config=PikachuConfig(opponent='random',max_rally_frames=1)
        env=flashgame_rl.make_tensor_env('pikachu-volleyball',4,config=config)
        try:
            start=env.reset(seed=3)
            out=env.step(torch.zeros(4,dtype=torch.long))
            self.assertTrue(out.terminated.all());self.assertFalse(out.truncated.any())
            torch.testing.assert_close(out.rewards,-torch.ones(4))
            torch.testing.assert_close(out.final_obs[:,-1],start[:,-1])
            torch.testing.assert_close(out.obs[:,-1],-start[:,-1])
            self.assertEqual(out.episode_frames.tolist(),[1]*4)
            frozen=out.final_obs.clone()
            env.step(torch.ones(4,dtype=torch.long))
            torch.testing.assert_close(frozen,out.final_obs)
        finally: env.close()

    def test_snapshot_pool_frozen_until_rally_reset_and_does_not_change_rng(self):
        from models.registry import build_model
        config=PikachuConfig(builtin_probability=0,latest_probability=1,snapshot_interval=1,pool_size=2)
        env=flashgame_rl.make_tensor_env('pikachu-volleyball',4,config=config)
        policy=build_model(PPOConfig(observation_dim=36,action_dim=18,hidden_size=16).to_dict())
        try:
            env.update_training_policy(policy,0)
            env.reset(seed=1)
            old=env.pool.latest
            weights={k:v.clone() for k,v in old.state_dict().items()}
            with torch.no_grad():
                for p in policy.parameters():p.add_(1)
            env.update_training_policy(policy,1)
            self.assertTrue(all(opponent is old for opponent in env.opponents))
            state=torch.random.get_rng_state().clone()
            env.step(torch.zeros(4,dtype=torch.long))
            torch.testing.assert_close(state,torch.random.get_rng_state())
            for k,v in old.state_dict().items():torch.testing.assert_close(v,weights[k])
            self.assertFalse(any(p.requires_grad for p in old.parameters()))
        finally: env.close()

    def test_partial_reset_preserves_other_worlds_and_terminal_side(self):
        env=flashgame_rl.make_tensor_env('pikachu-volleyball',8,
            config=PikachuConfig(opponent='random',max_rally_frames=200))
        try:
            env.reset(seed=21)
            rng=np.random.default_rng(33)
            found=False
            for _ in range(200):
                out=env.step(torch.from_numpy(rng.integers(18,size=8)))
                done=out.terminated
                if done.any() and not done.all():
                    torch.testing.assert_close(out.obs[~done],out.final_obs[~done])
                    torch.testing.assert_close(out.obs[done,-1],-out.final_obs[done,-1])
                    found=True
                    break
            self.assertTrue(found)
        finally:env.close()

    def test_ppo_real_rollout_update_checkpoint_and_four_cell_evaluation(self):
        from training.extensions import train
        from models.registry import build_model
        config=PPOConfig(observation_dim=36,action_dim=18,hidden_size=16,
                         num_envs=4,num_steps=8,num_minibatches=2,update_epochs=1,eval_interval=1)
        env_config=PikachuConfig(max_rally_frames=12,eval_max_steps=12,eval_episodes=1,eval_opponent='builtin',
                                  snapshot_interval=1)
        with tempfile.TemporaryDirectory() as folder:
            output=Path(folder)/'smoke'
            result=train(config,env_config,64,output)
            self.assertEqual(result['global_step'],64)
            self.assertTrue(result['environment_training']['policy_attached'])
            self.assertEqual(result['environment_training']['generation'],2)
            self.assertEqual(len(result['final_eval']['by_side_serve']),4)
            saved=torch.load(output/'final.pt',weights_only=False)
            self.assertEqual(saved['env_config']['policy_frame'],'canonical_left_v1')
            self.assertFalse(saved['env_config']['initial_jitter'])
            restored=build_model(saved['config'])
            restored.load_state_dict(saved['model_state_dict'],strict=True)
            self.assertEqual(tuple(restored(torch.zeros(1,36)).shape),(1,18))
            self.assertEqual(sum(isinstance(m,torch.nn.ReLU) for m in restored.modules()),2)
            self.assertFalse(any(isinstance(m,(torch.nn.Tanh,torch.nn.LayerNorm)) for m in restored.modules()))
            self.assertTrue((output/'best.pt').exists());self.assertTrue((output/'latest.pt').exists())


if __name__=='__main__':unittest.main()
