"""User-authorized displacement speed task with unchanged native physics."""
import unittest,math
from dataclasses import replace
from pathlib import Path
import numpy as np,torch
from envs.qwop_lyihub.reward import displacement_upright_speed,torso_position_m

class DisplacementTests(unittest.TestCase):
    def test_historical_linear_speed_formula_and_backward_baseline(self):
        a=np.zeros(68,dtype=np.float32);a[63]=1000.;a[27]=-math.pi/2
        for speed,expected in [(-3.,1/6),(0.,1/6),(1.5,7/12),(3.,1.),(6.,1.)]:
            b=a.copy();b[25]=speed/3
            f=displacement_upright_speed(a,b,curve='linear')
            self.assertAlmostEqual(f['reward'],expected,places=6)
        b=a.copy();b[27]=math.pi/2
        self.assertAlmostEqual(displacement_upright_speed(a,b,curve='linear')['reward'],0.,places=6)
        with self.assertRaises(ValueError):displacement_upright_speed(a,a,curve='unsupported')

    def test_linear_task_changes_only_reward_and_survives_checkpoint_restore(self):
        from envs.registry import resolve_config
        from training.checkpoints import checkpoint_env_config
        old=resolve_config('qwop-lyihub',task='upright_speed_displacement')
        new=resolve_config('qwop-lyihub',task='upright_speed_displacement_linear')
        diff={k:(old.to_dict()[k],v) for k,v in new.to_dict().items() if old.to_dict()[k]!=v}
        self.assertEqual(diff,{'reward_mode':('upright_speed_displacement_v1','upright_speed_displacement_linear_v1')})
        self.assertEqual(checkpoint_env_config({'env_config':new.to_dict()}),new)

    def test_linear_and_square_same_physics_finite_boundary_and_final_obs(self):
        from envs.registry import resolve_config,make_tensor_env
        from envs.qwop_lyihub.state import decode
        torch.set_num_threads(1)
        cfg=resolve_config('qwop-lyihub',task='upright_speed_displacement_linear',episode_limit_frames=32)
        old=replace(cfg,reward_mode='upright_speed_displacement_v1')
        env=make_tensor_env('qwop-lyihub',1,config=cfg);reference=make_tensor_env('qwop-lyihub',1,config=old)
        try:
            np.testing.assert_array_equal(env.reset(),reference.reset())
            for frame in range(1,33):
                previous=env.observations[0].copy();r=env.step([2]);s=reference.step([2])
                np.testing.assert_array_equal(r.obs,s.obs);np.testing.assert_array_equal(r.final_obs,s.final_obs)
                current=decode(r.final_obs.cpu().numpy(),cfg)[0]
                self.assertAlmostEqual(float(r.rewards[0]),displacement_upright_speed(previous,current,curve='linear')['reward'],places=4)
            self.assertTrue(r.truncated[0]);self.assertTrue(env.bootstrap_termination(r)[0])
            previous=env.observations[0].copy();r=env.step([2])
            self.assertLess(abs(float(r.velocity[0])),1.)
        finally:env.close();reference.close()

    def test_formula_backward_motion_and_camera_cancellation(self):
        def sample(x,camera,angle=-math.pi/2):
            a=np.zeros(68,dtype=np.float32);a[25]=(x-camera)*10;a[63]=(100-camera)*10;a[27]=angle
            return a
        previous=sample(5.,4.);current=sample(5.05,4.05)
        self.assertAlmostEqual(torso_position_m(previous),5.,places=5)
        f=displacement_upright_speed(previous,current)
        self.assertAlmostEqual(f['speed_mps'],1.5,places=3);self.assertAlmostEqual(f['reward'],.25,places=3)
        self.assertEqual(f['height'],1.);self.assertEqual(f['control'],1.)
        self.assertEqual(displacement_upright_speed(current,previous)['reward'],0)
        self.assertEqual(displacement_upright_speed(previous,previous)['reward'],0)
        upside=sample(5.1,4.1,math.pi/2)
        self.assertAlmostEqual(displacement_upright_speed(previous,upside)['reward'],0)
        self.assertAlmostEqual(displacement_upright_speed(previous,sample(5.2,4.2))['reward'],1.)

    def test_configuration_and_checkpoint_versions(self):
        from envs.registry import resolve_config
        from training.checkpoints import checkpoint_env_config
        cfg=resolve_config('qwop-lyihub',task='upright_speed_displacement')
        self.assertEqual(cfg.reward_mode,'upright_speed_displacement_v1');self.assertEqual(cfg.max_episode_steps,7500)
        self.assertFalse(cfg.timeout_bootstrap);self.assertEqual(cfg.policy_encoding,'physical_units_v1')
        self.assertEqual(checkpoint_env_config({'env_config':cfg.to_dict()}),cfg)
        for bad in [replace(cfg,timeout_bootstrap=True),replace(cfg,episode_limit_frames=0),replace(cfg,target_speed=0.)]:
            with self.assertRaises(ValueError):bad.validate()

    def test_actual_250_second_limit_and_autoreset_velocity(self):
        if not Path('games/qwop_lyihub/vendor/bin/_running_env.cp310-win_amd64.pyd').exists():self.skipTest('Native module missing')
        from envs.registry import resolve_config,make_tensor_env
        torch.set_num_threads(1);cfg=resolve_config('qwop-lyihub',task='upright_speed_displacement')
        env=make_tensor_env('qwop-lyihub',1,config=cfg)
        try:
            env.reset()
            for frame in range(1,7501):
                r=env.step([2])
                if frame<7500:self.assertFalse(bool(r.terminated[0] or r.truncated[0]))
            self.assertTrue(r.truncated[0]);self.assertFalse(r.terminated[0]);self.assertFalse(r.episode_success[0])
            self.assertEqual(int(r.episode_frames[0]),7500);self.assertAlmostEqual(float(r.episode_time[0]),250.,places=3)
            self.assertTrue(env.bootstrap_termination(r)[0])
            previous=env.observations[0].copy();r=env.step([2]);current=env.observations[0]
            self.assertAlmostEqual(float(r.velocity[0]),30*(torso_position_m(current)-torso_position_m(previous)),places=6)
            self.assertLess(abs(float(r.velocity[0])),1.)
        finally:env.close()

    def test_small_training_saving_and_greedy_replay(self):
        import tempfile,contextlib,io
        from configs.schema import PPOConfig
        from envs.registry import resolve_config,game_definition
        from training.extensions import train
        from training.checkpoints import checkpoint_env_config
        from models.registry import build_model
        torch.set_num_threads(1)
        learner=PPOConfig(model='mlp',hidden_size=32,num_envs=4,num_steps=8,num_minibatches=2,
            update_epochs=1,observation_dim=68,action_dim=16,seed=2)
        for task in ['upright_speed_displacement','upright_speed_displacement_linear']:
            cfg=resolve_config('qwop-lyihub',task=task)
            with self.subTest(task=task),tempfile.TemporaryDirectory() as folder,contextlib.redirect_stdout(io.StringIO()):
                out=Path(folder)/'run';result=train(learner,cfg,32,out)
                checkpoint=torch.load(out/'final.pt',map_location='cpu',weights_only=False)
                restored=checkpoint_env_config(checkpoint);model=build_model(checkpoint['config']);model.load_state_dict(checkpoint['model_state_dict'])
                replay=game_definition('qwop-lyihub').evaluate(model,restored)
                self.assertEqual(replay['frames'],result['final_eval']['frames']);self.assertEqual(replay['ep_return'],result['final_eval']['ep_return'])
                self.assertEqual(replay['reward_mode'],cfg.reward_mode)

if __name__=='__main__':unittest.main()
