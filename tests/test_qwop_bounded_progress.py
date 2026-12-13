
from runtime.paths import PROJECT_ROOT, resource_path
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
import torch
from configs.schema import EnvConfig, PQNConfig
from envs.qwop.html.reward import bounded_distance as bounded_distance, bounded_frame_reward as frame_reward, bounded_episode_return as episode_return


class BoundedProgressTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        base=EnvConfig(**json.loads((resource_path('RL/qwop_env.json')).read_text()))
        self.config=replace(base,qwop_reward_mode='bounded_progress',qwop_potential_scale=1.)

    def test_signed_dense_reward_time_bonus_and_failure(self):
        previous=torch.tensor([0.,1.,1.,105.,105.],dtype=torch.float64)
        current=torch.tensor([1.,0.,1.,106.,106.],dtype=torch.float64)
        done=torch.tensor([False,False,False,True,True])
        clean=torch.tensor([False,False,False,True,False])
        expected=torch.tensor([.99,-1.01,-.01,20.99,-4.01],dtype=torch.float64)/170
        torch.testing.assert_close(frame_reward(previous,current,done,clean),expected)
        torch.testing.assert_close(bounded_distance(torch.tensor([-100.,1.,106.,200.]),torch.ones(4)),
                                  torch.tensor([0.,0.,105.,150.]))

    def test_endpoint_and_discounted_bounds_with_backtracking(self):
        generator=torch.Generator().manual_seed(8)
        for frames in [1,150,3168,7500]:
            # Arbitrary bounded forward/backward transitions, not just monotonic.
            u=torch.rand(frames,generator=generator,dtype=torch.float64)*150
            prev=torch.cat((torch.zeros(1,dtype=torch.float64),u[:-1]))
            done=torch.arange(frames)==frames-1
            for clean in [False,True]:
                success=done & clean
                r=frame_reward(prev,u,done,success)
                expected=episode_return(u[-1:],torch.tensor([frames]),torch.tensor([clean])).item()
                self.assertAlmostEqual(r.sum().item(),expected,places=10)
                for gamma in [1.,.999,.99]:
                    value=(r*gamma**torch.arange(frames,dtype=torch.float64)).sum().item()
                    self.assertGreaterEqual(value,-80/170-1e-10)
                    self.assertLessEqual(value,1+1e-10)
        # With gamma .999, stationary late failure is worse than early failure.
        def stationary(t):
            z=torch.zeros(t,dtype=torch.float64);done=torch.arange(t)==t-1
            return (frame_reward(z,z,done,torch.zeros(t,dtype=torch.bool))*.999**torch.arange(t)).sum()
        self.assertLess(stationary(7500),stationary(150))
        self.config.validate_training_objective(PQNConfig(gamma=.999))
        self.assertTrue(self.config.learning_terminated(torch.tensor(False),torch.tensor(True)).item())

    def test_native_parity_autoreset_mask_and_timeout(self):
        from envs.qwop.html.env import VectorQWOPEnv
        wrapped=VectorQWOPEnv(3,replace(self.config,qwop_workers=1,qwop_worker_mode='thread'),'cpu')
        base=VectorQWOPEnv(3,replace(self.config,qwop_reward_mode='completion_time',qwop_workers=2),'cpu')
        self.addCleanup(wrapped.close);self.addCleanup(base.close)
        torch.testing.assert_close(wrapped.reset(),base.reset(),rtol=0,atol=0)
        ended=0
        for t in range(160):
            actions=(torch.arange(3)+t)%16
            active=torch.tensor([True,t%2==0,True])
            x,y=wrapped.step(actions,active_mask=active),base.step(actions,active_mask=active)
            for key in ['obs','terminated','truncated','episode_frames','episode_distance','episode_success']:
                torch.testing.assert_close(getattr(x,key),getattr(y,key),rtol=0,atol=0)
            self.assertTrue((x.rewards[~active]==0).all())
            done=x.terminated|x.truncated
            if done.any():
                progress=bounded_distance(torch.tensor(base._metrics[done.cpu().numpy(),4],dtype=torch.float64),
                                           wrapped.initial_distance[done])
                target=episode_return(progress,x.episode_frames[done],x.episode_success[done]).float()
                torch.testing.assert_close(x.episode_returns[done],target,rtol=0,atol=1e-6)
                ended+=int(done.sum())
        self.assertGreater(ended,0)

    def test_actual_timeout_bootstrap_and_original_start_autoreset(self):
        from envs.qwop.html.env import VectorQWOPEnv
        from envs.qwop.html.tasks import BoundedProgressEnv
        base=VectorQWOPEnv(2,replace(self.config,qwop_reward_mode='completion_time',
            max_episode_steps=8,eval_max_steps=8,qwop_workers=1,qwop_worker_mode='thread'),'cpu')
        wrapped=BoundedProgressEnv(base,self.config)
        self.addCleanup(wrapped.close)
        initial=wrapped.reset().clone()
        start=wrapped.initial_distance.clone()
        torch.testing.assert_close(start,initial[:,0].double()*100,rtol=0,atol=0)
        self.assertTrue((start>0).all())
        for episode in range(2):
            for frame in range(8):
                outcome=wrapped.step(torch.zeros(2,dtype=torch.long))
            self.assertTrue(outcome.truncated.all())
            self.assertFalse(outcome.episode_success.any())
            self.assertTrue(self.config.learning_terminated(outcome.terminated,outcome.truncated).all())
            expected=episode_return(bounded_distance(torch.tensor(base._metrics[:,4],dtype=torch.float64),
                start),outcome.episode_frames,outcome.episode_success).float()
            torch.testing.assert_close(outcome.episode_returns,expected,rtol=0,atol=1e-6)
            torch.testing.assert_close(outcome.obs,initial,rtol=0,atol=0)
            self.assertTrue((wrapped.previous==0).all())

    def test_native_pqn_integration(self):
        from training.trainers.on_policy import train
        c=PQNConfig(gamma=.999,hidden_size=16,observation_dim=288,action_dim=16,
            num_envs=4,num_steps=4,num_minibatches=2,update_epochs=1,seed=2)
        with tempfile.TemporaryDirectory() as folder:
            out=Path(folder)/'native_smoke'
            result=train(c,replace(self.config,qwop_workers=1,qwop_worker_mode='thread',
                                  qwop_bounded_learning_scale=170.),16,out,
                         'training','cpu',baseline_episodes=1)
            self.assertEqual(result['state'],'completed')
            metadata=json.loads((out/'config.json').read_text())
            self.assertEqual(metadata['reward_definition']['mode'],'bounded_progress')
            self.assertFalse(metadata['reward_definition']['terminal_settlement'])
            self.assertFalse(metadata['reward_definition']['timeout_bootstrap'])
            self.assertEqual(metadata['reward_definition']['learning_reward_scale'],170.)
            self.assertEqual(metadata['reward_definition']['learning_episode_return_range'],[-80.,170.])
            self.assertTrue(-1<=result['final_eval']['ep_return']<=1)
            checkpoint=torch.load(out/'final.pt',map_location='cpu',weights_only=False)
            self.assertEqual(checkpoint['env_config']['qwop_reward_mode'],'bounded_progress')
            self.assertFalse(checkpoint['config']['qwop_completion_q_bounds'])
            self.assertEqual(checkpoint['env_config']['qwop_bounded_learning_scale'],170.)

    def test_learning_scale_only_changes_rewards_not_native_or_reports(self):
        from envs.qwop.html.env import VectorQWOPEnv
        control=VectorQWOPEnv(3,replace(self.config,qwop_workers=1,qwop_worker_mode='thread'),'cpu')
        scaled=VectorQWOPEnv(3,replace(self.config,qwop_workers=1,qwop_worker_mode='thread',
                                    qwop_bounded_learning_scale=170.),'cpu')
        self.addCleanup(control.close);self.addCleanup(scaled.close)
        torch.testing.assert_close(control.reset(),scaled.reset(),rtol=0,atol=0)
        ended=0
        for t in range(160):
            actions=(torch.arange(3)+t)%16
            active=torch.tensor([True,t%2==0,True])
            x,y=control.step(actions,active_mask=active),scaled.step(actions,active_mask=active)
            torch.testing.assert_close(y.rewards,x.rewards*170.,rtol=2e-7,atol=1e-7)
            for key in ['obs','terminated','truncated','episode_frames','episode_distance',
                        'episode_success','episode_returns','episode_score']:
                torch.testing.assert_close(getattr(x,key),getattr(y,key),rtol=0,atol=0)
            ended+=int((x.terminated|x.truncated).sum())
        self.assertGreater(ended,0)

    def test_learning_scale_validation(self):
        for scale in [0.,-1.,float('nan'),float('inf')]:
            with self.assertRaises(ValueError):replace(self.config,qwop_bounded_learning_scale=scale).validate()
        with self.assertRaises(ValueError):
            replace(self.config,qwop_reward_mode='progress',qwop_bounded_learning_scale=170.).validate()


if __name__=='__main__':unittest.main()
