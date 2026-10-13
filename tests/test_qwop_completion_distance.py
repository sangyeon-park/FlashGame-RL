
from runtime.paths import PROJECT_ROOT, resource_path
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
import torch
from configs.schema import EnvConfig, PQNConfig
from envs.qwop.reward import completion_distance_episode_target as episode_target, completion_distance_frame_reward as frame_reward


class CompletionDistanceTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.env=EnvConfig(**json.loads((resource_path('RL/qwop_env.json')).read_text()))

    def test_target_reference_times_and_failure_distance(self):
        frames=torch.tensor([900.,1500.,4500.,7500.])
        torch.testing.assert_close(episode_target(frames,torch.ones(4),torch.ones(4,dtype=torch.bool)),
                                  torch.tensor([1.,1.,.5,0.]))
        torch.testing.assert_close(episode_target(frames,torch.tensor([-.2,0.,.46,1.2]),torch.zeros(4,dtype=torch.bool)),
                                  torch.tensor([-1.,-1.,-.54,0.]))

    def test_episode_sum_and_timeout_failure(self):
        for frames in [25,1500,4500,7500]:
            t=torch.arange(1,frames+1,dtype=torch.float64)
            for distance in [-.2,0.,.46,1.,1.2]:
                phi=(t/frames*distance).clamp(0,1)
                initial=torch.full_like(t,.0025)
                prev=torch.cat((initial[:1],phi[:-1]))
                for success in [False,True]:
                    done=t==frames;clean=done&success
                    rewards=frame_reward(prev,phi,initial,t,done,clean)
                    target=episode_target(t[-1:],phi[-1:],clean[-1:]).item()
                    self.assertAlmostEqual(rewards.sum().item(),target,places=10)
                    self.assertTrue(-1<=target<=1)
        cfg=PQNConfig(gamma=1.,hidden_size=16,observation_dim=288,action_dim=16)
        self.env.validate_training_objective(cfg)
        self.assertTrue(self.env.learning_terminated(torch.tensor(False),torch.tensor(True)).item())
        self.env.validate_training_objective(replace(cfg,gamma=.999))
        self.env.validate_training_objective(replace(cfg,gamma=.99))
        with self.assertRaises(ValueError):self.env.validate_training_objective(replace(cfg,qwop_completion_q_bounds=True))

    def test_dense_feedback_and_no_terminal_time_refund(self):
        # Forward/backward transitions pay signed progress, and stalling pays0.
        prev=torch.tensor([0.,.01,.01],dtype=torch.float64)
        nxt=torch.tensor([.01,0.,.01],dtype=torch.float64)
        zeros=torch.zeros(3,dtype=torch.float64)
        no=torch.zeros(3,dtype=torch.bool)
        torch.testing.assert_close(frame_reward(prev,nxt,zeros,torch.ones(3),no,no),
                                  torch.tensor([.01,-.01,0.],dtype=torch.float64))
        # A failure at unchanged distance has the same correction at5s/250s.
        frames=torch.tensor([150.,7500.],dtype=torch.float64)
        phi=torch.full_like(frames,.46);initial=torch.zeros_like(frames)
        done=torch.ones(2,dtype=torch.bool);clean=torch.zeros_like(done)
        torch.testing.assert_close(frame_reward(phi,phi,initial,frames,done,clean),
                                  torch.full_like(frames,-1.))
        # At100m, a100s clean gets .75 total and -.25 correction.
        torch.testing.assert_close(frame_reward(torch.ones(1),torch.ones(1),torch.zeros(1),
            torch.tensor([3000.]),torch.tensor([True]),torch.tensor([True])),torch.tensor([-.25]))

    def test_native_physics_parity_and_terminated_returns(self):
        from envs.qwop.env import VectorQWOPEnv
        wrapped=VectorQWOPEnv(3,replace(self.env,qwop_workers=1,qwop_worker_mode='thread'),'cpu')
        base=VectorQWOPEnv(3,replace(self.env,qwop_reward_mode='completion_time',qwop_workers=2),'cpu')
        self.addCleanup(wrapped.close);self.addCleanup(base.close)
        torch.testing.assert_close(wrapped.reset(),base.reset(),rtol=0,atol=0)
        ended=0
        for t in range(160):
            actions=(torch.arange(3)+t)%16
            x,y=wrapped.step(actions),base.step(actions)
            for key in ['obs','terminated','truncated','episode_frames','episode_distance','episode_success']:
                torch.testing.assert_close(getattr(x,key),getattr(y,key),rtol=0,atol=0)
            done=x.terminated|x.truncated
            if done.any():
                target=episode_target(x.episode_frames[done].float(),x.episode_distance[done]/100,x.episode_success[done])
                torch.testing.assert_close(x.episode_returns[done],target,atol=1e-6,rtol=0)
                ended+=int(done.sum())
        self.assertGreater(ended,0)

    def test_native_linear_pqn_integration(self):
        from training.trainers.on_policy import train
        cfg=PQNConfig(gamma=.999,hidden_size=16,observation_dim=288,action_dim=16,
            num_envs=4,num_steps=4,num_minibatches=2,update_epochs=1,seed=2)
        with tempfile.TemporaryDirectory() as folder:
            out=Path(folder)/'native_smoke'
            result=train(cfg,replace(self.env,qwop_workers=1,qwop_worker_mode='thread'),16,out,
                         'training','cpu',baseline_episodes=1)
            self.assertEqual(result['state'],'completed')
            metadata=json.loads((out/'config.json').read_text())
            self.assertEqual(metadata['reward_definition']['episode_return_range'],[-1.,1.])
            c=torch.load(out/'final.pt',map_location='cpu',weights_only=False)
            self.assertFalse(c['config']['qwop_completion_q_bounds'])
            self.assertFalse(c['config']['qwop_curriculum_q_bounds'])
            self.assertTrue(-1<=result['final_eval']['ep_return']<=1)


if __name__=='__main__':unittest.main()
