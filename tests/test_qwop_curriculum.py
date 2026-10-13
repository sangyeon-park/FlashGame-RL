
from runtime.paths import PROJECT_ROOT, resource_path
import unittest
from dataclasses import replace
from pathlib import Path
import json
import torch
from configs.schema import EnvConfig, PQNConfig
from envs.qwop.reward import curriculum_frame_reward as mixed_frame_reward
from envs.qwop.tasks import CurriculumController
from models.mlp import build_model


class CurriculumTests(unittest.TestCase):
    def test_native_train_eval_and_curriculum_log(self):
        import tempfile
        from training.trainers.on_policy import train
        cfg=PQNConfig(gamma=1.,hidden_size=16,observation_dim=289,action_dim=16,
            num_envs=4,num_steps=4,num_minibatches=2,update_epochs=1,seed=2,
            qwop_curriculum_q_bounds=False)
        env=replace(self.env,qwop_workers=1,qwop_worker_mode='thread')
        with tempfile.TemporaryDirectory() as folder:
            out=Path(folder)/'native_smoke'
            result=train(cfg,env,16,out,'training','cpu',baseline_episodes=1)
            self.assertEqual(result['state'],'completed')
            self.assertEqual(result['global_step'],16)
            event=json.loads((out/'run_support/curriculum_events.jsonl').read_text())
            self.assertEqual(event['mix'],0.)
            self.assertIn('final_objective_eval',event)
            self.assertTrue((out/'final.pt').exists())
    def setUp(self):
        torch.set_num_threads(1)
        self.env=replace(EnvConfig(**json.loads((resource_path('RL/qwop_env.json')).read_text())),
                         qwop_reward_mode='curriculum')
    def test_episode_objective_and_terminal_cancellation(self):
        for frames,success in [(2400,True),(3300,True),(50,False),(7500,False)]:
            t=torch.arange(1,frames+1,dtype=torch.float64)
            phi=(1.2*t/frames).clamp(0,1)
            previous=torch.cat((torch.tensor([.0025],dtype=torch.float64),phi[:-1]))
            done=t==frames;clean=done&success
            for mix in [0.,.4,1.]:
                r=mixed_frame_reward(previous,phi,t,done,clean,torch.full_like(t,mix))
                dense=100*(float(phi[-1])-.0025)-.01*frames+(20 if success else -5)
                final=100*((1-frames/7500 if success else -1)-.0025)
                self.assertAlmostEqual(float(r.sum()),(1-mix)*dense+mix*final,places=9)
    def test_gate_pause_and_monotonic_ramp(self):
        c=CurriculumController(1000)
        c.observe([True]*100);c.evaluate(True)
        self.assertEqual(c.advance(100),0)
        c.evaluate(True);self.assertAlmostEqual(c.advance(100),.1)
        c.observe([False]*100);self.assertEqual(c.advance(100),.1)
        c.observe([True]*100);self.assertEqual(c.advance(10000),1)
    def test_q_bounds_and_checkpoint_factory(self):
        cfg=PQNConfig(gamma=1,hidden_size=16,observation_dim=289,action_dim=16,qwop_curriculum_q_bounds=True)
        # Preserve historical bounded checkpoint loading, but forbid new bounded curriculum training.
        with self.assertRaises(ValueError):self.env.validate_training_objective(cfg)
        model=build_model(cfg.to_dict());obs=torch.zeros(4,289)
        obs[:,0]=torch.tensor([.0025,.5,1.,.2]);obs[:,287]=torch.tensor([0.,.2,.5,.9])
        obs[:,288]=torch.tensor([0.,.4,1.,.8])
        for bias in [-100,0,100]:
            with torch.no_grad():model.final.bias.fill_(bias)
            q=model(obs);self.assertTrue(torch.isfinite(q).all())
            self.assertTrue((q>=-180).all() and (q<=120).all())
        with self.assertRaises(ValueError):replace(cfg,gamma=.999).validate()
    def test_new_curriculum_uses_linear_head_and_default_initialization(self):
        cfg=PQNConfig(gamma=1,hidden_size=16,observation_dim=289,action_dim=16)
        self.env.validate_training_objective(cfg)
        torch.manual_seed(17);model=build_model(cfg.to_dict())
        torch.manual_seed(17)
        from models.mlp import MLP
        reference=MLP(16,True,289,16)
        for key,value in reference.state_dict().items():
            torch.testing.assert_close(model.state_dict()[key],value,rtol=0,atol=0)
        obs=torch.randn(8,289)
        torch.testing.assert_close(model(obs),model.final(model.forward_features(obs)),rtol=0,atol=0)
    def test_native_process_parity_and_episode_fixed_mix(self):
        from envs.qwop.env import VectorQWOPEnv
        a=VectorQWOPEnv(3,replace(self.env,qwop_workers=1,qwop_worker_mode='thread',qwop_curriculum_eval_mix=0),'cpu')
        self.addCleanup(a.close)
        b=VectorQWOPEnv(3,replace(self.env,qwop_workers=2,qwop_worker_mode='process',qwop_curriculum_eval_mix=0),'cpu')
        self.addCleanup(b.close)
        torch.testing.assert_close(a.reset(),b.reset(),rtol=0,atol=0)
        for t in range(160):
            before=a.mix.clone()
            if t==5:a.set_mix(.6);b.set_mix(.6)
            actions=(torch.arange(3)+t)%16
            x,y=a.step(actions),b.step(actions)
            for key in ['obs','rewards','terminated','truncated','episode_distance','episode_success','episode_returns']:
                torch.testing.assert_close(getattr(x,key),getattr(y,key),rtol=0,atol=0)
            done=x.terminated|x.truncated
            torch.testing.assert_close(x.obs[~done,288],before[~done],rtol=0,atol=0)
            if t>=5:self.assertTrue((x.obs[done,288]==.6).all())

if __name__=='__main__':unittest.main()
