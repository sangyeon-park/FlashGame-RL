
from runtime.paths import PROJECT_ROOT, resource_path
import json,tempfile,unittest
from pathlib import Path
from dataclasses import replace
import torch
from configs.schema import EnvConfig, PQNConfig
from envs.qwop.html.reward import priority_distance as bounded_distance, priority_frame_reward as frame_reward, priority_episode_return as episode_return

class CompletionPriorityTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        base=EnvConfig(**json.loads((resource_path('RL/qwop_env.json')).read_text()))
        self.e=replace(base,qwop_reward_mode='completion_priority',qwop_potential_scale=1.,
            qwop_time_penalty=.02,qwop_success_reward=100.,death_reward=-50.,qwop_progress_cap=100.)
    def test_dense_signs_completion_and_bounds(self):
        p=torch.tensor([0.,1.,50.,100.,98.],dtype=torch.float64)
        u=torch.tensor([1.,0.,50.,100.,97.],dtype=torch.float64)
        done=torch.tensor([False,False,False,False,True]);clean=done.clone()
        torch.testing.assert_close(frame_reward(p,u,done,clean),torch.tensor([.98,-1.02,-.02,-.02,101.98],dtype=torch.float64))
        for t in [1,150,3297,7500]:
            u=torch.rand(t,generator=torch.Generator().manual_seed(t),dtype=torch.float64)*100
            prev=torch.cat((torch.zeros(1,dtype=torch.float64),u[:-1]));done=torch.arange(t)==t-1
            for clear in [False,True]:
                clean=done & clear;r=frame_reward(prev,u,done,clean)
                expected=episode_return(u[-1:],torch.tensor([t]),torch.tensor([clear]))*200
                self.assertAlmostEqual(r.sum().item(),expected.item(),places=9)
                for gamma in [1.,.999,.99]:
                    g=(r*gamma**torch.arange(t,dtype=torch.float64)).sum().item()/200
                    self.assertTrue(-1-1e-9<=g<=1+1e-9)
        slow_clean=episode_return(torch.tensor([0.],dtype=torch.float64),torch.tensor([7500]),torch.tensor([True]))
        fastest_failure=episode_return(torch.tensor([100.],dtype=torch.float64),torch.tensor([1]),torch.tensor([False]))
        self.assertGreater(slow_clean.item(),fastest_failure.item())
        self.assertAlmostEqual(slow_clean.item(),.25)
        self.assertAlmostEqual(episode_return(torch.tensor([0.]),torch.tensor([7500]),torch.tensor([False])).item(),-1)
    def test_configuration(self):
        self.e.validate();self.e.validate_training_objective(PQNConfig(gamma=.999))
        for field,value in [('qwop_time_penalty',.01),('death_reward',-5.),('qwop_success_reward',20.),('qwop_progress_cap',150.)]:
            with self.assertRaises(ValueError):replace(self.e,**{field:value}).validate()
        self.assertTrue(self.e.learning_terminated(torch.tensor(False),torch.tensor(True)).item())
    def test_native_parity_and_reported_endpoint(self):
        from envs.qwop.html.env import VectorQWOPEnv
        a=VectorQWOPEnv(3,replace(self.e,qwop_workers=1,qwop_worker_mode='thread'),'cpu')
        b=VectorQWOPEnv(3,replace(self.e,qwop_reward_mode='completion_time',qwop_workers=2),'cpu')
        self.addCleanup(a.close);self.addCleanup(b.close)
        torch.testing.assert_close(a.reset(),b.reset(),rtol=0,atol=0);count=0
        for t in range(160):
            active=torch.tensor([True,t%2==0,True]);actions=(torch.arange(3)+t)%16
            x,y=a.step(actions,active_mask=active),b.step(actions,active_mask=active)
            for key in ['obs','terminated','truncated','episode_frames','episode_distance','episode_success','episode_score']:
                torch.testing.assert_close(getattr(x,key),getattr(y,key),rtol=0,atol=0)
            self.assertTrue((x.rewards[~active]==0).all())
            done=x.terminated|x.truncated
            if done.any():
                u=bounded_distance(torch.tensor(b._metrics[done.numpy(),4],dtype=torch.float64),a.initial_distance[done])
                target=episode_return(u,x.episode_frames[done],x.episode_success[done]).float()
                torch.testing.assert_close(x.episode_returns[done],target,rtol=0,atol=1e-6);count+=int(done.sum())
        self.assertGreater(count,0)
    def test_timeout_and_autoreset(self):
        from envs.qwop.html.env import VectorQWOPEnv
        from envs.qwop.html.tasks import CompletionPriorityEnv
        base=VectorQWOPEnv(2,replace(self.e,qwop_reward_mode='completion_time',max_episode_steps=8,eval_max_steps=8,qwop_workers=1,qwop_worker_mode='thread'),'cpu')
        env=CompletionPriorityEnv(base,self.e);self.addCleanup(env.close);initial=env.reset().clone()
        for episode in range(2):
            r=torch.zeros(2)
            for _ in range(8):out=env.step(torch.zeros(2,dtype=torch.long));r+=out.rewards
            self.assertTrue(out.truncated.all());self.assertFalse(out.episode_success.any())
            torch.testing.assert_close(r/200,out.episode_returns,rtol=0,atol=1e-6)
            torch.testing.assert_close(out.obs,initial,rtol=0,atol=0)
    def test_native_pqn_integration(self):
        from training.trainers.on_policy import train
        c=PQNConfig(gamma=.999,hidden_size=16,observation_dim=288,action_dim=16,num_envs=4,num_steps=4,num_minibatches=2,update_epochs=1,seed=2)
        with tempfile.TemporaryDirectory() as folder:
            out=Path(folder)/'native_smoke';r=train(c,replace(self.e,qwop_workers=1,qwop_worker_mode='thread'),16,out,'training','cpu',baseline_episodes=1)
            self.assertEqual(r['state'],'completed');m=json.loads((out/'config.json').read_text())
            self.assertEqual(m['reward_definition']['mode'],'completion_priority')
            self.assertEqual(m['reward_definition']['learning_reward_scale'],200.)
            self.assertTrue(-1<=r['final_eval']['ep_return']<=1)
            ck=torch.load(out/'final.pt',map_location='cpu',weights_only=False)
            self.assertFalse(ck['config']['qwop_completion_q_bounds'])
            self.assertEqual(ck['env_config']['qwop_reward_mode'],'completion_priority')

if __name__=='__main__':unittest.main()
