
from runtime.paths import PROJECT_ROOT, resource_path
import unittest
from dataclasses import replace
import numpy as np
import torch
from algorithms.off_policy import FastConfig, build_fast_agent, FlashActor, FastReplay, project_distribution, key_mask, collect_events, normalize_weights
from models.mlp import build_model


class FastTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)
    def test_c51_mass_and_exact_endpoint(self):
        p=torch.tensor([[.2,.3,.5]])
        out=project_distribution(p,torch.tensor([[-1.,0.,1.]]),-1,1)
        torch.testing.assert_close(out,p)
        terminal=project_distribution(p,torch.zeros_like(p),-1,1)
        torch.testing.assert_close(terminal,torch.tensor([[0.,1.,0.]]))
    def test_masks_exhaust_original_actions(self):
        x=torch.tensor([[1 if i&(1<<j) else -1 for j in range(4)] for i in range(16)])
        self.assertEqual(key_mask(x).tolist(),list(range(16)))
    def test_schedule_physical_not_vector(self):
        c=FastConfig(learning_starts=1024)
        self.assertEqual(sum(collect_events(i,i+128,c) for i in range(0,4096,128)),6)
        self.assertEqual(collect_events(0,4096,c),6)
    def test_completion_entropy_bound_and_zero_tail(self):
        c=FastConfig(completion_aligned=True,gamma=1.,normalize_reward=False,
            actor_hidden=32,critic_hidden=32)
        a=build_fast_agent(c,'cpu')
        for frame in [0,100000,c.total_timesteps//4,c.total_timesteps//2,c.total_timesteps]:
            a.interaction_frames=frame
            coefficient=float(a.entropy_coefficient())
            self.assertLessEqual(coefficient*np.log(16),.1/7500+1e-10)
            if frame>=c.total_timesteps//2:self.assertEqual(coefficient,0.)
        with self.assertRaises(ValueError):replace(c,gamma=.99).validate()
        with self.assertRaises(ValueError):replace(c,normalize_reward=True).validate()
    def test_completion_backup_independent_of_temperature(self):
        c=FastConfig(completion_aligned=True,gamma=1.,normalize_reward=False,
            actor_hidden=32,critic_hidden=32,batch_size=16)
        data=(torch.randn(16,c.observation_dim),torch.randn(16,c.observation_dim),torch.arange(16),
              torch.full((16,),-1/7500),torch.zeros(16,dtype=torch.bool))
        agents=[]
        for initial in [.01,1.]:
            torch.manual_seed(9);agents.append(build_fast_agent(replace(c,initial_alpha=initial),'cpu'))
        x,y=[a.update(data) for a in agents]
        torch.testing.assert_close(x['critic_loss'],y['critic_loss'],rtol=0,atol=0)
        torch.testing.assert_close(x['target_q_mean'],y['target_q_mean'],rtol=0,atol=0)
        for a,b in zip(agents[0].q.parameters(),agents[1].q.parameters()):
            torch.testing.assert_close(a,b,rtol=0,atol=0)
    def test_bn_inference_independent_of_batch(self):
        c=FastConfig(actor_hidden=32,critic_hidden=32)
        actor=FlashActor(c);actor.logits(torch.randn(64,c.observation_dim),True)
        x=torch.randn(1,c.observation_dim)
        torch.testing.assert_close(actor(x),actor(torch.cat([x,torch.randn(31,c.observation_dim)]))[:1],atol=1e-6,rtol=1e-5)
    def test_updates_and_checkpoint_roundtrip(self):
        for algorithm in ['flashsac_discrete','fasttd3_keys']:
            c=replace(FastConfig() if algorithm=='flashsac_discrete' else FastConfig.td3(),
                actor_hidden=32,critic_hidden=32,batch_size=16)
            torch.manual_seed(1);agent=build_fast_agent(c,'cpu');r=FastReplay(c,64)
            rng=np.random.default_rng(1);x=rng.normal(size=(64,c.observation_dim)).astype('float32')
            a=rng.integers(0,16,64) if algorithm=='flashsac_discrete' else rng.uniform(-1,1,(64,4)).astype('float32')
            r.add(x,x*.9,a,np.zeros(64,'float32'),np.ones(64,'bool'))
            for _ in range(2):
                metrics=agent.update(r.sample(16,'cpu'));self.assertTrue(all(torch.isfinite(v).all() for v in metrics.values()))
            model=build_model(c.to_dict());model.load_state_dict(agent.actor.state_dict())
            torch.testing.assert_close(model(torch.from_numpy(x[:2])),agent.actor(torch.from_numpy(x[:2])))
    def test_replay_wrap_and_memory_cap(self):
        c=FastConfig();r=FastReplay(c,3);x=np.ones((2,c.observation_dim),'float32')
        for k in range(3):r.add(x*k,x*k,np.zeros(2,'int64'),np.zeros(2),np.ones(2,'bool'))
        self.assertEqual(r.size,3);self.assertEqual(r.position,0)
        self.assertEqual(r.nbytes,3*(c.observation_dim*8+8+4+1))
        with self.assertRaises(ValueError):FastReplay(c,1_000_001)
    def test_native_key_exploration_and_physical_schedule(self):
        c=replace(FastConfig.td3(total_timesteps=10000),actor_hidden=32,critic_hidden=32,
                  td3_key_epsilon_initial=1.,td3_key_epsilon_final=.01,td3_key_epsilon_fraction=.1)
        torch.manual_seed(3);agent=build_fast_agent(c,'cpu')
        self.assertEqual(agent.key_epsilon(),1.)
        keys,latent=agent.act(torch.zeros(128,c.observation_dim))
        self.assertEqual(keys.tolist(),key_mask(latent).tolist())
        self.assertEqual(set(keys.tolist()),set(range(16)))
        self.assertTrue(bool((latent.abs()<=1).all()))
        agent.interaction_frames=500;self.assertAlmostEqual(agent.key_epsilon(),.505)
        agent.interaction_frames=10000;self.assertAlmostEqual(agent.key_epsilon(),.01)
        with self.assertRaises(ValueError):replace(c,td3_key_epsilon_final=1.1).validate()
    @unittest.skipUnless(torch.cuda.is_available(),'CUDA unavailable')
    def test_native_cpu_done_mask_cuda_actor(self):
        c=FastConfig.td3(actor_hidden=32,critic_hidden=32)
        agent=build_fast_agent(c,'cuda')
        keys,latent=agent.act(torch.randn(128,c.observation_dim,device='cuda'),torch.ones(128,dtype=torch.bool))
        self.assertEqual(keys.shape,(128,));self.assertEqual(latent.shape,(128,4))


if __name__=='__main__':unittest.main()
