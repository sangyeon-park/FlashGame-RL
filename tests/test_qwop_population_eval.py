"""No native pools are started; cover first episodes, bounded counts and verification."""

from runtime.paths import PROJECT_ROOT, resource_path
from dataclasses import replace
from types import SimpleNamespace
import unittest
import numpy as np
import torch
from configs.schema import EnvConfig
from models.heads import ActorCritic
from experiments.qwop.html.search_core import pack_actor
from experiments.qwop.html.population_eval import evaluate_population, screening_metrics, verify_exported_candidate
from envs.qwop.html.env import is_better_qwop_evaluation


class FakePopulationEnv:
    num_envs=4
    def __init__(self,missing=False):self.missing=missing
    def reset(self):
        self.frames=torch.zeros(4,dtype=torch.long)
        return torch.zeros(4,3)
    def step(self,actions,active_mask):
        self.frames+=active_mask.long()
        limits=torch.tensor([1,2,4,6])
        done=(self.frames==limits)&active_mask
        if self.missing:done[-1]=False
        timeout=done&torch.tensor([False,False,False,True])
        native=done&~timeout;clean=done&torch.tensor([False,True,True,False])
        reward=-active_mask.float()/6
        reward=torch.where(done,reward+torch.where(clean,1.,-(6-self.frames.float())/6),reward)
        # Inactive metric rows are deliberately stale; masks must ignore them.
        reward[~active_mask]=float('nan')
        distance=torch.tensor([1.,99.,100.,1.])
        return SimpleNamespace(obs=torch.zeros(4,3),rewards=reward,terminated=native,truncated=timeout,
            transition_frames=active_mask.long(),episode_success=clean,episode_q=distance,
            episode_score=distance)


class PopulationEvalTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1);torch.manual_seed(4)
        self.model=ActorCritic(hidden_size=8,observation_dim=3,action_dim=16)
        self.vectors=pack_actor(self.model).repeat(4,1)
        self.env=EnvConfig(.01,-20.,'divide_100','float64',6,6,1,game='qwop',
            qwop_reward_mode='completion_time',qwop_completion_horizon=6)

    def test_all_first_episodes_including_failure_timeout_exact_fitness_and_frames(self):
        env=FakePopulationEnv();r=evaluate_population(self.model,self.vectors,env,self.env)
        self.assertEqual(r.frames.tolist(),[1,2,4,6]);self.assertEqual(r.physical_frames,13)
        np.testing.assert_allclose(r.fitness,[-1,1-2/6,1-4/6,-1],atol=1e-7)
        self.assertEqual(r.success.tolist(),[False,True,True,False])
        self.assertTrue(r.truncated[-1]);self.assertEqual(r.frames_100m.tolist(),[-1,-1,1,-1])
        m=screening_metrics(r,2);self.assertEqual(m['finish_time_seconds'],4/30)
        self.assertEqual(sum(m['action_counts']),4)
        self.assertIn('screening',m['scope'])
        self.assertFalse(is_better_qwop_evaluation(m,None))

    def test_unfinished_or_unbounded_population_rejected(self):
        with self.assertRaisesRegex(RuntimeError,'no censored fitness'):
            evaluate_population(self.model,self.vectors,FakePopulationEnv(True),self.env)
        for c in [replace(self.env,max_episode_steps=5),replace(self.env,qwop_action_repeat=2),
                  replace(self.env,qwop_reward_mode='progress')]:
            with self.assertRaises(ValueError):evaluate_population(self.model,self.vectors,FakePopulationEnv(),c)
        with self.assertRaises(ValueError):
            evaluate_population(self.model,self.vectors.repeat(17,1),FakePopulationEnv(),self.env)

    def test_screening_success_cannot_replace_failed_single_model_verification(self):
        initial={name:p.clone() for name,p in self.model.state_dict().items()}
        rng=torch.get_rng_state().clone();self.model.train()
        vector=self.vectors[0].clone()+.001
        failed=dict(clear_rate=0.,terminated=True,truncated=False,finish_time_seconds=None,
                    best_criterion='all_clean_landings_min_mean_finish_time')
        def evaluate(exported,c):
            self.assertFalse(exported.training)
            torch.testing.assert_close(pack_actor(exported),vector,rtol=0,atol=0)
            torch.testing.assert_close(exported.value_head.weight,initial['value_head.weight'])
            return failed
        verified=verify_exported_candidate(self.model,vector,self.env,evaluator=evaluate)
        self.assertFalse(is_better_qwop_evaluation(verified,None))
        self.assertTrue(self.model.training)
        torch.testing.assert_close(torch.get_rng_state(),rng,rtol=0,atol=0)
        for name,p in self.model.state_dict().items():torch.testing.assert_close(p,initial[name],rtol=0,atol=0)


if __name__=='__main__':unittest.main()
