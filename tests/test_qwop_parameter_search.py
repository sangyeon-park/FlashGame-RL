
from runtime.paths import PROJECT_ROOT, resource_path
import contextlib
import io
import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock
import numpy as np
import torch
from configs.schema import EnvConfig, PPOConfig
from models.heads import ActorCritic
from experiments.qwop.html.search_core import pack_actor, noise
from experiments.qwop.html.population_eval import IndividualPopulationActor
from experiments.qwop.html.parameter_search import SearchConfig, parameter_scales, population_vectors, step_center, pipeline, preflight_seeds, verify_fastest_preflight, exact_center_vector, search_indices


class ShortNativeFixture:
    def __init__(self,count,*args):self.num_envs=count;self.closed=False
    def reset(self):self.frames=torch.zeros(self.num_envs,dtype=torch.long);return torch.zeros(self.num_envs,3)
    def step(self,actions,active_mask):
        self.frames+=active_mask.long();done=active_mask&(self.frames>=2)
        reward=-active_mask.float()/6+done.float()
        return SimpleNamespace(obs=torch.zeros(self.num_envs,3),rewards=reward,
            terminated=done,truncated=torch.zeros_like(done),episode_success=done,
            episode_q=torch.ones(self.num_envs),episode_score=torch.ones(self.num_envs),transition_frames=active_mask.long())
    def close(self):self.closed=True


class SearchTests(unittest.TestCase):
    def setUp(self):torch.set_num_threads(1);torch.manual_seed(17)

    def test_mirrored_scaled_vectors_local_rng_and_bounded_adam_tie_behavior(self):
        model=ActorCritic(hidden_size=8,observation_dim=3,action_dim=16)
        actor=pack_actor(model);scales=parameter_scales(model,.001);center=actor/scales
        rng=torch.get_rng_state().clone();vectors=population_vectors(center,scales,[3,5],.02)
        torch.testing.assert_close((vectors[:2]+vectors[2:])/2,actor.repeat(2,1),rtol=1e-6,atol=1e-7)
        torch.testing.assert_close(vectors[0],(center+.02*noise(3,len(actor)))*scales,rtol=0,atol=0)
        torch.testing.assert_close(torch.get_rng_state(),rng,rtol=0,atol=0)
        parameter=torch.nn.Parameter(torch.zeros(3));optimizer=torch.optim.Adam([parameter],lr=.005)
        self.assertTrue(step_center(parameter,optimizer,torch.ones(3)))
        before=parameter.detach().clone()
        self.assertFalse(step_center(parameter,optimizer,torch.zeros(3)))
        torch.testing.assert_close(parameter,before,rtol=0,atol=0)
        self.assertLessEqual(float(parameter.abs().max()),.00500001)

    def test_individual_forward_matches_export_exactly_and_owns_weights(self):
        model=ActorCritic(hidden_size=8,observation_dim=3,action_dim=16);vector=pack_actor(model)
        members=IndividualPopulationActor(model,vector.repeat(4,1))
        obs=torch.randn(4,3);active=torch.tensor([True,False,True,True])
        logits=members(obs,active)
        for i in [0,2,3]:torch.testing.assert_close(logits[i],model(obs[i:i+1])[0],rtol=0,atol=0)
        self.assertEqual(float(logits[1].abs().sum()),0)
        with torch.no_grad():model.final.weight.fill_(999.)
        torch.testing.assert_close(members(obs,active),logits,rtol=0,atol=0)

    def fixture(self,root):
        config=PPOConfig(hidden_size=8,observation_dim=3,action_dim=16,num_envs=4,num_steps=2,num_minibatches=4,gamma=1.,gae_lambda=1.)
        env=EnvConfig(.01,-20.,'divide_100','float64',6,6,1,game='qwop',qwop_reward_mode='completion_time',qwop_completion_horizon=6)
        model=ActorCritic(hidden_size=8,observation_dim=3,action_dim=16)
        source=root/'source';source.mkdir();path=source/'best.pt'
        metric=dict(frames=2.,safe_frames=2.,q=1.,score=1.,ep_return=2/3,clear_rate=1.,evaluation_episodes=1,
            terminated=True,truncated=False,finish_time_seconds=2/30,time_100m_seconds=None,
            best_criterion='all_clean_landings_min_mean_finish_time')
        torch.save(dict(algorithm='ppo',config=config.to_dict(),env_config=env.to_dict(),model_state_dict=model.state_dict(),eval=metric),path)
        (source/'results.json').write_text(json.dumps(dict(state='completed',global_step=8,total_timesteps=8)))
        output=root/'result';(output/'run_support').mkdir(parents=True);group=root/'group';group.mkdir()
        manifest=dict(group=str(group),baseline=str(source),source_best=str(path),source_best_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            search_config=dict(population=4,sigma_grid=[.01],total_physical_frames=20,maximum_generations=4),
            jobs=[dict(key='search_fixture',output=str(output),env_config=env.to_dict())])
        return manifest,metric

    def test_full_pipeline_counts_real_frames_and_only_verified_inherited_best(self):
        with tempfile.TemporaryDirectory() as tmp,contextlib.redirect_stdout(io.StringIO()),\
             mock.patch('experiments.qwop.html.parameter_search.MemoryGate'),\
             mock.patch('experiments.qwop.html.parameter_search.VectorQWOPEnv',ShortNativeFixture):
            manifest,metrics=self.fixture(Path(tmp));out=Path(manifest['jobs'][0]['output'])
            with mock.patch('experiments.qwop.html.parameter_search.evaluate_qwop',return_value=metrics),\
                 mock.patch('training.evaluators.qwop.evaluate_qwop',return_value=metrics):
                self.assertEqual(pipeline(manifest),0)
            result=json.loads((out/'results.json').read_text())
            self.assertEqual(result['state'],'completed');self.assertEqual(result['global_step'],24)
            self.assertEqual(result['total_timesteps'],20);self.assertEqual(result['generation'],3)
            self.assertEqual(result['best_eval']['global_step'],0)
            self.assertFalse(result['optimizer_step_taken']);self.assertEqual(result['verification_frames'],14)
            saved=torch.load(out/'best.pt',weights_only=False)
            self.assertEqual(saved['algorithm'],'parameter_search');self.assertFalse(saved['critic_trained_for_source_policy'])
            self.assertIsNone(saved['optimizer_state_dict'])
            self.assertEqual(json.loads((Path(manifest['group'])/'comparison.json').read_text())['state'],'completed')

    def test_generation_cap_is_failure_and_never_falsely_completed(self):
        with tempfile.TemporaryDirectory() as tmp,contextlib.redirect_stdout(io.StringIO()),\
             mock.patch('experiments.qwop.html.parameter_search.MemoryGate'),\
             mock.patch('experiments.qwop.html.parameter_search.VectorQWOPEnv',ShortNativeFixture):
            manifest,metrics=self.fixture(Path(tmp));manifest['search_config']['maximum_generations']=1
            with mock.patch('experiments.qwop.html.parameter_search.evaluate_qwop',return_value=metrics),\
                 mock.patch('training.evaluators.qwop.evaluate_qwop',return_value=metrics):
                with self.assertRaisesRegex(RuntimeError,'not completed'):pipeline(manifest)
            out=Path(manifest['jobs'][0]['output']);self.assertFalse((out/'results.json').exists())
            self.assertEqual(json.loads((out/'status.json').read_text())['state'],'failed')

    def test_elite_only_never_moves_without_verified_improvement_or_uses_adam(self):
        with tempfile.TemporaryDirectory() as tmp,contextlib.redirect_stdout(io.StringIO()),\
             mock.patch('experiments.qwop.html.parameter_search.MemoryGate'),\
             mock.patch('experiments.qwop.html.parameter_search.VectorQWOPEnv',ShortNativeFixture):
            manifest,metrics=self.fixture(Path(tmp));out=Path(manifest['jobs'][0]['output'])
            manifest['search_config']['center_update']='verified_elite_only'
            with mock.patch('experiments.qwop.html.parameter_search.evaluate_qwop',return_value=metrics),\
                 mock.patch('training.evaluators.qwop.evaluate_qwop',return_value=metrics),\
                 mock.patch('experiments.qwop.html.parameter_search.mirrored_gradient') as gradient,\
                 mock.patch('experiments.qwop.html.parameter_search.torch.optim.Adam') as optimizer:
                self.assertEqual(pipeline(manifest),0)
                gradient.assert_not_called();optimizer.assert_not_called()
            source=torch.load(manifest['source_best'],weights_only=False)
            final=torch.load(out/'final.pt',weights_only=False)
            self.assertIsNone(final['optimizer_state_dict'])
            for key,value in source['model_state_dict'].items():
                self.assertEqual(value.numpy().tobytes(),final['model_state_dict'][key].numpy().tobytes())
            result=json.loads((out/'results.json').read_text())
            self.assertFalse(result['optimizer_step_taken']);self.assertFalse(result['elite_recentering'])

    def test_elite_only_adopts_verified_candidate_and_keeps_that_anchor(self):
        with tempfile.TemporaryDirectory() as tmp,contextlib.redirect_stdout(io.StringIO()),\
             mock.patch('experiments.qwop.html.parameter_search.MemoryGate'),\
             mock.patch('experiments.qwop.html.parameter_search.VectorQWOPEnv',ShortNativeFixture):
            manifest,metrics=self.fixture(Path(tmp));out=Path(manifest['jobs'][0]['output'])
            manifest['search_config']['center_update']='verified_elite_only'
            original=torch.load(manifest['source_best'],weights_only=False)['model_state_dict']
            improved=dict(metrics,frames=1.,safe_frames=1.,finish_time_seconds=1/30)
            def verify(model,env):
                unchanged=all(torch.equal(value,original[key]) for key,value in model.state_dict().items())
                return metrics if unchanged else improved
            with mock.patch('experiments.qwop.html.parameter_search.evaluate_qwop',return_value=metrics),\
                 mock.patch('training.evaluators.qwop.evaluate_qwop',side_effect=verify):
                self.assertEqual(pipeline(manifest),0)
            rows=[json.loads(line) for line in (out/'run_support/generations.jsonl').read_text().splitlines()]
            self.assertTrue(rows[0]['elite_recentering'])
            self.assertTrue(all(not row['elite_recentering'] for row in rows[1:]))
            final=torch.load(out/'final.pt',weights_only=False)
            best=torch.load(out/'best.pt',weights_only=False)
            for key,value in best['model_state_dict'].items():
                self.assertEqual(value.numpy().tobytes(),final['model_state_dict'][key].numpy().tobytes())
            self.assertEqual(final['eval']['frames'],1.)

    def test_pipeline_retains_independently_verified_recovered_preflight(self):
        class ImprovingFixture(ShortNativeFixture):
            def __init__(self,count,*args):
                super().__init__(count,*args);self.resets=0
            def reset(self):
                self.resets+=1
                return super().reset()
            def step(self,actions,active_mask):
                if self.resets>1:self.frames[0]=1
                return super().step(actions,active_mask)
        with tempfile.TemporaryDirectory() as tmp,contextlib.redirect_stdout(io.StringIO()),\
             mock.patch('experiments.qwop.html.parameter_search.MemoryGate'),\
             mock.patch('experiments.qwop.html.parameter_search.VectorQWOPEnv',ImprovingFixture):
            manifest,metrics=self.fixture(Path(tmp));out=Path(manifest['jobs'][0]['output'])
            manifest['recover_preflight']=dict(population=4,source_best=manifest['source_best'],
                source_sha256=manifest['source_best_sha256'],scale_floor=.001,seed=2026,sigma_grid=[.01],sigma=.01)
            improved=dict(metrics,frames=1.,safe_frames=1.,finish_time_seconds=1/30)
            with mock.patch('experiments.qwop.html.parameter_search.evaluate_qwop',return_value=metrics),\
                 mock.patch('training.evaluators.qwop.evaluate_qwop',return_value=improved):
                self.assertEqual(pipeline(manifest),0)
            result=json.loads((out/'results.json').read_text())
            self.assertEqual(result['best_eval']['origin'],'verified_previous_preflight_recovery')
            self.assertEqual(result['best_eval']['global_step'],0)
            self.assertEqual(result['best_eval']['frames'],1.)
            preflight=json.loads((Path(manifest['group'])/'preflight.json').read_text())
            self.assertEqual(preflight['rows'][0]['candidate_index'],0)
            self.assertEqual(preflight['preflight_verification_frames'],1)
            saved=torch.load(out/'best.pt',weights_only=False)
            self.assertEqual(saved['eval']['origin'],'verified_previous_preflight_recovery')

    def test_config_resource_limits(self):
        for change in [dict(population=66),dict(population=3),dict(sigma_grid=[.2]),dict(actor_backend='bmm'),
                       dict(maximum_generations=257),dict(total_physical_frames=30000001),dict(center_update='unsupported'),
                       dict(search_scope='unsupported'),dict(search_scope='actor_head')]:
            with self.assertRaises(ValueError):SearchConfig(**change).validate()

    def test_head_only_noise_leaves_feature_parameters_bitwise_unchanged(self):
        model=ActorCritic(hidden_size=8,observation_dim=3,action_dim=16)
        anchor=pack_actor(model);scales=parameter_scales(model,.001);indices=search_indices(model,'actor_head')
        self.assertEqual(len(indices),16*8+16)
        vectors=population_vectors(torch.zeros_like(anchor),scales,[3,5],.02,anchor=anchor,active_indices=indices)
        self.assertEqual(vectors[:,:indices[0]].numpy().tobytes(),anchor[:indices[0]].repeat(4,1).numpy().tobytes())
        torch.testing.assert_close(vectors[0,indices],anchor[indices]+.02*noise(3,len(indices))*scales[indices],rtol=0,atol=0)
        with self.assertRaises(ValueError):
            population_vectors(torch.zeros_like(anchor),scales,[3],.02,anchor=anchor,active_indices=torch.tensor([2,1]))

    def test_head_only_pipeline_preserves_feature_extractor_after_acceptance(self):
        with tempfile.TemporaryDirectory() as tmp,contextlib.redirect_stdout(io.StringIO()),\
             mock.patch('experiments.qwop.html.parameter_search.MemoryGate'),\
             mock.patch('experiments.qwop.html.parameter_search.VectorQWOPEnv',ShortNativeFixture):
            manifest,metrics=self.fixture(Path(tmp));out=Path(manifest['jobs'][0]['output'])
            manifest['search_config'].update(center_update='verified_elite_only',search_scope='actor_head')
            original=torch.load(manifest['source_best'],weights_only=False)['model_state_dict']
            improved=dict(metrics,frames=1.,safe_frames=1.,finish_time_seconds=1/30)
            def verify(model,env):
                for key,value in model.state_dict().items():
                    if not key.startswith('final.'):
                        self.assertEqual(value.numpy().tobytes(),original[key].numpy().tobytes())
                return metrics if torch.equal(model.final.weight,original['final.weight']) else improved
            with mock.patch('experiments.qwop.html.parameter_search.evaluate_qwop',return_value=metrics),\
                 mock.patch('training.evaluators.qwop.evaluate_qwop',side_effect=verify):self.assertEqual(pipeline(manifest),0)
            result=json.loads((out/'results.json').read_text())
            self.assertEqual(result['metadata']['searched_actor_parameters'],144)
            self.assertTrue(result['metadata']['frozen_features'])
            final=torch.load(out/'final.pt',weights_only=False)['model_state_dict']
            for key,value in original.items():
                if not key.startswith('final.'):self.assertEqual(value.numpy().tobytes(),final[key].numpy().tobytes())

    def test_preflight_seed_recovery_and_exact_zero_offset_anchor(self):
        rng=np.random.default_rng(2026);first=rng.integers(0,2**63-1,16).tolist();second=rng.integers(0,2**63-1,16).tolist()
        self.assertEqual(preflight_seeds(2026,32,[.005,.02,.05],.02),second)
        self.assertNotEqual(first,second)
        anchor=torch.tensor([-.0,.01234567,-.03123456]);scale=torch.tensor([.003,.007,.023])
        center=torch.zeros(3)
        self.assertEqual(exact_center_vector(center,scale,anchor).numpy().tobytes(),anchor.numpy().tobytes())
        vectors=population_vectors(center,scale,[3],.02,anchor=anchor)
        torch.testing.assert_close(vectors[0],anchor+.02*noise(3,3)*scale,rtol=0,atol=0)

    def test_faster_preflight_requires_independent_verified_improvement(self):
        model=ActorCritic(hidden_size=8,observation_dim=3,action_dim=16);vectors=pack_actor(model).repeat(4,1)
        result=SimpleNamespace(success=np.array([True,True,False,True]),frames=np.array([100,90,1,110]))
        previous=dict(frames=95.,finish_time_seconds=95/30,clear_rate=1.,terminated=True,truncated=False,
                      best_criterion='all_clean_landings_min_mean_finish_time')
        failed=dict(previous,clear_rate=0.,finish_time_seconds=None)
        with mock.patch('experiments.qwop.html.parameter_search.verify_exported_candidate',return_value=failed) as evaluate:
            vector,metrics,index=verify_fastest_preflight(model,vectors,result,None,previous)
            self.assertIsNone(vector);self.assertEqual(index,1);evaluate.assert_called_once()
        successful=dict(previous,frames=92.,finish_time_seconds=92/30)
        with mock.patch('experiments.qwop.html.parameter_search.verify_exported_candidate',return_value=successful):
            vector,metrics,index=verify_fastest_preflight(model,vectors,result,None,previous)
            torch.testing.assert_close(vector,vectors[1],rtol=0,atol=0)
            self.assertEqual(metrics,successful)
        result.success[:]=False
        with mock.patch('experiments.qwop.html.parameter_search.verify_exported_candidate') as evaluate:
            self.assertEqual(verify_fastest_preflight(model,vectors,result,None,previous),(None,None,None))
            evaluate.assert_not_called()


if __name__=='__main__':unittest.main()
