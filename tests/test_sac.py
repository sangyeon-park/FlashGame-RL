
from runtime.paths import PROJECT_ROOT, resource_path
import ast
import contextlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest import mock
import numpy as np
import torch
from algorithms.sac import SACConfig, SACActor, SACAgent, Replay, events, replay_transition
from configs.schema import EnvConfig
from training.trainers.sac import run_phase, pipeline, actor_hash, seed_all, analyze_completed
from models.mlp import build_model


class SACFixtures:
    def __init__(self,count,*args):
        from envs.qwop.html.state import observation_dim
        self.num_envs=count;self.observation_dim=observation_dim()
    def reset(self):self.frames=torch.zeros(self.num_envs,dtype=torch.long);return torch.zeros(self.num_envs,self.observation_dim)
    def step(self,actions):
        self.frames+=1;done=self.frames>=2;frames=self.frames.clone();self.frames[done]=0
        return SimpleNamespace(obs=torch.zeros(self.num_envs,self.observation_dim),final_obs=torch.ones(self.num_envs,self.observation_dim)*7,
            rewards=-torch.ones(self.num_envs)*.01,terminated=done,truncated=torch.zeros_like(done),
            episode_success=done,episode_frames=frames,episode_score=torch.ones(self.num_envs),
            episode_distance=torch.ones(self.num_envs),episode_returns=-torch.ones(self.num_envs),transition_frames=torch.ones(self.num_envs,dtype=torch.long))
    def close(self):pass


class SACTests(unittest.TestCase):
    def setUp(self):torch.set_num_threads(1)
    def test_defaults_match_pinned_cleanrl(self):
        tree=ast.parse((Path(__file__).parent/'reference/cleanrl_sac_atari.py').read_text())
        node=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='Args')
        defaults={n.target.id:n.value for n in node.body if isinstance(n,ast.AnnAssign)}
        config=SACConfig()
        for key in ['total_timesteps','buffer_size','gamma','tau','batch_size','learning_starts','policy_lr','q_lr',
                    'target_network_frequency','alpha','autotune','target_entropy_scale','seed']:
            value=defaults[key]
            expected=int(ast.literal_eval(value.args[0])) if isinstance(value,ast.Call) else ast.literal_eval(value)
            self.assertEqual(getattr(config,key),expected,key)
        self.assertEqual(ast.literal_eval(defaults['update_frequency']),4)
        self.assertEqual(config.update_frequency,1)  # Explicit user-requested UTD1 override.
    def test_event_schedule_preserves_serial_update_and_target_counts(self):
        batched=[i for start in range(0,25088,128) for i in events(start,start+128,4,20000)]
        serial=[i for i in range(25088) if i>20000 and i%4==0]
        self.assertEqual(batched,serial);self.assertEqual([i for i in batched if i%8000==0],[24000])
    def test_utd1_counts_total_transitions_across_128_worlds(self):
        config=SACConfig()
        batched=[i for start in range(0,25088,128)
                 for i in events(start,start+128,config.update_frequency,config.learning_starts)]
        self.assertEqual(batched,list(range(config.learning_starts+1,25088)))
        self.assertEqual(len(events(20096,20224,config.update_frequency,config.learning_starts)),128)
        self.assertEqual(len(events(0,5000064,config.update_frequency,config.learning_starts)),4980063)
    def test_replay_wraparound_and_terminal_observation_timeout_mask(self):
        buffer=Replay(5,2)
        for ids in [np.arange(4),np.arange(4,8)]:buffer.add(np.repeat(ids[:,None],2,1),np.repeat((ids+10)[:,None],2,1),ids%2,ids,ids%2==0)
        self.assertEqual(buffer.size,5);self.assertEqual(sorted(buffer.obs[:,0].tolist()),list(range(3,8)))
        self.assertEqual(buffer.nbytes,5*(2*2*4+8+4+1))
        before=torch.zeros(2,2);end=SimpleNamespace(terminated=torch.tensor([True,False]),truncated=torch.tensor([False,True]),
            obs=torch.zeros(2,2),final_obs=torch.tensor([[7.,8.],[9.,10.]]),rewards=torch.tensor([1.,-1.]))
        values=replay_transition(before,end,torch.tensor([0,1]));np.testing.assert_array_equal(values[1],end.final_obs.numpy())
        self.assertTrue(values[-1].all())
        with self.assertRaises(ValueError):Replay(1000001,288)
    def test_cleanrl_update_losses_and_hard_target_replacement(self):
        config=SACConfig(hidden_size=8,observation_dim=3,action_dim=2,batch_size=4,buffer_size=8)
        seed_all(config);agent=SACAgent(config,'cpu');obs=torch.randn(4,3);next_obs=torch.randn(4,3)
        actions=torch.tensor([0,1,0,1]);rewards=torch.tensor([1.,-1.,.2,.3]);dones=torch.tensor([True,True,False,False])
        with torch.no_grad():
            logits=agent.actor(next_obs);p=logits.softmax(1);logp=logits.log_softmax(1)
            target=rewards+(~dones).float()*config.gamma*(p*(torch.minimum(agent.t1(next_obs),agent.t2(next_obs))-logp)).sum(1)
            predicted1=agent.q1(obs).gather(1,actions[:,None]).flatten()
            predicted2=agent.q2(obs).gather(1,actions[:,None]).flatten()
            expected1=((predicted1-target)**2).mean();expected2=((predicted2-target)**2).mean()
        # Preserve actor parameters before actor step; critic losses use initial Q.
        actor_before={k:v.detach().clone() for k,v in agent.actor.state_dict().items()}
        losses=agent.update((obs,next_obs,actions,rewards,dones))
        torch.testing.assert_close(losses['qf1_loss'],expected1);torch.testing.assert_close(losses['qf2_loss'],expected2)
        prior=SACActor(8,3,2);prior.load_state_dict(actor_before)
        with torch.no_grad():
            p=prior(obs).softmax(1);logp=prior(obs).log_softmax(1)
            expected_actor=(p*(logp-torch.minimum(agent.q1(obs),agent.q2(obs)))).mean()
            expected_alpha=(p*(-(logp+config.target_entropy_scale*np.log(2)))).mean()
        torch.testing.assert_close(losses['actor_loss'],expected_actor);torch.testing.assert_close(losses['alpha_loss'],expected_alpha)
        agent.update_targets()
        for name,p in agent.q1.state_dict().items():torch.testing.assert_close(p,agent.t1.state_dict()[name],rtol=0,atol=0)
        self.assertFalse(any(p is q for p in agent.actor.parameters() for q in agent.q1.parameters()))

    def test_omitted_native_terminal_observation_uses_absorbing_zero(self):
        obs=torch.ones(2,3);end=SimpleNamespace(terminated=torch.tensor([True,False]),truncated=torch.tensor([False,False]),
            obs=torch.ones(2,3)*9,final_obs=None,rewards=torch.tensor([-1.,.1]))
        stored=replay_transition(obs,end,torch.tensor([0,1]))
        np.testing.assert_array_equal(stored[1][0],np.zeros(3));np.testing.assert_array_equal(stored[1][1],np.ones(3)*9)
        self.assertEqual(stored[-1].tolist(),[True,False])
    def test_progress_timeout_bootstraps_final_observation(self):
        obs=torch.zeros(2,3);end=SimpleNamespace(terminated=torch.tensor([True,False]),truncated=torch.tensor([False,True]),
            obs=torch.ones(2,3)*99,final_obs=torch.tensor([[1.,2.,3.],[4.,5.,6.]]),rewards=torch.zeros(2))
        stored=replay_transition(obs,end,torch.tensor([0,1]),timeout_as_terminal=False)
        self.assertEqual(stored[-1].tolist(),[True,False])
        np.testing.assert_array_equal(stored[1][1],[4,5,6])
        end.final_obs=None
        with self.assertRaises(ValueError):replay_transition(obs,end,torch.tensor([0,1]),timeout_as_terminal=False)
    def test_preflight_is_discarded_and_main_starts_fresh_without_loading_models(self):
        with TemporaryDirectory() as temp,contextlib.redirect_stdout(io.StringIO()):
            root=Path(temp);out=root/'output';(out/'run_support').mkdir(parents=True);group=root/'group';group.mkdir()
            config=SACConfig(total_timesteps=16,buffer_size=32,batch_size=4,num_envs=4,hidden_size=8,learning_starts=4,
                target_network_frequency=8,eval_interval_frames=8)
            env=EnvConfig(.01,-20.,'divide_100','float64',7500,7500,1,game='qwop',qwop_reward_mode='completion_time')
            manifest=dict(group=str(group),preflight_frames=16,jobs=[dict(output=str(out))]);gate=SimpleNamespace(wait=lambda:None)
            metrics=dict(frames=2.,clear_rate=1.,terminated=True,truncated=False,finish_time_seconds=2/30,
                best_criterion='all_clean_landings_min_mean_finish_time')
            with mock.patch('training.trainers.sac.VectorQWOPEnv',SACFixtures),mock.patch('training.trainers.sac.evaluate_qwop',return_value=metrics),\
                 mock.patch('training.trainers.sac.torch.load',side_effect=AssertionError('No loading during either phase')):
                pre=run_phase(manifest,config,env,torch.device('cpu'),gate,preflight=True)
                result=run_phase(manifest,config,env,torch.device('cpu'),gate,preflight=False,expected_initial_hash=pre['initial_actor_sha256'])
            self.assertEqual(pre['initial_actor_sha256'],result['initial_actor_sha256']);self.assertEqual(result['global_step'],16)
            self.assertEqual(result['updates'],11);self.assertEqual(result['target_updates'],1)
            checkpoint=torch.load(out/'best.pt',weights_only=False);model=build_model(checkpoint['config']);model.load_state_dict(checkpoint['model_state_dict'])
            self.assertEqual(checkpoint['initialization'],'from_scratch_only');self.assertEqual(model(torch.zeros(2,config.observation_dim)).shape,(2,16))
    def test_pretrained_manifest_is_rejected(self):
        for key in ['source_best','resume','value_calibration','search_config']:
            with self.assertRaisesRegex(ValueError,'From scratch'):pipeline({key:None})

    def test_completed_analysis_distinguishes_no_best_and_failed_final(self):
        with TemporaryDirectory() as temp:
            root=Path(temp);output=root/'output';group=root/'group';(output/'run_support').mkdir(parents=True);group.mkdir()
            final=dict(frames=7500.,distance_m=20.,clear_rate=0.,time_100m_seconds=None,finish_time_seconds=None)
            (group/'comparison.json').write_text(json.dumps(dict(runs=[dict(key='from_scratch_sac_final',evaluation=final,sha256='test')])))
            manifest=dict(group=str(group),jobs=[dict(output=str(output))],sac_config=dict(update_frequency=1))
            result=dict(global_step=128,updates=100,elapsed_seconds=10.,update_seconds=8.,rollout_seconds=1.,
                final_eval=final,best_eval=None,episode_count=5,observed_clean_episodes=0,recent_clean_rate=0.)
            analysis=analyze_completed(manifest,result,dict(elapsed_seconds=1.),12.,1.)
            self.assertIsNone(analysis['best_eval']);self.assertEqual(analysis['independent_final_eval']['clear_rate'],0.)
            self.assertEqual(analysis['post_warmup_utd'],1.);self.assertTrue((group/'analysis.md').exists())

    def test_completed_analysis_rejects_changed_independent_final(self):
        with TemporaryDirectory() as temp:
            root=Path(temp);output=root/'output';group=root/'group';(output/'run_support').mkdir(parents=True);group.mkdir()
            final=dict(frames=7500.,distance_m=20.,clear_rate=0.)
            (group/'comparison.json').write_text(json.dumps(dict(runs=[dict(key='from_scratch_sac_final',evaluation=dict(final,frames=7000.),sha256='test')])))
            manifest=dict(group=str(group),jobs=[dict(output=str(output))],sac_config=dict(update_frequency=1))
            with self.assertRaisesRegex(RuntimeError,'Final SAC native evaluation changed'):
                analyze_completed(manifest,dict(final_eval=final,best_eval=None),{},0.,0.)

    def test_small_actor_head_changes_only_actor_initial_output(self):
        from dataclasses import replace
        config=SACConfig(hidden_size=8,observation_dim=3,action_dim=2,actor_output_gain=1.)
        seed_all(config);base=SACAgent(config,'cpu')
        small_config=replace(config,actor_output_gain=.01);seed_all(small_config);small=SACAgent(small_config,'cpu')
        for name,value in base.actor.state_dict().items():
            expected=value*.01 if name=='fc_logits.weight' else value
            torch.testing.assert_close(expected,small.actor.state_dict()[name],rtol=0,atol=0)
        for a,b in [(base.q1,small.q1),(base.q2,small.q2),(base.t1,small.t1),(base.t2,small.t2)]:
            for name,value in a.state_dict().items():torch.testing.assert_close(value,b.state_dict()[name],rtol=0,atol=0)


if __name__=='__main__':unittest.main()
