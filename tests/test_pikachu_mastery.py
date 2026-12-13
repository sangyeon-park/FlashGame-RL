"""Strict match coverage, stage rehearsal, bounded starts and real PPO lifecycle."""
import contextlib
import copy
import io
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import importlib.util
import unittest
from unittest import mock

import numpy as np
import torch

from configs.schema import PPOConfig
from envs.pikachu_volleyball.config import PikachuConfig
from envs.pikachu_volleyball.mastery import VIDEO_ORDER,MasteryDuckLLBatch,full_sweep,checked_rows
from experiments.pikachu.mastery import certify,run_training
from models.registry import build_model
from runtime.model_hash import model_hash


def settings():return dict(order=list(VIDEO_ORDER),pass_wins=13,pass_streak=2,
    current_probability=.75,ball_jitter=12,player_jitter=4)


def evaluation(wins=20):
    counts={p:wins for p in VIDEO_ORDER} if isinstance(wins,int) else {p:wins.get(p,0) for p in VIDEO_ORDER}
    rows=[dict(opponent=p,side='right',initial_serve=('left','right')[i%2],win=i<counts[p],
        loss=i>=counts[p],timeout=False,completed=True,points_for=15 if i<counts[p] else 0,
        points_against=0 if i<counts[p] else 15) for p in VIDEO_ORDER for i in range(20)]
    total=sum(counts.values())
    return dict(winning_score=15,episodes=rows,matches=260,wins=total,losses=260-total,timeouts=0,
        match_win_rate=total/260,selection_score=total/260,ep_return=2*total/260-1,
        levels_swept=sum(n==20 for n in counts.values()),
        by_opponent={p:dict(matches=20,wins=n,losses=20-n,timeouts=0,win_rate=n/20) for p,n in counts.items()})


def envconfig(**changes):
    values=dict(opponent='duckll13',learner_side='right',eval_learner_side='right',
        eval_episodes=20,eval_batch_profiles=True,duckll_sampling='uniform',random_ball_x=True)
    values.update(changes);return PikachuConfig(**values)


class MasteryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)

    def test_strict_sweep_rejects_losses_and_malformed_coverage(self):
        self.assertTrue(full_sweep(evaluation()))
        self.assertFalse(full_sweep(evaluation(19)))
        for mutation in ('missing','wrong_court','wrong_serve','bad_score','lying_summary'):
            value=evaluation()
            if mutation=='missing':value['episodes'].pop()
            if mutation=='wrong_court':value['episodes'][0]['side']='left'
            if mutation=='wrong_serve':value['episodes'][0]['initial_serve']='right'
            if mutation=='bad_score':value['episodes'][0]['points_for']=14
            if mutation=='lying_summary':value['by_opponent']['L0']['wins']=19
            with self.subTest(mutation=mutation),self.assertRaises(ValueError):full_sweep(value)

    def test_timeout_never_counts_as_sweep(self):
        value=evaluation();value['episodes'][0].update(win=False,loss=False,timeout=True,completed=False,points_for=0)
        value.update(wins=259,timeouts=1)
        value['by_opponent']['L0'].update(wins=19,timeouts=1)
        self.assertFalse(full_sweep(value))

    def test_stage_two_evaluations_and_rehearsal_without_mid_rally_reset(self):
        env=MasteryDuckLLBatch(envconfig(),4,'cpu',seed=8,settings=settings())
        try:
            env.reset(seed=8);raw=env.raw_observations.copy();assigned=list(env.assigned)
            partial=evaluation({'L0':13})
            with mock.patch.object(env.runtime,'call',wraps=env.runtime.call) as call:
                first=env.on_evaluation(partial,global_step=4096)
                second=env.on_evaluation(partial,global_step=8192)
                call.assert_not_called()
            self.assertEqual(first['stage_streak'],1)
            self.assertEqual(second['stage'],'L3')
            self.assertEqual(second['passed_stages'],['L0'])
            self.assertEqual(env.assigned,assigned)
            np.testing.assert_array_equal(raw,env.raw_observations)
            draws=[env._choose_profile(1) for _ in range(2000)]
            self.assertEqual(set(draws),{'L0','L3'})
            self.assertGreater(draws.count('L3'),1300);self.assertGreater(draws.count('L0'),350)
            env.on_evaluation(evaluation(),global_step=12288)
            env.on_evaluation(evaluation(0),global_step=16384)
            self.assertEqual(env.stage_streak,0)
            env.passed=list(VIDEO_ORDER)
            self.assertEqual(set(env._choose_profile(1) for _ in range(10000)),set(VIDEO_ORDER))
        finally:env.close()

    def test_real_jitter_stays_near_original_serves_and_sparse_rewards(self):
        env=MasteryDuckLLBatch(envconfig(max_rally_frames=3),128,'cpu',seed=8,settings=settings())
        try:
            env.reset(seed=8);raw=env.raw_observations
            self.assertTrue(np.all((raw[:,0]>=392)&(raw[:,0]<=400)))
            self.assertTrue(np.all((raw[:,13]>=32)&(raw[:,13]<=40)))
            self.assertTrue(np.all((abs(raw[:,26]-56)<=12)|(abs(raw[:,26]-376)<=12)))
            np.testing.assert_array_equal(raw[:,26],raw[:,28]);np.testing.assert_array_equal(raw[:,26],raw[:,30])
            for _ in range(2):self.assertTrue((env.step(torch.zeros(128,dtype=torch.long)).rewards==0).all())
            terminal=env.step(torch.zeros(128,dtype=torch.long))
            self.assertTrue(terminal.terminated.all());self.assertTrue((terminal.rewards==-1).all())
            metadata=env.training_metadata()
            self.assertEqual(metadata['reward_statistics']['frame_penalty_sum'],0.)
            self.assertEqual(metadata['reward_statistics']['court_penalty_sum'],0.)
            self.assertFalse(metadata['start_distribution']['full_court_random_x'])
        finally:env.close()

    def test_confirmation_uses_new_seed_and_failure_never_certifies(self):
        with tempfile.TemporaryDirectory() as folder:
            evaluator=mock.Mock(return_value=evaluation(19))
            self.assertIsNone(certify(None,envconfig(),evaluation(19),folder,4096,0,evaluator))
            evaluator.assert_not_called()
            record=certify(None,envconfig(),evaluation(),folder,8192,0,evaluator)
            self.assertFalse(record['passed']);self.assertEqual(record['confirmation_seed'],20001)
            evaluator.return_value=evaluation()
            record=certify(None,envconfig(),evaluation(),folder,12288,1,evaluator)
            self.assertTrue(record['passed']);self.assertEqual(record['confirmation_seed'],20002)

    def manifest(self,folder):
        folder=Path(folder);group=folder/'group';group.mkdir()
        cfg=PPOConfig(model='pikachu_right_court',observation_dim=36,action_dim=18,hidden_size=16,
            learning_rate=.0001,num_envs=4,num_steps=4,num_minibatches=2,update_epochs=2,
            gamma=1.,gae_lambda=.95,seed=8,eval_interval=1,plasticity_interval=76)
        torch.manual_seed(8);initial=model_hash(build_model(cfg.to_dict()))
        return dict(group=str(group),initial_model_sha256=initial,mastery_settings=settings(),
            goal=dict(required_win_rate=1.,step_budget=None),jobs=[dict(output=str(folder/'output'),
                config=cfg.to_dict(),env_config=envconfig().to_dict(),requested_total_timesteps=None)])

    def test_real_ppo_stops_only_after_confirmation_and_frozen_audits(self):
        with tempfile.TemporaryDirectory() as folder:
            manifest=self.manifest(folder)
            with contextlib.redirect_stdout(io.StringIO()):
                code=run_training(manifest,evaluator=lambda *args,**kwargs:evaluation(),max_updates_for_test=1)
            self.assertEqual(code,0)
            output=Path(manifest['jobs'][0]['output'])
            best=torch.load(output/'best.pt',weights_only=False)
            final=torch.load(output/'final.pt',weights_only=False)
            self.assertEqual(best['global_step'],16);self.assertEqual(final['global_step'],16)
            for key in best['model_state_dict']:torch.testing.assert_close(best['model_state_dict'][key],final['model_state_dict'][key])
            self.assertEqual(json.loads((output/'status.json').read_text())['state'],'completed')
            certificate=json.loads((output/'goal_certificate.json').read_text())
            self.assertTrue(certificate['passed']);self.assertEqual(certificate['confirmation_seed'],20001)

    def test_failed_confirmation_does_not_create_final_or_success_status(self):
        with tempfile.TemporaryDirectory() as folder:
            manifest=self.manifest(folder)
            def evaluator(*args,seed,**kwargs):return evaluation(19 if seed==20001 else 20)
            with contextlib.redirect_stdout(io.StringIO()),self.assertRaisesRegex(RuntimeError,'Test-only'):
                run_training(manifest,evaluator=evaluator,max_updates_for_test=1)
            output=Path(manifest['jobs'][0]['output'])
            self.assertFalse((output/'final.pt').exists());self.assertFalse((output/'goal_certificate.json').exists())
            self.assertEqual(json.loads((output/'status.json').read_text())['state'],'failed')

    @unittest.skipUnless(importlib.util.find_spec('win32com'), 'pywin32 is required (Windows-only launcher path)')
    def test_launch_updates_manifest_workspace_pointer_from_frozen_import(self):
        from experiments.pikachu.launch import launch
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);(root/'measurements').mkdir();group=root/'group';group.mkdir()
            manifest=dict(group=str(group),project_root=str(root),jobs=[dict(output=str(root/'output'))])
            path=group/'manifest.json';path.write_text(json.dumps(manifest))
            pointer=dict(group=str(group),manifest=str(path),output=str(root/'output'))
            pp=root/'pointer.json';pp.write_text(json.dumps(pointer))
            service=mock.MagicMock();response=service.ExecMethod.return_value
            response.Properties_.side_effect=lambda key:SimpleNamespace(Value=0 if key=='ReturnValue' else 123)
            process=mock.Mock();process.create_time.return_value=1.;process.cmdline.return_value=['python','launch_detached.py']
            with mock.patch('runtime.paths.PROJECT_ROOT',root/'fake_frozen_source'), \
                    mock.patch('win32com.client.GetObject',return_value=service), \
                    mock.patch('psutil.Process',return_value=process),contextlib.redirect_stdout(io.StringIO()):
                launch(pp)
            self.assertEqual(json.loads((root/'measurements/pikachu_active_run.json').read_text()),pointer)
            self.assertFalse((root/'fake_frozen_source/measurements').exists())


if __name__=='__main__':unittest.main()
