"""Independent left policy, side-aware gates, CUDA learning and frozen audits."""
import contextlib
from dataclasses import replace
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import torch

from configs.schema import PPOConfig
from envs.pikachu_volleyball.duckll_cuda import CudaMasteryDuckLLBatch
from envs.pikachu_volleyball.evaluate_cuda import evaluate_cuda,stage_pair_passed
from envs.pikachu_volleyball.mastery import full_sweep
from models.registry import build_model
from runtime.model_hash import model_hash
from tests.test_pikachu_cuda_evaluation import pair
from tests.test_pikachu_duckll_cuda import envconfig
from tests.test_pikachu_mastery import evaluation,settings


def left_evaluation():
    value=evaluation()
    for row in value['episodes']:row['side']='left'
    return value


class LeftContractTests(unittest.TestCase):
    def test_handoff_preserves_parameters_and_waits_for_successful_predecessor(self):
        from experiments.pikachu.cuda_handoff import validate_plan,transition
        from experiments.pikachu.mastery import write
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);before=dict(group=str(root/'right'),jobs=[dict(output=str(root/'right_output'),
                config=dict(model='pikachu_right_court',seed=10,gamma=.99),
                env_config=dict(learner_side='right',eval_learner_side='right'))],mastery_settings=settings(),
                goal=dict(required_win_rate=1.),evaluation_mode='cuda_stage_pairs')
            after=dict(before,group=str(root/'left'),baseline=before['jobs'][0]['output'],fresh_only=True,
                jobs=[dict(output=str(root/'left_output'),config=dict(model='pikachu_left_court',seed=11,gamma=.99),
                    env_config=dict(learner_side='left',eval_learner_side='left'))])
            write(root/'right.json',before);write(root/'left.json',after)
            plan=dict(left_seed=11,right=dict(group=before['group'],output=before['jobs'][0]['output'],manifest=str(root/'right.json')),
                left=dict(group=after['group'],output=after['jobs'][0]['output'],manifest=str(root/'left.json')))
            write(root/'plan.json',plan);validate_plan(plan)
            with mock.patch('experiments.pikachu.cuda_handoff.readiness',return_value=('waiting','training')),mock.patch(
                    'experiments.pikachu.cuda_handoff.completed_report') as report,mock.patch('experiments.pikachu.launch.launch') as launch:
                self.assertEqual(transition(root/'plan.json',launch_left=True)['state'],'waiting')
                report.assert_not_called();launch.assert_not_called()
            after['jobs'][0]['config']['gamma']=1.;write(root/'left.json',after)
            with self.assertRaises(RuntimeError):validate_plan(plan)

    def test_policy_same_architecture_but_rejects_wrong_physical_court(self):
        config=PPOConfig(model='pikachu_left_court',observation_dim=36,action_dim=18,hidden_size=32)
        torch.manual_seed(11);left=build_model(config.to_dict())
        torch.manual_seed(11);right=build_model(dict(config.to_dict(),model='pikachu_right_court'))
        self.assertEqual(model_hash(left),model_hash(right))
        x=torch.zeros(4,36);x[:,-1]=-1
        self.assertEqual(left(x).shape,(4,18));self.assertEqual(left.get_value(x).shape,(4,1))
        with self.assertRaises(ValueError):right(x)
        x[:,-1]=1
        with self.assertRaises(ValueError):left(x)
        self.assertTrue(full_sweep(left_evaluation(),side='left'))
        with self.assertRaises(ValueError):full_sweep(left_evaluation())
        value=pair()
        for row in value['episodes']:row['side']='left'
        self.assertTrue(stage_pair_passed(value,'L0',side='left'))
        with self.assertRaises(ValueError):stage_pair_passed(value,'L0')
        cfg=replace(envconfig(),learner_side='left',eval_learner_side='left');cfg.validate()
        with self.assertRaises(ValueError):replace(cfg,eval_learner_side='right').validate()


@unittest.skipUnless(torch.cuda.is_available(),'CUDA required')
class LeftCudaTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)

    def test_unlimited_evaluation_finishes_on_score_without_timeout(self):
        from torch import nn
        class Neutral(nn.Module):
            def forward(self,x):return torch.zeros((len(x),18),device=x.device)
        cfg=replace(envconfig(),eval_episodes=2,eval_max_steps=0)
        # Exercise the score-only protocol explicitly; the production default
        # additionally enables the separately tested repetition heuristic.
        result=evaluate_cuda(Neutral(),cfg,profiles=['L0'],detect_repetition=False)
        self.assertEqual(result['timeouts'],0);self.assertEqual(result['completed_matches'],2)
        self.assertFalse(result['evaluation_timeout_enabled'])
        self.assertFalse(result['evaluation_frame_timeout_enabled'])
        self.assertFalse(result['repetition_detection_enabled'])
        self.assertTrue(all(max(r['points_for'],r['points_against'])==15 for r in result['episodes']))
        # A scoreless frame ends a capped match, but not an unlimited match.
        from games.pikachu_volleyball.duckll_cuda_simulator import DuckLLCudaSimulator
        for limit in (1,0):
            sim=DuckLLCudaSimulator(1,'cuda',limit=limit,jitter=False,autoreset=False)
            sim.reset_matches([11],[0],[0]);_,stats=sim.step_matches([0])
            self.assertEqual(bool(stats[0,5]),bool(limit));self.assertEqual(bool(stats[0,4]),bool(limit))

    def test_eval_only_resume_preserves_model_optimizer_steps_and_curriculum(self):
        from experiments.pikachu.mastery import run_training
        cfg=PPOConfig(model='pikachu_left_court',observation_dim=36,action_dim=18,num_envs=4,num_steps=4,
            num_minibatches=2,update_epochs=1,hidden_size=16,eval_interval=1,seed=11)
        ecfg=replace(envconfig(max_rally_frames=2),learner_side='left',eval_learner_side='left')
        gate=settings();gate.update(pass_wins=2,pass_streak=1)
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);group=root/'old';group.mkdir();torch.manual_seed(11)
            manifest=dict(device='cuda',group=str(group),initial_model_sha256=model_hash(build_model(cfg.to_dict())),
                evaluation_mode='cuda_stage_pairs',mastery_settings=gate,goal=dict(required_win_rate=1.,step_budget=None),
                jobs=[dict(output=str(root/'old_output'),config=cfg.to_dict(),env_config=ecfg.to_dict())])
            def evaluator(model,config,*,profiles,**kwargs):
                (group/'stop_requested.json').write_text('{}')
                value=pair()
                for row in value['episodes']:row.update(side='left',opponent=profiles[0])
                return value
            with contextlib.redirect_stdout(io.StringIO()),self.assertRaisesRegex(RuntimeError,'Explicit stop'):
                run_training(manifest,evaluator=evaluator)
            checkpoint=root/'old_output/interrupted.pt';before=torch.load(checkpoint,weights_only=False)
            new=root/'new';new.mkdir();manifest.update(group=str(new),resume_checkpoint=str(checkpoint),
                jobs=[dict(output=str(root/'new_output'),config=cfg.to_dict(),env_config=replace(ecfg,eval_max_steps=0).to_dict())])
            with contextlib.redirect_stdout(io.StringIO()),self.assertRaisesRegex(RuntimeError,'Test-only'):
                run_training(manifest,evaluator=evaluator,max_updates_for_test=2)
            audit=json.loads((root/'new_output/resume_audit.json').read_text());self.assertEqual(audit['global_step'],16)
            probe=build_model(cfg.to_dict());probe.load_state_dict(before['model_state_dict'])
            self.assertEqual(audit['model_sha256'],model_hash(probe))
            after=torch.load(root/'new_output/latest.pt',weights_only=False)
            self.assertEqual(after['global_step'],32)
            self.assertEqual(after['mastery_state']['evaluation_curriculum']['passed_stages'],['L0','L3'])
            a=next(iter(before['optimizer_state_dict']['state'].values()))['step']
            b=next(iter(after['optimizer_state_dict']['state'].values()))['step'];self.assertEqual(float(b-a),2.)

    def test_left_real_ppo_update_pair_advance_and_gpu_evaluation(self):
        from algorithms.ppo import PPOAgent
        cfg=PPOConfig(model='pikachu_left_court',observation_dim=36,action_dim=18,num_envs=8,
            num_steps=8,num_minibatches=2,update_epochs=2,hidden_size=32,seed=11)
        ecfg=replace(envconfig(max_rally_frames=4),learner_side='left',eval_learner_side='left')
        gate=settings();gate.update(pass_wins=2,pass_streak=1)
        env=CudaMasteryDuckLLBatch(ecfg,8,'cuda',seed=11,settings=gate)
        try:
            agent=PPOAgent(cfg,'cuda');before=model_hash(agent.model);obs=env.reset(seed=11)
            self.assertTrue((obs[:,-1]==-1).all());self.assertEqual(env.training_metadata()['learner_side'],'left')
            for t in range(8):
                r=env.step(agent.act(t,obs));agent.record_outcomes(t,r.rewards,r.terminated,r.truncated,r.final_obs);obs=r.obs
            targets=agent.compute_returns(obs);self.assertTrue(all(v.is_cuda for v in targets));agent.learn(targets)
            self.assertNotEqual(before,model_hash(agent.model))
            state=env.physics.state.clone();value=pair()
            for row in value['episodes']:row['side']='left'
            self.assertTrue(env.on_stage_evaluation(value,global_step=64)['passed'])
            torch.testing.assert_close(env.physics.state,state)
            result=evaluate_cuda(agent.model,replace(ecfg,eval_max_steps=2,eval_episodes=20))
            self.assertEqual(result['matches'],260);self.assertEqual(result['timeouts'],260)
            self.assertEqual(result['by_side']['left']['matches'],260);self.assertEqual(result['by_side']['right']['matches'],0)
            self.assertFalse(full_sweep(result,side='left'))
        finally:env.close()

    def test_left_runner_confirmation_and_reloaded_audits_with_mock_results(self):
        from experiments.pikachu.mastery import run_training
        cfg=PPOConfig(model='pikachu_left_court',observation_dim=36,action_dim=18,num_envs=4,num_steps=4,
            num_minibatches=2,update_epochs=1,hidden_size=16,eval_interval=1,seed=11)
        ecfg=replace(envconfig(max_rally_frames=2),learner_side='left',eval_learner_side='left')
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);group=root/'group';group.mkdir();torch.manual_seed(11)
            manifest=dict(device='cuda',group=str(group),initial_model_sha256=model_hash(build_model(cfg.to_dict())),
                mastery_settings=settings(),goal=dict(required_win_rate=1.,step_budget=None),
                jobs=[dict(output=str(root/'output'),config=cfg.to_dict(),env_config=ecfg.to_dict())])
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(run_training(manifest,evaluator=lambda *a,**k:left_evaluation(),max_updates_for_test=1),0)
            for name in ('best','final'):
                value=json.loads((root/'output'/(name+'_duckll260.json')).read_text())
                self.assertTrue(full_sweep(value['evaluation'],side='left'))
            self.assertEqual(json.loads((root/'output/status.json').read_text())['state'],'completed')


if __name__=='__main__':unittest.main()
