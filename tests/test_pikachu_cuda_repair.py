"""Actual CUDA updates with deterministic mock evaluations exercise repair control."""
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
from envs.pikachu_volleyball.mastery import VIDEO_ORDER
from models.registry import build_model
from runtime.model_hash import model_hash
from tests.test_pikachu_mastery import evaluation,settings
from tests.test_pikachu_duckll_cuda import envconfig
from tests.test_pikachu_cuda_evaluation import pair


@unittest.skipUnless(torch.cuda.is_available(),'CUDA required')
class TargetedRepairTests(unittest.TestCase):
    def test_stage_completion_repair_recheck_confirmation_failure_and_audits(self):
        from experiments.pikachu.mastery import run_training
        torch.set_num_threads(1)
        gate=settings();gate.update(pass_wins=2,pass_streak=1,targeted_repair=True)
        ecfg=replace(envconfig(max_rally_frames=2),learner_side='left',eval_learner_side='left',eval_max_steps=0)
        cfg=PPOConfig(model='pikachu_left_court',observation_dim=36,action_dim=18,num_envs=4,num_steps=2,
            hidden_size=16,num_minibatches=2,update_epochs=1,eval_interval=1,seed=11)
        training_targets=[];calls=[];full_count=0
        class RecordingEnv(CudaMasteryDuckLLBatch):
            def step(self,*args,**kwargs):
                if self.repair_target:
                    expected=self.profiles.index(self.repair_target)
                    if not bool((self.physics.state[:,93]==expected).all()):
                        raise AssertionError('Repair rollout contains another opponent')
                    training_targets.append(self.repair_target)
                return super().step(*args,**kwargs)
        def evaluator(model,config,*,seed,profiles=None):
            nonlocal full_count
            calls.append((profiles,seed,model_hash(model)))
            if profiles:
                value=pair()
                for row in value['episodes']:row.update(side='left',opponent=profiles[0])
                return value
            counts={p:20 for p in VIDEO_ORDER}
            if seed==10001:
                full_count+=1
                if full_count==1:counts.update(L8=19,**{'L8+serve':18})
                if full_count==2:counts['L8+serve']=19
            if seed==20001:counts['L3']=19
            value=evaluation(counts)
            for row in value['episodes']:row['side']='left'
            return value
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);group=root/'group';group.mkdir();torch.manual_seed(11)
            manifest=dict(device='cuda',evaluation_mode='cuda_stage_pairs',require_all_stage_gates=True,
                group=str(group),initial_model_sha256=model_hash(build_model(cfg.to_dict())),mastery_settings=gate,
                goal=dict(required_win_rate=1.,step_budget=None),jobs=[dict(output=str(root/'output'),
                    config=cfg.to_dict(),env_config=ecfg.to_dict())])
            with mock.patch('envs.pikachu_volleyball.duckll_cuda.CudaMasteryDuckLLBatch',RecordingEnv),contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(run_training(manifest,evaluator=evaluator,max_updates_for_test=17),0)
            out=root/'output';s=json.loads((out/'status.json').read_text())
            self.assertEqual(s['global_step'],16*8)
            self.assertEqual(s['confirmation_attempts'],2)
            self.assertEqual(s['environment_training']['evaluation_curriculum']['passed_stages'],list(VIDEO_ORDER))
            repairs=[json.loads(x) for x in (out/'repair_transitions.jsonl').read_text().splitlines()]
            self.assertEqual([r['repair_target'] for r in repairs],['L8','L8+serve','L3'])
            self.assertEqual(repairs[-1]['reason'],'confirmation_failure')
            self.assertEqual(training_targets,['L8']*2+['L8+serve']*2+['L3']*2)
            for i,(profiles,seed,digest) in enumerate(calls):
                if profiles and (profiles[0] in ['L8+serve','L8','L3']) and i+1<len(calls) and calls[i+1][0] is None:
                    self.assertEqual(digest,calls[i+1][2])
            self.assertTrue((out/'best_duckll260.json').exists());self.assertTrue((out/'final_duckll260.json').exists())


if __name__=='__main__':unittest.main()
