"""Reproducibility and interrupted-save regressions for the generic PPO path."""
import contextlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch

from configs.schema import PPOConfig
from envs.pikachu_volleyball.config import PikachuConfig
from training.checkpoints import atomic_torch_save


class PipelineAuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls): torch.set_num_threads(1)

    def test_failed_checkpoint_write_preserves_previous_file(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'latest.pt'
            atomic_torch_save({'step':1},path)
            def failed_save(value,temporary):
                Path(temporary).write_bytes(b'incomplete checkpoint')
                raise OSError('simulated disk write failure')
            with mock.patch('training.checkpoints.torch.save',side_effect=failed_save):
                with self.assertRaisesRegex(OSError,'simulated disk'):
                    atomic_torch_save({'step':2},path)
            self.assertEqual(torch.load(path,weights_only=False),{'step':1})
            self.assertFalse(path.with_suffix('.pt.tmp').exists())

    def test_checkpoint_read_during_save_sees_previous_complete_file(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'latest.pt'
            atomic_torch_save({'step':1},path)
            original=torch.save
            def observed_save(value,temporary):
                self.assertEqual(torch.load(path,weights_only=False),{'step':1})
                original(value,temporary)
                self.assertEqual(torch.load(path,weights_only=False),{'step':1})
            with mock.patch('training.checkpoints.torch.save',side_effect=observed_save):
                atomic_torch_save({'step':2},path)
            self.assertEqual(torch.load(path,weights_only=False),{'step':2})

    def test_generic_ppo_seed_controls_minibatch_shuffle(self):
        from training.extensions import train
        config=PPOConfig(observation_dim=36,action_dim=18,hidden_size=16,
            num_envs=4,num_steps=8,num_minibatches=2,update_epochs=2,eval_interval=2,seed=7)
        env=PikachuConfig(opponent='duckll13',duckll_match_training=True,max_rally_frames=12)
        checkpoints=[]
        with tempfile.TemporaryDirectory() as directory:
            for unrelated_seed in (11,999):
                np.random.seed(unrelated_seed)
                output=Path(directory)/str(unrelated_seed)
                with contextlib.redirect_stdout(io.StringIO()),mock.patch(
                    'envs.pikachu_volleyball.evaluate.evaluate',return_value={'ep_return':0.,'selection_score':0.}):
                    train(config,env,64,output)
                checkpoints.append(torch.load(output/'final.pt',weights_only=False))
        self.assertEqual(checkpoints[0]['global_step'],64)
        for key,value in checkpoints[0]['model_state_dict'].items():
            torch.testing.assert_close(value,checkpoints[1]['model_state_dict'][key],rtol=0,atol=0)


if __name__=='__main__': unittest.main()
