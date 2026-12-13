import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

from configs.schema import PPOConfig,EnvConfig
from experiments.qwop.html import speed_campaign


class SpeedCampaignTest(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name);self.campaign=self.root/'campaign';self.campaign.mkdir()
        self.baseline=self.root/'baseline';self.baseline.mkdir()
        self.config=PPOConfig(hidden_size=512,layer_norm=True,observation_dim=253,action_dim=16)
        self.env=EnvConfig(alive_reward=.01,death_reward=-5.,observation_mode='divide_100',
                           physics_dtype='float64',max_episode_steps=7500,eval_max_steps=7500,
                           eval_episodes=1,game='qwop',qwop_reward_mode='run',qwop_run_target_speed=2.5)
        (self.baseline/'config.json').write_text(json.dumps(dict(config=self.config.to_dict(),env_config=self.env.to_dict())))
        (self.campaign/'campaign.json').write_text(json.dumps(dict(baseline=str(self.baseline),deadline_unix=time.time()+1000)))

    def test_only_requested_target_changes_and_duplicate_refused(self):
        with patch.object(speed_campaign,'PROJECT_ROOT',self.root),patch('runtime.snapshot.freeze_sources',return_value={'f':'hash'}):
            path=speed_campaign.prepare(self.campaign,'v30',env_changes={'qwop_run_target_speed':3.})
            manifest=json.loads(path.read_text());job=manifest['jobs'][0]
            self.assertEqual(job['config'],self.config.to_dict())
            changed=dict(self.env.to_dict(),qwop_run_target_speed=3.)
            self.assertEqual(job['env_config'],changed)
            self.assertTrue(manifest['fresh_only'])
            self.assertEqual({p.name for p in Path(job['output']).iterdir()},{'run_support'})
            with self.assertRaises(ValueError):speed_campaign.prepare(self.campaign,'v30')

    def test_expired_campaign_cannot_prepare_a_trial(self):
        (self.campaign/'campaign.json').write_text(json.dumps(dict(baseline=str(self.baseline),deadline_unix=time.time()-1)))
        with self.assertRaises(ValueError):speed_campaign.prepare(self.campaign,'expired')
        self.assertFalse((self.campaign/'expired').exists())

    def test_requested_device_date_and_rollout_changes_are_saved(self):
        study=json.loads((self.campaign/'campaign.json').read_text())
        study['run_date']='20261016'
        (self.campaign/'campaign.json').write_text(json.dumps(study))
        changes=dict(num_envs=4,num_steps=128,num_minibatches=4,update_epochs=4)
        with patch.object(speed_campaign,'PROJECT_ROOT',self.root),patch('runtime.snapshot.freeze_sources',return_value={}):
            path=speed_campaign.prepare(self.campaign,'cleanrl_rollout',config_changes=changes,device='cuda')
        job=json.loads(path.read_text())['jobs'][0]
        self.assertEqual(job['device'],'cuda')
        self.assertIn('20261016',Path(job['output']).name)
        self.assertEqual(job['config']['num_envs']*job['config']['num_steps'],512)
        self.assertEqual(job['env_config'],self.env.to_dict())
        for key,value in self.config.to_dict().items():
            self.assertEqual(job['config'][key],changes.get(key,value))

    def test_invalid_device_rejected_before_creating_output(self):
        with self.assertRaisesRegex(ValueError,'device'):
            speed_campaign.prepare(self.campaign,'baddevice',device='other')
        self.assertFalse((self.campaign/'baddevice').exists())

    def test_checkpoint_input_is_rejected_before_environment_creation(self):
        with patch('algorithms.registry.make_algorithm') as factory:
            with self.assertRaisesRegex(ValueError,'From scratch only'):
                speed_campaign.pipeline(dict(fresh_only=True,resume='old.pt'))
            factory.assert_not_called()


if __name__=='__main__':unittest.main()
