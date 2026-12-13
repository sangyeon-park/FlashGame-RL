"""Gamma1 full-sized PPO smoke test and fail-closed successor launch gates."""
import copy
import json
from pathlib import Path
import tempfile
import importlib.util
import unittest
from unittest import mock

import torch

from experiments.pikachu.queue_followup import readiness, validate_pair, worker, write


class FollowupGateTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        root = Path(self.folder.name)
        self.group, self.output = root/'previous', root/'output'
        self.group.mkdir(); self.output.mkdir()
        self.previous = dict(group=str(self.group), initial_model_sha256='same',
            final_audit_matches=260, jobs=[dict(output=str(self.output),
            config=dict(gamma=.99, seed=7, gae_lambda=.95), env_config=dict(frame_penalty=.01),
            requested_total_timesteps=30000000)])
        write(self.group/'manifest.json', self.previous)
        write(self.group/'dispatch.json', dict(launcher_pid=42, created=1, command=['python']))
        write(self.group/'launch_status.json', dict(state='completed', exit_code=0,
            launcher_pid=42, manifest=str(self.group/'manifest.json')))
        self.study = dict(state='completed', final_audits={
            name:dict(matches=260) for name in ('best', 'final')})
        write(self.group/'study_status.json', self.study)
        write(self.output/'status.json', dict(state='completed', global_step=100))
        for name in ('best', 'final'):
            (self.output/(name+'.pt')).touch()
            write(self.output/(name+'_duckll260.json'), dict(
                checkpoint=str(self.output/(name+'.pt')), checkpoint_global_step=100,
                evaluation=dict(matches=260, wins=1, losses=2, timeouts=257)))
        self.successor = copy.deepcopy(self.previous)
        self.successor.update(group=str(root/'next'), baseline=str(self.output), fresh_only=True,
            depends_on_manifest=str(self.group/'manifest.json'))
        self.successor['jobs'][0].update(output=str(root/'new_output'))
        self.successor['jobs'][0]['config']['gamma'] = 1.

    def gate(self, alive=False):
        return readiness(self.previous, lambda _: 'alive' if alive else 'exited')[0]

    def test_requires_successful_exit_and_both_full_audits(self):
        self.assertEqual(self.gate(), 'ready')
        self.assertEqual(self.gate(alive=True), 'waiting')
        (self.output/'best_duckll260.json').unlink()
        self.assertEqual(self.gate(), 'blocked')

    def test_training_completed_does_not_skip_final_audit(self):
        write(self.group/'study_status.json', dict(state='final_audit'))
        self.assertEqual(self.gate(alive=True), 'waiting')
        self.assertEqual(self.gate(), 'blocked')

    def test_failure_or_bad_identity_never_dispatches(self):
        write(self.group/'launch_status.json', dict(state='failed', exit_code=1,
            launcher_pid=42, manifest=str(self.group/'manifest.json')))
        self.assertEqual(self.gate(alive=True), 'blocked')
        self.assertEqual(readiness(self.previous, lambda _: 'identity_mismatch')[0], 'blocked')

    def test_partial_audit_or_wrong_checkpoint_blocks(self):
        path = self.output/'final_duckll260.json'
        audit = json.loads(path.read_text())
        audit['checkpoint_global_step'] = 99
        write(path, audit)
        self.assertEqual(self.gate(), 'blocked')
        audit['checkpoint_global_step'] = 100
        audit['evaluation']['matches'] = 26
        write(path, audit)
        self.assertEqual(self.gate(), 'blocked')

    def test_exactly_one_config_difference_and_identical_initialization(self):
        self.assertEqual(validate_pair(self.successor), self.previous)
        for section, key, value in (('config', 'seed', 8), ('config', 'gae_lambda', 1.),
                                    ('env_config', 'frame_penalty', 0.)):
            changed = copy.deepcopy(self.successor)
            changed['jobs'][0][section][key] = value
            with self.assertRaises(RuntimeError): validate_pair(changed)
        changed = copy.deepcopy(self.successor)
        changed['initial_model_sha256'] = 'other'
        with self.assertRaises(RuntimeError): validate_pair(changed)

    def test_queue_dispatch_claim_is_exclusive(self):
        claim = self.group/'queue_launch_claim.json'
        with claim.open('x') as handle: handle.write('{}')
        with self.assertRaises(FileExistsError): claim.open('x')

    def queued_pointer(self):
        group = Path(self.successor['group'])
        group.mkdir()
        write(group/'manifest.json', self.successor)
        pointer = dict(group=str(group), output=self.successor['jobs'][0]['output'],
                       manifest=str(group/'manifest.json'))
        path = group/'prepared_pointer.json'
        write(path, pointer)
        return group, path

    @unittest.skipUnless(importlib.util.find_spec('win32job'), 'pywin32 is required (Windows-only launcher path)')
    def test_worker_dispatches_once_and_refuses_second_worker(self):
        group, pointer = self.queued_pointer()
        def dispatch(_): write(group/'dispatch.json', dict(launcher_pid=123))
        with mock.patch('win32job.IsProcessInJob', return_value=False), \
                mock.patch('experiments.pikachu.launch.launch', side_effect=dispatch) as launch:
            self.assertEqual(worker(pointer), 0)
            self.assertEqual(json.loads((group/'queue_status.json').read_text())['state'], 'launched')
            with self.assertRaises(FileExistsError): worker(pointer)
            launch.assert_called_once_with(pointer)

    @unittest.skipUnless(importlib.util.find_spec('win32job'), 'pywin32 is required (Windows-only launcher path)')
    def test_cancellation_exits_without_dispatch(self):
        group, pointer = self.queued_pointer()
        write(group/'cancel_queued.json', dict(reason='test cancellation'))
        with mock.patch('win32job.IsProcessInJob', return_value=False), \
                mock.patch('experiments.pikachu.launch.launch') as launch:
            self.assertEqual(worker(pointer), 1)
            launch.assert_not_called()
        self.assertEqual(json.loads((group/'queue_status.json').read_text())['state'], 'cancelled')


class GammaOnePPOTests(unittest.TestCase):
    def test_actual_128_by32_rollout_and64_updates_are_finite(self):
        from algorithms.ppo import PPOAgent
        from configs.schema import PPOConfig
        from envs.pikachu_volleyball.config import PikachuConfig
        from envs.registry import make_tensor_env
        torch.set_num_threads(1); torch.manual_seed(7)
        cfg = PPOConfig(model='pikachu_right_court', observation_dim=36, action_dim=18,
            hidden_size=512, num_envs=128, num_steps=32, num_minibatches=32, update_epochs=2,
            learning_rate=.0001, gamma=1., gae_lambda=.95, seed=7)
        envcfg = PikachuConfig(opponent='duckll13', learner_side='right',
            eval_learner_side='right', duckll_sampling='eval_elimination',
            random_ball_x=True, own_court_penalty=0., frame_penalty=.01)
        agent = PPOAgent(cfg, 'cpu')
        env = make_tensor_env(envcfg.game, cfg.num_envs, config=envcfg, seed=cfg.seed)
        try:
            obs = env.reset(seed=7)
            for step in range(cfg.num_steps):
                result = env.step(agent.act(step, obs))
                agent.record_outcomes(step, result.rewards, result.terminated,
                    result.truncated, result.final_obs)
                obs = result.obs
            returns = agent.compute_returns(obs)
            agent.learn(returns)
            self.assertTrue(all(torch.isfinite(p).all() for p in agent.model.parameters()))
            self.assertTrue(all(int(state['step']) == 64 for state in agent.optimizer.state.values()))
            self.assertEqual(env.training_metadata()['reward_statistics']['court_penalty_sum'], 0.)
        finally:
            env.close()


if __name__ == '__main__':
    unittest.main()
