"""Training uses evaluation physics/bots, isolated partial resets and PPO terminals."""
import tempfile
from pathlib import Path
import unittest
from unittest import mock
import torch
import flashgame_rl
from configs.schema import PPOConfig
from envs.pikachu_volleyball.config import PikachuConfig
from games.pikachu_volleyball.runtime import NodeSimulator


class NodeSimulator(NodeSimulator):
    """Replies with observations as nested lists, so assertEqual can compare whole replies."""
    def call(self, **message):
        result = super().call(**message)
        if isinstance(result, dict) and 'observations' in result:
            result['observations'] = result['observations'].tolist()
        return result


class DuckLLTrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls): torch.set_num_threads(1)

    def test_training_protocol_matches_evaluation_and_partial_reset_preserves_other_world(self):
        training = NodeSimulator(2,1800,module='duckll_rallies.mjs')
        reference = NodeSimulator(2,1800,module='duckll_matches.mjs',
            options=dict(profiles=['L10+serve','L8+serve'],winning_score=1))
        try:
            reset=dict(seeds=[13,27],sides=[0,1],serves=[1,0])
            a=training.call(op='reset',indices=[0,1],profiles=['L10+serve','L8+serve'],**reset)
            b=reference.call(op='reset',**reset)
            self.assertEqual(a,b)
            for frame in range(140):
                actions=[frame%18,frame*7%18]
                a=training.call(op='step',actions=actions)
                b=reference.call(op='step',actions=actions)
                self.assertEqual(a,b)
            prior=a
            a=training.call(op='reset',indices=[0],profiles=['L0'],seeds=[99],sides=[1],serves=[1])
            for key in ['observations','matches']: self.assertEqual(a[key][1],prior[key][1])
            for frame in range(30):
                a=training.call(op='step',actions=[3,frame%18])
                b=reference.call(op='step',actions=[0,frame%18])
                for key in ['observations','matches']: self.assertEqual(a[key][1],b[key][1])
        finally: training.close();reference.close()

    def test_timeout_terminal_reward_and_reset(self):
        env=flashgame_rl.make_tensor_env('pikachu-volleyball',4,
            config=PikachuConfig(opponent='duckll13',max_rally_frames=1),seed=1)
        try:
            obs=env.reset(seed=1)
            result=env.step(torch.zeros(4,dtype=torch.long))
            torch.testing.assert_close(result.rewards,-torch.ones(4))
            self.assertTrue(result.terminated.all())
            self.assertTrue(result.task_timeouts.all())
            self.assertFalse(result.truncated.any())
            self.assertFalse(torch.equal(result.obs,result.final_obs))
            torch.testing.assert_close(result.obs[:,-1],-obs[:,-1])
            self.assertEqual(sum(v['timeouts'] for v in env.training_metadata()['rally_outcomes'].values()),4)
        finally: env.close()

    def test_continued_rallies_match_full_match_frame_for_frame(self):
        training=NodeSimulator(2,1800,module='duckll_rallies.mjs')
        reference=NodeSimulator(2,1800,module='duckll_matches.mjs',
            options=dict(profiles=['L4','L10+serve'],winning_score=15))
        points=[0,0]
        try:
            reset=dict(seeds=[13,27],sides=[0,1],serves=[1,0])
            a=training.call(op='reset',indices=[0,1],profiles=['L4','L10+serve'],**reset)
            b=reference.call(op='reset',**reset)
            self.assertEqual(a['observations'],b['observations'])
            previous_scores=[[0,0],[0,0]]
            for frame in range(5000):
                actions=[frame%18,frame*7%18]
                a=training.call(op='step',actions=actions)
                b=reference.call(op='step',actions=actions)
                continuation=[]
                for i in range(2):
                    if a['matches'][i]['done'] and b['matches'][i]['scores']!=previous_scores[i]:
                        winner=a['matches'][i]['winner']
                        self.assertGreaterEqual(winner,0)
                        self.assertEqual(b['matches'][i]['scores'][winner],previous_scores[i][winner]+1)
                        points[i]+=1
                        if not b['matches'][i]['done']: continuation.append(i)
                    previous_scores[i]=b['matches'][i]['scores'][:]
                if continuation: a=training.call(op='continue',indices=continuation)
                self.assertEqual(a['observations'],b['observations'])
                if all(v['done'] for v in b['matches']): break
            self.assertTrue(all(v['done'] for v in b['matches']))
            self.assertTrue(all(v>=15 for v in points))
        finally: training.close();reference.close()

    def test_match_training_point_terminal_keeps_court_and_match_end_switches(self):
        env=flashgame_rl.make_tensor_env('pikachu-volleyball',2,
            config=PikachuConfig(opponent='duckll13',duckll_match_training=True),seed=1)
        try:
            obs=env.reset(seed=1)
            initial_sides=env.sides.copy();initial_profiles=env.assigned[:]
            for _ in range(1800):
                result=env.step(torch.zeros(2,dtype=torch.long))
                if result.terminated.any(): break
            self.assertTrue(result.terminated.any())
            self.assertFalse(result.truncated.any())
            self.assertTrue((result.rewards[result.terminated].abs()==1).all())
            self.assertEqual(env.sides.tolist(),initial_sides.tolist())
            self.assertEqual(env.assigned,initial_profiles)
            self.assertGreater(int(env.match_scores.sum()),0)
            # Force the same real engine's next point to finish each match.
            env.match_scores[:]=14
            switched=torch.zeros(2,dtype=torch.bool)
            for _ in range(1800):
                result=env.step(torch.zeros(2,dtype=torch.long))
                switched |= torch.from_numpy(env.sides!=initial_sides)
                if switched.all(): break
            self.assertTrue(switched.all())
            env.reset(seed=1)
            torch.testing.assert_close(env.reset(seed=1),obs)
            self.assertEqual(env.match_scores.sum(),0)
        finally: env.close()

    def test_match_training_timeout_starts_new_match(self):
        env=flashgame_rl.make_tensor_env('pikachu-volleyball',2,
            config=PikachuConfig(opponent='duckll13',duckll_match_training=True,max_rally_frames=1),seed=1)
        try:
            obs=env.reset(seed=1)
            result=env.step(torch.zeros(2,dtype=torch.long))
            self.assertTrue(result.task_timeouts.all())
            torch.testing.assert_close(result.rewards,-torch.ones(2))
            torch.testing.assert_close(result.obs[:,-1],-obs[:,-1])
            self.assertEqual(env.match_scores.sum(),0)
        finally: env.close()

    def test_curriculum_requires_both_courts_and_rehearses_previous_profiles(self):
        env=flashgame_rl.make_tensor_env('pikachu-volleyball',4,
            config=PikachuConfig(opponent='duckll13',duckll_sampling='curriculum'),seed=7)
        try:
            env.reset(seed=7)
            env.recent['L0',0].extend([True]*100)
            for _ in range(20): env._choose_profile()
            self.assertEqual(env.frontier,0)
            env.recent['L0',1].extend([True]*49)
            env._choose_profile()
            self.assertEqual(env.frontier,0)
            env.recent['L0',1].append(True)
            env._choose_profile()
            self.assertEqual(env.frontier,1)
            draws=[env._choose_profile() for _ in range(3000)]
            self.assertGreater(draws.count('L1'),1700)
            self.assertGreater(draws.count('L0'),600)
            self.assertIn('L10',draws)
            self.assertEqual(env.frontier,1)
        finally: env.close()

    def test_real_ppo_checkpoint_and_evaluation(self):
        from training.extensions import train
        config=PPOConfig(observation_dim=36,action_dim=18,hidden_size=16,
                         num_envs=4,num_steps=8,num_minibatches=2,update_epochs=1,eval_interval=1)
        env_config=PikachuConfig(opponent='duckll13',max_rally_frames=12,
            duckll_match_training=True,eval_batch_profiles=True,eval_max_steps=12,eval_episodes=2)
        with tempfile.TemporaryDirectory() as folder:
            output=Path(folder)/'duckll'
            result=train(config,env_config,64,output)
            saved=torch.load(output/'final.pt',weights_only=False)
            self.assertEqual(saved['env_config']['opponent'],'duckll13')
            self.assertTrue(saved['env_config']['duckll_match_training'])
            self.assertEqual(result['global_step'],64)
            self.assertEqual(result['environment_training']['physical_worlds'],4)
            self.assertEqual(result['final_eval']['matches'],26)

    def test_rehearsal_emphasizes_regressed_court_without_dropping_other_profiles(self):
        env=flashgame_rl.make_tensor_env('pikachu-volleyball',4,
            config=PikachuConfig(opponent='duckll13',duckll_sampling='curriculum_rehearsal'),seed=7)
        try:
            env.reset(seed=7)
            env.raw.frontier=3
            for p in ['L0','L1','L2']:
                for side in (0,1):env.recent[p,side].extend([True]*100)
            env.recent['L2',1].clear();env.recent['L2',1].extend([False]*100)
            draws=[env._choose_profile() for _ in range(5000)]
            self.assertGreater(draws.count('L3'),3000)
            self.assertGreater(draws.count('L2'),900)
            self.assertLess(draws.count('L0'),180)
            for profile in env.profiles:self.assertIn(profile,draws)
            self.assertEqual(env.frontier,3)
        finally:env.close()

    def test_winner_rewards_and_right_action_reflection(self):
        env=flashgame_rl.make_tensor_env('pikachu-volleyball',4,
            config=PikachuConfig(opponent='duckll13'),seed=7)
        try:
            env.reset(seed=7)
            call=env.runtime.call
            sent=[]
            def controlled(**message):
                result=call(**message)
                if message['op']=='step':
                    sent.extend(message['actions'])
                    for i,m in enumerate(result['matches']):
                        m.update(done=True,winner=0 if i<2 else 1,timeout=False)
                return result
            with mock.patch.object(env.runtime,'call',side_effect=controlled):
                result=env.step(torch.full((4,),3,dtype=torch.long))
            self.assertEqual(sent,[3,4,3,4])
            torch.testing.assert_close(result.rewards,torch.tensor([1.,-1.,-1.,1.]))
            self.assertTrue(result.terminated.all())
        finally: env.close()


if __name__=='__main__': unittest.main()
