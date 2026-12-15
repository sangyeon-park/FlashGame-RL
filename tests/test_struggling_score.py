
from runtime.paths import PROJECT_ROOT, resource_path
import unittest
from unittest import mock

import numpy as np
import torch

from configs.schema import EnvConfig
from envs.struggling.env import VectorStrugglingEnv
from games.struggling.simulator.score import CoinScore
from tools.benchmark.replay_struggling import parse_scores, supply_coins


class ScoreTests(unittest.TestCase):
    def test_gold_silver_and_native_bonus_increment_limit(self):
        for level,expected in ((0,150),(5,225),(6,20)):
            with self.subTest(level=level):
                score=CoinScore(1,1)
                score.column_x[0,0]=250.
                score.items[0,0,0]=32
                score.remaining[0,0]=1
                score.collect(np.array([365.]),np.array([0]),np.array([0.]),np.array([level]))
                self.assertEqual(score.scores[0],expected)
                self.assertEqual(score.remaining[0,0],-1)
                score.collect(np.array([365.]),np.array([0]),np.array([0.]),np.array([level]))
                self.assertEqual(score.scores[0],expected)  # Eaten coin cannot score twice.
        score=CoinScore(1,1)
        score.column_x[0,0]=250.
        score.items[0,0,0]=132
        score.collect(np.array([365.]),np.array([0]),np.array([0.]),np.array([0]))
        self.assertEqual(score.scores[0],5)

    def test_original_coin_layouts_replace_the_simulator_draw(self):
        coins,scores=parse_scores(["REPLAY_COINS,10,3,32:133;;20","REPLAY_COINS,20,0,","REPLAY_SCORE,11,50"])
        self.assertEqual(coins,[[[32,133],[],[20]],[]])
        self.assertEqual(scores,{11:50})
        score=CoinScore(1,1)
        supply_coins(score,coins)
        score.queue_pattern(0,[2,2,2])
        self.assertEqual(score.pending[0],coins[0])
        self.assertEqual(score.remaining[0,score.group[0]],2)

    def test_terminal_score_is_preserved_before_individual_autoreset(self):
        config=EnvConfig(.01,-1.,"divide_100","float64",None,20,1,game="struggling")
        env=VectorStrugglingEnv(2,config,seed=1)
        env.coin_score.scores[:]=[123,456]
        env.character[0],env.y[0],env.dy[0]=2,471.,-21.
        result=env.step(np.zeros(2,dtype=int))
        self.assertEqual(result.terminated.tolist(),[True,False])
        self.assertEqual(result.episode_score.tolist(),[123,456])
        self.assertEqual(env.coin_score.scores.tolist(),[0,456])

    def test_coin_tracking_preserves_terrain_policy_rng_observations_and_rewards(self):
        config=EnvConfig(.01,-1.,"divide_100","float64",None,20,1,game="struggling")
        tracked=VectorStrugglingEnv(2,config,seed=3)
        disabled=VectorStrugglingEnv(2,config,seed=3)
        rng=np.random.default_rng(7)
        torch_state=torch.get_rng_state().clone()
        with mock.patch.object(disabled.coin_score,"queue_pattern"), \
             mock.patch.object(disabled.coin_score,"spawn"), \
             mock.patch.object(disabled.coin_score,"collect"):
            for _ in range(200):
                actions=rng.integers(2,size=2)
                a,b=tracked.step(actions),disabled.step(actions)
                for field in ("obs","rewards","terminated","truncated","episode_distance"):
                    torch.testing.assert_close(getattr(a,field),getattr(b,field),rtol=0,atol=0)
        self.assertEqual(tracked.rng.bit_generator.state,disabled.rng.bit_generator.state)
        self.assertTrue(torch.equal(torch_state,torch.get_rng_state()))


if __name__=="__main__":
    unittest.main()
