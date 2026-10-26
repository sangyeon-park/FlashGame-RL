"""Prepare (not launch)128x32 PPO with evaluation-driven opponent elimination."""
from experiments.pikachu.right_duckll import prepare


if __name__=='__main__':
    prepare(own_court_penalty=.01,seed=6,rollout_shape=(128,32),duckll_sampling='eval_elimination')
