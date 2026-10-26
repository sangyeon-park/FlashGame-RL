"""Prepare the authorized single-variable gamma1 follow-up, without launching."""
from experiments.pikachu.right_duckll import prepare


if __name__=='__main__':
    prepare(frame_penalty=.01,own_court_penalty=0.,seed=7,rollout_shape=(128,32),
        duckll_sampling='eval_elimination',gamma=1.)
