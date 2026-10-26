"""User-requested128 environments x32steps; .01 cost and all other task rules retained."""
from experiments.pikachu.right_duckll import prepare


if __name__=='__main__':
    prepare(own_court_penalty=.01,seed=5,rollout_shape=(128,32))
