"""Fresh128x32 right-court PPO: global nonterminal cost .01, no court cost."""
from experiments.pikachu.right_duckll import prepare


if __name__=='__main__':
    prepare(frame_penalty=.01,own_court_penalty=0.,seed=7,rollout_shape=(128,32),
        duckll_sampling='eval_elimination')
