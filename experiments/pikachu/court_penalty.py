"""One fresh30m right-DuckLL experiment with nonterminal own-court cost .01."""
from experiments.pikachu.right_duckll import prepare


if __name__ == '__main__':
    prepare(own_court_penalty=.01,seed=4)
