"""AdamW, legacy Adam or PSGD Kron with configurable weight decay.

Reference: roger-creus/stable-deep-rl-at-scale, commit
5018636839caaf94be46c52e1e7f0ae2916d480a, src/utils/utils.py.
"""

from runtime.paths import PROJECT_ROOT, resource_path

import inspect
import os
from types import FunctionType

import torch

KRON_LEARNING_RATE_NOTICE = (
    "The Kron optimizer is generally recommended to use one-third of the learning "
    "rate used for the standard Adam optimizer. Please keep this in mind."
)


def create_optimizer(parameters, config):
    if config.optimizer == "adamw":
        parameters = list(parameters)
        groups = [
            {"params": [p for p in parameters if p.ndim >= 2],
             "weight_decay": config.weight_decay},
            {"params": [p for p in parameters if p.ndim < 2],
             "weight_decay": 0.0},
        ]
        return torch.optim.AdamW(groups, lr=config.learning_rate,
                                 eps=getattr(config, "adam_eps", 1e-8),
                                 weight_decay=config.weight_decay)
    if config.optimizer == "adam":
        return torch.optim.Adam(parameters, lr=config.learning_rate,
                                eps=getattr(config, "adam_eps", 1e-8),
                                weight_decay=config.weight_decay)
    if config.optimizer != "kron":
        raise ValueError(f"Unknown optimizer: {config.optimizer}")
    try:
        import opt_einsum  # Required to avoid enormous eager einsum intermediates.
        from kron_torch import Kron
        from kron_torch import kron as kron_module
    except ImportError as error:
        raise RuntimeError(
            "Kron requires kron-torch and opt-einsum. Install them in your Python environment with: "
            "python -m pip install --no-deps -r RL/requirements-kron.txt"
        ) from error
    if os.name != "nt":
        return Kron(parameters, lr=config.learning_rate, weight_decay=config.weight_decay)

    # Bind the original step to a private namespace of unwrapped kernels.
    # force_eager still enters Dynamo and repeated set_stance contexts leak
    # None references on the supported Python 3.10 / torch 2.7.1 combination.
    # Do not mutate torch or the installed kron_torch module globally.
    eager_globals = dict(vars(kron_module))
    for name in ("_balance_Q", "_update_precond", "_precond_grad", "_clip_update_rms"):
        eager_globals[name] = inspect.unwrap(getattr(kron_module, name))
    original_step = inspect.unwrap(Kron.step)
    eager_step = FunctionType(original_step.__code__, eager_globals,
                              original_step.__name__, original_step.__defaults__,
                              original_step.__closure__)
    eager_step.__kwdefaults__ = original_step.__kwdefaults__

    class WindowsEagerKron(Kron):
        step = torch.no_grad()(eager_step)

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self._use_eager_schedule()

        def _use_eager_schedule(self):
            for group in self.param_groups:
                schedule = group["preconditioner_update_probability"]
                if isinstance(schedule, kron_module.ProbScheduler):
                    schedule._compiled = False

        def load_state_dict(self, state_dict):
            result = super().load_state_dict(state_dict)
            # ProbScheduler.__reduce__ reconstructs a compiled scheduler when
            # loading an old checkpoint. Keep restored schedules eager too.
            self._use_eager_schedule()
            return result

    return WindowsEagerKron(parameters, lr=config.learning_rate,
                            weight_decay=config.weight_decay)


def print_optimizer_notice(config):
    if config.optimizer == "kron":
        print(KRON_LEARNING_RATE_NOTICE, flush=True)
