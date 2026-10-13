"""Checkpoint format and atomic writes; old dictionary/state keys are preserved."""
import time
from pathlib import Path
import json
import torch
from configs.schema import CLEANRL_COMMIT, REFERENCE_COMMIT
def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False,
                                    allow_nan=False), encoding="utf-8")
    # Windows readers may briefly omit FILE_SHARE_DELETE while polling status.
    for attempt in range(12):
        try:
            temporary.replace(path)
            break
        except PermissionError:
            if attempt == 11:
                raise
            time.sleep(min(.01 * 2**attempt, .25))


def save_checkpoint(path, agent, config, env_config, global_step, iteration, metrics, training_state=None):
    torch.save(dict(algorithm=config.algorithm, model_state_dict=agent.model.state_dict(),
        optimizer_state_dict=agent.optimizer.state_dict(),
        config=config.to_dict(), env_config=env_config.to_dict(),
        global_step=global_step, iteration=iteration, eval=metrics,
        reference_commit=CLEANRL_COMMIT if config.algorithm == "ppo" else REFERENCE_COMMIT,
        scope=(f"QWOP {env_config.qwop_backend}, original float64 Box2D and corrected atlas geometry" if env_config.game == "qwop"
               else "rendering-free SWF-equation training; not an engine record"),
        training_state=training_state), path)



def load_checkpoint(path,device="cpu"):
    return torch.load(path,map_location=device,weights_only=False)
