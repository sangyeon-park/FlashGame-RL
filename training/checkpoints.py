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


def atomic_torch_save(value, path):
    """Readers see either the previous complete checkpoint or the new one."""
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    try:
        torch.save(value, temporary)
        for attempt in range(12):
            try:
                temporary.replace(path)
                break
            except PermissionError:
                if attempt == 11: raise
                time.sleep(min(.01 * 2**attempt, .25))
    finally:
        temporary.unlink(missing_ok=True)


def save_checkpoint(path, agent, config, env_config, global_step, iteration, metrics, training_state=None):
    atomic_torch_save(dict(algorithm=config.algorithm, model_state_dict=agent.model.state_dict(),
        optimizer_state_dict=agent.optimizer.state_dict(),
        config=config.to_dict(), env_config=env_config.to_dict(),
        global_step=global_step, iteration=iteration, eval=metrics,
        reference_commit=CLEANRL_COMMIT if config.algorithm == "ppo" else REFERENCE_COMMIT,
        scope=(f"QWOP {env_config.qwop_backend}, original float64 Box2D and corrected atlas geometry" if env_config.game == "qwop"
               else "rendering-free SWF-equation training; not an engine record"),
        training_state=training_state), path)



def load_checkpoint(path,device="cpu"):
    return torch.load(path,map_location=device,weights_only=False)


def checkpoint_env_config(checkpoint):
    """Restore the saved policy input ABI, including pre-projection QWOP runs."""
    values = dict(checkpoint['env_config'])
    if values.get('game') == 'pikachu-volleyball' and values.get('policy_frame') != 'canonical_left_v1':
        raise ValueError('Pikachu checkpoint lacks the canonical_left_v1 policy frame; '
                         'legacy absolute-coordinate weights cannot be evaluated with canonical inputs/actions')
    # Ignore obsolete optional fields in historical built-in checkpoint metadata.
    if values.get('game', 'walk-the-stork') in ('walk-the-stork', 'struggling', 'qwop'):
        from dataclasses import fields
        from configs.schema import EnvConfig
        allowed = {field.name for field in fields(EnvConfig)}
        values = {key: value for key, value in values.items() if key in allowed}
    if values.get('game') == 'qwop' and values.get('qwop_observation_features') is None:
        from envs.qwop.html.state import NATIVE_FEATURES, feature_names, observation_dim
        dimension = checkpoint['config'].get('observation_dim', 288)
        if dimension == 288:
            values['qwop_observation_features'] = NATIVE_FEATURES
        elif dimension == observation_dim():
            values['qwop_observation_features'] = feature_names()
        else:
            raise ValueError('Checkpoint lacks the QWOP observation schema for its input dimension')
    from envs.registry import resolve_config
    return resolve_config(values.get('game','walk-the-stork'),values)
