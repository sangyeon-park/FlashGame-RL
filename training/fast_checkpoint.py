"""An additional checkpoint for the fastest fully successful QWOP evaluation."""
import math
from pathlib import Path
import json
from training.checkpoints import write_json


def fast_finish_time(metrics):
    if not metrics or metrics.get('clear_rate') != 1.0:
        return None
    if not metrics.get('terminated') or metrics.get('truncated'):
        return None
    seconds = metrics.get('finish_time_seconds')
    if not isinstance(seconds, (int, float)) or not math.isfinite(seconds) or seconds <= 0:
        return None
    episodes = metrics.get('episodes', [])
    if any(not e.get('success') or not e.get('terminated') or e.get('truncated')
           or e.get('finish_time_seconds') is None for e in episodes):
        return None
    return float(seconds)


def save_fast_checkpoint(output, metrics, global_step, save):
    """Strictly faster wins; ties keep the previous model. save receives its path."""
    seconds = fast_finish_time(metrics)
    if seconds is None:
        return False
    output = Path(output)
    metadata = output / 'best_fast.json'
    previous = json.loads(metadata.read_text(encoding='utf8')) if metadata.exists() else None
    if previous and (output / 'best_fast.pt').exists() and seconds >= previous['finish_time_seconds']:
        return False
    target = output / 'best_fast.pt'
    temporary = output / 'best_fast.pending.pt'
    save(temporary)
    temporary.replace(target)
    write_json(metadata, dict(criterion='all_clean_landings_min_mean_finish_time',
        finish_time_seconds=seconds, global_step=global_step, eval=metrics,
        time_basis=metrics.get('finish_time_basis','Clean landing frame / 30Hz; nominal game time')))
    return True
