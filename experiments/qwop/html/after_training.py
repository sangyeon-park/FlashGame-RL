"""Capture live PQN fast checkpoints, then run an explicitly queued PPO job."""
import argparse
from datetime import datetime
import io
import json
import os
import pickle
from pathlib import Path
import subprocess
import time

import psutil
import torch
from training.checkpoints import write_json
from training.fast_checkpoint import save_fast_checkpoint


def capture_checkpoint(run, name):
    path = run / name
    if not path.exists():
        return
    try:
        before = path.stat()
        data = path.read_bytes()
        after = path.stat()
        if (before.st_mtime_ns, before.st_size) != (after.st_mtime_ns, after.st_size):
            return
        value = torch.load(io.BytesIO(data), map_location='cpu', weights_only=False)
        if value.get('env_config', {}).get('game') != 'qwop':
            return
        save_fast_checkpoint(run, value.get('eval'), value['global_step'],
                             lambda target: target.write_bytes(data))
    except (OSError, EOFError, RuntimeError, ValueError, KeyError, pickle.UnpicklingError):
        # The running trainer writes latest.pt directly. Retry partial writes.
        return


def run_queue(manifest_path):
    plan = json.loads(manifest_path.read_text(encoding='utf8'))
    run = Path(plan['previous_run'])
    support = manifest_path.parent
    status_path = support / 'queue_status.json'
    if status_path.exists():
        previous = json.loads(status_path.read_text(encoding='utf8'))
        if previous.get('state') != 'waiting_for_pqn':
            raise RuntimeError('Queue was already dispatched; refusing a duplicate launch')
    process = psutil.Process(plan['previous_pid'])
    if abs(process.create_time() - plan['previous_create_time']) > .01:
        raise RuntimeError('PQN process identity changed')
    write_json(status_path, dict(state='waiting_for_pqn', watcher_pid=os.getpid(), **plan))
    def still_running():
        try:
            return process.is_running() and process.status() != psutil.STATUS_ZOMBIE
        except psutil.NoSuchProcess:
            return False
    while still_running():
        for name in ('best.pt', 'latest.pt'):
            capture_checkpoint(run, name)
        time.sleep(10)
    for name in ('best.pt', 'latest.pt', 'final.pt'):
        capture_checkpoint(run, name)
    previous = json.loads((run / 'status.json').read_text(encoding='utf8'))
    if previous.get('state') != 'completed' or not (run / 'final.pt').exists():
        write_json(status_path, dict(state='blocked_previous_not_completed', previous_status=previous))
        return
    output = Path(plan['next_output'])
    if output.exists():
        raise RuntimeError('PPO output already exists; refusing to overwrite')
    with (support / 'ppo.stdout.log').open('w', encoding='utf8') as stdout, \
         (support / 'ppo.stderr.log').open('w', encoding='utf8') as stderr:
        child = subprocess.Popen(plan['command'], cwd=plan['cwd'], stdin=subprocess.DEVNULL,
            stdout=stdout, stderr=stderr,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
        write_json(status_path, dict(state='ppo_running', ppo_pid=child.pid,
            launched_at=datetime.now().astimezone().isoformat(), **plan))
        code = child.wait()
    write_json(status_path, dict(state='completed' if code == 0 else 'ppo_failed',
        exit_code=code, completed_at=datetime.now().astimezone().isoformat(), **plan))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--manifest', required=True, type=Path)
    args = parser.parse_args()
    try:
        run_queue(args.manifest)
    except Exception as error:
        write_json(args.manifest.parent / 'queue_error.json', dict(error=repr(error)))
        raise
