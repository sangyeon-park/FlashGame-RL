"""File-based lifecycle for unattended expansion; no model or network calls.

Launch with survival_expansion.ps1. Resume starts a fresh directory from the
last fully verified cycle, retaining all earlier and partial certificates.
"""

import argparse
from contextlib import contextmanager
import ctypes
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import traceback
import uuid


ROOT = Path(__file__).resolve().parent
DEFAULT_CONTROL = ROOT / 'measurements/infinite_survival/unattended'
DEFAULT_PROGRESS = ROOT / 'measurements/infinite_survival/cycle_expansion/progress.json'


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write_json(path, data):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(data, indent=2), encoding='utf-8')
    temporary.replace(path)


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def process_identity(pid):
    """A live process's creation token prevents mistaking a reused PID."""
    if sys.platform != 'win32':
        try:
            stat = Path(f'/proc/{pid}/stat').read_text()
            fields = stat[stat.rfind(')') + 2:].split()
            return fields[19] if fields[0] != 'Z' else None
        except (OSError, IndexError):
            return None
    from ctypes import wintypes
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
    kernel.GetProcessTimes.argtypes = [wintypes.HANDLE] + [ctypes.POINTER(wintypes.FILETIME)] * 4
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    handle = kernel.OpenProcess(0x1000, False, int(pid))
    if not handle:
        return None
    try:
        code = wintypes.DWORD()
        times = [wintypes.FILETIME() for _ in range(4)]
        if (not kernel.GetExitCodeProcess(handle, ctypes.byref(code)) or
                code.value != 259 or
                not kernel.GetProcessTimes(handle, *[ctypes.byref(t) for t in times])):
            return None
        return str((times[0].dwHighDateTime << 32) | times[0].dwLowDateTime)
    finally:
        kernel.CloseHandle(handle)


@contextmanager
def worker_lock(path):
    """Released by the OS even after a crash; never delete lock files."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a+b') as stream:
        if stream.tell() == 0:
            stream.write(b'\0')
            stream.flush()
        stream.seek(0)
        try:
            if sys.platform == 'win32':
                import msvcrt
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise RuntimeError('another unattended worker holds the lock') from error
        try:
            yield
        finally:
            stream.seek(0)
            if sys.platform == 'win32':
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream, fcntl.LOCK_UN)


def verified_entry(progress):
    """Bind the resume pointer to an existing whole-cycle verification."""
    source = Path(progress['last_verified_entry_path']).resolve()
    expected_hash = progress['last_verified_entry_sha256'].lower()
    frame = progress['last_verified_entry_frame']
    if type(frame) is not int or (500 + frame) % 180000 != 137500:
        raise ValueError('resume point is not a vulnerable-window entry')
    center_q = (500 + frame) // 500 - 275
    manifest = read_json(source.parent / f'q{center_q}_cycle.json')
    verification = manifest.get('verification', {})
    if (manifest.get('kind') != 'certified_finite_survival_cycle_v1' or
            manifest.get('status') != 'verified' or
            manifest.get('center_q') != center_q or
            manifest.get('final_frame') != frame or
            manifest.get('base_frame') != frame - 180000 or
            Path(manifest.get('final_path', '')).resolve() != source or
            manifest.get('final_sha256') != expected_hash or
            verification.get('horizon') != frame or
            verification.get('added_actions') != 180000 or
            any(verification.get(key) is not True for key in (
                'ok', 'all_tail_angles_enclosed_in_safe_arc',
                'exact_endpoint_computed', 'finite_survival_proven_given_verified_base'))):
        raise ValueError('resume point has no matching full-cycle verification')
    if sha256_file(source) != expected_hash:
        raise ValueError('verified entry file hash mismatch')
    # The worker's checked_source also validates certificate metadata before use.
    return source, expected_hash, frame


def status(control_directory):
    latest = control_directory / 'latest_run.json'
    if not latest.exists():
        return dict(status='not_started', process_alive=False)
    run_directory = Path(read_json(latest)['run_directory'])
    config = read_json(run_directory / 'config.json')
    metadata_path = run_directory / 'worker.json'
    metadata = read_json(metadata_path) if metadata_path.exists() else {}
    identity = metadata.get('process_identity')
    alive = identity is not None and process_identity(metadata['pid']) == identity
    progress_path = run_directory / 'progress.json'
    progress = read_json(progress_path) if progress_path.exists() else {}
    recorded = metadata.get('status', 'starting')
    effective = recorded if recorded != 'running' or alive else 'interrupted'
    return dict(status=effective, process_alive=alive, pid=metadata.get('pid'),
        stage=progress.get('stage'), center_q=progress.get('center_q'),
        target_frame=progress.get('target_frame'),
        last_verified_entry_frame=progress.get('last_verified_entry_frame', config['source_frame']),
        completed_cycles=progress.get('completed_cycles', 0),
        stop_requested=(run_directory / 'stop.request').exists(),
        run_directory=str(run_directory), progress_path=str(progress_path),
        stdout_path=str(run_directory / 'stdout.log'),
        stderr_path=str(run_directory / 'stderr.log'),
        error=metadata.get('error'), universal_extinction_proven=False,
        infinite_survival_proven=False)


def prepare(control_directory, source_progress=None, cycles=None):
    control_directory = control_directory.resolve()
    control_directory.mkdir(parents=True, exist_ok=True)
    previous = status(control_directory)
    if previous['process_alive']:
        raise RuntimeError('the unattended worker is already running')
    if source_progress is None and 'run_directory' in previous:
        previous_directory = Path(previous['run_directory'])
        if (previous_directory / 'progress.json').exists():
            pointer = read_json(previous_directory / 'progress.json')
        else:
            config = read_json(previous_directory / 'config.json')
            pointer = dict(last_verified_entry_path=config['source_path'],
                last_verified_entry_sha256=config['source_sha256'],
                last_verified_entry_frame=config['source_frame'])
    else:
        pointer = read_json(source_progress or DEFAULT_PROGRESS)
    source, digest, frame = verified_entry(pointer)
    name = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '-' + uuid.uuid4().hex[:8]
    run_directory = control_directory / name
    run_directory.mkdir()
    write_json(run_directory / 'config.json', dict(kind='unattended_survival_run_v1',
        created_at=timestamp(), control_directory=str(control_directory),
        source_path=str(source), source_sha256=digest, source_frame=frame,
        cycles=cycles))
    return dict(run_directory=str(run_directory), source_frame=frame,
                source_sha256=digest)


def request_stop(control_directory):
    current = status(control_directory)
    if current['process_alive']:
        Path(current['run_directory'], 'stop.request').write_text(timestamp(), encoding='utf-8')
        current['stop_requested'] = True
    return current


def worker(run_directory):
    config = read_json(run_directory / 'config.json')
    control_directory = Path(config['control_directory'])
    metadata_path = run_directory / 'worker.json'
    with worker_lock(control_directory / 'worker.lock'):
        metadata = dict(pid=os.getpid(), process_identity=process_identity(os.getpid()),
            status='running', started_at=timestamp(), python=sys.executable,
            universal_extinction_proven=False, infinite_survival_proven=False)
        write_json(metadata_path, metadata)
        write_json(control_directory / 'latest_run.json',
                   dict(run_directory=str(run_directory.resolve())))
        print(json.dumps(dict(event='worker_started', **metadata)), flush=True)
        try:
            from run_certified_cycle_expansion import run
            result = run(Path(config['source_path']), config['source_sha256'],
                run_directory, cycles=config['cycles'],
                stop_file=run_directory / 'stop.request')
            metadata.update(status=result['status'], ended_at=timestamp())
            write_json(metadata_path, metadata)
            print(json.dumps(dict(event='worker_finished', **result)), flush=True)
            return 0 if result['status'] in ('stopped', 'cycle_limit_reached') else 2
        except BaseException as error:
            metadata.update(status='error', error=f'{type(error).__name__}: {error}',
                            ended_at=timestamp())
            write_json(metadata_path, metadata)
            traceback.print_exc()
            return 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--control-directory', type=Path, default=DEFAULT_CONTROL)
    sub = parser.add_subparsers(dest='command', required=True)
    prepare_parser = sub.add_parser('prepare')
    prepare_parser.add_argument('--source-progress', type=Path)
    prepare_parser.add_argument('--cycles', type=int)
    sub.add_parser('status')
    sub.add_parser('stop')
    worker_parser = sub.add_parser('worker')
    worker_parser.add_argument('--run-directory', type=Path, required=True)
    args = parser.parse_args()
    if getattr(args, 'cycles', None) is not None and args.cycles < 1:
        parser.error('--cycles must be positive')
    try:
        if args.command == 'worker':
            return worker(args.run_directory.resolve())
        if args.command == 'prepare':
            result = prepare(args.control_directory, args.source_progress, args.cycles)
        elif args.command == 'stop':
            result = request_stop(args.control_directory)
        else:
            result = status(args.control_directory)
        print(json.dumps(result, indent=2))
        return 0
    except Exception as error:
        print(json.dumps(dict(error=f'{type(error).__name__}: {error}')), file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
