"""One-shot, detached successor launch after a pinned study and both audits finish."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import subprocess
import sys
import time


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding='utf-8')
    temporary.replace(path)


def now():
    return datetime.now().astimezone().isoformat()


def validate_pair(successor):
    previous = read(successor['depends_on_manifest'])
    before, after = previous['jobs'][0], successor['jobs'][0]
    if (after['config'] != dict(before['config'], gamma=1.) or
            before['config']['gamma'] != .99 or
            after['env_config'] != before['env_config'] or
            after['requested_total_timesteps'] != before['requested_total_timesteps'] or
            successor['initial_model_sha256'] != previous['initial_model_sha256'] or
            successor['final_audit_matches'] != previous['final_audit_matches'] or
            successor['final_audit_matches'] != 260 or
            Path(successor['baseline']) != Path(before['output']) or
            Path(successor['group']) == Path(previous['group']) or
            Path(after['output']) == Path(before['output']) or
            not successor['fresh_only']):
        raise RuntimeError('Successor must be fresh, changing only gamma .99 to1')
    return previous


def process_state(dispatch):
    import psutil
    try:
        process = psutil.Process(dispatch['launcher_pid'])
        if abs(process.create_time()-dispatch['created']) >= .01:
            return 'exited'  # PID was reused; the original supervisor is gone.
        if process.cmdline() != dispatch['command']:
            return 'identity_mismatch'
        return 'alive' if process.is_running() else 'exited'
    except psutil.NoSuchProcess:
        return 'exited'


def readiness(previous, identity_check=process_state):
    """Never consider training completion alone sufficient for dispatch."""
    group, output = Path(previous['group']), Path(previous['jobs'][0]['output'])
    dispatch = read(group/'dispatch.json')
    process = identity_check(dispatch)
    if process not in ('alive', 'exited'):
        return 'blocked', 'Predecessor supervisor identity mismatch'
    try:
        launch = read(group/'launch_status.json')
        study = read(group/'study_status.json')
        status = read(output/'status.json')
    except (FileNotFoundError, json.JSONDecodeError):
        return ('waiting', 'Predecessor status is being written') if process == 'alive' else (
            'blocked', 'Predecessor exited without valid status files')
    if (launch['launcher_pid'] != dispatch['launcher_pid'] or
            Path(launch['manifest']) != group/'manifest.json'):
        return 'blocked', 'Predecessor launch status does not match pinned dispatch'
    if any(item.get('state') in ('failed', 'error', 'interrupted', 'cancelled')
           for item in (launch, study, status)):
        return 'blocked', 'Predecessor reported failure; no restart or successor launch'
    complete = (launch.get('state') == 'completed' and launch.get('exit_code') == 0 and
                study.get('state') == 'completed' and status.get('state') == 'completed')
    if not complete:
        return ('waiting', 'Predecessor training or final audits still running') if process == 'alive' else (
            'blocked', 'Predecessor supervisor exited before confirmed successful completion')
    if process == 'alive':
        return 'waiting', 'Waiting for predecessor supervisor to exit and release workspace mutex'
    for name in ('best', 'final'):
        try:
            audit = read(output/(name+'_duckll260.json'))
            evaluation = audit['evaluation']
            if (evaluation['matches'] != 260 or
                    sum(evaluation[key] for key in ('wins', 'losses', 'timeouts')) != 260 or
                    Path(audit['checkpoint']) != output/(name+'.pt') or
                    not (output/(name+'.pt')).is_file() or
                    audit['checkpoint_global_step'] <= 0 or
                    audit['checkpoint_global_step'] > status['global_step'] or
                    (name == 'final' and audit['checkpoint_global_step'] != status['global_step']) or
                    study['final_audits'][name]['matches'] != 260):
                return 'blocked', 'Predecessor '+name+' audit is incomplete or mismatched'
        except (FileNotFoundError, json.JSONDecodeError, KeyError):
            return 'blocked', 'Missing valid predecessor '+name+'260-match audit'
    return 'ready', 'Training, both260-match audits and supervisor exit0 confirmed'


def worker(pointer_path):
    import os
    import win32api
    import win32job
    from experiments.pikachu.launch import launch
    pointer = read(pointer_path)
    group = Path(pointer['group'])
    successor = read(pointer['manifest'])
    if (Path(successor['group']) != group or
            Path(successor['jobs'][0]['output']) != Path(pointer['output'])):
        raise RuntimeError('Queued pointer mismatch')
    previous = validate_pair(successor)
    if win32job.IsProcessInJob(win32api.GetCurrentProcess(), None):
        raise RuntimeError('Queue worker inherited a caller job; refusing non-durable queue')
    with (group/'queue_claim.json').open('x', encoding='utf-8') as handle:
        json.dump(dict(pid=os.getpid(), at=now(), pointer=str(pointer_path)), handle)
    try:
        while True:
            if (group/'cancel_queued.json').exists():
                state, reason = 'cancelled', 'Explicit queue cancellation file present'
            else:
                state, reason = readiness(previous)
            write(group/'queue_status.json', dict(state=state, reason=reason, at=now(),
                pid=os.getpid(), predecessor=successor['depends_on_manifest'],
                successor=pointer['manifest'], outside_inherited_job=True))
            if state == 'waiting':
                time.sleep(60)
                continue
            if state != 'ready':
                return 1
            # Exclusive claim persists after crashes: never retry uncertain dispatches.
            with (group/'queue_launch_claim.json').open('x', encoding='utf-8') as handle:
                json.dump(dict(at=now(), reason=reason), handle)
            if (group/'cancel_queued.json').exists():
                raise RuntimeError('Queue was cancelled before dispatch')
            validate_pair(read(pointer['manifest']))
            launch(pointer_path)
            write(group/'queue_status.json', dict(state='launched', at=now(), pid=os.getpid(),
                predecessor=successor['depends_on_manifest'], successor=pointer['manifest'],
                dispatch=read(group/'dispatch.json'), outside_inherited_job=True))
            return 0
    except BaseException as error:
        write(group/'queue_status.json', dict(state='blocked', at=now(), pid=os.getpid(),
            error=repr(error), reason='Queue stopped; automatic retries are forbidden'))
        raise


def arm(pointer_path):
    import psutil
    import win32com.client
    pointer_path = Path(pointer_path).resolve()
    pointer = read(pointer_path)
    group = Path(pointer['group'])
    manifest = read(pointer['manifest'])
    validate_pair(manifest)
    if Path(pointer['output']).exists() or any((group/name).exists() for name in (
            'queue_arm_claim.json', 'queue_claim.json', 'dispatch.json', 'queue_dispatch.json')):
        raise RuntimeError('Already armed or launched; refusing duplicate queue')
    with (group/'queue_arm_claim.json').open('x', encoding='utf-8') as handle:
        json.dump(dict(at=now(), pointer=str(pointer_path)), handle)
    write(group/'prepared_pointer.json', pointer)
    script = group/'queue_detached.py'
    script.write_text("""from pathlib import Path
import json, os, sys
group=Path(__file__).resolve().parent
manifest=json.loads((group/'manifest.json').read_text(encoding='utf-8'))
sys.path.insert(0,str(group/'source'))
os.chdir(manifest['project_root'])
os.environ['PYTHONIOENCODING']='utf-8'
sys.stdout=(group/'queue.stdout.log').open('x',encoding='utf-8',buffering=1)
sys.stderr=(group/'queue.stderr.log').open('x',encoding='utf-8',buffering=1)
from experiments.pikachu.queue_followup import worker
raise SystemExit(worker(group/'prepared_pointer.json'))
""", encoding='utf-8')
    service = win32com.client.GetObject(r'winmgmts:{impersonationLevel=impersonate}!\\.\root\cimv2')
    startup = service.Get('Win32_ProcessStartup').SpawnInstance_()
    startup.ShowWindow = 0
    parameters = service.Get('Win32_Process').Methods_('Create').InParameters.SpawnInstance_()
    parameters.CommandLine = subprocess.list2cmdline([sys.executable, '-u', str(script)])
    parameters.CurrentDirectory = manifest['project_root']
    parameters.ProcessStartupInformation = startup
    result = service.ExecMethod('Win32_Process', 'Create', parameters)
    code = int(result.Properties_('ReturnValue').Value)
    pid = int(result.Properties_('ProcessId').Value or 0)
    write(group/'queue_wmi_result.json', dict(ReturnValue=code, ProcessId=pid))
    if code:
        raise RuntimeError('Queue WMI Create failed: '+str(code))
    process = psutil.Process(pid)
    dispatch = dict(pid=pid, created=process.create_time(), command=process.cmdline(),
                    at=now(), pointer=str(group/'prepared_pointer.json'))
    write(group/'queue_dispatch.json', dispatch)
    print(json.dumps(dispatch, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--pointer', type=Path, required=True)
    arm(parser.parse_args().pointer)
