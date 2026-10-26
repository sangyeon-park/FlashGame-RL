"""Own a sequential study in a bounded Windows process job.

The job includes the supervisor, training and physics children, but no other app.
No model/optimizer settings change; rejection of extra allocations is reported.
"""

from runtime.paths import PROJECT_ROOT, resource_path
import argparse
import hashlib
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid

from experiments.qwop.ablation import preflight, preview, read, sample, pressured, supervisor, write
from runtime.git_guard import GitQueryGuard


def pipeline(path):
    manifest=read(path)
    if manifest.get('pikachu_cuda_court_selfplay'):
        from experiments.pikachu.cuda_court_selfplay import pipeline as selfplay_pipeline
        return selfplay_pipeline(manifest)
    if manifest.get('pikachu_cuda_duckll_mastery'):
        from experiments.pikachu.cuda_mastery import pipeline as cuda_mastery_pipeline
        return cuda_mastery_pipeline(manifest)
    if manifest.get('pikachu_duckll_mastery'):
        from experiments.pikachu.mastery import pipeline as mastery_pipeline
        return mastery_pipeline(manifest)
    if manifest.get('qwop_lyihub_study'):
        from experiments.qwop_lyihub.study import pipeline as lyihub_pipeline
        return lyihub_pipeline(manifest)
    if manifest.get('qwop_flash_transfer'):
        from experiments.qwop_flash.transfer import pipeline as transfer_pipeline
        return transfer_pipeline(manifest)
    if manifest.get('qwop_flash_study'):
        from experiments.qwop_flash.study import pipeline as flash_pipeline
        return flash_pipeline(manifest)
    if manifest.get('generic_rollout'):
        from runtime.rollout_study import pipeline as rollout_pipeline
        return rollout_pipeline(manifest)
    if manifest.get('speed_study'):
        from experiments.qwop.speed_campaign import pipeline as speed_pipeline
        return speed_pipeline(manifest)
    if manifest.get('pqn_config'):
        from experiments.qwop.pqn import pipeline as pqn_pipeline
        return pqn_pipeline(manifest)
    if manifest.get('fast_offpolicy_config'):
        from training.trainers.off_policy import pipeline as fast_pipeline
        return fast_pipeline(manifest)
    if manifest.get('sac_config'):
        from training.trainers.sac import pipeline as sac_pipeline
        return sac_pipeline(manifest)
    if manifest.get('search_config'):
        from experiments.qwop.parameter_search import pipeline as search_pipeline
        return search_pipeline(manifest)
    if manifest.get('value_calibration'):
        from experiments.qwop.transfer import calibrate
        calibrate(manifest)
    preview(manifest)
    preflight(manifest)
    return supervisor(manifest,path)


def launch(path):
    if os.name!='nt':raise RuntimeError('This resource-limited launcher requires Windows')
    import pywintypes
    import win32api,win32con,win32event,win32file,win32job,win32process
    manifest=read(path);group=Path(manifest['group']);status=group/'launch_status.json'
    # Every campaign run shares one workspace mutex, including calibration.
    # Reject accidental duplicate launches instead of doubling the 12GiB budget.
    baseline=Path(manifest['baseline']).resolve()
    if manifest.get('project_root'):
        workspace=Path(manifest['project_root']).resolve()
    elif 'runs' in baseline.parts:
        workspace=Path(*baseline.parts[:baseline.parts.index('runs')])
    else:
        workspace=baseline.parents[3]
    workspace=str(workspace).casefold()
    namespace='QWOP_FLASH_single_study_' if manifest.get('qwop_flash_study') else 'QWOP_single_study_'
    mutex=win32event.CreateMutex(None,False,'Local\\'+namespace+hashlib.sha256(workspace.encode()).hexdigest()[:24])
    if win32event.WaitForSingleObject(mutex,0) not in (win32event.WAIT_OBJECT_0,win32event.WAIT_ABANDONED):
        win32api.CloseHandle(mutex)
        write(status,dict(state='failed',launcher_pid=os.getpid(),error='Another QWOP study owns this workspace'))
        return 1
    guard=GitQueryGuard(group/'git_query_guard.jsonl');guard.start()
    while pressured(sample()):
        write(status,dict(state='waiting_for_memory',launcher_pid=os.getpid(),sample=sample()))
        time.sleep(5)
    job=win32job.CreateJobObject(None,'QWOP_study_'+uuid.uuid4().hex)
    info=win32job.QueryInformationJobObject(job,win32job.JobObjectExtendedLimitInformation)
    info['BasicLimitInformation']['LimitFlags']=(win32job.JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE|
        win32job.JOB_OBJECT_LIMIT_ACTIVE_PROCESS|win32job.JOB_OBJECT_LIMIT_JOB_MEMORY)
    info['BasicLimitInformation']['ActiveProcessLimit']=256
    info['JobMemoryLimit']=12*2**30
    win32job.SetInformationJobObject(job,win32job.JobObjectExtendedLimitInformation,info)
    security=pywintypes.SECURITY_ATTRIBUTES();security.bInheritHandle=True
    handles=[];process=thread=None
    started=datetime.now().astimezone().isoformat()
    try:
        for name,access,mode in [('NUL',win32con.GENERIC_READ,win32con.OPEN_EXISTING),
            (str(group/'pipeline.stdout.log'),win32con.GENERIC_WRITE,win32con.CREATE_NEW),
            (str(group/'pipeline.stderr.log'),win32con.GENERIC_WRITE,win32con.CREATE_NEW)]:
            handles.append(win32file.CreateFile(name,access,win32con.FILE_SHARE_READ|win32con.FILE_SHARE_WRITE,
                security,mode,0,None))
        startup=win32process.STARTUPINFO();startup.dwFlags|=win32process.STARTF_USESTDHANDLES
        startup.hStdInput,startup.hStdOutput,startup.hStdError=handles
        args=[sys.executable,'-u','-m','runtime.study','--manifest',str(path),'--pipeline']
        process,thread,pid,_=win32process.CreateProcess(sys.executable,subprocess.list2cmdline(args),
            None,None,True,win32process.CREATE_SUSPENDED|win32process.CREATE_NO_WINDOW,
            None,manifest['jobs'][0]['source_root'],startup)
        # Assign before resume: descendants cannot escape the initial limits.
        win32job.AssignProcessToJobObject(job,process)
        win32process.ResumeThread(thread)
        def publish(state,code=None):
            stats=win32job.QueryInformationJobObject(job,win32job.JobObjectExtendedLimitInformation)
            write(status,dict(state=state,launcher_pid=os.getpid(),pipeline_pid=pid,exit_code=code,
                started_at=started,at=datetime.now().astimezone().isoformat(),
                job_process_limit=256,job_commit_limit_gib=12,
                peak_job_commit_gib=stats['PeakJobMemoryUsed']/2**30,
                git_query_guard=dict(readonly_codex_queries_only=True,max_parallel=16,timeout_seconds=45),
                manifest=str(path)),optional=True)
        publish('preflight_or_training')
        while win32event.WaitForSingleObject(process,5000)==win32event.WAIT_TIMEOUT:
            publish('preflight_or_training')
        code=win32process.GetExitCodeProcess(process)
        publish('completed' if code==0 else 'failed',code)
        return code
    except BaseException as error:
        # Assignment can fail before the suspended child belongs to the job.
        # Close that owned child too, rather than leaving it suspended forever.
        if process is not None:
            try:
                if win32process.GetExitCodeProcess(process)==259:
                    win32api.TerminateProcess(process,1)
            except pywintypes.error:pass
        write(status,dict(state='failed',launcher_pid=os.getpid(),error=repr(error)),optional=True)
        raise
    finally:
        guard.close()
        win32api.CloseHandle(job)
        if thread is not None:win32api.CloseHandle(thread)
        if process is not None:win32api.CloseHandle(process)
        for handle in handles:win32api.CloseHandle(handle)
        win32event.ReleaseMutex(mutex);win32api.CloseHandle(mutex)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--manifest',type=Path,required=True)
    parser.add_argument('--pipeline',action='store_true');args=parser.parse_args()
    path=args.manifest.resolve()
    return pipeline(path) if args.pipeline else launch(path)


if __name__=='__main__':raise SystemExit(main())
