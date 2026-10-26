"""Launch exactly one prepared Pikachu study through an invisible WMI process."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import subprocess
import sys


def launch(pointer_path):
    import psutil
    import win32com.client
    pointer=json.loads(Path(pointer_path).read_text(encoding='utf-8-sig'))
    group=Path(pointer['group'])
    manifest=json.loads(Path(pointer['manifest']).read_text(encoding='utf-8'))
    workspace=Path(manifest['project_root'])
    if Path(manifest['group'])!=group or Path(manifest['jobs'][0]['output'])!=Path(pointer['output']):
        raise RuntimeError('Prepared pointer/manifest mismatch')
    if Path(pointer['output']).exists() or (group/'dispatch.json').exists() or (group/'launcher_ownership.json').exists():
        raise RuntimeError('Study was already dispatched; refusing duplicate launch')
    command=subprocess.list2cmdline([sys.executable,'-u',str(group/'launch_detached.py')])
    service=win32com.client.GetObject(r'winmgmts:{impersonationLevel=impersonate}!\\.\root\cimv2')
    startup=service.Get('Win32_ProcessStartup').SpawnInstance_();startup.ShowWindow=0
    parameters=service.Get('Win32_Process').Methods_('Create').InParameters.SpawnInstance_()
    parameters.CommandLine=command;parameters.CurrentDirectory=str(workspace)
    parameters.ProcessStartupInformation=startup
    result=service.ExecMethod('Win32_Process','Create',parameters)
    code=int(result.Properties_('ReturnValue').Value)
    pid=int(result.Properties_('ProcessId').Value or 0)
    (group/'launch_wmi_result.json').write_text(json.dumps(dict(ReturnValue=code,ProcessId=pid)),encoding='utf-8')
    if code:raise RuntimeError(f'WMI Create returned{code}')
    process=psutil.Process(pid)
    dispatch=dict(launcher_pid=pid,created=process.create_time(),command=process.cmdline(),
        at=datetime.now().astimezone().isoformat(),method='WMI SWbemServices.ExecMethod',manifest=pointer['manifest'])
    (group/'dispatch.json').write_text(json.dumps(dispatch,indent=2),encoding='utf-8')
    (workspace/'measurements/pikachu_active_run.json').write_text(json.dumps(pointer,indent=2),encoding='utf-8')
    print(json.dumps(dispatch,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--pointer',type=Path,required=True)
    launch(parser.parse_args().pointer)
