"""Inventory executable sources and capture bounded process attribution evidence.

This does not start/stop applications or run repository code. The process snapshot
has a time and row budget so collecting evidence cannot become a pressure source.
"""

from runtime.paths import PROJECT_ROOT, resource_path
import argparse
import ast
import ctypes
from ctypes import wintypes
from collections import Counter
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import time

import psutil

ROOT=PROJECT_ROOT
EXCLUDED={'archive','runs','third_party','.git','.proof-deps','node_modules','__pycache__','results','assets',
          'reference','vendor','run_support'}
SPAWNERS={'Popen','run','call','check_call','check_output','system','spawn',
          'Process','Pool','ProcessPoolExecutor','Thread','ThreadPoolExecutor'}


def source_inventory():
    files=[];calls=[];errors=[]
    for directory,folders,names in os.walk(ROOT):
        folders[:]=[n for n in folders if n not in EXCLUDED and not Path(directory,n).is_symlink()]
        for name in names:
            path=Path(directory,name)
            if path.suffix.lower() not in {'.py','.ps1','.bat','.js','.cjs','.as'}:continue
            # Original downloaded/minified third-party libraries are not our launchers.
            if name in {'howler.js'}:continue
            data=path.read_bytes();relative=str(path.relative_to(ROOT))
            record=dict(path=relative,bytes=len(data),sha256=hashlib.sha256(data).hexdigest())
            files.append(record)
            if path.suffix!='.py':continue
            try:tree=ast.parse(data.decode('utf-8-sig'),filename=relative)
            except (SyntaxError,UnicodeError) as error:
                errors.append(dict(path=relative,error=str(error)));continue
            for node in ast.walk(tree):
                if isinstance(node,ast.Call):
                    callee=node.func.attr if isinstance(node.func,ast.Attribute) else getattr(node.func,'id','')
                    if callee in SPAWNERS:
                        calls.append(dict(path=relative,line=node.lineno,call=ast.unparse(node)[:800]))
    return dict(at=datetime.now().astimezone().isoformat(),scope=str(ROOT),
        exclusions=sorted(EXCLUDED),files=files,launch_sites=calls,parse_errors=errors)


def _process_rows():
    if os.name!='nt':
        return [dict(pid=p.pid,parent=p.ppid(),name=p.name()) for p in psutil.process_iter()]
    # One native snapshot supplies all names and parents; Process.ppid() on
    # Windows otherwise builds a new whole-system parent map for every PID.
    class Entry(ctypes.Structure):
        _fields_=[('size',wintypes.DWORD),('usage',wintypes.DWORD),('pid',wintypes.DWORD),
            ('heap',ctypes.c_size_t),('module',wintypes.DWORD),('threads',wintypes.DWORD),
            ('parent',wintypes.DWORD),('priority',wintypes.LONG),('flags',wintypes.DWORD),
            ('name',wintypes.WCHAR*260)]
    kernel=ctypes.WinDLL('kernel32',use_last_error=True)
    kernel.CreateToolhelp32Snapshot.argtypes=[wintypes.DWORD,wintypes.DWORD]
    kernel.CreateToolhelp32Snapshot.restype=wintypes.HANDLE
    for name in ('Process32FirstW','Process32NextW'):
        fn=getattr(kernel,name);fn.argtypes=[wintypes.HANDLE,ctypes.POINTER(Entry)];fn.restype=wintypes.BOOL
    kernel.CloseHandle.argtypes=[wintypes.HANDLE];kernel.CloseHandle.restype=wintypes.BOOL
    handle=kernel.CreateToolhelp32Snapshot(2,0)
    if handle==ctypes.c_void_p(-1).value:raise ctypes.WinError(ctypes.get_last_error())
    rows=[]
    try:
        entry=Entry();entry.size=ctypes.sizeof(entry)
        more=kernel.Process32FirstW(handle,ctypes.byref(entry))
        while more:
            rows.append(dict(pid=int(entry.pid),parent=int(entry.parent),name=entry.name))
            more=kernel.Process32NextW(handle,ctypes.byref(entry))
        return rows
    finally:kernel.CloseHandle(handle)


def process_snapshot(max_seconds=.5,max_rows=1000):
    start=time.monotonic();all_rows=_process_rows();rows=all_rows[:max_rows];skipped=0
    counts=Counter(row['name'] for row in all_rows)
    for row in sorted(rows,key=lambda row:row['name'].lower()!='git.exe'):
        if time.monotonic()-start>=max_seconds:break
        try:
            # Store useful attribution for launchers; do not read environments.
            if row['name'].lower() in {'git.exe','python.exe','pythonw.exe','node.exe','chrome.exe','chatgpt.exe','taskkill.exe'}:
                p=psutil.Process(row['pid'])
                row.update(exe=p.exe(),command=p.cmdline(),created=p.create_time())
        except (psutil.NoSuchProcess,psutil.AccessDenied):skipped+=1
    return dict(at=datetime.now().astimezone().isoformat(),total_pids=len(all_rows),
        duration_seconds=time.monotonic()-start,complete=len(rows)==len(all_rows),
        skipped=skipped,counts=dict(counts.most_common()),processes=rows)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--source-scan',action='store_true');args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    if args.source_scan:
        inventory=source_inventory()
        (args.output/'source_inventory.json').write_text(json.dumps(inventory,indent=2),encoding='utf8')
        print(f"Inventoried {len(inventory['files'])} source files; {len(inventory['launch_sites'])} Python launch sites; {len(inventory['parse_errors'])} parse errors")
    snapshot=process_snapshot()
    (args.output/'process_snapshot.json').write_text(json.dumps(snapshot,indent=2),encoding='utf8')
    print(json.dumps({k:v for k,v in snapshot.items() if k!='processes'}))


if __name__=='__main__':main()
