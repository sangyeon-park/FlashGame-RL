"""Frozen sequential QWOP PPO ablations, memory gates and four-run comparison."""

from runtime.paths import PROJECT_ROOT, resource_path
import argparse
import ctypes
from ctypes import wintypes
from datetime import datetime,timedelta
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time

import psutil

ROOT=PROJECT_ROOT
PROJECT=PROJECT_ROOT
GUARD=dict(pause_commit=.85,resume_commit=.75,pause_ram_gib=4.,resume_ram_gib=6.,
           pause_processes=1000,resume_processes=700,poll_seconds=5)


def read(path):
    try:return json.loads(Path(path).read_text(encoding='utf8'))
    except (OSError,ValueError):return {}


def write(path,value,optional=False):
    path=Path(path);tmp=path.with_suffix(path.suffix+'.tmp')
    try:
        tmp.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf8')
        for attempt in range(12):
            try:tmp.replace(path);return
            except PermissionError:
                if attempt==11:raise
                time.sleep(min(.01*2**attempt,.25))
    except OSError as error:
        if not optional:raise
        print(f'Optional telemetry write failed: {path}: {error}',file=sys.stderr,flush=True)


def sample(pid=None):
    memory=psutil.virtual_memory()
    commit=commit_limit=commit_used=None
    if os.name=='nt':
        class Status(ctypes.Structure):
            _fields_=[('length',wintypes.DWORD),('load',wintypes.DWORD)]+[
                (n,ctypes.c_ulonglong) for n in ('total_physical','available_physical',
                    'total_commit','available_commit','total_virtual','available_virtual','extra')]
        for _ in range(3):
            status=Status();status.length=ctypes.sizeof(status)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                commit=1-status.available_commit/status.total_commit
                commit_limit=status.total_commit/2**30
                commit_used=(status.total_commit-status.available_commit)/2**30
                break
            time.sleep(.05)
    result=dict(at=datetime.now().astimezone().isoformat(),commit_fraction=commit,
                commit_limit_gib=commit_limit,commit_used_gib=commit_used,
                available_ram_gib=memory.available/2**30,process_count=len(psutil.pids()))
    if pid is not None:
        if pressured(result):
            result.update(owned_private_gib=None,owned_process_count=None,
                          owned_metrics_skipped='system pressure; avoid process tree enumeration')
            return result
        try:
            parent=psutil.Process(pid);tree=[parent,*parent.children(recursive=True)]
        except (psutil.NoSuchProcess,psutil.AccessDenied):tree=[]
        private=0
        for process in tree:
            try:
                info=process.memory_info();private+=getattr(info,'private',info.rss)
            except (psutil.NoSuchProcess,psutil.AccessDenied):pass
        result.update(owned_private_gib=private/2**30,owned_process_count=len(tree))
    return result


def pressured(value):
    return ((value['commit_fraction'] is not None and value['commit_fraction']>=GUARD['pause_commit'])
            or value['available_ram_gib']<GUARD['pause_ram_gib']
            or value['process_count']>=GUARD['pause_processes'])


def recovered(value):
    return ((value['commit_fraction'] is None or value['commit_fraction']<GUARD['resume_commit'])
            and value['available_ram_gib']>=GUARD['resume_ram_gib']
            and value['process_count']<GUARD['resume_processes'])


class MemoryGate:
    def __init__(self,path,capture_diagnostics=True):
        self.path=Path(path);self.next_check=0;self.capture_diagnostics=capture_diagnostics
        self._captured_incident=False
    def _capture_pressure(self):
        if not self.capture_diagnostics or self._captured_incident:return
        self._captured_incident=True
        def capture():
            try:
                from runtime.audit import process_snapshot
                snapshot=process_snapshot(max_seconds=.5,max_rows=5000)
                # Do not block the dispatch gate on process metadata retrieval.
                stamp=datetime.now().strftime('%Y%m%d_%H%M%S_%f')
                write(self.path.parent/f'pressure_processes_{stamp}.json',snapshot,optional=True)
            except Exception as error:
                print(f'Optional pressure snapshot failed: {error}',file=sys.stderr,flush=True)
        threading.Thread(target=capture,daemon=True,name='pressure-process-snapshot').start()
    def wait(self):
        if time.monotonic()<self.next_check:return
        # The pause decision must not enumerate process trees. Under a process
        # storm children(recursive=True) can stall before protection is applied.
        value=sample()
        if pressured(value):
            while not recovered(value):
                write(self.path,dict(state='paused_for_memory',**value),optional=True)
                self._capture_pressure()
                try:
                    with self.path.with_suffix('.history.jsonl').open('a',encoding='utf8') as history:
                        history.write(json.dumps(dict(state='paused_for_memory',**value))+'\n')
                except OSError as error:
                    print(f'Optional memory history failed: {error}',file=sys.stderr,flush=True)
                time.sleep(GUARD['poll_seconds']);value=sample()
            self._captured_incident=False
        write(self.path,dict(state='running',**value),optional=True)
        # Telemetry polls at 5s; the dispatch gate checks cheaply every second.
        self.next_check=time.monotonic()+1.


