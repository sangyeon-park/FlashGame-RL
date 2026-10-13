"""Bound stuck/excess read-only Git queries spawned by the Codex desktop app.

This limits the observed process storm, not native DLL faults in the app itself.
User terminals and all Git commands that could write repository state are excluded.
"""

from runtime.paths import PROJECT_ROOT, resource_path
from datetime import datetime
import json
from pathlib import Path
import threading
import time

import psutil

from runtime.audit import _process_rows


def readonly_query(args):
    args=list(args[1:])
    while args:
        arg=args.pop(0)
        if arg in ('-c','-C','--git-dir','--work-tree'):
            if not args:return False
            args.pop(0)
        elif arg in ('--no-pager','--no-optional-locks','--literal-pathspecs'):
            continue
        elif arg.startswith(('--git-dir=','--work-tree=')):
            continue
        else:
            return arg in ('status','diff','rev-parse','ls-files','show') and not any(
                a=='--output' or a.startswith('--output=') for a in args)
    return False


def codex_descendant(row,rows):
    seen=set();parent=row['parent']
    while parent in rows and parent not in seen:
        seen.add(parent);ancestor=rows[parent]
        if ancestor['name'].lower()=='codex.exe':return True
        parent=ancestor['parent']
    return False


def select_excess(queries,now,max_parallel=16,timeout_seconds=45):
    # Keep the youngest queries; an older hung query must not occupy the budget.
    ordered=sorted(queries,key=lambda q:q['created'],reverse=True)
    return [q for i,q in enumerate(ordered)
            if i>=max_parallel or now-q['created']>=timeout_seconds]


class GitQueryGuard:
    def __init__(self,path):
        self.path=Path(path);self.stop_event=threading.Event();self.thread=None

    def tick(self):
        snapshot=_process_rows();rows={r['pid']:r for r in snapshot}
        candidates=[r for r in snapshot if r['name'].lower()=='git.exe' and codex_descendant(r,rows)]
        queries=[];start=time.monotonic()
        for row in candidates:
            if time.monotonic()-start>.5:break
            try:
                p=psutil.Process(row['pid']);created=p.create_time();args=p.cmdline()
                if p.name().lower()!='git.exe' or not readonly_query(args):continue
                queries.append(dict(pid=p.pid,created=created,args=args))
            except (psutil.NoSuchProcess,psutil.AccessDenied):continue
        selected=select_excess(queries,time.time())
        current={r['pid']:r for r in _process_rows()} if selected else {}
        for query in selected:
            try:
                p=psutil.Process(query['pid'])
                # PID reuse and changed command/ancestry must not target another task.
                if p.create_time()!=query['created'] or not readonly_query(p.cmdline()):continue
                if p.pid not in current or not codex_descendant(current[p.pid],current):continue
                p.terminate()
                with self.path.open('a',encoding='utf8') as log:
                    log.write(json.dumps(dict(at=datetime.now().astimezone().isoformat(),
                        action='terminate_readonly_codex_query',codex_git_count=len(candidates),
                        reason='concurrency>16 or age>=45s',**query),ensure_ascii=False)+'\n')
            except (psutil.NoSuchProcess,psutil.AccessDenied,OSError):continue

    def start(self):
        def run():
            while not self.stop_event.is_set():
                try:self.tick()
                except Exception as error:
                    print(f'Optional Git query guard failed: {error}',flush=True)
                self.stop_event.wait(1.)
        self.thread=threading.Thread(target=run,daemon=True,name='codex-git-query-guard')
        self.thread.start()

    def close(self):
        self.stop_event.set()
        if self.thread:self.thread.join(timeout=1.)
