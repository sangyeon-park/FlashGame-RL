"""Run the migrated tests with full logs on disk and compact failure output."""
from pathlib import Path
import json
import sys
import unittest
import contextlib
import torch
from runtime.paths import PROJECT_ROOT


if __name__=='__main__':
    torch.set_num_threads(1)
    sys.path.insert(0,str(PROJECT_ROOT))
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--report-dir',type=Path,default=PROJECT_ROOT/'docs/migration/validation')
    parser.add_argument('modules',nargs='*')
    args=parser.parse_args()
    destination=args.report_dir;destination.mkdir(parents=True,exist_ok=True)
    modules=args.modules
    suite=unittest.defaultTestLoader.loadTestsFromNames(modules) if modules else unittest.defaultTestLoader.discover(str(PROJECT_ROOT/'tests'),top_level_dir=str(PROJECT_ROOT))
    with (destination/'tests.log').open('w',encoding='utf8') as log, contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
        result=unittest.TextTestRunner(stream=log,verbosity=2).run(suite)
    problems=[(str(test),detail) for test,detail in result.errors+result.failures]
    # Keep the end of each traceback: that is where the exception and its message are.
    failures=[dict(test=test,detail=detail if len(detail)<=5000 else detail[:1000]+'\n...\n'+detail[-4000:]) for test,detail in problems]
    report=dict(tests_run=result.testsRun,successful=result.wasSuccessful(),skipped=len(result.skipped),failures=failures)
    (destination/'tests.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    print('Tests:',result.testsRun,'Failures:',len(result.failures),'Errors:',len(result.errors),'Skipped:',len(result.skipped),flush=True)
    for test,detail in problems:
        lines=[line for line in detail.splitlines() if line.strip()]
        print(test,lines[-1][:300] if lines else '',flush=True)
    # Tracebacks for CI logs, where the report directory is only an artifact.
    for test,detail in problems:
        print('\n=== '+test,flush=True)
        print('\n'.join(detail.splitlines()[-25:]),flush=True)
    sys.exit(0 if result.wasSuccessful() else 1)
