"""Failure-path tests: fast pressure checks and owned-resource cleanup."""

from runtime.paths import PROJECT_ROOT, resource_path
import contextlib
import io
import json
import hashlib
import os
from pathlib import Path
import queue
import tempfile
import threading
import unittest
from unittest.mock import Mock, patch

import torch

import experiments.qwop.html.ablation as monitor
import runtime.memory as memory
from configs.schema import EnvConfig, PPOConfig
from games.qwop.html.runtimes.chrome import ChromeRuntime
from training.trainers.on_policy import train


def pressure(count):
    return dict(at='test',commit_fraction=.5,available_ram_gib=20.,process_count=count)


class ResourceSafetyTests(unittest.TestCase):
    @unittest.skipUnless(os.name=='nt','Windows named mutex protection')
    def test_duplicate_study_is_rejected_before_creating_job_or_child(self):
        import win32api,win32event
        from runtime.study import launch
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);group=root/'measurement';group.mkdir()
            baseline=root/'RL/results/qwop/original'
            name='Local\\QWOP_single_study_'+hashlib.sha256(str(root.resolve()).casefold().encode()).hexdigest()[:24]
            acquired=threading.Event();release=threading.Event()
            def hold():
                handle=win32event.CreateMutex(None,False,name)
                win32event.WaitForSingleObject(handle,1000);acquired.set()
                release.wait(10)
                win32event.ReleaseMutex(handle);win32api.CloseHandle(handle)
            owner=threading.Thread(target=hold);owner.start()
            try:
                self.assertTrue(acquired.wait(5))
                manifest=group/'manifest.json'
                manifest.write_text(json.dumps(dict(group=str(group),baseline=str(baseline))))
                with patch('win32job.CreateJobObject') as create_job:
                    self.assertEqual(launch(manifest),1)
                    create_job.assert_not_called()
                self.assertIn('Another QWOP study',json.loads((group/'launch_status.json').read_text())['error'])
            finally:
                release.set();owner.join(5)

    def test_pressure_sample_does_not_enumerate_owned_tree(self):
        with patch.object(monitor.psutil,'pids',return_value=list(range(1200))), \
             patch.object(monitor.psutil,'Process') as process:
            value=monitor.sample(123)
        self.assertTrue(monitor.pressured(value))
        process.assert_not_called()
        self.assertIsNone(value['owned_private_gib'])

    def test_preflight_pressure_stops_before_creating_browser_worlds(self):
        with patch.object(monitor,'sample',return_value=pressure(1200)), \
             patch('envs.qwop.html.env.VectorQWOPEnv') as environment:
            with self.assertRaisesRegex(RuntimeError,'Memory pressure during preflight'):
                monitor.preflight(dict(jobs=[{}]))
        environment.assert_not_called()

    def test_gate_checks_system_only_and_preserves_pause_history(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'memory_gate.json'
            with patch.object(memory,'sample',side_effect=[pressure(1200),pressure(500)]) as sample, \
                 patch.object(memory.time,'sleep'):
                memory.MemoryGate(path,capture_diagnostics=False).wait()
            self.assertEqual(sample.call_args_list[0].args,())
            self.assertEqual(sample.call_args_list[1].args,())
            self.assertEqual(json.loads(path.read_text())['state'],'running')
            row=json.loads(path.with_suffix('.history.jsonl').read_text())
            self.assertEqual(row['state'],'paused_for_memory')
            self.assertEqual(row['process_count'],1200)

    def test_history_permission_error_does_not_fail_recovered_training(self):
        with patch.object(memory,'sample',side_effect=[pressure(1200),pressure(500)]), \
             patch.object(memory,'write'),patch.object(memory.time,'sleep'), \
             patch.object(Path,'open',side_effect=PermissionError('reader contention')), \
             contextlib.redirect_stderr(io.StringIO()) as stderr:
            memory.MemoryGate(Path('unused.json'),capture_diagnostics=False).wait()
        self.assertIn('Optional memory history failed',stderr.getvalue())

    def test_baseline_failure_does_not_allocate_training_environment(self):
        class FakeQWOPEnv:
            observation_dim=288;action_dim=16;worker_count=1;engine_version='fake'
            instance=None
            def __init__(self,*args):
                self.closed=False;FakeQWOPEnv.instance=self
            def close(self):self.closed=True
        config=PPOConfig(num_envs=2,num_steps=2,num_minibatches=2,hidden_size=8)
        env=EnvConfig(.01,-5.,'divide_100','float64',3,3,1,game='qwop',qwop_backend='chrome')
        with tempfile.TemporaryDirectory() as directory, \
             patch('envs.qwop.html.env.VectorQWOPEnv',FakeQWOPEnv), \
             patch('training.trainers.on_policy.evaluate_random_baseline',side_effect=RuntimeError('baseline failed')), \
             contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(RuntimeError,'baseline failed'):
                train(config,env,4,Path(directory)/'run','test','cpu')
        # Baseline evaluation now precedes persistent training-world allocation.
        # A failed baseline must never start a browser environment to clean up.
        self.assertIsNone(FakeQWOPEnv.instance)

    def test_close_cleans_owned_orphan_without_terminating_dead_root(self):
        runtime=ChromeRuntime.__new__(ChromeRuntime)
        runtime.closed=False;runtime.requests=queue.Queue();runtime.thread=Mock()
        runtime.thread.is_alive.return_value=False
        root=Mock();root.is_running.side_effect=[True,False]
        child=Mock();child.is_running.return_value=True
        root.children.return_value=[child];runtime._owned_processes=[root]
        with patch('games.qwop.html.runtimes.chrome.psutil.wait_procs',return_value=([],[])):
            runtime.close();runtime.close()
        root.terminate.assert_not_called()
        child.terminate.assert_called_once()
        self.assertEqual(runtime._owned_processes,[])


if __name__=='__main__':
    torch.set_num_threads(1)
    unittest.main()
