import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import unattended_survival_expansion as control
import run_certified_cycle_expansion as cycles


class UnattendedExpansionTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.source = self.root / 'q360_easy_phase.json'
        self.source.write_text('{"horizon":317000}', encoding='utf-8')
        self.digest = control.sha256_file(self.source)
        self.manifest_path = self.root / 'q360_cycle.json'
        self.manifest = dict(kind='certified_finite_survival_cycle_v1',
            status='verified', center_q=360, base_frame=137000,
            final_frame=317000, final_path=str(self.source), final_sha256=self.digest,
            verification=dict(ok=True, horizon=317000, added_actions=180000,
                all_tail_angles_enclosed_in_safe_arc=True, exact_endpoint_computed=True,
                finite_survival_proven_given_verified_base=True))
        control.write_json(self.manifest_path, self.manifest)
        self.pointer = dict(last_verified_entry_path=str(self.source),
            last_verified_entry_sha256=self.digest, last_verified_entry_frame=317000,
            # An unverified later checkpoint must never be selected for resume.
            partial_path=str(self.root / 'unverified.json'), partial_frame=359200)
        self.progress = self.root / 'progress.json'
        control.write_json(self.progress, self.pointer)
        self.directory = self.root / 'unattended'

    def test_resume_uses_verified_entry_and_preserves_partial_run(self):
        prepared = control.prepare(self.directory, self.progress)
        first = Path(prepared['run_directory'])
        control.write_json(first / 'progress.json', self.pointer)
        control.write_json(self.directory / 'latest_run.json', dict(run_directory=str(first)))
        partial = first / 'partial.json'
        partial.write_text('retained', encoding='utf-8')
        resumed = control.prepare(self.directory)
        second = Path(resumed['run_directory'])
        self.assertNotEqual(first, second)
        self.assertEqual(resumed['source_frame'], 317000)
        self.assertEqual(control.read_json(second / 'config.json')['source_path'], str(self.source))
        self.assertEqual(partial.read_text(), 'retained')

    def test_tampered_file_and_unverified_manifest_rejected(self):
        self.source.write_text('changed', encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'hash mismatch'):
            control.verified_entry(self.pointer)
        self.source.write_text('{"horizon":317000}', encoding='utf-8')
        for mutation in [dict(status='unresolved'), dict(final_frame=359200),
                         dict(verification=dict(ok=True, horizon=317000, added_actions=95000))]:
            control.write_json(self.manifest_path, dict(self.manifest, **mutation))
            with self.assertRaisesRegex(ValueError, 'full-cycle verification'):
                control.verified_entry(self.pointer)

    def test_duplicate_lock_and_pid_reuse_detection(self):
        lock = self.directory / 'worker.lock'
        with control.worker_lock(lock):
            with self.assertRaisesRegex(RuntimeError, 'another unattended worker'):
                with control.worker_lock(lock):
                    self.fail('second worker acquired the lock')
        with control.worker_lock(lock):
            pass
        prepared = control.prepare(self.directory, self.progress)
        run_directory = Path(prepared['run_directory'])
        identity = control.process_identity(os.getpid())
        self.assertIsNotNone(identity)
        control.write_json(run_directory / 'worker.json',
            dict(pid=os.getpid(), process_identity=identity, status='running'))
        control.write_json(self.directory / 'latest_run.json', dict(run_directory=str(run_directory)))
        self.assertTrue(control.status(self.directory)['process_alive'])
        self.assertTrue(control.request_stop(self.directory)['stop_requested'])
        self.assertTrue((run_directory / 'stop.request').exists())
        with self.assertRaisesRegex(RuntimeError, 'already running'):
            control.prepare(self.directory)
        control.write_json(run_directory / 'worker.json',
            dict(pid=os.getpid(), process_identity='reused-pid', status='running'))
        current = control.status(self.directory)
        self.assertFalse(current['process_alive'])
        self.assertEqual(current['status'], 'interrupted')

    def test_worker_records_errors_and_does_not_claim_extinction(self):
        prepared = control.prepare(self.directory, self.progress)
        run_directory = Path(prepared['run_directory'])
        with patch('run_certified_cycle_expansion.run', side_effect=ValueError('test failure')):
            with patch('unattended_survival_expansion.traceback.print_exc'):
                self.assertEqual(control.worker(run_directory), 1)
        record = control.read_json(run_directory / 'worker.json')
        self.assertEqual(record['status'], 'error')
        self.assertIn('test failure', record['error'])
        self.assertFalse(record['universal_extinction_proven'])
        with control.worker_lock(self.directory / 'worker.lock'):
            pass

    def simulate_cycle(self, verification_ok):
        source = dict(horizon=137000)
        stop = self.root / 'stop.request'
        output = self.root / 'cycles'

        def extend(base, target, **settings):
            return dict(horizon=target), dict(reached_target=True)

        def certify(base, target):
            return dict(horizon=target), dict(ok=True)

        def verify(base, candidate):
            # Request a graceful stop while a full cycle is being checked.
            stop.write_text('stop', encoding='utf-8')
            return dict(ok=verification_ok, horizon=candidate['horizon'], added_actions=180000)

        with patch.object(cycles, 'checked_source', return_value=source), \
                patch.object(cycles, 'extend', side_effect=extend), \
                patch.object(cycles, 'certify', side_effect=certify), \
                patch.object(cycles, 'verify', side_effect=verify):
            if verification_ok:
                cycles.run(self.source, self.digest, output, stop_file=stop)
            else:
                with self.assertRaisesRegex(ValueError, 'cycle verification failed'):
                    cycles.run(self.source, self.digest, output, stop_file=stop)
        return control.read_json(output / 'progress.json')

    def test_stop_waits_for_whole_cycle_then_retains_verified_entry(self):
        result = self.simulate_cycle(True)
        self.assertEqual(result['status'], 'stopped')
        self.assertEqual(result['completed_cycles'], 1)
        self.assertEqual(result['last_verified_entry_frame'], 317000)
        self.assertEqual(len(list((self.root / 'cycles').glob('*_cycle.json'))), 1)

    def test_verification_failure_never_promotes_resume_pointer(self):
        result = self.simulate_cycle(False)
        self.assertEqual(result['status'], 'verification_failed')
        self.assertEqual(result['completed_cycles'], 0)
        self.assertEqual(result['last_verified_entry_frame'], 137000)


if __name__ == '__main__':
    unittest.main()
