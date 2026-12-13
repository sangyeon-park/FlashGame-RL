
from runtime.paths import PROJECT_ROOT, resource_path
import json
from pathlib import Path
import tempfile
import unittest
from experiments.qwop.html.queue import verify


class QueueCompletionTests(unittest.TestCase):
    def setUp(self):
        self.directory=tempfile.TemporaryDirectory();self.root=Path(self.directory.name)
        self.output=self.root/'output';self.output.mkdir()
        self.manifest=self.root/'manifest.json'
        self.put('manifest.json',dict(group=str(self.root),jobs=[dict(output=str(self.output))],
            fast_offpolicy_config=dict(total_timesteps=1000,num_envs=128)))
        self.put('launch_status.json',dict(state='completed',exit_code=0))
        self.put('scheduled_entry.json',dict(state='completed',exit_code=0))
        self.put('output/results.json',dict(state='completed',global_step=1024))
        (self.output/'final.pt').write_bytes(b'checkpoint presence fixture')
    def put(self,name,value):
        (self.root/name).write_text(json.dumps(value),encoding='utf8')
    def tearDown(self):self.directory.cleanup()
    def test_batch_boundary_completion(self):self.assertEqual(verify(self.manifest)['global_step'],1024)
    def test_success_state_with_short_budget_rejected(self):
        self.put('output/results.json',dict(state='completed',global_step=896))
        with self.assertRaises(RuntimeError):verify(self.manifest)
    def test_unsuccessful_supervisor_rejected(self):
        self.put('launch_status.json',dict(state='failed',exit_code=1))
        with self.assertRaises(RuntimeError):verify(self.manifest)
    def test_missing_final_rejected(self):
        (self.output/'final.pt').unlink()
        with self.assertRaises(RuntimeError):verify(self.manifest)


if __name__=='__main__':unittest.main()
