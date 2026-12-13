import json
from pathlib import Path
import tempfile
import unittest
from experiments.qwop.html.ablation_queue import validate_plan,verify_completion,run

class AblationQueueTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name);self.group=self.root/'trial';self.group.mkdir()
        self.output=self.root/'out';self.output.mkdir()
        self.config={'num_envs':128,'num_steps':32,'seed':1}
        self.env={'game':'qwop'}
        self.manifest=self.group/'manifest.json'
        self.write(self.manifest,{'fresh_only':True,'speed_study':True,'group':str(self.group),
                   'jobs':[{'output':str(self.output),'config':self.config,'env_config':self.env,'requested_total_timesteps':30000000}]})
    def write(self,path,x):path.write_text(json.dumps(x),encoding='utf8')
    def complete(self):
        self.write(self.output/'status.json',{'state':'completed','global_step':29999104})
        self.write(self.output/'config.json',{'config':self.config,'env_config':self.env,'model_initialization':{'kind':'fresh'}})
        self.write(self.group/'study_status.json',{'state':'completed'})
        self.write(self.group/'launch_status.json',{'exit_code':0})
        (self.output/'final.pt').write_bytes(b'checkpoint-presence-fixture')
    def test_duplicate_and_resumed_trials_refused(self):
        with self.assertRaises(ValueError):validate_plan({'manifests':[str(self.manifest)]*2})
        m=json.loads(self.manifest.read_text());m['jobs'][0]['resume']='old.pt';self.write(self.manifest,m)
        with self.assertRaises(ValueError):validate_plan({'manifests':[str(self.manifest)]})
    def test_already_started_trial_refused(self):
        self.write(self.group/'launch_status.json',{'state':'running'})
        with self.assertRaises(ValueError):validate_plan({'manifests':[str(self.manifest)]})
    def test_pqn_pipeline_config_must_match_queued_trial(self):
        m=json.loads(self.manifest.read_text());m.pop('speed_study')
        m['jobs'][0]['config']['algorithm']='pqn'
        m['pqn_config']=dict(m['jobs'][0]['config']);self.write(self.manifest,m)
        self.assertEqual(validate_plan({'manifests':[str(self.manifest)]}),[self.manifest.resolve()])
        m['pqn_config']['seed']=3;self.write(self.manifest,m)
        with self.assertRaises(ValueError):validate_plan({'manifests':[str(self.manifest)]})
    def test_ambiguous_pipeline_refused(self):
        m=json.loads(self.manifest.read_text());m['pqn_config']=dict(self.config);self.write(self.manifest,m)
        with self.assertRaises(ValueError):validate_plan({'manifests':[str(self.manifest)]})
    def test_normal_completion_required(self):
        self.complete();self.assertEqual(verify_completion(self.manifest,0)['frames'],29999104)
        with self.assertRaises(RuntimeError):verify_completion(self.manifest,1)
        self.write(self.output/'status.json',{'state':'stopped_by_user','global_step':4096})
        with self.assertRaises(RuntimeError):verify_completion(self.manifest,0)
    def test_partial_budget_and_mismatched_config_refused(self):
        self.complete();self.write(self.output/'status.json',{'state':'completed','global_step':4096})
        with self.assertRaises(RuntimeError):verify_completion(self.manifest,0)
        self.complete();x=json.loads((self.output/'config.json').read_text());x['config']['seed']=3;self.write(self.output/'config.json',x)
        with self.assertRaises(RuntimeError):verify_completion(self.manifest,0)
    def test_cancelled_before_dispatch_and_no_automatic_resume(self):
        plan=self.root/'plan.json';self.write(plan,{'manifests':[str(self.manifest)]})
        (self.root/'STOP_QUEUE').touch();self.assertEqual(run(plan),1)
        self.assertEqual(json.loads((self.root/'queue_status.json').read_text())['state'],'cancelled')
        with self.assertRaises(RuntimeError):run(plan)
