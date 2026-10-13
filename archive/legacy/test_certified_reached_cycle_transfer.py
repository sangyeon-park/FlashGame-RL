import json
import tempfile
import unittest
from pathlib import Path

from certified_reached_cycle_transfer import verify_transfer,digest
from continue_exact_prefix import continue_prefix
from verify_reached_cycle_transfer import verify_report


class ReachedCycleTransferTests(unittest.TestCase):
    def setUp(self):
        folder=Path('measurements/infinite_survival')
        self.source=json.loads((folder/'true_start_exact_prefix_3000.json').read_text())
        self.target,_=continue_prefix(self.source,3100)

    def test_short_exact_transfer(self):
        result=verify_transfer(self.source,self.target,100,6)
        self.assertTrue(result['ok'],result)
        self.assertFalse(result['all_k_induction_proven'])

    def test_rejects_nonmatching_prefix(self):
        self.target['actions'][0]=9
        result=verify_transfer(self.source,self.target,100,6)
        self.assertEqual(result['reason'],'nonmatching_action_prefix')

    def test_rejects_insufficient_lipschitz(self):
        result=verify_transfer(self.source,self.target,100,2)
        self.assertEqual(result['reason'],'lipschitz_bound_too_small')

    def test_portable_report_rechecks_hashes_and_steps(self):
        with tempfile.TemporaryDirectory() as folder:
            source_path=Path(folder)/'source.json'
            target_path=Path(folder)/'target.json'
            source_path.write_text(json.dumps(self.source),encoding='utf-8')
            target_path.write_text(json.dumps(self.target),encoding='utf-8')
            report=verify_transfer(self.source,self.target,100,6)
            report.update(kind='exact_reached_cycle_transfer_v1',
                source_sha256=digest(source_path),target_sha256=digest(target_path))
            self.assertTrue(verify_report(report,source_path,target_path)['ok'])
            report['steps']=99
            self.assertEqual(verify_report(report,source_path,target_path)['reason'],
                             'report_mismatch')


if __name__=='__main__':unittest.main()
