import json
import tempfile
import unittest
from pathlib import Path

from verify_rebased_exact_prefix import verify


ROOT = Path(__file__).parent
BASE = ROOT / 'measurements/infinite_survival/true_start_exact_prefix_q720_plus4.json'
SHORT = ROOT / 'measurements/infinite_survival/q1080_search_stage8.json'


class RebasedPrefixTests(unittest.TestCase):
    def test_new_branch_replays_from_verified_base(self):
        result = verify(BASE, SHORT)
        self.assertTrue(result['ok'])
        self.assertEqual(result['horizon'], 359590)

    def test_changed_endpoint_is_rejected(self):
        candidate = json.loads(SHORT.read_text(encoding='utf-8'))
        candidate['final_pair_hex'][1]['numerator'] = '0'
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'bad.json'
            path.write_text(json.dumps(candidate), encoding='utf-8')
            self.assertEqual(verify(BASE, path)['reason'], 'wrong_final_pair_hex')


if __name__ == '__main__':
    unittest.main()
