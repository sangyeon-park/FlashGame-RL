"""Check composition with a pinned base and reject forged base reports."""

import json
import tempfile
import unittest
from pathlib import Path

from certified_endpoint_tube_transfer import verify


ROOT = Path('measurements/infinite_survival')
CERTIFICATE = ROOT/'reached_q360_to_q720_endpoint_tube.json'
BASE = ROOT/'reached_q360_to_q720_cycle_tube.json'


class EndpointTubeTransferTests(unittest.TestCase):
    def test_pinned_real_transfer_gives_stronger_tube(self):
        certificate = json.loads(CERTIFICATE.read_text(encoding='utf-8'))
        result = verify(certificate, BASE)
        self.assertTrue(result['ok'])
        self.assertEqual(result['steps'], 180000)
        self.assertTrue(result['finite_cycle_endpoint_tube_proven_given_verified_base'])
        self.assertTrue(result['contains_prior_lipschitz_square'])
        self.assertFalse(result['all_k_induction_proven'])
        self.assertFalse(result['arbitrary_tube_point_reachability_proven'])

    def test_modified_base_rejected(self):
        certificate = json.loads(CERTIFICATE.read_text(encoding='utf-8'))
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder)/'base.json'
            base.write_bytes(BASE.read_bytes()+b' ')
            self.assertEqual(verify(certificate, base)['reason'],
                             'base_hash_mismatch')


if __name__ == '__main__':
    unittest.main()
