"""Exact checks for the closed-grid alias obstruction."""

import json
import unittest
from pathlib import Path

from certified_grid_alias_obstruction import verify


CERT = Path('measurements/infinite_survival/uniform_grid_origin_alias.json')
SOURCE = Path('measurements/infinite_survival/true_start_exact_prefix_q360_plus4.json')


class GridAliasObstructionTests(unittest.TestCase):
    def test_pinned_reached_point_aliases_origin(self):
        result = verify(json.loads(CERT.read_text(encoding='utf-8')), SOURCE)
        self.assertTrue(result['ok'])
        self.assertFalse(result['backward_outer_extinction_certificate_possible'])
        self.assertTrue(result['conditional_on_preverified_source'])
        self.assertEqual(result['exact_cut_separating_reached_pair_from_origin'],
                         '-1/1000')

    def test_wrong_hash_rejected(self):
        cert = json.loads(CERT.read_text(encoding='utf-8'))
        cert['source_sha256'] = '0' * 64
        self.assertFalse(verify(cert, SOURCE)['ok'])


if __name__ == '__main__':
    unittest.main()
