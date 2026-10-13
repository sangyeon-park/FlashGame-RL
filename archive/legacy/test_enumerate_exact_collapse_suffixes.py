import json
import unittest
from pathlib import Path

from enumerate_exact_collapse_suffixes import (enumerate_suffixes,
                                               verify_suffixes)


class CollapseSuffixTests(unittest.TestCase):
    def test_nominal_suffix_and_completeness(self):
        path=Path('measurements/infinite_survival/true_start_exact_prefix_3000.json')
        source=json.loads(path.read_text(encoding='utf-8'))
        certificate=enumerate_suffixes(source,4)
        self.assertIn(certificate['nominal_suffix'],certificate['suffixes'])
        self.assertTrue(verify_suffixes(certificate,source)['ok'])
        certificate['suffixes'].pop()
        self.assertFalse(verify_suffixes(certificate,source)['ok'])


if __name__=='__main__':unittest.main()
