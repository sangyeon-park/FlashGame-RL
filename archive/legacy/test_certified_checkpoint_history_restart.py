import json
from pathlib import Path
import tempfile
import unittest

from certified_checkpoint_history_restart import terminal_pair_stream


class CheckpointHistoryRestartTests(unittest.TestCase):
    def test_stream_only_terminal_pair_and_form_common_exact_denominator(self):
        example=dict(kind='exact_true_start_action_prefix_v1',
            actions=[-1,0,1]*20,
            final_pair_hex=[dict(numerator='-7',denominator='f'),
                            dict(numerator='c',denominator='23')],
            tail_policy=dict(status='ignored'))
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'prefix.json'
            path.write_text(json.dumps(example,indent=2),encoding='utf-8')
            pair,denominator=terminal_pair_stream(path)
            self.assertEqual((pair,denominator),((-49,36),105))


if __name__=='__main__':
    unittest.main()
