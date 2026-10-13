import json
import unittest
from pathlib import Path
from unittest.mock import patch

import gmpy2

from certified_fast_tail import certify, interval_step, verify
from exact_integer_walk import State
from receding_certified_beam import extend
from search_exact_collapse_continuation import beam_propose_mpfr


class FastTailTests(unittest.TestCase):
    def test_unsafe_uncommitted_outlook_is_not_accepted(self):
        state = State(previous=gmpy2.mpz(-1), current=gmpy2.mpz(0),
                      denominator=gmpy2.mpz(1))
        source = dict(kind='exact_true_start_action_prefix_v1',
            q0='501/500', initial_pair=['-1', '0'], horizon=0,
            actions=[], final_pair_hex=state.endpoint())
        self.assertIsNotNone(state.next_for_action(-1))
        def invalid_outlook(*args, **kwargs):
            return [(120, 0, (-1,)*120)]
        with patch('receding_certified_beam.beam_propose_mpfr', invalid_outlook):
            candidate, report = extend(source, 1, progress_every=0,
                                       preserve_lookahead=True)
        self.assertEqual(candidate['horizon'], 0)
        self.assertFalse(report['reached_target'])

    def test_checkpoint_keeps_full_outlook_and_rejects_short_proposals(self):
        state = State(previous=gmpy2.mpz(-1), current=gmpy2.mpz(0),
                      denominator=gmpy2.mpz(1))
        source = dict(kind='exact_true_start_action_prefix_v1',
            q0='501/500', initial_pair=['-1', '0'], horizon=0,
            actions=[], final_pair_hex=state.endpoint())
        horizons = []
        def tracked(origin, suffixes, horizon, precision, policy, width, **kwargs):
            horizons.append(horizon)
            return beam_propose_mpfr(origin, suffixes, horizon, precision,
                                     policy, width, **kwargs)
        with patch('receding_certified_beam.beam_propose_mpfr', tracked):
            candidate, report = extend(source, 200, progress_every=0,
                                       preserve_lookahead=True)
        self.assertTrue(report['reached_target'])
        self.assertEqual(horizons, [120, 120, 120])
        for action in candidate['actions']:
            choice = state.next_for_action(action)
            self.assertIsNotNone(choice)
            state.advance(choice[1])
        self.assertEqual(state.endpoint(), candidate['final_pair_hex'])
        def shortened(origin, suffixes, horizon, precision, policy, width, **kwargs):
            return beam_propose_mpfr(origin, suffixes, 40, precision,
                                     policy, width, **kwargs)
        with patch('receding_certified_beam.beam_propose_mpfr', shortened):
            rejected, failure = extend(source, 20, progress_every=0,
                                      preserve_lookahead=True)
        self.assertEqual(rejected['horizon'], 0)
        self.assertFalse(failure['reached_target'])

    def test_failed_narrow_search_widens_and_commits_only_safe_actions(self):
        state = State(previous=gmpy2.mpz(-1), current=gmpy2.mpz(0),
                      denominator=gmpy2.mpz(1))
        source = dict(kind='exact_true_start_action_prefix_v1',
            q0='501/500', initial_pair=['-1', '0'], horizon=0,
            actions=[], final_pair_hex=state.endpoint())
        def fail_narrow(origin, suffixes, horizon, precision, policy, width,
                        **kwargs):
            if width < 256:
                return []
            return beam_propose_mpfr(origin, suffixes, horizon, precision,
                                     policy, width, **kwargs)
        with patch('receding_certified_beam.beam_propose_mpfr', fail_narrow):
            candidate, report = extend(source, 200, progress_every=0,
                                       adaptive=True)
        self.assertTrue(report['reached_target'])
        self.assertEqual(len(report['fallback_events']), 1)
        for action in candidate['actions']:
            choice = state.next_for_action(action)
            self.assertIsNotNone(choice)
            state.advance(choice[1])
        self.assertEqual(state.endpoint(), candidate['final_pair_hex'])

    def test_new_beam_actions_and_endpoint_by_full_integer_replay(self):
        state = State(previous=gmpy2.mpz(-1), current=gmpy2.mpz(0),
                      denominator=gmpy2.mpz(1))
        source = dict(kind='exact_true_start_action_prefix_v1',
            q0='501/500', initial_pair=['-1', '0'], horizon=0,
            actions=[], final_pair_hex=state.endpoint())
        candidate, report = extend(source, 200, progress_every=0)
        self.assertTrue(report['reached_target'])
        for action in candidate['actions']:
            choice = state.next_for_action(action)
            self.assertIsNotNone(choice)
            state.advance(choice[1])
        self.assertEqual(state.endpoint(), candidate['final_pair_hex'])

    def test_existing_true_start_path_against_exact_sequential_replay(self):
        path = Path(__file__).parent/'measurements/infinite_survival/true_start_exact_prefix_3000.json'
        candidate = json.loads(path.read_text(encoding='utf-8'))
        initial = State(previous=gmpy2.mpz(-1), current=gmpy2.mpz(0),
                        denominator=gmpy2.mpz(1))
        source = dict(kind='exact_true_start_action_prefix_v1',
            q0='501/500', initial_pair=['-1', '0'], horizon=0,
            actions=[], final_pair_hex=initial.endpoint())
        rebuilt, report = certify(source, candidate['horizon'],
            fixed_actions=candidate['actions'], progress_every=0)
        for action in candidate['actions']:
            chosen = initial.next_for_action(action)
            self.assertIsNotNone(chosen)
            initial.advance(chosen[1])
        self.assertEqual(rebuilt['final_pair_hex'], initial.endpoint())
        self.assertEqual(rebuilt['final_pair_hex'], candidate['final_pair_hex'])
        self.assertTrue(report['ok'])
        candidate['final_pair_hex'][1]['numerator'] = '0'
        self.assertEqual(verify(source, candidate)['reason'], 'wrong_final_pair_hex')

    def test_safe_boundary_and_straddling_interval(self):
        scale = gmpy2.mpz(1) << 128
        safe = interval_step((-80*scale, -80*scale), (0, 0), scale, 1, 0)
        self.assertEqual(safe[0], (80*scale, 80*scale))
        self.assertIsNone(interval_step((-80*scale-1, -80*scale),
                                       (0, 0), scale, 1, 0))

    def test_enclosures_against_exact_high_q_with_both_wrap_directions(self):
        scale = gmpy2.mpz(1) << 128
        wraps = set()
        accepted = 0
        for previous in (-109, -51, 0, 27, 79):
            for current in (-103, -30, 0, 41, 73):
                state = State(2400000, gmpy2.mpz(previous*7+1),
                    gmpy2.mpz(current*7-2), gmpy2.mpz(7))
                p = divmod(state.previous*scale, state.denominator)
                c = divmod(state.current*scale, state.denominator)
                for action in (-1, 0, 1):
                    result = interval_step((p[0], p[0]+bool(p[1])),
                        (c[0], c[0]+bool(c[1])), scale, state.frame+1, action)
                    exact = state.next_for_action(action)
                    if result is not None:
                        accepted += 1
                        wraps.add(result[1])
                        self.assertIsNotNone(exact)
                        lo, hi = result[0]
                        denominator = 150000*state.denominator
                        self.assertLessEqual(lo*denominator, exact[1]*scale)
                        self.assertLessEqual(exact[1]*scale, hi*denominator)
                    elif exact is not None:
                        self.fail('wide-margin exact action not enclosed')
        self.assertGreater(accepted, 10)
        self.assertTrue(any(wrap < 0 for wrap in wraps))
        self.assertTrue(any(wrap > 0 for wrap in wraps))


if __name__ == '__main__':
    unittest.main()
