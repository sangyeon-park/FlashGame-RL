"""Small exact cross-checks for the shared-denominator transition."""

import json
import unittest
from fractions import Fraction as F
from pathlib import Path

from analyze_infinite_survival import angle_pair_transition
from exact_integer_walk import State, walk
from audit_exact_action_prefix import (verify_exact_action_prefix,
                                       verify_exact_action_prefix_integer)
from plan_exact_chunks import plan
from plan_exact_chunks import state_from_certificate
from trim_exact_prefix import trim


class IntegerWalkTests(unittest.TestCase):
    def test_all_safe_branches_match_fraction(self):
        states = [(F(-1), F(0), State())]
        for _ in range(8):
            following_states = []
            for previous, current, state in states:
                choices = {a: z for a, z, _ in state.candidates()}
                for action in (-1, 0, 1):
                    angle = angle_pair_transition(previous, current,
                                                  F(501 + state.frame, 500), action)
                    self.assertEqual(action in choices, -110 <= angle <= 80)
                    if action in choices:
                        self.assertEqual(F(choices[action], 150000 * state.denominator),
                                         angle)
                        successor = State(state.frame, state.previous,
                                          state.current, state.denominator)
                        successor.advance(choices[action])
                        following_states.append((current, angle, successor))
            states = following_states[:30]

    def test_modulo_impulse_at_later_cycles(self):
        for frame in (179499, 179500, 179501, 359499, 359500, 540001):
            state = State(frame-1, -1, 0, 1)
            choices = {a: z for a, z, _ in state.candidates()}
            q = F(500+frame, 500)
            for action in (-1, 0, 1):
                angle = angle_pair_transition(F(-1), F(0), q, action)
                self.assertEqual(action in choices, -110 <= angle <= 80)
                if action in choices:
                    self.assertEqual(F(choices[action], 150000), angle)

    def test_replays_existing_certified_prefix(self):
        path = Path('measurements/infinite_survival/true_start_exact_prefix_3000.json')
        source = json.loads(path.read_text(encoding='utf-8'))
        certificate, result = walk(source, 3000)
        self.assertTrue(result['reached_target'])
        self.assertEqual(certificate['final_pair_hex'], source['final_pair_hex'])
        self.assertEqual(verify_exact_action_prefix(source),
                         verify_exact_action_prefix_integer(source))

    def test_integer_verifier_rejects_mutation(self):
        path = Path('measurements/infinite_survival/true_start_exact_prefix_534.json')
        source = json.loads(path.read_text(encoding='utf-8'))
        self.assertEqual(verify_exact_action_prefix(source),
                         verify_exact_action_prefix_integer(source))
        source['actions'][0] = 9
        self.assertFalse(verify_exact_action_prefix_integer(source)['ok'])

    def test_decimal_proposal_is_exactly_checked(self):
        path = Path('measurements/infinite_survival/true_start_exact_prefix_3000.json')
        source = json.loads(path.read_text(encoding='utf-8'))
        certificate, result = plan(source, 3100, 100, 32, 120)
        self.assertTrue(result['reached_target'])
        self.assertTrue(verify_exact_action_prefix_integer(certificate)['ok'])

    def test_unique_safe_reverse_trim(self):
        path = Path('measurements/infinite_survival/true_start_exact_prefix_3000.json')
        source = json.loads(path.read_text(encoding='utf-8'))
        shorter = trim(source, 2950)
        self.assertTrue(verify_exact_action_prefix_integer(shorter)['ok'])
        state = state_from_certificate(shorter)
        for action in source['actions'][2950:]:
            choice = state.next_for_action(action)
            self.assertIsNotNone(choice)
            state.advance(choice[1])
        self.assertEqual(state.endpoint(), source['final_pair_hex'])


if __name__ == '__main__':
    unittest.main()
