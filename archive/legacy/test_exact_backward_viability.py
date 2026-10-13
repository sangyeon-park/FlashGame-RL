"""Regression checks for exact all-action predecessor unions."""

import unittest
from fractions import Fraction as F

from exact_backward_viability import (
    Cell, predecessor_branches, prune_contained, viable_layers,
)


def successors(state, q):
    x,y = state
    for action in (-1,0,1):
        raw = (2+q/300)*y-x+action*q
        z = raw-360*((raw+180)//360)
        if -110 <= z <= 80:
            yield (y,z)


def brute_survives(state, q, horizon):
    states = {state}
    for step in range(horizon):
        states = {next_state for state in states
                  for next_state in successors(state,q+F(step,500))}
        if not states:
            return False
    return True


class ExactBackwardViabilityTests(unittest.TestCase):
    def test_tangent_point_is_retained(self):
        target = Cell.rectangle(0,0,80,80)
        branches = list(predecessor_branches(target,F(360)))
        self.assertTrue(any(cell.contains((-80,0)) for _,_,cell in branches))
        self.assertTrue(all(len(cell.vertices) <= 2 for _,_,cell in branches))

    def test_complete_one_and_two_step_samples(self):
        for horizon in (1,2):
            q = F(360)-F(1,500)
            layers = viable_layers(q,horizon)
            self.assertEqual(len(layers),horizon+1)
            for x in (-110,-80,-1,0,1,80):
                for y in (-110,-80,-1,0,1,80):
                    state = (F(x),F(y))
                    expected = brute_survives(state,q,horizon)
                    found = any(cell.contains(state) for cell in layers[0])
                    self.assertEqual(found,expected,(horizon,state))

    def test_known_one_step_death_and_zero_survival(self):
        cells = viable_layers(F(360),1)[0]
        self.assertFalse(any(cell.contains((80,80)) for cell in cells))
        self.assertTrue(any(cell.contains((0,0)) for cell in cells))

    def test_containment_pruning_preserves_sampled_union(self):
        full = viable_layers(F(360)-F(1,500),3,prune=False)[0]
        reduced = prune_contained(full)
        self.assertLess(len(reduced),len(full))
        for x in (-110,-80,-1,0,1,80):
            for y in (-110,-80,-1,0,1,80):
                p = (F(x),F(y))
                self.assertEqual(any(c.contains(p) for c in full),
                                 any(c.contains(p) for c in reduced))


if __name__ == '__main__':
    unittest.main()
