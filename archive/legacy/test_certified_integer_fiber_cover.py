import unittest

from certified_history_residue_lift import lattice_at,original_start_alias_counterexample,replay
from certified_integer_fiber_cover import fixed_cover


def singleton_rows(fiber):
    return ((1,0,fiber[0]),(-1,0,-fiber[0]),
            (0,1,fiber[1]),(0,-1,-fiber[1]))


class IntegerFiberCoverTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lattice=lattice_at(12)
        cls.witnesses=original_start_alias_counterexample()['witnesses']

    def test_original_start_dead_fiber_is_independently_found(self):
        dead=self.witnesses[1]
        residue=tuple(dead['residue'])
        state=self.lattice.encode(replay(dead['actions'])[0])
        source_rows=singleton_rows(state.fiber)
        transition=self.lattice.advance()
        targets={transition.residue_step(residue,action):((),)
                 for action in (-1,0,1)}
        result=fixed_cover(self.lattice,residue,source_rows,targets)
        self.assertEqual(result['status'],'uncovered')
        self.assertEqual(tuple(map(int,result['witness_fiber'])),state.fiber)
        self.assertFalse(result['source_has_distinct_integer_fibers'])
        self.assertTrue(all(not action['safe'] for action in result['witness_actions']))
        self.assertTrue(result['independently_replayed_uncovered'])

    def test_nontrivial_integer_split_covers_continuous_gap(self):
        live=self.witnesses[0]
        residue=tuple(live['residue'])
        state=self.lattice.encode(replay(live['actions'])[0])
        transfer=self.lattice.advance()
        raw=(2*150000+513)*self.lattice.decode(state)[1] \
             -150000*self.lattice.decode(state)[0]
        turns=(raw+180*transfer.target.denominator)//(360*transfer.target.denominator)
        source_rows=transfer.predecessor_rows(residue,0,turns)
        following=transfer.safe_step(state,0)
        self.assertIsNotNone(following)
        boundary=following.fiber[1]
        # An open real slit (boundary,boundary+1) remains, but it
        # contains no integer fiber coordinate.
        targets={following.residue:[((0,1,boundary),),
                                    ((0,-1,-boundary-1),)]}
        result=fixed_cover(self.lattice,residue,source_rows,targets)
        self.assertEqual(result['status'],'covered')
        self.assertTrue(result['source_nonempty'])
        self.assertTrue(result['source_has_distinct_integer_fibers'])
        self.assertEqual(len(result['distinct_source_fiber_witnesses']),2)
        first,second=(tuple(map(int,pair))
                      for pair in result['distinct_source_fiber_witnesses'])
        self.assertNotEqual(first,second)
        self.assertFalse(result['all_future_invariant_proven'])

    def test_missing_target_cell_returns_exact_hole(self):
        live=self.witnesses[0]
        residue=tuple(live['residue'])
        state=self.lattice.encode(replay(live['actions'])[0])
        rows=singleton_rows(state.fiber)
        result=fixed_cover(self.lattice,residue,rows,{})
        self.assertEqual(result['status'],'uncovered')
        self.assertEqual(tuple(map(int,result['witness_fiber'])),state.fiber)


if __name__=='__main__':
    unittest.main()
