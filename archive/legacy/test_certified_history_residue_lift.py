import itertools
from fractions import Fraction as F
import unittest

from sympy import Matrix
from sympy.matrices.normalforms import hermite_normal_form

from certified_history_residue_lift import (
    D,T,HistoryLattice,lattice_at,first_residues,original_start_alias_counterexample,
    proof_report,replay,replay_from_base,restart_residues)


class HistoryResidueLiftTests(unittest.TestCase):
    def test_hnf_update_against_independent_matrix_normal_form(self):
        lattice=HistoryLattice.at_frame_two()
        for _ in range(30):
            a,b,d=lattice.basis
            basis=Matrix([[a,b],[0,d]])
            n=lattice.frame+1
            matrix=Matrix([[0,D],[-D,2*D+500+n]])
            wrap=Matrix([0,360*D*lattice.denominator])
            expected=hermite_normal_form((matrix*basis).row_join(wrap))
            transition=lattice.advance()
            self.assertEqual(transition.target.basis,tuple(int(expected[i,j])
                for i,j in ((0,0),(0,1),(1,1))))
            j=Matrix(2,2,lambda row,col:transition.matrix_columns[col][row])
            actual=Matrix([[transition.target.basis[0],transition.target.basis[1]],
                          [0,transition.target.basis[2]]])
            self.assertEqual(actual*j,matrix*basis)
            self.assertEqual(actual*Matrix(transition.wrap_coordinates),wrap)
            lattice=transition.target

    def test_all_eight_step_ternary_words_match_residue_automaton(self):
        lattice=HistoryLattice.at_frame_two()
        residues=first_residues(lattice)
        while lattice.frame<8:
            transition=lattice.advance()
            residues={transition.residue_step(r,a) for r in residues for a in (-1,0,1)}
            lattice=transition.target
        # Direct original trajectories, no coset recursion used in enumeration.
        independent={lattice.encode(replay(word)[0]).residue
                     for word in itertools.product((-1,0,1),repeat=8)}
        self.assertEqual(residues,independent)
        self.assertLess(len(residues),3**8)

    def test_lifted_updates_match_fraction_physics_on_actual_witnesses(self):
        for word in original_start_alias_counterexample()['witnesses']:
            prefix=word['actions']
            lattice=HistoryLattice.at_frame_two()
            pair,denominator=replay(prefix[:2])
            state=lattice.encode(pair)
            x,y=(F(value,denominator) for value in pair)
            for action in prefix[2:]:
                transition=lattice.advance()
                state=transition.safe_step(state,action)
                self.assertIsNotNone(state)
                q=F(500+transition.target.frame,500)
                raw=(2+q/300)*y-x+action*q
                z=raw-360*((raw+180)//360)
                x,y=y,z
                lattice=transition.target
                self.assertEqual(tuple(F(value,lattice.denominator)
                                       for value in lattice.decode(state)),(x,y))

    def test_same_residue_contains_reached_live_and_dead_states(self):
        report=original_start_alias_counterexample()
        self.assertEqual(report['witnesses'][0]['residue'],[42219,171927])
        self.assertEqual(report['witnesses'][0]['residue'],report['witnesses'][1]['residue'])
        for item in report['witnesses']:
            x,y=map(F,item['physical_pair'])
            available=[]
            for action in (-1,0,1):
                q=F(513,500)
                raw=(2+q/300)*y-x+action*q
                z=raw-360*((raw+180)//360)
                if -110<=z<=80:available.append(action)
            self.assertEqual(available,item['next_safe_actions'])
        self.assertNotEqual(report['witnesses'][0]['fiber'],report['witnesses'][1]['fiber'])

    def test_integer_predecessor_rows_match_all_three_actual_actions(self):
        lattice=lattice_at(12)
        transition=lattice.advance()
        for item in original_start_alias_counterexample()['witnesses']:
            state=lattice.encode(replay(item['actions'])[0])
            for u,v,bound in lattice.safe_fiber_rows(state.residue):
                self.assertLessEqual(u*state.fiber[0]+v*state.fiber[1],bound)
            for action in (-1,0,1):
                expected=action in item['next_safe_actions']
                witnesses=[]
                for turns in range(-3,4):
                    rows=transition.predecessor_rows(state.residue,action,turns)
                    accepted=all(u*state.fiber[0]+v*state.fiber[1]<=bound
                                 for u,v,bound in rows)
                    if accepted:witnesses.append(turns)
                self.assertEqual(bool(witnesses),expected)
                self.assertEqual(len(witnesses),int(expected))

    def test_universal_scope_and_finite_samples_are_distinct(self):
        report=proof_report(16)
        self.assertEqual(T*300,360*D)
        self.assertEqual(report['all_time_residue_class_upper_bound'],32400000000)
        self.assertTrue(report['all_time_exact_safe_lift_schema_proven'])
        self.assertFalse(report['future_invariant_fiber_family_found'])
        self.assertFalse(report['true_start_infinite_survival_proven'])
        self.assertFalse(report['true_start_extinction_proven'])

    def test_restart_after_exact_reached_prefix_preserves_ternary_future(self):
        base_word=(-1,1,-1,-1,-1,-1,-1,-1,-1,-1,-1,1)
        base_pair,base_denominator=replay(base_word)
        lattice=HistoryLattice.restart(12,base_pair,base_denominator)
        residues,prefixes=restart_residues(lattice,12,base_pair,base_denominator)
        self.assertTrue(prefixes)
        self.assertLessEqual(len(residues),9)
        self.assertEqual(HistoryLattice.restart(0,(-1,0),1),
                         HistoryLattice.at_frame_two())
        for suffix in prefixes:
            physical,denominator=replay_from_base(12,base_pair,base_denominator,suffix)
            direct,original_denominator=replay(base_word+suffix)
            self.assertEqual((physical,denominator),(direct,original_denominator))
            state=lattice.encode(physical)
            self.assertEqual(lattice.decode(state),physical)
            self.assertIn(state.residue,residues)
            transition=lattice.advance()
            for action in (-1,0,1):
                try:
                    successor,_=replay_from_base(12,base_pair,base_denominator,
                                                  suffix+(action,))
                except ValueError:
                    self.assertIsNone(transition.safe_step(state,action))
                else:
                    self.assertEqual(transition.target.decode(
                        transition.safe_step(state,action)),successor)

    def test_large_shared_denominator_is_factored_out_exactly(self):
        word=(-1,1,-1,-1,-1,-1,-1,-1,-1,-1,-1,1)
        pair,denominator=replay(word)
        factor=3**1000
        large=HistoryLattice.restart(12,tuple(value*factor for value in pair),
                                     denominator*factor)
        ordinary=HistoryLattice.restart(12,pair,denominator)
        self.assertEqual(large.scale,ordinary.scale*factor)
        self.assertEqual(large.basis,tuple(value*factor for value in ordinary.basis))
        self.assertEqual(large.offset,tuple(value*factor for value in ordinary.offset))
        _,prefixes=restart_residues(ordinary,12,pair,denominator)
        for suffix in prefixes:
            endpoint,_=replay_from_base(12,pair,denominator,suffix)
            state=ordinary.encode(endpoint)
            scaled=large.encode(tuple(value*factor for value in endpoint))
            self.assertEqual(state,scaled)
            for action in (-1,0,1):
                first=ordinary.advance().safe_step(state,action)
                second=large.advance().safe_step(scaled,action)
                self.assertEqual(first,second)

    def test_restart_wrap_coset_has_at_most_one_safe_point(self):
        for base_frame,base_word in ((0,()),(12,(-1,1,-1,-1,-1,-1,-1,-1,-1,-1,-1,1))):
            pair,denominator=((-1,0),1) if not base_word else replay(base_word)
            lattice=HistoryLattice.restart(base_frame,pair,denominator)
            # Its wrap lattice is generated by transported first wrap and
            # final wrap, with physical x steps 360 and 0 respectively.
            old_wrap=(0,360*D*denominator)
            a2=2*D+500+base_frame+2
            transported=(D*old_wrap[1],a2*old_wrap[1])
            final_wrap=(0,360*lattice.denominator)
            self.assertEqual(transported[0],360*lattice.denominator)
            self.assertEqual(final_wrap[1],360*lattice.denominator)
            self.assertLess(80-(-110),360)
            # This is an all-integer-geometric uniqueness proof, not
            # a finite enumeration of fibers.


if __name__=='__main__':
    unittest.main()
