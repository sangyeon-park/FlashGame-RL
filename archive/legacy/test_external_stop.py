import unittest
from audit_external_stop import audit
from search_external_recovery import search
from external_planner import Planner,advance,PLAN_LEAD


class StopAuditTests(unittest.TestCase):
    def test_adaptive_online_recovery_and_return_to_base_width(self):
        state=(4.279085073620081,-10116356.74897037,1.4263616912066936,719.9559999967986)
        frame=359478;planner=Planner(adaptive_recovery=True)
        plan=planner.make_plan(frame,state,'')
        for _ in range(50):
            prefix=plan['actions'][frame-int(plan['base']):][:PLAN_LEAD]
            self.assertEqual(len(prefix),PLAN_LEAD)
            future=planner.make_plan(frame,state,prefix)
            for c in prefix:state=advance(state,ord(c)-49);frame+=1
            plan=future
        self.assertEqual(frame,359478+50*PLAN_LEAD)
        self.assertEqual({r['width'] for r in planner.stats},{64,planner.recovery_width})
        self.assertEqual(planner.policy.width,64)
        self.assertEqual(planner.policy.cell,0.)

    def test_recovery_search_replays_witness(self):
        result=search((0.,1.,0.,1.),1,1.02,width=32)
        self.assertEqual(result['status'],'target_reached')
        self.assertGreaterEqual(result['last_safe_q'],1.02)
        self.assertTrue(result['scalar_replay_verified'])

    def test_recovery_search_agrees_with_exhaustive_dead_state(self):
        state=(-.20403724908828735,-10117439.225475674,-.06801241636276245,719.9879999967978)
        result=search(state,359494,720.02,width=4096,cell=0,margin=0)
        self.assertEqual(result['counts'],[3,9,27,81,243,0])
        self.assertFalse(result['pruning_used'])

    def test_exact_state_has_no_six_update_survivor(self):
        report=dict(last_safe_frame=359493,final_state_before_next_update=[
            -0.20403724908828735,-10117439.225475674,-0.06801241636276245,719.9879999967978])
        result=audit(report)
        self.assertEqual(result['status'],'all_branches_extinct_in_model')
        self.assertFalse(result['pruning_used'])
        self.assertEqual([c['survivors'] for c in result['counts']],[3,9,27,81,243,0])
        self.assertEqual(len(result['actions']),5)

    def test_cap_is_not_impossibility(self):
        report=dict(last_safe_frame=359493,final_state_before_next_update=[
            -0.20403724908828735,-10117439.225475674,-0.06801241636276245,719.9879999967978])
        self.assertEqual(audit(report,cap=2)['status'],'resource_cap_NOT_extinction')


if __name__=='__main__':unittest.main()
