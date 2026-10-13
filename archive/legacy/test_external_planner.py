"""Read-only physics/HTTP tests: never starts Ruffle."""
import csv
import json
import math
import random
import re
from pathlib import Path
import threading
import unittest
from urllib.error import HTTPError
from urllib.parse import urlencode, parse_qs
from urllib.request import urlopen

from external_planner import (Planner, advance, decode_number, encode_number,
                              server_for, PROTOCOL, RECOVERY_TRIGGER_Q,
                              in_recovery_window)
from external_planner import PLAN_LEAD
from benchmark_adaptive_recovery import resumable_branch


def avm_number(text):
    """Finite decimal subset of cd1a032 value.rs parse_float_impl/decimal_shift."""
    def shift(value,exponent):
        base=10.;negative=exponent<0;exponent=abs(exponent)
        while exponent:
            if exponent&1:value=value/base if negative else value*base
            exponent>>=1;base*=base
        return value
    sign=-1 if text.startswith('-') else 1
    mantissa,*power=re.split('[eE]',text.lstrip('+-'))
    exponent=len(mantissa.split('.')[0])-1+(int(power[0]) if power else 0)
    value=0.
    for char in mantissa:
        if char=='.':continue
        value+=shift(float(char),exponent);exponent-=1
    return sign*value


def avm_encode(value):
    # Same arithmetic as netEncode, independently of Python frexp encoder.
    if value==0:return '0,0,0'
    sign=-1 if value<0 else 1;mantissa=abs(value);exponent=0
    while mantissa>=2:mantissa/=2;exponent+=1
    while mantissa<1:mantissa*=2;exponent-=1
    mantissa*=4503599627370496;hi=math.floor(mantissa/67108864);lo=mantissa-hi*67108864
    return f'{sign*hi},{int(lo)},{exponent-52}'


def avm_decode(text):
    hi,lo,exponent=map(avm_number,text.split(','))
    value=(abs(hi)*67108864+lo)*2.**exponent
    return -value if hi<0 else value


def state_at(plan,index):
    return tuple(avm_decode(plan[key].split('|')[index]) for key in ('angles','velocities','outers','scales'))


class ExternalPlannerTests(unittest.TestCase):
    def test_completed_benchmark_summary_can_be_resumed(self):
        summary={'initial_state':[1,2,3,4],'start_frame':10,
                 'final_state_before_next_update':[5,6,7,8],
                 'last_safe_frame':99}
        self.assertEqual(resumable_branch(summary),
                         {'initial_state':[5,6,7,8],'start_frame':100})
        seed={'initial_state':[1,2,3,4],'start_frame':10}
        self.assertIs(resumable_branch(seed),seed)

    def test_exact_bidirectional_transport(self):
        rng=random.Random(731)
        values=[0.,-4084503.897339397,79.84921864327043,359.274000000987,1e-25,2.**-500,2.**500]
        values += [math.ldexp(rng.uniform(-1,1),rng.randint(-490,490)) for _ in range(2000)]
        for value in values:
            self.assertEqual(avm_encode(value),encode_number(value))
            self.assertEqual(decode_number(avm_encode(value)),value)
            self.assertEqual(avm_decode(encode_number(value)),value)

    def test_reproduce_old_rejections_and_remove_transport_error(self):
        folder=Path(__file__).resolve().parent/'measurements/external_planner/20260921_192121_657381'
        with (folder/'states.csv').open(encoding='utf-8',newline='') as src:rows=list(csv.DictReader(src))
        keys=('angle_before','velocity_before','outer_before','input_scale')
        initial=json.loads((folder/'run.json').read_text())['build_metadata']['resume_diagnostic']['injected_state']
        state=tuple(float(initial[k]) for k in keys);states={}
        for row in rows:
            states[int(row['frame'])]=state;state=advance(state,int(row['action']))
            self.assertLess(abs(state[0]-float(row['angle_after'])),1e-10)
        states[179038]=state
        rejected=set(map(int,re.findall(r'STORK_NET_REJECT,(\d+)',(folder/'ruffle.log').read_text())))
        reproduced=set()
        for request in json.loads((folder/'planner_stats.json').read_text()):
            frame=request['frame'];anchor=request['anchor'];row=rows[frame-178838];actual=states[frame]
            old=tuple(float(row[k])+float(format(x-avm_number(row[k]),'.15g')) for k,x in zip(keys,actual))
            fixed=tuple(decode_number(avm_encode(x)) for x in actual)
            for f in range(frame,anchor):
                action=int(rows[f-178838]['action']);old=advance(old,action);fixed=advance(fixed,action)
            if any(abs(avm_number(repr(x))-y)>tol for x,y,tol in zip(old,states[anchor],(1e-7,1e-6,1e-7,1e-8))):
                reproduced.add(anchor)
            self.assertEqual(tuple(avm_decode(encode_number(x)) for x in fixed),states[anchor])
        self.assertEqual(reproduced,rejected);self.assertEqual(len(reproduced),16)

    def test_reject_malformed_numbers(self):
        for text in ('1,0','nan,0,0','67108864,67108864,-52','67108864,0,9999','1,0,0','01,0,0'):
            with self.assertRaises(ValueError):decode_number(text)

    def test_invalid_input(self):
        planner=Planner(8,8)
        for state,prefix in [((0,float('nan'),0,1),''),((0,1,0,1),'x'),((111,1,0,1),'')]:
            with self.assertRaises(ValueError):planner.make_plan(1,state,prefix)

    def test_recovery_starts_one_full_lead_window_early(self):
        planner=Planner(adaptive_recovery=True)
        state=(0.,0.,0.,RECOVERY_TRIGGER_Q)
        planner.make_plan(1,state,'')
        self.assertEqual(planner.stats[-1]['width'],planner.recovery_width)
        self.assertEqual(planner.stats[-1]['cell'],1e-7)

    def test_recovery_window_repeats_every_360_q(self):
        for q in (719.926,720.1,1079.926,1080.1,1439.926,1440.1):
            self.assertTrue(in_recovery_window(q),q)
        for q in (719.9,720.7,1079.9,1080.7):
            self.assertFalse(in_recovery_window(q),q)

    def test_recovery_transition_discards_narrow_pending_plan(self):
        planner=Planner(adaptive_recovery=True)
        planner.previous_base=1;planner.previous=[0]*64
        planner.policy.pending=[0]*63
        planner.make_plan(2,(0.,0.,0.,RECOVERY_TRIGGER_Q),'')
        self.assertTrue(planner.recovery_active)
        self.assertNotEqual(planner.previous,[0]*64)

    def test_lead_aware_recovery_avoids_recorded_q720_trap(self):
        # Actual frame 359473 state from the failed 2,120,670 m run. The old
        # threshold committed the fatal branch before recovery was enabled.
        state=(-0.0274699730798602,-6283799.9505828,
               -0.00915665769328674,719.945999996799)
        frame=359473;end=frame+400;minimum_margin=190.
        planner=Planner(adaptive_recovery=True)
        plan=planner.make_plan(frame,state,'')
        while frame<end:
            offset=frame-int(plan['base'])
            prefix=plan['actions'][offset:offset+PLAN_LEAD]
            self.assertTrue(prefix)
            try:future=planner.make_plan(frame,state,prefix)
            except ValueError as exc:
                self.fail(f'replanning failed at frame {frame}, q={state[3]}, prefix={prefix}: {exc}')
            for c in prefix:
                if frame>=end:break
                state=advance(state,ord(c)-49);frame+=1
                minimum_margin=min(minimum_margin,state[0]+110,80-state[0])
            if frame<end:plan=future
        self.assertEqual(frame,end)
        self.assertGreaterEqual(minimum_margin,0.)
        self.assertGreater(state[3],720.7)
        self.assertTrue(any(item['width']==planner.recovery_width for item in planner.stats))
        recovery_costs=[item['plan_ms'] for item in planner.stats
                        if item['width']==planner.recovery_width]
        self.assertLess(max(recovery_costs),PLAN_LEAD*33,
                        f'recovery request exceeded its {PLAN_LEAD}-frame lead: {max(recovery_costs):.3f} ms')

    def test_http_and_authentication(self):
        server=server_for(Planner(8,8),'test-token')
        worker=threading.Thread(target=server.serve_forever,daemon=True);worker.start()
        try:
            base=f'http://127.0.0.1:{server.server_port}/plan?'
            with self.assertRaises(HTTPError) as caught:urlopen(base+'token=wrong',timeout=3)
            self.assertEqual(caught.exception.code,403)
            query=dict(token='test-token',protocol=PROTOCOL,frame=1,b=encode_number(0),v=encode_number(1),o=encode_number(0),q=encode_number(1),prefix='')
            with urlopen(base+urlencode(query),timeout=3) as response:
                reply={k:v[0] for k,v in parse_qs(response.read().decode()).items()}
            self.assertEqual(reply['ok'],'1');self.assertEqual(state_at(reply,0),(0,1,0,1))
            current=(0,1,0,1)
            for i,c in enumerate(reply['actions']):
                self.assertEqual(state_at(reply,i),current);current=advance(current,ord(c)-49)
        finally:server.shutdown();server.server_close();worker.join(timeout=2)

    def test_feedback_client_drains_safe_buffer_before_native_game_over(self):
        source=(Path(__file__).resolve().parent/'feedback_external.as').read_text(encoding='utf-8')
        self.assertIn(f'netActive.actions.substr(offset,{PLAN_LEAD})',source)
        self.assertIn('clip.netTerminal = true;',source)
        terminal=source.index('if(netTerminal && activeRemaining <= 0)')
        mismatch=source.index('if(!netMatches(netActive,frame))',terminal)
        self.assertLess(terminal,mismatch)
        self.assertIn('netAction = 0;',source[terminal:mismatch])
        self.assertIn('if(!netTerminal && !netBusy',source)

    def test_vulnerable_segment_with_eight_committed_actions(self):
        source=Path(__file__).resolve().parent/'measurements/runs/20260920_232532_182489/states.csv'
        with source.open(encoding='utf-8',newline='') as src:
            row=next(r for r in csv.DictReader(src) if int(r['frame'])==178838)
        state=tuple(float(row[k]) for k in ('angle_before','velocity_before','outer_before','input_scale'))
        frame=178838;end=frame+1163;planner=Planner()
        plan=planner.make_plan(frame,state,'')
        while frame<end:
            offset=frame-int(plan['base']);prefix=plan['actions'][offset:offset+8]
            self.assertTrue(prefix)
            future=planner.make_plan(frame,tuple(decode_number(avm_encode(x)) for x in state),prefix)
            for c in prefix:
                if frame>=end:break
                self.assertEqual(state_at(plan,frame-int(plan['base'])),state)
                state=advance(state,ord(c)-49);frame+=1
            if frame<end:
                self.assertEqual(int(future['base']),frame)
                self.assertEqual(state_at(future,0),state)
                plan=future
        self.assertEqual(frame,180001)


if __name__=='__main__':unittest.main()
