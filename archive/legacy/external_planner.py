"""Local-only async planner protocol. No Ruffle, window, or file I/O on import."""
import math
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse, urlencode
from online_stable_controller import StableController
from search_survival_path import normalize_rotation


PROTOCOL='int26_v1'
PLAN_LEAD=12
Q_STEP=.002
RECOVERY_START_Q=719.95
RECOVERY_TRIGGER_Q=RECOVERY_START_Q-PLAN_LEAD*Q_STEP
RECOVERY_END_Q=720.6
RECOVERY_WIDTH=384
RECOVERY_PHASE_START=RECOVERY_TRIGGER_Q%360
RECOVERY_PHASE_END=RECOVERY_END_Q%360


def in_recovery_window(q):
    """Use the verified bridge around every multiple of 360 after q=720."""
    epsilon=1e-9
    if q<RECOVERY_TRIGGER_Q-epsilon:return False
    phase=q%360
    return phase>=RECOVERY_PHASE_START-epsilon or phase<RECOVERY_PHASE_END


def encode_number(value):
    """Exact binary mantissa in small decimal integers; no decimal fractions."""
    if not math.isfinite(value):raise ValueError('nonfinite_number')
    if value==0:return '0,0,0'
    if not 2.**-500<=abs(value)<=2.**500:raise ValueError('number_out_of_range')
    fraction,exponent=math.frexp(abs(value))
    mantissa=int(fraction*2**53)
    hi,lo=divmod(mantissa,2**26)
    return f'{-hi if value<0 else hi},{lo},{exponent-53}'


def decode_number(value):
    if not re.fullmatch(r'-?(?:0|[1-9][0-9]*),(?:0|[1-9][0-9]*),-?(?:0|[1-9][0-9]*)',value):
        raise ValueError('invalid_number')
    hi,lo,exponent=map(int,value.split(','))
    if hi==0 and lo==0 and exponent==0:return 0.
    if not 2**26<=abs(hi)<2**27 or not 0<=lo<2**26 or not -552<=exponent<=448:
        raise ValueError('invalid_number_parts')
    result=math.ldexp(float(abs(hi)*2**26+lo),exponent)
    return -result if hi<0 else result


def advance(state, action):
    b,v,o,q=state
    v+=action*q;v+=o*q/100;b=normalize_rotation(b+v)
    if not -110<=b<=80:raise ValueError('no_safe_prefix')
    return b,v,b/3,q+.002


class Planner:
    def __init__(self, horizon=256, width=64, buffer=64, adaptive_recovery=False,
                 recovery_width=RECOVERY_WIDTH):
        self.policy=StableController(horizon,width,retain_plan=True)
        self.base_width=width;self.adaptive_recovery=adaptive_recovery
        self.recovery_width=recovery_width
        self.recovery_active=False
        self.previous_base=None;self.previous=[];self.buffer=buffer
        self.lock=threading.Lock();self.stats=[]

    def make_plan(self, frame, state, prefix):
        if not 0<=frame<=100000000 or len(prefix)>PLAN_LEAD or any(c not in '012' for c in prefix):
            raise ValueError('invalid_request')
        if not all(math.isfinite(x) for x in state):raise ValueError('nonfinite_state')
        b,v,o,q=state
        if not -110<=b<=80 or abs(v)>1e12 or abs(o)>180 or not 0<q<1e6:
            raise ValueError('state_out_of_bounds')
        with self.lock:
            request_state=state
            for c in prefix:state=advance(state,ord(c)-49)
            anchor=frame+len(prefix)
            if self.adaptive_recovery:
                # Requests commit as many as PLAN_LEAD actions before this anchor.
                # Enter recovery one complete lead window early, before a fatal
                # branch can become part of that committed prefix.
                recovery=in_recovery_window(state[3])
                self.policy.width=self.recovery_width if recovery else self.base_width
                self.policy.cell=1e-7 if recovery else 0.
                if recovery and not self.recovery_active:
                    # Do not let a longer plan selected by the narrow search win
                    # over the first recovery search merely because it is longer.
                    self.previous_base=None;self.previous=[]
                self.recovery_active=recovery
            offset=anchor-self.previous_base if self.previous_base is not None else -1
            self.policy.pending=self.previous[offset:] if 0<=offset<len(self.previous) else []
            started=time.perf_counter()
            first=self.policy.act(*state)
            full=[first]+self.policy.pending
            ms=(time.perf_counter()-started)*1000
            snapshots=[];actions=[];current=state
            for action in full[:self.buffer]:
                try:nxt=advance(current,action)
                except ValueError:break
                snapshots.append(current);actions.append(action);current=nxt
            if not actions:raise ValueError('planner_no_safe_action')
            self.previous_base=anchor;self.previous=full
            self.stats.append(dict(frame=frame,anchor=anchor,plan_ms=ms,buffer=len(actions),
                protocol=PROTOCOL,request_state=request_state,anchor_state=state,prefix=prefix))
            self.stats[-1].update(width=self.policy.width,cell=self.policy.cell)
            return dict(ok='1',protocol=PROTOCOL,base=str(anchor),actions=''.join(str(a+1) for a in actions),
                angles='|'.join(encode_number(s[0]) for s in snapshots),
                velocities='|'.join(encode_number(s[1]) for s in snapshots),
                outers='|'.join(encode_number(s[2]) for s in snapshots),
                scales='|'.join(encode_number(s[3]) for s in snapshots),plan_ms=f'{ms:.3f}')


def server_for(planner, token):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args):pass
        def do_GET(self):
            parsed=urlparse(self.path);query=parse_qs(parsed.query,keep_blank_values=True)
            if parsed.path!='/plan' or query.get('token')!=[token]:
                self.send_error(403);return
            try:
                if query.get('protocol')!=[PROTOCOL]:raise ValueError('protocol_mismatch')
                reply=planner.make_plan(int(query['frame'][0]),
                    tuple(decode_number(query[k][0]) for k in ('b','v','o','q')),query.get('prefix',[''])[0])
            except (ValueError,KeyError,IndexError) as exc:
                reply=dict(ok='0',error=type(exc).__name__+'_'+str(exc))
            except Exception:
                reply=dict(ok='0',error='planner_internal_error')
            body=urlencode(reply).encode('ascii')
            self.send_response(200)
            self.send_header('Content-Type','application/x-www-form-urlencoded')
            self.send_header('Cache-Control','no-store')
            self.send_header('Content-Length',str(len(body)))
            self.end_headers()
            try:self.wfile.write(body)
            except (BrokenPipeError,ConnectionResetError):pass
    return ThreadingHTTPServer(('127.0.0.1',0),Handler)
