"""Separate infinite-orbit existence from reachability and IEEE execution."""
import json
import math
from pathlib import Path

from online_stable_controller import slopes
from search_survival_path import normalize_rotation

ROOT=Path(__file__).resolve().parent
CHECKPOINTS=[
    ROOT/'measurements/adaptive_recovery_model/20260922_195114_602664/summary.json',
    ROOT/'measurements/adaptive_recovery_model/20260922_200542_271295/summary.json',
    ROOT/'measurements/adaptive_recovery_model/20260922_201246_550499/summary.json',
    ROOT/'measurements/adaptive_recovery_model/20260922_202334_629204/summary.json',
    ROOT/'measurements/adaptive_recovery_model/20260922_203225_472165/summary.json',
    ROOT/'measurements/adaptive_recovery_model/20260922_225845_114133/summary.json',
    ROOT/'measurements/adaptive_recovery_model/20260922_230629_134820/summary.json',
]


def checkpoint_diagnostics(path):
    report=json.loads(path.read_text(encoding='utf-8'))
    b,v,_,q=report['final_state_before_next_update']
    h=slopes(q,512)[0]
    next_h=slopes(q+.002,512)[0]
    residual=normalize_rotation(v+h*b)
    return dict(report=str(path.relative_to(ROOT)),frame=report['last_safe_frame'],q=q,
        angle=b,velocity_mod_360=normalize_rotation(v),stable_slope_approx=h,
        graph_residual_mod_360=residual,
        switching_coordinate_p_mod_360=residual,
        local_expanding_multiplier=1+next_h,
        local_zero_input_error_gain=1+next_h)


def main():
    finite=json.loads((ROOT/'measurements/infinite_survival/exact8_lattice1000.json').read_text(encoding='utf-8'))
    simple_probe=json.loads((ROOT/'measurements/infinite_survival/asymptotic_policy_probe.json').read_text(encoding='utf-8'))
    pair_audit=json.loads((ROOT/'measurements/infinite_survival/angle_pair_audit.json').read_text(encoding='utf-8'))
    diagnostics=[checkpoint_diagnostics(path) for path in CHECKPOINTS]
    result=dict(
        exact_real_model=dict(
            infinite_safe_orbits_exist=True,
            construction='For the unique positive h_t satisfying h_t=q_t/300+h_(t+1)/(1+h_(t+1)), every v_t=360*m-h_t*b_t with b_t in [-110,80] is safe forever under action 0.',
            transition_on_graph='b_(t+1)=b_t/(1+h_(t+1)); v_(t+1)=360*m-h_(t+1)*b_(t+1)',
            robustness='Not robust: with graph error e_t and action a_t, e_(t+1)=(1+h_(t+1))*(e_t+a_t*q_t) while the same wrap branch applies.',
            true_start_reachability='UNRESOLVED',
            true_start_not_on_known_graph='At b=0 the graph requires v=360*m, but the true start has v=1.',
            known_graph_finite_entry=dict(
                nonzero_angle='IMPOSSIBLE AT EVERY FINITE FRAME in the exact rational model',
                proof=(
                    'Every finitely reachable state is rational.  But d_t=1+h_t is '
                    'J_(t+300500)(300000)/J_(t+300501)(300000) and is irrational by '
                    'the Bessel-ratio theorem; at nonzero rational b, graph membership '
                    'would force h_t=(360*m-v)/b to be rational.'),
                zero_angle_equilibrium='UNRESOLVED for all time; excluded through the finite lattice horizon only'),
            reason='The true start cannot enter the nonzero-angle part of the known graph at any finite frame. A relaxed exact lattice excludes its remaining b=0,v=360*m subset through 1000 frames, but this is not an all-time exclusion and says nothing decisive about a larger switching invariant set.',
            finite_graph_exclusion_frames=finite['exact_short_search'][-1]['frame'],
            finite_equilibrium_exclusion_frames=finite['equilibrium_certificate']['checked_frames'],
            original_start_infinity_criterion=(
                'By Konig\'s infinity lemma for the ternary safe-prefix tree, an infinite '
                'safe action sequence exists iff a safe prefix exists at every finite depth.'),
            switching_coordinate=dict(
                definition='p_t=v_t+h_t*b_t, d_t=1+h_(t+1)',
                transition=(
                    'b_next=b/d+p+a*q-360*k; '
                    'p_next=360*k+d*(p+a*q-360*k)'),
                local_jacobian='[[1/d,1],[0,d]], determinant 1',
                implication=(
                    'The known zero-input graph is only p=360*m. The unresolved problem '
                    'is the survivor set of this area-preserving nonautonomous switched map.')),
            minimal_angle_pair_map=dict(
                state='(b_(t-1),b_t), true start=(-1,0)',
                transition=('b_(t+1)=wrap360((2+q_t/300)*b_t-'
                            'b_(t-1)+a_t*q_t)'),
                safe_state_space='[-110,80]^2 (compact)',
                branch_matrix='[[0,1],[-1,2+q_t/300]], determinant 1',
                full_from_start_log_audit=pair_audit,
                unresolved_membership=(
                    'Whether (-1,0) belongs to the infinite survivor set of this '
                    'nonautonomous three-branch map.')),
            simple_graph_feedback_probe=simple_probe),
        current_online_policy=dict(
            proves_infinite_play=False,
            finite_checkpoint_diagnostics=diagnostics,
            explanation='Finite MPC survival, even across repeated 360-q boundaries, does not prove membership in an infinite viability kernel.'),
        ruffle_ieee_model=dict(
            infinite_play_proven=False,
            explanation='The exact graph requires exact equality and its transverse error expands. IEEE-754 rounding therefore is not covered by the real-arithmetic proof. A separate finite-state/cycle certificate would be required.'),
        current_external_planner=dict(
            literally_unlimited=False,
            request_frame_limit=100_000_000,
            state_q_limit=1_000_000,
            explanation='These are implementation guards, independent of whether the original ideal physics has an infinite controlled trajectory.'),
        verdict=(
            'The physics admits mathematically exact infinite safe trajectories, so unbounded play is not forbidden by the equations. '
            'However, unbounded play from the game\'s true initial state, and in Ruffle floating-point arithmetic, is not currently proven. '
            'The existing finite extensions cannot close that logical gap.'),
    )
    out=ROOT/'measurements/infinite_survival/unbounded_play_verdict.json'
    out.write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2));print('Result:',out)


if __name__=='__main__':main()
