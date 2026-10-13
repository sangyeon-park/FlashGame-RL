"""Read and independently check a finite survival or extinction certificate."""
import argparse
import json
from pathlib import Path

from certified_markov import verify_finite_markov_tube
from certified_outer_reachability import verify_outer_certificate
from audit_exact_action_prefix import verify_exact_action_prefix_integer
from certified_uniform_induction import verify_uniform_induction
from certified_all_k_local_bridge import verify_all_k_local_bridge
from certified_full_gap_bridge import verify as verify_full_gap_bridge
from certified_stable_strip_bridge import verify as verify_stable_strip_bridge
from certified_center_resonance import verify as verify_center_resonance
from certified_origin_inaccessibility import verify as verify_origin_inaccessibility
from certified_resonant_dead_box import verify as verify_resonant_dead_box
from certified_collapse_one_step_outer import verify as verify_collapse_one_step_outer


def verify(certificate):
    if certificate.get('kind')=='exact_all_m_two_step_dead_box_v1':
        verdict=verify_resonant_dead_box(certificate)
        verdict['certificate_type']='all_m_two_step_dead_box'
        return verdict
    if certificate.get('kind')=='exact_all_time_origin_inaccessibility_v1':
        verdict=verify_origin_inaccessibility(certificate)
        verdict['certificate_type']='all_time_origin_inaccessibility'
        return verdict
    if certificate.get('kind')=='exact_all_m_two_step_center_resonance_v1':
        verdict=verify_center_resonance(certificate)
        verdict['certificate_type']='all_m_two_step_center_obstruction'
        return verdict
    if certificate.get('kind')=='exact_all_k_stable_strip_bridge_v1':
        verdict=verify_stable_strip_bridge(certificate)
        verdict['certificate_type']='all_k_full_gap_stable_strip_bridge'
        return verdict
    if certificate.get('kind')=='exact_all_k_full_gap_zero_bridge_v1':
        verdict=verify_full_gap_bridge(certificate)
        verdict['certificate_type']='all_k_full_gap_zero_bridge'
        return verdict
    if certificate.get('kind')=='exact_collapse_one_step_outer_v1':
        verdict=verify_collapse_one_step_outer(certificate)
        verdict['certificate_type']='complete_one_step_collapse_outer'
        return verdict
    if certificate.get('kind')=='exact_all_k_zero_bridge_v1':
        verdict=verify_all_k_local_bridge(certificate)
        verdict['certificate_type']='all_k_local_zero_bridge'
        return verdict
    if certificate.get('kind')=='exact_uniform_box_induction_v1':
        verdict=verify_uniform_induction(certificate)
        verdict['certificate_type']='uniform_all_time_induction'
        return verdict
    if certificate.get('kind')=='exact_true_start_action_prefix_v1':
        verdict=verify_exact_action_prefix_integer(certificate)
        verdict['certificate_type']='finite_true_start_action_prefix'
        return verdict
    if certificate.get('kind')=='exact_closed_grid_outer_reachability_v1':
        verdict=verify_outer_certificate(certificate)
        verdict['certificate_type']='finite_outer_extinction'
        return verdict
    if 'layer_sizes' in certificate:
        verdict=verify_finite_markov_tube(certificate)
        verdict['certificate_type']='finite_inner_survival'
        return verdict
    return dict(ok=False,reason='unsupported_or_legacy_edge_only_certificate')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('certificate',type=Path)
    args=parser.parse_args()
    certificate=json.loads(args.certificate.read_text(encoding='utf-8'))
    verdict=verify(certificate)
    print(json.dumps(verdict,indent=2))
    if not verdict['ok']:
        raise SystemExit(1)


if __name__=='__main__':main()
