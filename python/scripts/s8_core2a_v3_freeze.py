"""Immutable v3 candidate, with finite-rank status and fixed sensitivity receipts."""
from motiogen.evalkit.alignment.s8_core2a_v3_access import *


def code_files():
    return sorted([*ROOT.glob('python/scripts/s8_core2a_v3_*.py'),*ROOT.glob('utils/motiogen/evalkit/alignment/**/s8_core2a_v3_*.py'),
        ROOT/'python/s8_core2a_v3_bootstrap/sitecustomize.py',ROOT/'scripts/run_s8_core2a_v3.sh',
        ROOT/'scripts/s8_core2a_v3_node_guard.cjs',ROOT/'python/tests/test_s8_core2a_v3.py'])


def numerical_files():
    scripts=('prepare','predict','cv','diagnostics','sensitivity','propagation','run','freeze')
    return sorted([*[ROOT/'python/scripts'/('s8_core2a_v3_'+n+'.py') for n in scripts],
        *ROOT.glob('utils/motiogen/evalkit/alignment/**/s8_core2a_v3_*.py'),
        *[ROOT/'utils/motiogen/evalkit/alignment/core'/('s8_core2a_'+n+'.py') for n in ('predict','math','metrics','propagation','v2_inputs','v2_predict')],
        ROOT/'python/s8_core2a_v3_bootstrap/sitecustomize.py',ROOT/'scripts/run_s8_core2a_v3.sh'])


if __name__=='__main__':
    install_guard();cv=read(OUT/'cross_validation.json');assert cv['recommended_family'] is not None, 'no_finite_official_winner_downstream_not_authorized';physics=read(OUT/'physics_constraints.json');reg=read(OUT/'registration.json')
    assert physics['all_27_all_configurations_pass']
    sensitivity=[asset(OUT/a.replace('/','__')/'sensitivity/index.json') for a in ACTORS]
    for ref in sensitivity:
        for r in read(ref)['records']:read(r)
    result=dict(schema='s8-core2a-xpred-candidate-v3',baseline='521a797d',status='pending_user_review_and_signature',user_signature=None,
        method=cv['recommended_family'],weight=cv['final_development_weight'],actors=list(ACTORS),
        finite_error_ranking_identifiable=cv['finite_error_ranking_identifiable'],finite_rank_families=cv['finite_rank_families'],
        selection_note='If all normalized ranks are undefined, structural ordering is only a deterministic diagnostic fallback; no finite-error winner is certified.',
        f_floor=.005,floor_sensitivity=[.001,.005,.01],all_five_families_finite=cv['all_five_families_finite'],
        demand_bandwidth_hz=10,output_filter_passes=0,temporal_reference_seconds=.02,prior_weights=[.0001,.001,.01],
        friction_coefficient=.8,support_geometry='unchanged frozen optical shoe proxy',
        output_semantics='feasible native cone output driven by matched demand; not guaranteed strictly Fourier-bandlimited',
        constraints=asset(OUT/'physics_constraints.json'),sensitivity=sensitivity,
        protocol=reg['protocol'],inputs=asset(OUT/'registration.json'),CV=asset(OUT/'cross_validation.json'),
        code=[asset(p) for p in numerical_files()],external_lock=True,qualification_claim=False,**FLAGS)
    write(OUT/'s8_core2a_xpred_freeze_candidate_v3.json',result)
    print('Pending v3 candidate',result['method'],result['weight'],'finite rank:',result['finite_error_ranking_identifiable'],flush=True)
