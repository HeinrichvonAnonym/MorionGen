"""Emit one pending candidate; never unlock external evaluation or qualification."""
from motiogen.evalkit.alignment.s8_core2a_access import *


def code_files():
    return sorted([*ROOT.glob('python/scripts/s8_core2a_*.py'),
        *ROOT.glob('utils/motiogen/evalkit/alignment/**/s8_core2a_*.py'),
        ROOT/'python/s8_core2a_bootstrap/sitecustomize.py',ROOT/'scripts/run_s8_core2a.sh',
        ROOT/'scripts/s8_core2a_node_guard.cjs',ROOT/'python/tests/test_s8_core2a.py'])


def prediction_code_files():
    """Freeze numerical semantics; the final manifest separately pins reports."""
    names=('prepare','schedule','run','native','predict','rescore','cv','propagation','sensitivity','interface','attachments','freeze')
    return sorted([*ROOT.glob('utils/motiogen/evalkit/alignment/**/s8_core2a_*.py'),
        *[ROOT/'python/scripts'/('s8_core2a_'+name+'.py') for name in names],
        ROOT/'utils/motiogen/evalkit/alignment/core/s8_core1_math.py',
        ROOT/'utils/motiogen/evalkit/alignment/core/s8_core1_native.py',
        ROOT/'utils/motiogen/evalkit/alignment/s8_core1_source.py',
        ROOT/'python/s8_core2a_bootstrap/sitecustomize.py',ROOT/'scripts/run_s8_core2a.sh'])


if __name__=='__main__':
    install_guard();cv=read(OUT/'cross_validation.json')
    name=cv['recommended_family']+'_'+format(cv['final_development_weight'],'g')
    physical=read(OUT/'physics_constraints.json')
    constraints={band:{k:max(r['checks'][name+'_'+band][k] for r in physical['records'])
        for k in physical['records'][0]['checks'][name+'_'+band] if k!='frames'} for band in ('raw','lp10')}
    write(OUT/'s8_core2a_xpred_freeze_candidate_v1.json',dict(schema='s8-core2a-xpred-candidate-v1',
        status='pending_user_review_and_signature',user_signature=None,external_lock=True,
        actors=list(ACTORS),method=cv['recommended_family'],weight=cv['final_development_weight'],
        weight_selection='three-actor training within each fold; final weight refit on all four development actors',
        bandwidth_hz=10,evaluation_bandwidth_hz=10,native_output_extra_lowpass_hz=None,raw_control=True,
        filter='fourth-order Butterworth sosfiltfilt; odd padding min(15,N-1); no crossing unknown',
        output_semantics='native contact-constrained wrench; matched filtered evaluation is separate and may violate instantaneous moving cones',
        matched_filtered_values_are_diagnostic_only=True,physical_constraint_maxima=constraints,physical_audit=asset(OUT/'physics_constraints.json'),
        friction_coefficient=.8,support_geometry='frozen optical shoe outline projected onto Y=0; bare bone sensitivity separate',
        contact='independent optical height <= 0.02 m, no GRF values',
        temporal='causal one-step physical derivative penalty, weight/dt^2, 1 second scale; reset gaps/contact changes',
        torque_reference='fixed ground origin; Y-up',protocol=read(OUT/'registration.json')['protocol'],
        cross_validation=asset(OUT/'cross_validation.json'),inputs=asset(OUT/'registration.json'),
        code_scope='numerical prediction/selection/propagation semantics and process guard; full report/test code is independently pinned in final_manifest.json',
        code=[asset(p) for p in prediction_code_files()],qualification_claim=False,**FLAGS))
    print('Pending candidate emitted; user signature absent, external lock retained',flush=True)
