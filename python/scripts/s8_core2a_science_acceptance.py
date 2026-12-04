"""Independent denominator reconciliation and paired X3/propagation evidence."""
from motiogen.evalkit.alignment.s8_core2a_access import *
from s8_core2a_summary import v1_comparison,chain_table,defect_table


if __name__=='__main__':
    install_guard();reg=read(OUT/'registration.json')
    native=[read(OUT/r['actor_id'].replace('/','__')/'native'/r['motion_id']/'result.json') for r in reg['records']]
    assert len(native)==253 and sum(bool(r['states']) for r in reg['records'])==245
    assert sum(r['frames'] for r in reg['records'] if r['states'])==936416
    propagation=[read(ref) for actor in ACTORS for ref in read(OUT/actor.replace('/','__')/'propagation/index.json')['records']]
    assert len(propagation)==144
    expected={(r['actor_id'],r['window_id'],r['method']) for r in reg['jobs']}
    observed={(r['actor_id'],r['window_id'],r['label']) for r in propagation if r['label']!='R_K'}
    assert expected==observed and len(expected)==128
    assert all(len(r['cases'])==7 for r in propagation)
    result=dict(source_records=len(native),frozen_FK_routes=len(observed),reference_routes=16,
        scored_windows=sum(r['common_kinematic_frames']>0 for r in propagation if r['label']=='R_K'),
        native_scored_frames=sum(r['scored_frames'] for r in native),
        native_failure_frames=sum(r['native_failure_frames'] for r in native),domain_overshoot_frames=sum(r['domain_overshoot_frames'] for r in native),
        scored_walk_records=sum(r['family']=='walk' and r['scored_frames']>0 for r in native),
        walk_frames=sum(r['scored_frames'] for r in native if r['family']=='walk'),
        X3_comparison=v1_comparison(native,read(X3/'20261129_s8_core1_han_force_audit_and_closure.summary.json')),
        propagation=chain_table(propagation),defects=defect_table(propagation),
        algorithm=asset(ROOT/'python/scripts/s8_core2a_summary.py'),external_lock=True,**FLAGS)
    prior=OUT/'scientific_acceptance.json'
    result['earlier_science_receipt']=asset(prior) if prior.exists() else None
    path=OUT/'scientific_acceptance_v2.json'
    if path.exists():
        previous=read(path)
        assert {k:v for k,v in previous.items() if k!='algorithm'}=={k:v for k,v in result.items() if k!='algorithm'}
        print('Final implementation reproduced all scientific summary values',flush=True)
    else:write(path,result)
    print({k:v for k,v in result.items() if k not in ('X3_comparison','propagation','defects','algorithm')},flush=True)
    print('X3 paired', {k:v for k,v in result['X3_comparison'].items() if k!='records'},flush=True)
    print('Chains',result['propagation'],flush=True)
    print('Defects', {g:{c:{k:v for k,v in d.items() if k in ('AUROC','scored_windows','empirical_ROC')} for c,d in r['cases'].items()} for g,r in result['defects']['groups'].items()},flush=True)
