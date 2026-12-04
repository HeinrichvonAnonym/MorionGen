"""Register certified Han identities and original roles before one-shot fitting."""
from motiogen.evalkit.alignment.kx2b_access import ROOT,DISK,OUT,ACTORS,AUTH_SHA,read,write,asset,grant,require_actor
from motiogen.evalkit.alignment.kx2b_sources import grant_refs

CFG=ROOT/'config/evalkit_osim_alignment_v1'

def main():
    if (OUT/'registration.json').exists():raise RuntimeError('single_registration')
    pref=asset(CFG/'s8_prep_han_protocol_v1.json');cfg=read(pref)
    policy=read(cfg['source_protocol']);actors=[]
    accepted=read(ROOT/'develop_logs/notes/20261128_han_s005_budget200_closure_summary.json')
    for actor in ACTORS:
        require_actor(actor)
        p=next(x for x in policy['actors'] if x['actor_id']==actor)
        # Actor authorization precedes all path operations; a certificate is
        # metadata. Its own digest pins the subsequently granted typed refs.
        certref=next(x['result']['certificate'] for x in accepted['actors'] if x['actor_id']==actor)
        grant(actor,certref);cert=read(certref);binding=cert['binding'];grant_refs(actor,binding)
        source=read(binding['source_validation']);grant_refs(actor,source)
        if cert['status']!='passed' or binding['actor_id']!=actor:raise ValueError('certified_identity')
        if set(cert['retained_motions'])!=set(p['retained_motions']):raise ValueError('retained_denominator')
        if source['production_calibration_motions']!=p['calibration_motions']:raise ValueError('original_calibration_roles')
        obs=read(binding['observability']);grant_refs(actor,obs)
        a={k:binding[k] for k in ('model','actor_receipt','source_mapping','public_features','ROM_contract','ROM_sets','source_validation')}
        a.update(actor_id=actor,partition='KX-test',source_id='han_optical',certificate=certref,motions=[])
        for ref in source['records']:
            row=read(ref);grant_refs(actor,row)
            role='calibration' if row['motion'] in p['calibration_motions'] else 'validation'
            if row['role']!=role or row['model']!=a['model'] or row['actor_id']!=actor:raise ValueError('record_identity')
            a['motions'].append(dict(motion_id=row['motion'],role=role,record=ref,observability_mask=row['observability_mask'],expected_frames=row['frames'],action=row['source']['action']))
        if len(p['calibration_motions'])!=3:raise ValueError('frozen_Han_three_calibration_actions')
        actors.append(a)
        print(actor,len(a['motions']),sum(x['expected_frames'] for x in a['motions']),p['calibration_motions'],flush=True)
    reg={k:cfg[k] for k in ('base_model','model_contract','calibration','solver','source_protocol')}
    reg.update(schema='kx2b-blind-source-registration-v1',authorized_track='B',authorization_sha256=AUTH_SHA,actors=actors,
        protocol=cfg['continuity_protocol'],Han_protocol=pref,environment=asset(OUT/'environment.json'),
        expected_windows=12,expected_exports=96,expected_fits=192,
        source_denominators=dict(actors=3,motions=sum(len(a['motions']) for a in actors),frames=sum(x['expected_frames'] for a in actors for x in a['motions'])))
    write(OUT/'registration.json',reg)

if __name__=='__main__':main()
