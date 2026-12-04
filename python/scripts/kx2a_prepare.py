"""Register all certified motions before any calibration/fit; no task-row reads."""
import copy
from pathlib import Path
from motiogen.evalkit.alignment.kx2a_access import ROOT,DISK,OUT,ACTORS,AUTH_SHA,read,write,asset,grant,grant_bvh_archive,require_actor
from motiogen.evalkit.alignment.kx2a_sources import grant_refs
from motiogen.evalkit.alignment.core.kx2a_protocol import scoped_function
from motiogen.evalkit.alignment.core import handoff_contract as handoff

CFG=ROOT/'config/evalkit_osim_alignment_v1'


def main():
    if (OUT/'registration.json').exists():raise RuntimeError('single_registration_already_exists')
    contract_ref=asset(CFG/'a_to_k_skeleton_contract_v3_3.json');contract=read(contract_ref)
    original_partition=handoff.partition_of
    def signed_partition(doc,source,actor):
        require_actor(actor)
        if original_partition(doc,source,actor)!='heldout_test':raise PermissionError('expected_original_heldout_partition')
        return 'KX2A_signed_single_opening'
    authorize=scoped_function(handoff.authorize_source,{'partition_of':signed_partition})
    old=read(DISK/'outputs/20261128_s6_16dev_actor_projection/registration.json')
    actors=[];archive_ref=None
    for actor in ACTORS:
        require_actor(actor)
        row=next(r for r in contract['allowlist'] if r['actor_id']==actor)
        if row['partition']!='heldout_test':raise PermissionError('original_heldout_required')
        cert=read(grant(actor,row['certificate']));binding=cert['binding'];grant_refs(actor,binding)
        source=read(binding['source_validation']);grant_refs(actor,source)
        authorize(contract_ref,row['source_id'],actor,row['motions'][0])
        a={k:binding[k] for k in ('model','actor_receipt','source_mapping','public_features','ROM_contract','ROM_sets')}
        a.update(actor_id=actor,source_id=row['source_id'],partition='heldout_test',certificate=row['certificate'],gate=row['gate'],source_validation=binding['source_validation'])
        if row['source_id']=='collaborate_bvh':
            container=grant_bvh_archive(actor,archive_ref)
            if archive_ref is None:archive_ref=asset(container['path'])
            grant_bvh_archive(actor,archive_ref)
            a['archive']=archive_ref['path'];a['archive_ref']=archive_ref
            records={r['member']:r for r in source['recordings']};motions=sorted(row['motions']);cal=motions[:2]
            a['motions']=[dict(motion_id=m,role='calibration' if m in cal else 'validation',payload_sha256=records[m]['sha256'],expected_frames=records[m]['all_source_frames']) for m in motions]
            a['selection_rule']='frozen S6: lexicographic first two admitted K records'
        else:
            original={r['motion']:(r['role'],ref) for r,ref in zip(source['original_roles'],source['records']) if r['motion'] in row['motions']}
            obsdoc=read(binding['observability']);grant_refs(actor,obsdoc)
            obs={r['motion']:r for r in obsdoc['records'] if r['motion'] in row['motions']}
            if set(original)!=set(row['motions']) or set(obs)!=set(row['motions']):raise ValueError('retained_motion_scope_changed')
            a['motions']=[]
            for motion in row['motions']:
                role,ref=original[motion];rec=read(ref);grant_refs(actor,rec)
                if rec['motion']!=motion or rec['model']!=a['model'] or ref not in source['retained_records']:raise ValueError('source_identity_changed')
                a['motions'].append(dict(motion_id=motion,role='calibration' if role=='calibration' else 'validation',record=ref,observability_mask=obs[motion]['mask'],expected_frames=rec['frames']))
            a['selection_rule']='frozen S6: exact original two calibration roles, all retained certified motions'
        if len(a['motions'])!=len(row['motions']) or sum(m['role']=='calibration' for m in a['motions'])!=2:raise ValueError('calibration_motion_denominator')
        actors.append(a)
        print(actor,'registered',len(a['motions']),'motions',sum(m['expected_frames'] for m in a['motions']),'frames',flush=True)
    reg={k:old[k] for k in ('target_family','base_model','model_contract','calibration','solver','readback','error_account')}
    reg.update(schema='kx2a-blind-source-registration-v1',authorized_track='A',authorization_sha256=AUTH_SHA,
        source_contract=contract_ref,actors=actors,protocol=asset(CFG/'s6_projection_v3_3.json'),
        geometry_protocol=asset(CFG/'s6_projection_v3.json'),calibration_protocol_source=old['calibration_protocol_source'],
        frozen_geometry_registration=asset(DISK/'outputs/20261128_s6_16dev_actor_projection/registration.json'),
        expected_windows=18,expected_exports=144,expected_fits=288,benchmark_task_rows_read=0,
        selection='No historical development overlap for heldout actors; frozen lexicographic validation-motion midpoint fallback, 5 s, two distinct motions. Never open Benchmark window/task indices.',
        source_denominators=dict(actors=9,motions=sum(len(a['motions']) for a in actors),frames=sum(m['expected_frames'] for a in actors for m in a['motions'])))
    write(OUT/'registration.json',reg)


if __name__=='__main__':main()
