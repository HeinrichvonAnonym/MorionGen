"""Full-source Track B force ledger; original X3 equations and X4 prop rule."""
import argparse
import time
import warnings
import struct
from pathlib import Path
from motiogen.evalkit.alignment.kx2b_access import ROOT,DISK,OUT,ACTORS,ANTHRO,read,write,asset,verify,grant,require_actor
from motiogen.evalkit.alignment.kx2b_runtime import FORCE,DYNAMICS,bind_io,FLAGS
from motiogen.evalkit.alignment.s8_core1_models import derive_actor,mesh_vertices
from motiogen.evalkit.alignment.core.s8_core1_native import NativeClosure
from motiogen.evalkit.alignment.s8_core2a_source import nonflat
import s8_core1_audit as frozen
from kx2b_force_receipts import finite_receipt,from_cached_arrays

def source_root(actor):
    require_actor(actor)
    return DISK/'datasets/groundlink_v1/raw'/actor.split('/')[1]

def registration():
    if (FORCE/'registration.json').exists():raise RuntimeError('single_source_registration')
    reg=read(OUT/'registration.json');policy=read(reg['source_protocol']);rows=[];actors=[];preserved=[]
    for actor in ACTORS:
        require_actor(actor);parent=OUT/actor.replace('/','__')
        original=next(a for a in reg['actors'] if a['actor_id']==actor)
        rule=next(a for a in policy['actors'] if a['actor_id']==actor)
        fref=read(parent/'selected_freeze.json');f=read(fref)
        states={r['motion_id']:r for r in map(read,read(parent/'solve/result.json')['records'])}
        source_rows={r['motion']:r for r in (read(m['record']) for m in original['motions'])}
        # This grant permits enumeration only inside one signed actor subtree.
        root=source_root(actor)
        from motiogen.evalkit.alignment.kx2b_access import grant_source_tree
        grant_source_tree(actor,root)
        files=sorted(root.rglob('*.c3d'))
        if len(files)!=rule['original_count']:raise ValueError('source_denominator_changed')
        for path in files:
            ref=asset(path);grant(actor,ref);motion=path.stem;m=states.get(motion);s=source_rows.get(motion)
            if s and any(ref[k]!=s['source'][k] for k in ('path','sha256')):raise ValueError('original_C3D_identity_changed')
            action=motion.split('_',2)[2].rsplit('_',1)[0]
            if action.endswith(tuple('_'+str(i) for i in range(1,10))):action=action.rsplit('_',1)[0]
            family=('static' if action in ('static','idling') else 'walk' if action=='walk' else 'squat' if action in ('squat','chair') else 'jump' if action in ('jumpingjack','hopping','balletsmalljump') else 'other')
            rows.append(dict(actor_id=actor,motion_id=motion,action=action,family=family,source=ref,source_bytes=path.stat().st_size,
                original_alias_candidate=motion.removesuffix('_full'),k_disposition='retained' if m else 'quarantined' if motion in rule['quarantined_motions'] else 'unscored_nonisomorphic',
                states=m['states'] if m else None,expected_frames=m['frames'] if m else None))
            preserved.append(ref)
        actors.append(dict(actor_id=actor,freeze=fref,model=f['model'],geometry_provenance=asset(parent/'calibration_geometry/parameter_sources.json'),mass_kg=ANTHRO[actor][0],height_m=ANTHRO[actor][1],source_mapping=original['source_mapping']))
        preserved.extend(f['immutable_assets'])
    write(FORCE/'registration.json',dict(protocol=asset(ROOT/'config/evalkit_osim_alignment_v1/s8_core1_protocol_v1.json'),actors=actors,records=rows,
        source_files=len(rows),reference_records=sum(r['states'] is not None for r in rows),reference_frames=sum(r['expected_frames'] or 0 for r in rows),**FLAGS))
    write(FORCE/'preserved_inputs.json',dict(assets=preserved))
    print('source registration',len(rows),flush=True)

def models():
    reg=read(FORCE/'registration.json');refs=[]
    derive=bind_io(derive_actor,FORCE,PRIOR=OUT)
    for actor in reg['actors']:
        ref=derive(actor,reg);refs.append(ref);print('M_X',actor['actor_id'],read(ref)['native_FK_max_m'],flush=True)
    write(FORCE/'model_registry.json',dict(actors=refs,**FLAGS))

def audit(actor,resume_serialization=False):
    require_actor(actor);reg=read(FORCE/'registration.json');rows=[r for r in reg['records'] if r['actor_id']==actor]
    for row in rows:grant(actor,row['source'])
    dest=FORCE/actor.replace('/','__')/'source_audit';dest.mkdir(parents=True,exist_ok=True)
    model=next(read(x) for x in read(FORCE/'model_registry.json')['actors'] if read(x)['actor_id']==actor)
    engine=NativeClosure(model['model']['path'],model['coordinate_names']);meshes=mesh_vertices(model['model']['path'])
    tpl=bind_io(frozen.template,FORCE)(actor,rows,dest);run=bind_io(frozen.audit_record,FORCE);refs=[]
    for row in rows:
        path=dest/(row['motion_id']+'.json')
        if path.exists():
            if not resume_serialization:raise RuntimeError('single_source_audit_no_replay')
            old=read(path)
            if old['source']!=row['source']:raise ValueError('resume_source_changed')
            if old['arrays']:verify(old['arrays'])
            refs.append(asset(path));continue
        cached=dest/(row['motion_id']+'.npz')
        if cached.exists():
            if not resume_serialization:raise RuntimeError('cached_array_requires_explicit_metadata_recovery')
            # Check the recovery reductions against one completed receipt.
            prior=next(r for r in rows if (dest/(r['motion_id']+'.json')).exists())
            expected=read(dest/(prior['motion_id']+'.json'))
            recovered=from_cached_arrays(prior,model,dest/(prior['motion_id']+'.npz'))
            for k,v in expected.items():
                if k!='elapsed_seconds' and recovered[k]!=v:raise ValueError('recovery_reduction_mismatch:'+k)
            value=from_cached_arrays(row,model,cached)
            value['engineering_recovery']=dict(kind='JSON_metadata_only',native_array=asset(cached),decoded_again=False,FK_replayed=False,reference_reductions_verified=asset(dest/(prior['motion_id']+'.json')))
        else:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore',RuntimeWarning)
                try:value=finite_receipt(run(row,model,engine,meshes,tpl,dest))
                except ValueError as exc:
                    if str(exc)!='Contradictory float-point source metadata' or row['states'] is not None or row['k_disposition']!='quarantined':raise
                    from motiogen.evalkit.alignment.c3d_points import parameters
                    verify(row['source']);raw=Path(row['source']['path']).read_bytes();p=parameters(raw,allow_empty=True)
                    count,analog,first,last=struct.unpack_from('<4H',raw,2);scale,start,subframes,rate=struct.unpack_from('<fHHf',raw,12)
                    value=finite_receipt(dict(**row,status='source_decode_failure',arrays=None,frames=None,native_frames=None,eligible_optical_frames=0,
                        complete_native_frames=0,hard_conflict_frames=0,shared_board_frames=0,nonfinite_sensor_samples=0,baseline=[],impulse_events=[],horizontal_COM_force_correlation=[None,None],
                        primary_bucket=1,bucket_flags=[1,2,4],issues=['contradictory_original_point_metadata','no_frozen_R_K'],code_counts={str(k):0 for k in (0,1,2)},
                        source_frame_denominator_unknown=True,source_error=str(exc),
                        header=dict(points=count,analog_words=analog,first=first,last=last,scale=scale,start=start,subframes=subframes,rate=rate),
                        point_parameters={k:p['POINT:'+k].number(unsigned=k in ('USED','FRAMES','DATA_START')) for k in ('USED','FRAMES','SCALE','RATE','DATA_START')},
                        gate_status={k:'not_evaluable_source_metadata_conflict' for k in ('units_clock_wrench','baseline_DC','COP','impulse','contact')},
                        original_source_retained=True,frozen_parser_modified=False,**FLAGS))
        refs.append(write(path,value));print(actor,row['motion_id'],value['eligible_optical_frames'],flush=True)
    write(dest/'index.json',dict(actor_id=actor,records=refs,source_records=len(rows),**FLAGS))

def dynamics_registration():
    rows=[];models=[]
    for actor in ACTORS:
        for ref in read(FORCE/actor.replace('/','__')/'source_audit/index.json')['records']:
            r=read(ref)
            rows.append({k:r[k] for k in ('actor_id','motion_id','action','family','source','arrays','states','frames','k_disposition','eligible_optical_frames','hard_conflict_frames')}|dict(source_receipt=ref,nonflat=nonflat(r['action']),original_group=r['motion_id'].removesuffix('_full')))
    for ref in read(FORCE/'model_registry.json')['actors']:
        m=read(ref);models.append({k:m[k] for k in ('actor_id','model','parent','target_mass_kg','height_m')}|dict(receipt=ref))
    candidates=sorted(rows,key=lambda r:(r['actor_id'],r['motion_id']))
    pilots=[next(r['motion_id'] for r in candidates if r['family']==f and not r['nonflat'] and r['states'] and r['eligible_optical_frames']>54) for f in ('static','jump')]
    write(DYNAMICS/'registration.json',dict(records=rows,models=models,pilots=pilots,**FLAGS))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['registration','models','audit','dynamics_registration']);p.add_argument('--actor');p.add_argument('--resume-serialization',action='store_true');a=p.parse_args()
    audit(a.actor,a.resume_serialization) if a.phase=='audit' else globals()[a.phase]()
