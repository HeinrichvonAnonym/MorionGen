"""External-disk, two-actor v2 ablations with an immutable v1 comparison."""
import argparse
import copy
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'utils'))
import numpy as np
from motiogen.evalkit.alignment.core._io import read,write_new,verify_asset,asset
from motiogen.evalkit.alignment.core.actor_projection import Projector
from motiogen.evalkit.alignment.core.actor_projection_v2 import ProjectorV2,calibrate_frames,measure,summary,boundary_mask,bend
from motiogen.evalkit.alignment.core.actor_projection_audit import NativeAudit
from motiogen.evalkit.alignment.core.pilot_access import install_heldout_read_seal
from motiogen.evalkit.alignment.core.handoff_contract import CANONICAL_BODIES
from motiogen.evalkit.alignment.projection_sources_v2 import FrozenPilotSourceV2,arrays

BASELINE='ca1a18c5abad6cb02bec9d6c4f75cc25cb38d0a4'
OLD=ROOT/'develop_logs/test_runs/20261128_dev_actor_projection_pilot'
FORENSICS=Path('/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen/outputs/20261128_pilot_projection_forensics')
OUT=FORENSICS.parent/'20261128_dev_actor_projection_pilot_v2'
ACTORS=('bvh/AirplaneRiveting/S01','andy/2274')
STAGES=('v1_split_readout','v2_frames_24','v2_frames_120')


def registration():return read(asset(OUT/'registration_v2.json'))


def folder(actor):
    if actor not in ACTORS:raise PermissionError('two_development_pilots_only')
    return OUT/actor.replace('/','__')


def source(actor):return FrozenPilotSourceV2(asset(OUT/'registration_v2.json'),actor,folder(actor)/'access.jsonl')


def prepare():
    assert subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip()==BASELINE
    if (OUT/'registration_v2.json').exists():raise FileExistsError('V2 registration already frozen')
    reg=copy.deepcopy(read(asset(OLD/'registration.json')))
    import opensim,scipy
    environment=dict(python=sys.executable,python_version=sys.version,opensim=opensim.GetVersionAndDate(),numpy=np.__version__,scipy=scipy.__version__,
                     threads={k:os.environ[k] for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS')})
    assert environment==read(asset(OLD/'environment.json'))
    write_new(OUT/'environment.json',environment)
    protected=[]
    for name in ('a_to_k_skeleton_contract_v1.json','k_actor_registry_v1.json'):
        protected.append(asset(ROOT/'config/evalkit_osim_alignment_v1'/name))
    protected += [asset(p) for p in (ROOT/'plans').rglob('*') if p.is_file()]
    for actor in reg['actors']:
        aid=actor['actor_id'];old=OLD/aid.replace('/','__')
        actor['v1_freeze']=json.loads((old/'selected_freeze.json').read_text())
        actor['v1_evaluation']=json.loads((old/'selected_evaluation.json').read_text())
        actor['source_cache']=asset(FORENSICS/aid.replace('/','__')/'source_cache.json')
        geo=read(json.loads((old/'selected_geometry.json').read_text()));actor['foot_proxy_definition']=geo['definition']
        protected += read(actor['v1_freeze'])['immutable_assets']
    reg.update(schema='development-projection-pilot-v2',baseline_commit=BASELINE,version='v2',environment=asset(OUT/'environment.json'),
        v1_registration=asset(OLD/'registration.json'),protected_v1_assets=protected,
        ablation_stages=list(STAGES),model_geometry='byte-identical inherited v1 geometry in a separately frozen v2 asset; no scaling, lock, domain or coupling changes',
        source_native_replay='reviewed content-pinned forensic native A transforms; original all-frame clocks and masks unchanged',
        local_frame_calibration={'motions_per_actor':2,'validation_used':False,'body_SO3':'equal-motion mean K_v1.T A on observable rotations only',
            'foot':'equal-motion Wahba map from A-foot-local shank direction to K-v1-foot-local shank direction; same constant for all motions',
            'sparse_SO3':'identity inherited; not independently observable','head_attachment':'fixed native torso geometry reexpressed in the calibrated public torso chart'},
        geometric_channels={'knee_elbow':'unsigned angle between two joint-position long axes','ankle':'asin(shank-up dot heel-to-toe); original reliable heel/toe eligibility',
            'signed_channels':'original proximal SO3 gate remains; no sparse twist promotion'},
        boundary_account={'tolerance_native':1e-8,'definition':'any independent free coordinate at either registered bound; excludes locked and coupled dependent coordinates',
            'label':'domain_bound_limited is boundary contact, not proof that the entire residual is caused by that coordinate',
            'partitions':['all','In-Domain','domain_bound_limited'],'paired_cohorts':'v1 boundary membership fixed across all three stages, additionally report each stage actual membership'},
        near_standing={'knee_deg_max':15,'hip_flexion_abs_deg_max':15,'membership':'fixed from v1 q; same per-side denominator in all stages'},
        overdomain_screen={'gold':'two-actor per-motion geometric knee >140 and pelvis-frame thigh-direction flexion outside [-30,120]; proxies, not direct equality to Rajagopal coordinates',
            'tasks':'six explicitly development-authorized existing skeleton output samples only; method x task family; no new generator or K fit'},
        final_status='not_yet_run')
    reg['solver'].update(maximum_iterations=120,candidates=1,checkpoints=[24,120],initialization='unchanged v1 initializer; one trajectory shared by both checkpoints')
    write_new(OUT/'registration_v2.json',reg)


def calibrate(actor):
    reg=registration();out=folder(actor);out.mkdir(exist_ok=True);s=source(actor)
    expected=[r['motion_id'] for r in s.actor['motions'] if r['role']=='calibration']
    records=[s.load(m)[0] for m in expected]
    conventions=calibrate_frames(records,expected)
    target=out/'target_v2';target.mkdir(exist_ok=False)
    old=s.v1_freeze;verify_asset(old['model']);shutil.copyfile(old['model']['path'],target/'M_K_actor_v2.osim')
    model=asset(target/'M_K_actor_v2.osim');assert model['sha256']==old['model']['sha256']
    cref=write_new(target/'local_frame_conventions_v2.json',conventions)
    mapping=copy.deepcopy(read(old['mapping']));mapping['m_k_actor']=model;mapping['version']='v2';mapping['local_frame_calibration']=cref
    for name,spec in mapping['segments'].items():
        frame=np.array(spec['local_frame']);frame[:3,:3]=frame[:3,:3]@np.array(conventions['segments'][name]['rotation']);spec['local_frame']=frame.tolist()
    mapping['geometric_channels']=reg['geometric_channels'];mapping['independent_axial_rotation_promoted']=False
    mref=write_new(target/'canonical_mapping_v2.json',mapping)
    head=copy.deepcopy(read(old['attachment']));head.update(version='v2',m_k_actor=model)
    C=np.array(conventions['segments']['Thorax']['rotation']);neck=np.array(head['parameters']['thorax_to_neck'])
    neck[:3,3]=C.T@neck[:3,3];head['parameters']['thorax_to_neck']=neck.tolist()
    head['provenance'].update(v1_attachment=old['attachment'],public_torso_reexpression=cref,geometry_recalibrated=False)
    href=write_new(target/'head_neck_attachment_v2.json',head)
    provenance=write_new(target/'parameter_sources_v2.json',dict(actor_id=actor,version='v2',v1_geometry=old['provenance'],
        inherited=['all physical model geometry','all domains','all locks','all knee coupling functions','head/neck physical geometry'],
        calibrated=['observable local readout frames','foot-to-shank direction correspondence'],
        source=cref,calibration_motions=expected,validation_frames_used=0))
    freeze=write_new(target/'freeze_v2.json',dict(actor_id=actor,version='v2',frozen=True,model=model,mapping=mref,attachment=href,provenance=provenance,
        calibration_motions=expected,registration=asset(OUT/'registration_v2.json'),immutable_assets=[model,mref,href,provenance,cref],
        geometry_identical_to_v1=old['model'],noncalibration_records_used=0))
    write_new(out/'selected_freeze_v2.json',freeze);s.verify_inputs()
    print(json.dumps(dict(event='v2_frozen',actor=actor,offsets={k:v.get('angle_deg',0) for k,v in conventions['segments'].items()})),flush=True)


def solve(actor):
    out=folder(actor);reg=registration();s=source(actor);freeze=read(asset(out/'selected_freeze_v2.json'));s.enable_evaluation(freeze)
    p=ProjectorV2(freeze,reg);dest=out/'solve_v2';dest.mkdir(exist_ok=False)
    impl=dest/'implementation';impl.mkdir()
    for path in [Path(__file__),ROOT/'utils/motiogen/evalkit/alignment/core/actor_projection_v2.py',ROOT/'utils/motiogen/evalkit/alignment/projection_sources_v2.py']:
        shutil.copyfile(path,impl/path.name)
    write_new(dest/'run.json',dict(actor=actor,registration=asset(OUT/'registration_v2.json'),freeze=freeze,implementation=[asset(p) for p in impl.iterdir()],started_unix=time.time()))
    rows=[]
    for i,row in enumerate(s.actor['motions']):
        r,v1=s.load(row['motion_id']);n=len(r['time']);data={24:[],120:[]};started=time.time()
        for lo in range(0,n,reg['solver']['batch_frames']):
            hi=min(n,lo+reg['solver']['batch_frames'])
            part={k:v[lo:hi] if isinstance(v,np.ndarray) and len(v)==n else v for k,v in r.items()}
            states=p.solve_checkpoints(part)
            for budget in data:data[budget].append(states[budget])
            if lo%4096==0:print(json.dumps(dict(event='projected',actor=actor,motion=r['motion_id'],frames=hi,total=n,elapsed_s=time.time()-started)),flush=True)
        directory=dest/f'record_{i:02d}';directory.mkdir();refs={}
        for budget,chunks in data.items():
            arrays_={k:np.concatenate([a[k] for a in chunks]) for k in chunks[0]}
            path=directory/f'checkpoint_{budget}.npz'
            np.savez_compressed(path,time=r['time'],coordinate_names=p.fk.names,**arrays_);refs[str(budget)]=asset(path)
        rows.append(write_new(directory/'result.json',dict(actor_id=actor,motion_id=r['motion_id'],role=r['role'],frames=n,checkpoints=refs,
            candidates=1,initializations=n,maximum_iterations=120,original_frames_retained=True)))
        print(json.dumps(dict(event='record_done',actor=actor,motion=r['motion_id'],frames=n,elapsed_s=time.time()-started)),flush=True)
    s.verify_inputs()
    for ref in read(freeze)['immutable_assets']:verify_asset(ref)
    write_new(dest/'result.json',dict(actor_id=actor,freeze=freeze,records=rows,frames=sum(read(r)['frames'] for r in rows),model_updates=0))


def audit(actor):
    out=folder(actor);reg=registration();s=source(actor);freeze=read(asset(out/'selected_freeze_v2.json'));s.enable_evaluation(freeze)
    p=ProjectorV2(freeze,reg);v1p=Projector(s.actor['v1_freeze'],read(reg['v1_registration']))
    dest=out/'audit_v2';dest.mkdir(exist_ok=False);native=NativeAudit(p,dest)
    solved=read(asset(out/'solve_v2/result.json'));results=[];pooled={k:[] for k in STAGES};roles=[];fixed=[];standing=[];native_rows=[]
    for i,ref in enumerate(solved['records']):
        row=read(ref);r,v1=s.load(row['motion_id']);directory=dest/f'record_{i:02d}';directory.mkdir()
        limited,_=boundary_mask(v1['q'],v1p.fk);fixed.append(limited)
        st=np.column_stack([(v1['q'][:,v1p.fk.index['knee_angle_'+side]]<=np.deg2rad(15))&(abs(v1['q'][:,v1p.fk.index['hip_flexion_'+side]])<=np.deg2rad(15)) for side in ('l','r')]);standing.append(st)
        stages={'v1_split_readout':(v1,v1p)}
        for budget in (24,120):
            ledger=arrays(row['checkpoints'][str(budget)]);na=native.record(r,ledger);native_rows.append(dict(motion=row['motion_id'],budget=budget,**na['audit']))
            stages['v2_frames_'+str(budget)]=(ledger,p)
        refs={}
        for stage,(ledger,projector) in stages.items():
            measured=measure(r,ledger,projector,s.proxy);pooled[stage].append(measured)
            path=directory/(stage+'.npz');np.savez_compressed(path,time=r['time'],**measured);refs[stage]=asset(path)
        roles.extend([row['role']]*row['frames'])
        results.append(write_new(directory/'result.json',dict(actor_id=actor,motion_id=row['motion_id'],role=row['role'],frames=row['frames'],stages=refs,states=refs['v2_frames_120'],source_solve=ref)))
        print(json.dumps(dict(event='audited',actor=actor,motion=row['motion_id'],frames=row['frames'])),flush=True)
    scopes={};roles=np.array(roles);fixed=np.concatenate(fixed);standing=np.concatenate(standing)
    for stage,chunks in pooled.items():
        data={k:np.concatenate([a[k] for a in chunks]) for k in chunks[0]};scopes[stage]={}
        for role in ('calibration','validation'):
            rm=roles==role;own=data['domain_bound_limited']
            result={kind:summary(data,mask) for kind,mask in [('all',rm),('In-Domain',rm&~own),('domain_bound_limited',rm&own)]}
            result['paired_v1_cohorts']={kind:summary(data,mask) for kind,mask in [('In-Domain',rm&~fixed),('domain_bound_limited',rm&fixed)]}
            result['v1_near_standing_fixed_cohort']={side:summary(data,rm&standing[:,j]) for j,side in enumerate(('l','r'))}
            scopes[stage][role]=result
        if stage=='v2_frames_120':
            # Dashboard-compatible top-level all-frame summaries, with the
            # explicitly separate split and geometric-channel tables retained.
            display={role:dict(scopes[stage][role]['all'],sole_proxy={k:v for k,v in scopes[stage][role]['all']['geometry'].items() if 'sole_proxy' in k}) for role in ('calibration','validation')}
    s.verify_inputs()
    for ref in read(freeze)['immutable_assets']:verify_asset(ref)
    checks=dict(native_export_position_max_m=max(r['native_export_position_max_m'] for r in native_rows),
                native_export_matrix_max=max(r['native_export_matrix_max'] for r in native_rows),
                canonical_position_max_m=max(r['canonical_position_max_m'] for r in native_rows),canonical_matrix_max=max(r['canonical_matrix_max'] for r in native_rows))
    assert max(checks.values())<=1e-10
    write_new(dest/'native_audit.json',dict(records=native_rows,all_original_frames=len(roles),audited_budgets=[24,120],all_frame_native_bodies=22,**checks))
    write_new(dest/'result.json',dict(actor_id=actor,version='v2',registration=asset(OUT/'registration_v2.json'),freeze=freeze,records=results,
        ablations=scopes,scopes=display,all_original_frames=len(roles),model_hashes_unchanged=True,input_hashes_unchanged=True,
        native_audit=asset(dest/'native_audit.json'),geometric_channels_are_separate=True,source_heldout_reads=0,model_updates_after_freeze=0,**checks))


def main():
    parser=argparse.ArgumentParser();parser.add_argument('phase',choices=['prepare','calibrate','solve','audit']);parser.add_argument('--actor',choices=ACTORS);args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True);assert OUT.stat().st_dev!=ROOT.stat().st_dev;os.chdir(OUT)
    contract=read(asset(ROOT/'config/evalkit_osim_alignment_v1/a_to_k_skeleton_contract_v1.json'))
    denied=install_heldout_read_seal(contract,OUT/'denied.jsonl')
    def hook(event,values):
        if event!='open' or not isinstance(values[0],(str,bytes)):return
        path=Path(os.fsdecode(values[0])).resolve();mode=values[1];flags=values[2] or 0
        write=(isinstance(mode,str) and any(c in mode for c in 'wax+')) or flags&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC)
        if write and not path.is_relative_to(OUT):raise PermissionError('v2_external_outputs_only: '+str(path))
    sys.addaudithook(hook)
    if args.phase=='prepare':prepare()
    else:globals()[args.phase](args.actor)
    for ref in registration()['protected_v1_assets']:verify_asset(ref)
    write_new(OUT/('completed_'+args.phase+('_'+args.actor.replace('/','__') if args.actor else '')+'.json'),dict(denied_heldout=denied,v1_hashes_unchanged=True,completed_unix=time.time()))


if __name__=='__main__':main()
