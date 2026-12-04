"""S8 metadata-only registration before calibration or stress selection."""
from pathlib import Path
import json,os,subprocess,sys
import numpy as np
import scipy,opensim
from motiogen.evalkit.alignment.core._io import read,asset,write_new
from motiogen.evalkit.alignment.core.han_kxdev_access import ACTORS,CALIBRATION,install_seal
from motiogen.evalkit.alignment.core.handoff_contract import FLAGS

ROOT=Path(__file__).resolve().parents[2];CFG=ROOT/'config/evalkit_osim_alignment_v1'
OUT=Path('/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen/outputs/20261129_s8_prep_han_kxdev_and_k2_stress')
BASE='f02211c1c239f169a063e789ea4ba14a36ffccaa'
CERTS=OUT.parent/'20261128_han_optical_certificates_v2/run_v2'

def main():
    denied=install_seal();assert subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()==BASE
    OUT.mkdir(exist_ok=False)
    s7ref=asset(CFG/'s7_k2_fixed_actor_v2.json');s7=read(s7ref)
    v3=read(read(s7['continuity_protocol'])['v3_registration'])
    env=dict(python=sys.executable,python_version=sys.version,opensim=opensim.GetVersionAndDate(),numpy=np.__version__,scipy=scipy.__version__,
        threads={k:os.environ[k] for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS')})
    assert env==read(v3['environment'])
    policy=read(asset(CFG/'han_optical_protocol_v2_1.json'));actors=[]
    for aid in ACTORS:
        p=next(a for a in policy['actors'] if a['actor_id']==aid)
        cref=asset(CERTS/aid.replace('/','_')/'certificate.json');cert=read(cref);b=cert['binding'];source=read(b['source_validation'])
        assert cert['status']=='passed' and b['actor_id']==aid
        assert set(cert['retained_motions'])==set(p['retained_motions'])
        assert source['production_calibration_motions']==p['calibration_motions']
        assert all(any(m.endswith('_'+s) for m in p['calibration_motions']) for s in CALIBRATION[aid])
        a={k:b[k] for k in ('model','actor_receipt','source_mapping','public_features','ROM_contract','ROM_sets','source_validation')}
        a.update(actor_id=aid,partition='KX-dev',certificate=cref,source_id='han_optical',motions=[])
        for ref in source['records']:
            row=read(ref);role='calibration' if row['motion'] in p['calibration_motions'] else 'validation'
            assert row['role']==role and row['model']==a['model'] and row['actor_id']==aid
            a['motions'].append(dict(motion_id=row['motion'],role=role,record=ref,observability_mask=row['observability_mask'],expected_frames=row['frames'],action=row['source']['action']))
        actors.append(a)
    implementation=[]
    tracked=subprocess.check_output(['git','ls-files','utils/motiogen/evalkit/alignment/core','utils/motiogen/evalkit/alignment/s7*','python/scripts/s7*'],cwd=ROOT,text=True).splitlines()
    for p in tracked:
        if p.endswith('.py'):implementation.append(asset(ROOT/p))
    cfg=dict(schema='s8-han-kxdev-projection-v1',baseline=BASE,output_root=str(OUT),actors=list(ACTORS),source_protocol=asset(CFG/'han_optical_protocol_v2_1.json'),
        parent_s7=s7ref,continuity_protocol=s7['continuity_protocol'],causal_protocol=s7['causal_protocol'],base_model=s7['base_model'],model_contract=s7['model_contract'],
        calibration=v3['calibration'],solver=v3['solver'],local_frame_calibration=dict(reference_budget=24,motion_weight='equal 1/3',foot='v1_identity',nonfoot='v2_observable_SO3'),
        panel_rule=dict(window_seconds=5.,start_offset_seconds=.1,per_actor=4,sort='lexicographic motion ID within class; first support >=5.1s; no residual selection',
            classes={'low_dynamic':['static','idling'],'walk':['walk'],'squat_sit':['squat','chair'],'high_dynamic':['ballethighleg','balletsmalljump','hopping','jumpingjack','lambadadance','soccerkick']},
            duplicate_rule='same raw label sort, no error-based exclusions'),
        workers=4,audit_workers=2,legacy_default='legacy_k4',radius_policy='undeclared Han marker radius: no correction, report marker-centre proxy',**FLAGS)
    pref=write_new(CFG/'s8_prep_han_protocol_v1.json',cfg)
    reg=dict(schema='s8-Han-native-A-registration-v1',protocol=pref,actors=actors,base_model=s7['base_model'],model_contract=s7['model_contract'],
        calibration=v3['calibration'],solver=v3['solver'],environment=write_new(OUT/'environment.json',env),s7_implementation=implementation,
        calibration_arrays_read=0,validation_arrays_read=0,source_protocol=cfg['source_protocol'],no_X_execution=True,**FLAGS)
    rr=write_new(OUT/'registration.json',reg)
    write_new(OUT/'preregistration.json',dict(registration=rr,actors=[dict(actor_id=a['actor_id'],motions=len(a['motions']),frames=sum(m['expected_frames'] for m in a['motions']),
        calibration=[m['motion_id'] for m in a['motions'] if m['role']=='calibration']) for a in actors],sealed_open_attempts=denied))
    print('registered',sum(len(a['motions']) for a in actors),'motions',sum(m['expected_frames'] for a in actors for m in a['motions']),'frames')

if __name__=='__main__':main()
