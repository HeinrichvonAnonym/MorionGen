"""Pin approved Part-1 assets and panel; no calibration or projection execution."""
from pathlib import Path
import copy,json,shutil,sys,os
import numpy as np,scipy,opensim
from motiogen.evalkit.alignment.core._io import read,asset,verify_asset,write_new
from motiogen.evalkit.alignment.core.han_kxdev_access import ACTORS,install_seal
from motiogen.evalkit.alignment.core.handoff_contract import FLAGS
ROOT=Path('/home/heinrich/MorionGen-k2-handoff');CFG=ROOT/'config/evalkit_osim_alignment_v1'
PRIOR=Path('/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen/outputs/20261129_s8_prep_han_kxdev_and_k2_stress')
OUT=PRIOR.parent/'20261129_s8_prep_part2_han_k2_stress'

def main():
    install_seal();assert shutil.disk_usage(OUT.parent).free>=50*1024**3;OUT.mkdir(exist_ok=False)
    oldreg=read(asset(PRIOR/'registration.json'));caps=read(asset(PRIOR/'capabilities.json'));oldpanel=read(caps['panel']);oldprotocol=read(caps['protocol'])
    selected=asset(CFG/'s8_prep_han_stress_panel_v1.json');registry=asset(CFG/'han_kxdev_k_actor_registry_v1.json');assert oldpanel['selection']==selected
    preserved={}
    def pin(ref):verify_asset(ref);preserved[ref['path']]=ref
    for ref in [asset(PRIOR/'registration.json'),asset(PRIOR/'capabilities.json'),caps['panel'],caps['protocol'],selected,registry,*oldreg['s7_implementation']]:pin(ref)
    for a in oldpanel['actors']:
        assert a['actor_id'] in ACTORS
        for key in ('freeze','cache_receipt','source_model','source_certificate','original_A_certificate','foot_proxy'):pin(a[key])
        f=read(a['freeze'])
        for ref in f['immutable_assets']:pin(ref)
    for w in oldpanel['windows']:
        assert w['actor_id'] in ACTORS and w['role']=='validation'
        pin(w['source']);pin(w['reference_k'])
    for entry in caps['entries']:
        pin(entry['capability']);c=read(entry['capability']);pin(c['freeze'])
        for ref in read(c['freeze'])['immutable_assets']:pin(ref)
    env=dict(python=sys.executable,version=sys.version,opensim=opensim.GetVersionAndDate(),numpy=np.__version__,scipy=scipy.__version__,threads={k:os.environ[k] for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS')})
    assert sys.version.startswith('3.11.15') and np.__version__=='2.4.6' and scipy.__version__=='1.17.1' and '4.6' in env['opensim'] and set(env['threads'].values())=={'1'}
    envref=write_new(OUT/'environment.json',env)
    cfg=dict(schema='s8-prep-part2-han-stress-v1',baseline='26fd9873067302108f7b9735a6b6c613a4385a8a',output_root=str(OUT),
        actors=list(ACTORS),original_panel=selected,original_registry=registry,source_runtime_panel=caps['panel'],source_runtime_protocol=caps['protocol'],
        alias_config=asset(CFG/'han17_auxiliary_nodes_v1.json'),allowed_change='Han auxiliary collar names only',windows=16,routes=128,fit_routes=256,
        total_window_support_s=75.236,expected_D_frames=15901,gate=dict(D_minus_R_A_RMS_mm=20,native_FK_m=1e-10,formula_deg=1e-8),
        workers=4,audit_workers=2,model_calibrations=0,Part1_projection_frames_rerun=0,default_mode='legacy_k4',**FLAGS)
    cfgref=write_new(CFG/'s8_prep_part2_han_k2_stress_v1.json',cfg)
    protocol=copy.deepcopy(oldprotocol);protocol.update(output_root=str(OUT),version='S8-Han-stress-part2-v1')
    pref=write_new(OUT/'stress_protocol.json',protocol)
    panel=copy.deepcopy(oldpanel);panel['protocol']=pref;panelref=write_new(OUT/'stress_panel.json',panel)
    entries=[]
    for e in caps['entries']:
        c=read(e['capability']);c['protocol']=pref
        cref=write_new(OUT/'capabilities'/(e['actor_id'].replace('/','__')+'_'+e['arm']+'.json'),c)
        entries.append(dict(e,capability=cref))
    write_new(OUT/'capabilities.json',dict(protocol=pref,panel=panelref,entries=entries,template=caps['template']))
    reg=copy.deepcopy(oldreg);reg.update(part2_config=cfgref,part1_registration=asset(PRIOR/'registration.json'),environment=envref)
    write_new(OUT/'registration.json',reg)
    write_new(OUT/'preregistration.json',dict(config=cfgref,preserved_assets=list(preserved.values()),panel_changed=False,geometry_changed=False,
        free_bytes=shutil.disk_usage(OUT).free,environment=envref,source_part1_frames_recomputed=0))
    print('Reused 4 Han targets, generic B target and exact 16-window panel; no projection run')

if __name__=='__main__':main()
