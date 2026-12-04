"""Read-only route/model identity checks after all actor geometry freezes."""
from . import ROOT,HISTORY,R3,read,asset,write_new,verify_asset
from .models import context


def run_preflight(run):
    reg=read(asset(run/'registration.json'));panel=read(asset(run/'panel.json'));checked=[]
    for row in reg['actors']:
        actor=row['actor_id'];_,_,dest=context(run,actor)
        cal=read(asset(dest/'calibration_result.json'));frozen=read(cal['freeze'])
        for ref in frozen['immutable_assets']:verify_asset(ref)
        g=next(g for g in panel['actors'] if g['actor_id']==actor)
        for ref in g['legacy_capabilities'].values():
            cap=read(ref);f=read(cap['freeze'])
            for k in ('model','mapping','attachment'):verify_asset(f[k])
            if cap['actor_id']!=actor:raise ValueError('legacy_actor_identity')
        # Model-independent source observations only, never baseline task rows.
        for route in g['routes']:verify_asset(route['D'])
        checked.append(dict(actor_id=actor,D_routes=len(g['routes']),model_frozen=True,
            calibration_motion_count=len(frozen['calibration_motions']),validation_frames_used=frozen['validation_frames_used']))
    tip=read(asset(HISTORY/'20261201_x_tipping_v2_rigid_dev/registration.json'))
    routes=[]
    for r in tip['routes']:
        if r['actor_id'] not in ('han/s001','han/s002','han/s004','han/s006'):raise PermissionError('non_Dev_XTip_metadata')
        g=next(g for g in panel['actors'] if g['actor_id']==r['actor_id'])
        if not any(w['window_id']==r['window_id'] and w['motion_id']==r['motion_id'] for w in g['windows']):
            raise ValueError('XTip_window_mismatch')
        if r['label']!='R_K' and r['label'] not in {x['method'] for x in g['routes']}:raise ValueError('XTip_representation_mismatch')
        routes.append({k:r[k] for k in ('actor_id','window_id','motion_id','label','family','bounds_s')})
    parity=[]
    for actor in ('han/s006','bvh/AirplaneRiveting/S01','andy/2274'):
        old=R3/actor.replace('/','__')/'target';new=run/actor.replace('/','__')/'target'
        same_model=asset(old/'M_K_actor.osim')['sha256']==asset(new/'M_K_actor.osim')['sha256']
        same_scales=read(asset(old/'scale_estimation.json'))==read(asset(new/'scale_estimation.json'))
        same_mapping=read(asset(old/'canonical_mapping.json'))['segments']==read(asset(new/'canonical_mapping.json'))['segments']
        if not(same_model and same_scales and same_mapping):raise ValueError('Round_3_pilot_reproduction_changed/'+actor)
        parity.append(dict(actor_id=actor,model_bytes_identical=same_model,scales_identical=same_scales,readout_matrices_identical=same_mapping))
    write_new(run/'preflight.json',dict(actors=checked,windows=panel['windows'],D_routes=panel['D_routes'],XTip_routes=routes,
        R3_reproduction=parity,parameter_changes=0,passed=True))
    print('PREFLIGHT_PASS',len(checked),'actors',len(routes),'XTip routes',flush=True)
