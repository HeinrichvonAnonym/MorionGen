"""Pin the Dev caches and injection protocol before any defect score exists."""
import sys
import numpy as np
import scipy
import opensim
from x_tipping_access import *

def main():
    if (OUT/'registration.json').exists():raise RuntimeError('registration_already_frozen')
    old=read(V2/'registration.json');panel=read(FK_ROOT/'stress_panel.json');models=[];routes=[];refs=[]
    def keep(ref):verify(ref);refs.append(ref);return ref
    manifest=read(ROOT/'config/evalkit_osim_alignment_v1/s8_core2b_xpred_frozen_manifest_v1.json')
    for ref in manifest['code']:keep(ref)
    for name in ('kx1_full_chain_freeze_manifest_v1.json','kx2_blind_unsealing_protocol_v1.json','kx2a_user_authorization_v1.json','kx2b_user_authorization_v1.json'):
        refs.append(asset(ROOT/'config/evalkit_osim_alignment_v1'/name))
    for actor in ACTORS:
        require_actor(actor);m=next(m for m in old['models'] if m['actor_id']==actor)
        keep(m['model']);keep(m['receipt']);details=read(m['receipt'])
        freeze=read(next(a['freeze'] for a in panel['actors'] if a['actor_id']==actor));attachment=keep(freeze['attachment'])
        models.append(dict(actor_id=actor,model=m['model'],names=details['coordinate_names'],attachment=attachment))
        for r in old['routes']:
            if r['actor_id']!=actor:continue
            w=next(w for w in panel['windows'] if w['window_id']==r['window_id']);source=next(s for s in old['records'] if s['motion_id']==r['motion_id'] and s['actor_id']==actor)
            if source['nonflat'] or not r['common_kinematic_frames']:continue
            require_actor(r['actor_id'])
            qref=w['reference_k'] if r['label']=='R_K' else read(keep(r['native_receipt']))['source']
            route={k:r[k] for k in ('actor_id','window_id','motion_id','label','family')}
            route.update(q=keep(qref),prior_arrays=keep(r['prior_arrays']),bounds_s=w['bounds_s'],native_demand=keep(source['native_arrays'] if r['label']=='R_K' else r['native_arrays']))
            routes.append(route)
    keep(asset(V1/'rigid_shoe_attachments.json'));keep(asset(ROOT/'config/e_v2_protocol_20261106.json'))
    contract=asset(ROOT/'config/evalkit_actor_prior_v1/contracts/rajagopal_base.json');keep(contract)
    protocol=dict(schema='x-tip-dev-protocol-v1',actors=list(ACTORS),kernels=[['minimum_joint_moment_temporal',.0001],['legacy',0.]],mu=.8,f_floor=.005,tau0=.02,
        ankle_pivot=dict(forward_degrees=[10,15,20],lateral_degrees=[10,15],foot_pose_tolerance_m=1e-7,foot_position_polish_m=1e-10,maximum_foot_drift_m=.001,legal_amplitude_factors=[1.,.75,.5,.25,0.],
          method='Preserve both full foot poses and constrain COM-axis lean; soft pelvis orientation and coordinate displacement objectives. Four homotopy stages x50 projected equality iterations, fixed route-wide geometric backoff, equality polish12. Analytic20-body COM is only the IK objective; all22 native bodies determine final achieved tilt and every reported COM/wrench. Finite-iteration failure is not a global infeasibility proof.'),
        lumbar=dict(forward_degrees=[20,35,45],lateral_degrees=[15,25,35],forward_sign=-1,lateral_sign=1,scope='Only named lumbar coordinate; route-wide legal amplitude cap from XML; no pelvis/leg change'),
        compression_factors=[1.5,2.],injection='Whole fixed window: A has a fixed requested COM-axis increment, but articulated coordinate offsets may vary between frames; B applies a constant single-coordinate offset. No entry/exit transition is added. A scored on baseline double support only; B all/single/double; C same spatial samples with physical time divided by factor.',
        common_grid_hz=250,filter='Unchanged lowpass order4/10Hz, odd min(15,N-1) within complete segments; demands/joint moments only; no output filter',
        joint_score='sqrt(||F_res/BW||^2+||M_res_COM/(BW*H)||^2), equal dimensionless weights, fixed before scores',
        moment='shift both matched world-origin wrenches to the same instantaneous native/interpolated COM; never compare different origins',
        geometry='max spatial matched-frame foot-vertex vertical/horizontal displacement from original, m; control exactly zero; <=1e-9 roundoff reported as numerical zero, raw maxima also retained. No velocity-based skate or shoe penetration term in physical scores.',
        label='Injected intended amplitude is not proof of inevitable dynamic tipping. COM outside is descriptive; infeasibility measured by contact-cone residual. Reachability and COM-outside fraction retained; no outcome-based exclusion.',
        scoring='RMS per actor x window; pool six/two methods within window by RMS, no method pseudo-replicates; AUROC, higher-quantile 95% empirical threshold, leave-one-actor clean-only thresholds; missing denominators retained',
        native='Original native clocks, frozen 5-point derivatives; no S6/K2 rerun; q couplers restored, locked defaults enforced; derivatives do not bridge source breaks. Compressed demand above250Hz uses identical segment-wise Kaiser5 reflection polyphase antialias for required and joint moments before the250Hz/10Hz operator.',
        regression='Three specified Han KX-test payload tests remain sealed. Previously accepted external fixtures may be restored only in the explicitly user-authorized historical regression mode; no such permission is reused for the physical experiment.',
        historical_plan='Repository has no plans/20261112; main tree access forbidden. Existing e_v2 protocol is read-only documentary reference; new explicit amplitudes follow current request.',
        S6_calls=0,K2_calls=0,force_eligible=False,X_qualified=False)
    unique={r['path']:r for r in refs}
    write(OUT/'protocol.json',protocol)
    write(OUT/'registration.json',dict(models=models,routes=routes,planned_dev_windows=16,excluded_nonflat_windows=4,selected_windows=len({r['window_id'] for r in routes}),route_count=len(routes),inputs=list(unique.values()),contract=contract,source=asset(V2/'registration.json'),panel=asset(FK_ROOT/'stress_panel.json')))
    write(OUT/'environment.json',dict(python=sys.executable,opensim=opensim.GetVersionAndDate(),numpy=np.__version__,scipy=scipy.__version__,threads={k:os.environ[k] for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS')}))
    write(OUT/'injection_implementation_v2.json',dict(code=[asset(ROOT/'python/scripts'/name) for name in ('x_tipping_run.py','x_tipping_injection.py')],protocol=asset(OUT/'protocol.json'),method=protocol['ankle_pivot']['method'],interpretation=protocol['label'],fresh_registration=True))
    print('Pinned routes',len(routes),'windows',len({r['window_id'] for r in routes}),'inputs',len(unique),flush=True)
if __name__=='__main__':main()
