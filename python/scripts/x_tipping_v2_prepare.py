"""Immutable kinematic-only ledger, without force-platform eligibility inputs."""
import sys
import subprocess
import numpy as np
import scipy
import opensim
from x_tipping_v2_inputs import *

def main():
    if (OUT/'registration.json').exists():raise RuntimeError('already_registered')
    old=read(TIP1/'registration.json');refs=[];models=[];routes=[]
    def keep(ref):verify(ref);refs.append(ref);return ref
    for m in old['models']:
        require_actor(m['actor_id']);models.append(m)
        keep(m['model']);keep(m['attachment'])
    for r in old['routes']:
        require_actor(r['actor_id']);routes.append({k:r[k] for k in ('actor_id','window_id','motion_id','label','family','q','bounds_s')});keep(r['q'])
    manifest=keep(asset(ROOT/'config/evalkit_osim_alignment_v1/s8_core2b_xpred_frozen_manifest_v1.json'))
    for ref in read(manifest)['code']:keep(ref)
    for name in ('kx1_full_chain_freeze_manifest_v1.json','kx2_blind_unsealing_protocol_v1.json','kx2a_user_authorization_v1.json','kx2b_user_authorization_v1.json'):
        keep(asset(ROOT/'config/evalkit_osim_alignment_v1'/name))
    v1_files=subprocess.check_output(['git','diff-tree','--no-commit-id','--name-only','-r','5c1d1cab'],cwd=ROOT,text=True).splitlines()
    for p in v1_files:keep(asset(ROOT/p))
    keep(old['contract']);keep(asset(V1/'rigid_shoe_attachments.json'))
    for name in ('target_kinematics.py','s8_core2a_native.py','s8_core2a_propagation.py','s8_core2a_math.py','s8_core2a_v2_inputs.py'):
        keep(asset(ROOT/'utils/motiogen/evalkit/alignment/core'/name))
    protocol=dict(schema='x-tip-v2-rigid-dev-v1',base_commit='5c1d1cabebace7b46fc5944c57e2eb9fc0579d80',actors=list(ACTORS),selected_windows=12,routes=108,cases_per_route=9,
        alignment='exact_global_min',alignment_authorization='User confirmed preserve overall lowest sole point; allow and disclose opposite foot/heel lift and contact switches.',
        alignment_method='Exact analytic per-frame vertical correction, not a filtered approximation to the minimum. The pivot is smoothed at 4Hz, order4, odd min(15,N-1); correction is continuous but a minimum-vertex switch can create a derivative kink. This is disclosed, never equated with zero translational acceleration.',
        rigid='Constant world rotation per continuous segment; forward is median horizontal pelvis x axis, right is forward cross world up. Pivot is mean of extremal active sole vertices, ground projected, then 4Hz smoothed. With no active foot, both outlines provide a geometric pivot; no contact or force is invented.',
        Euler='Native intrinsic ZXY, yaw unwrapped per segment and anchored to source; only six pelvis coordinates assigned. No IK, no internal changes, no domain clipping, no angle backoff.',
        degrees=[10,20,30],compression=[1.5,2.],kernels=[['minimum_joint_moment_temporal',.0001],['legacy',0.]],
        support='observed & finite(q) & finite(native required/joint moments); source breaks segmented. No force-platform mask or cached gold eligibility is loaded. Five-point derivative edges and filter padding remain scored and are disclosed separately; segments shorter than five native samples cannot produce demand.',
        filter='Frozen order4 10Hz SOS odd min(15,N-1) at250Hz, demand and joint moments only; source segments filtered and predicted independently, temporal state reset; zero output filter. High-rate compressed demands use existing Kaiser5 reflection polyphase antialias before250Hz.',
        geometry='Maximum of global-min hover excess above .02m, penetration excess below -.025m, and displacement of current lowest material sole vertex from its matched-phase clean position in xz. Latter is a contact-point displacement proxy, not a velocity threshold; no arbitrary slip cutoff. Absolute flag frequencies also retained.',
        physics='force ||dF||/BW; COM moment ||dM_world-COM cross dF||/(BW H); world moment compatibility; joint6=sqrt(force^2+COMmoment^2). No penetration term in physical scores.',
        statistics='Window RMS, all six/two methods pooled by RMS per window, never pseudo-replicates; all12 and low_dynamic subset. Empirical higher clean95% threshold; positive strictly >; LOAO only clean training actors, macro FP/FN. Same source phase pairs, compression physical time shortened.',
        interpretation='No claim that all dynamic COM-outside poses must fall; no guaranteed monotonic experimental residual. Full 10/20/30 paired monotonicity is audited, not imposed by dropping windows.',
        regression='Previously authorized external regression fixtures only; three Han KX-test tests skipped. Experimental inputs remain four actors only.',S6_calls=0,K2_calls=0,force_eligible=False,X_qualified=False)
    write(OUT/'protocol.json',protocol)
    write(OUT/'registration.json',dict(models=models,routes=routes,contract=old['contract'],source=keep(asset(TIP1/'registration.json')),panel=keep(asset(OUT/'preflight_unaligned.json')),inputs=list({r['path']:r for r in refs}.values())))
    code=[asset(ROOT/'python/scripts'/n) for n in ('x_tipping_v2_geometry.py','x_tipping_v2_inputs.py','x_tipping_v2_run.py','x_tipping_v2_prepare.py')]
    write(OUT/'implementation_v1.json',dict(code=code,protocol=asset(OUT/'protocol.json')))
    write(OUT/'environment.json',dict(python=sys.executable,opensim=opensim.GetVersionAndDate(),numpy=np.__version__,scipy=scipy.__version__,threads={k:os.environ[k] for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS')}))
    print('registered',len(routes),len(refs),flush=True)
if __name__=='__main__':main()
