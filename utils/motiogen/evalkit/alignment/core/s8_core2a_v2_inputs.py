"""One shared pre-cone demand operator and independent output constraint audit."""
import numpy as np
from .s8_core2a_math import lowpass,wrench_components
from .s8_core2a_predict import polygon_distance


def inputs(z,matched=True):
    mask=z['eligible'];result={k:z[k] for k in ('time','COM','joint_points','foot_subtree','polygons','optical_contact','optical_valid')}
    result['required']=z['required_lp10'] if matched else z['required']
    result['joint_moments']=lowpass(z['joint_moments'],mask,10.)[0] if matched else z['joint_moments']
    result['evaluation_support']=mask
    return result


def audit(w,polygons,active,eligible,mu=.8):
    valid=eligible&np.isfinite(w).all((1,2));force,cop,free=wrench_components(w)
    fn=force[:,:,1];good=valid[:,None]&(fn>1e-8)
    radius=np.linalg.norm(polygons[:,:,:,[0,2]]-cop[:,:,[0,2]][:,:,None],axis=-1).max(-1)
    distance=[polygon_distance(polygons[i,j][:,[0,2]],cop[i,j,[0,2]]) for i,j in zip(*np.nonzero(good))]
    def high(x,mask):return float(np.max(x[mask],initial=0.))
    out=dict(frames=int(valid.sum()),missing_frames=int(np.sum(eligible&~valid)),
        normal_violation_N=high(-fn,np.broadcast_to(valid[:,None],fn.shape)),
        friction_violation_N=high(np.linalg.norm(force[:,:,[0,2]],axis=-1)-mu*fn,np.broadcast_to(valid[:,None],fn.shape)),
        cop_outside_max_m=max(distance,default=0.),
        free_moment_bound_violation_Nm=high(abs(free[:,:,1])-mu*radius*fn,good),
        inactive_wrench_max=high(np.max(abs(w),axis=-1),valid[:,None]&~active))
    out['numerical_zero_at_1e_9']=out['missing_frames']==0 and all(v<=1e-9 for k,v in out.items() if k not in ('frames','missing_frames'))
    return out
