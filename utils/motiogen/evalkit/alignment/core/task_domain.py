"""Position-only development-clip domain screening, with explicit missingness."""
import numpy as np
from .actor_projection_v2 import unit,bend


def geometric_screen(joints,names):
    P=np.asarray(joints,dtype=float);names=list(names)
    if P.ndim!=3 or P.shape[1:]!=(len(names),3) or len(set(names))!=len(names):raise ValueError('Invalid named position array')
    def point(name):return P[:,names.index(name)]
    pelvis=point('pelvis');left=point('left_hip');right=point('right_hip')
    spine=next((n for n in ('spine3','Spine3','spine2','spine1') if n in names),None)
    if spine is None:raise ValueError('No registered torso direction for hip proxy')
    up=unit(point(spine)-pelvis);lateral=right-left
    lateral=unit(lateral-(lateral*up).sum(1)[:,None]*up);forward=unit(np.cross(up,lateral))
    knees=[];hips=[]
    for side in ('left','right'):
        h,k,a=[point(side+'_'+n) for n in ('hip','knee','ankle')]
        knees.append(bend(h,k,a))
        thigh=k-h;anterior=(thigh*forward).sum(1);inferior=-(thigh*up).sum(1)
        v=np.degrees(np.arctan2(anterior,inferior));v[np.hypot(anterior,inferior)<=1e-10]=np.nan
        hips.append(v)
    return dict(knee_deg=np.column_stack(knees),hip_proxy_deg=np.column_stack(hips))


def clip_counts(values):
    result={}
    for key,x in values.items():
        valid=np.isfinite(x);outside=valid&((x>140) if key=='knee_deg' else ((x<-30)|(x>120)))
        either=outside.any(1);complete=valid.all(1)
        result[key]=dict(frames=len(x),valid_bilateral_frames=int(complete.sum()),unknown_frames=int((~complete&~either).sum()),
            outside_frames=int(either.sum()),fraction_all_frames=float(either.mean()),
            affected_clip=bool(either.any()),fraction_valid_bilateral_frames=float(either[complete].mean()) if complete.any() else None,
            side_valid_frames=valid.sum(0).tolist(),side_outside_frames=outside.sum(0).tolist())
    return result


def aggregate_clips(rows):
    good=[r for r in rows if r['status']=='readable'];n=sum(r['frames'] for r in good)
    result=dict(registered_clips=len(rows),readable_clips=len(good),unavailable_clips=len(rows)-len(good),frames=n if good else None)
    for key in ('knee_deg','hip_proxy_deg'):
        outside=sum(r['counts'][key]['outside_frames'] for r in good);affected=sum(r['counts'][key]['affected_clip'] for r in good)
        result[key]=dict(outside_frames=outside if good else None,fraction_all_frames=outside/n if n else None,
            unknown_frames=sum(r['counts'][key]['unknown_frames'] for r in good) if good else None,
            affected_clips=affected if good else None,affected_clip_fraction=affected/len(good) if good else None,
            clips_at_least_fraction={str(t):sum(r['counts'][key]['fraction_all_frames']>=t for r in good) if good else None for t in (.01,.05,.1)})
    return result
