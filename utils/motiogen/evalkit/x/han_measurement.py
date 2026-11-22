"""Optical footprint/plate coverage evidence, never X-error-based eligibility.

This produces source-only audit candidates, not an automatic qualification.
Projection containment alone cannot establish contact, flight or absence of
other support. Publisher plate hints are preserved separately from geometry.
"""
import re
from pathlib import Path
import time

import ezc3d
import numpy as np
from scipy.spatial import ConvexHull

from .common import save_json,sha256


def author_hints(subject,action,repetition):
    """Literal candidate plate sets from the published process_force.py.

    Walking/taichi sets retain both source plates. Never inherit the author's
    half-record time switch or split one plate between two bodies.
    """
    left=right=None;hands={};notes=[]
    if action in ('tree','treearms','chair','squat','lambadadance','hopping','idling'):
        left,right=[1],[2]
    elif action in ('worrier1','worrier2'):
        left,right=[1],[3] if subject in ('s004','s007') else [2]
    elif action=='jumpingjack' and subject not in ('s001','s004'):left,right=[1],[2]
    elif action=='sidestretch':left,right=[1],[3]
    elif action=='dog':left,right=[1],[4];hands={'hand_l':[5],'hand_r':[3]}
    elif action in ('tennisserve','tennisgroundstroke'):
        if subject=='s001':left,right=[2],[1]
        elif subject in ('s006','s007'):left,right=[1],[2]
    elif action=='taichi':
        left,right=([1,2],[3]) if subject=='s004' else ([1],[2])
        if subject=='s004':notes.append('Source uses half-record left-plate switch; timing not certified')
    elif action=='walk':
        mirror=subject in ('s004','s006') or subject in ('s002','s005') and repetition==1 or subject=='s007' and repetition==4
        left,right=([2],[1,3]) if mirror else ([1,3],[2])
        notes.append('Source uses half-record plate switch; sets retained, switch timing not inherited')
    elif action=='balletsmalljump':
        left,right=([2],[3]) if subject=='s001' else ([1],[2]) if subject in ('s002','s003','s004') else ([1],[4])
    elif action in ('ballethighleg','ballet_high_leg'):left,right=[1],[3]
    elif action=='soccerkick':
        left,right=([4,5],[1,2,3]) if subject=='s001' else ([4],[2])
        notes.append('Source comments identify multi-plate support but exports fewer plates; needs interval-level audit')
    return dict(feet={'foot_l':left,'foot_r':right},hands=hands,notes=notes,
        evidence='https://github.com/hanxingjian/GroundLink/blob/main/GRF/scripts/process_force.py',
        meaning='publisher candidate assignment, not independently certified GT; unknown does not exclude an action')


def containment(points,corners,tolerance=1e-7):
    """All observed region points project inside the convex plate polygon.

    Three-dimensional plane projection is invariant to a proper rigid frame
    change. No COP/force proximity is used to decide which body owns a plate.
    """
    corners=np.asarray(corners,float);points=np.asarray(points,float)
    e=corners[1]-corners[0];e=e/np.linalg.norm(e)
    normal=np.cross(e,corners[2]-corners[0]);normal=normal/np.linalg.norm(normal)
    axes=np.stack((e,np.cross(normal,e)),axis=1)
    polygon=(corners-corners[0])@axes;hull=ConvexHull(polygon)
    projected=(points-corners[0])@axes
    distance=projected@hull.equations[:,:2].T+hull.equations[:,2]
    valid=np.isfinite(points).all(axis=(-1,-2))
    return valid&np.all(distance<=tolerance,axis=(-1,-2))


def runs(mask,times,rate):
    boundaries=np.flatnonzero(np.diff(np.r_[False,mask,False]));result=[]
    for first,end in zip(boundaries[::2],boundaries[1::2]):
        result.append(dict(first_frame=int(first),last_frame=int(end-1),time_start_s=float(times[first]),
            time_end_s=float(times[end-1]),observed_duration_s=float((end-first)/rate)))
    return result


def audit_file(path,output):
    started=time.monotonic();path,output=map(Path,(path,output));output.mkdir(parents=True,exist_ok=True)
    c=ezc3d.c3d(str(path),extract_forceplat_data=True);point=c['parameters']['POINT'];names=[n.removeprefix('QTMMod_') for n in point['LABELS']['value']]
    if point['UNITS']['value'][0].lower()!='mm':raise ValueError('Audit native GroundLink marker units before projection')
    positions=c['data']['points'][:3].transpose(2,1,0)*.001
    positions[c['data']['points'][3].T<0]=np.nan
    count=len(positions);rate=float(point['RATE']['value'][0]);times=(int(c['header']['points']['first_frame'])+np.arange(count))/rate
    platforms=c['data'].get('platform',[]);ns=len(platforms)
    if not count or not ns:raise ValueError('Missing optical or force-platform samples; preserve as an unresolved source record')
    source_name=path.stem;subject,trial=source_name.split('_',1);match=re.fullmatch(r'\d+_(.*)_(\d+)(?:_full)?',trial)
    if match is None:raise ValueError('Unknown original naming convention')
    action,repetition=match.group(1),int(match.group(2));hints=author_hints(subject,action,repetition)
    groups={'foot_l':['l_foot_heel','l_foot_lat','l_foot_m5','l_foot_m2','l_foot_toe','l_foot_m1','l_foot_med','l_foot_navi'],
            'foot_r':['r_foot_heel','r_foot_lat','r_foot_m5','r_foot_m2','r_foot_toe','r_foot_m1','r_foot_med','r_foot_navi']}
    if action=='dog':groups.update(hand_l=['l_hand','l_thmb','l_wri_lat','l_wri_med'],hand_r=['r_hand','r_thmb','r_wri_lat','r_wri_med'])
    regions=np.zeros((count,len(groups),ns),bool);availability=np.zeros((count,len(groups)),bool);heights=np.full((count,len(groups)),np.nan)
    body_names=list(groups);missing={}
    for b,(body,labels) in enumerate(groups.items()):
        missing[body]=[n for n in labels if n not in names]
        if missing[body]:continue
        points=positions[:,[names.index(n) for n in labels]];availability[:,b]=np.isfinite(points).all(axis=(1,2))
        heights[availability[:,b],b]=np.min(points[availability[:,b],:,2],axis=1)
        for s,p in enumerate(platforms):
            if p['unit_position']!='mm':raise ValueError('Audit source corner units')
            regions[:,b,s]=containment(points,p['corners'].T*.001)
    analog_rate=float(c['parameters']['ANALOG']['RATE']['value'][0]);ratio=int(round(analog_rate/rate))
    if not np.isclose(ratio*rate,analog_rate):raise ValueError('Noninteger optical/analog clock ratio')
    active=np.empty((count,ns),bool)
    for s,p in enumerate(platforms):
        if p['unit_force']!='N' or p['force'].shape[1]!=count*ratio:raise ValueError('Source force sampling/unit mismatch')
        # Maximum over each optical interval preserves short sensor activity.
        active[:,s]=np.max(np.linalg.norm(p['force'].T,axis=1).reshape(count,ratio),axis=1)>20.
    per_sensor=regions.sum(axis=1)
    ambiguous=np.any(active&(per_sensor>1),axis=1);unassigned=np.any(active&(per_sensor==0),axis=1)
    each_foot_contained=regions[:,:2].any(axis=2).all(axis=1)&availability[:,:2].all(axis=1)
    # Containment/projection is evidence only, never a claim that a raised foot
    # is touching a plate. Overlapping projections remain reviewable ambiguity.
    distinct=each_foot_contained&~np.any(regions[:,0]&regions[:,1],axis=1)
    candidate=distinct&~ambiguous&~unassigned
    np.savez_compressed(output/'geometry_evidence.npz',times=times,body_names=np.array(body_names),
        projection_contained=regions,optical_available=availability,minimum_marker_height_lab_m=heights,
        active_sensor_interval=active,distinct_feet_projection=distinct,overlapping_active_projection=ambiguous,
        unassigned_active_sensor=unassigned,candidate_complete_projection=candidate)
    result=dict(status='source_geometry_candidate_not_qualified',source=str(path),source_sha256=sha256(path),subject=subject,action=action,
        original_source_name=source_name,frames=count,rate_hz=rate,analog_rate_hz=analog_rate,sensors=ns,
        body_parts=body_names,missing_optical_labels=missing,publisher_hints=hints,
        distinct_feet_projection_frames=int(distinct.sum()),overlapping_active_projection_frames=int(ambiguous.sum()),
        active_sensor_without_full_region_projection_frames=int(unassigned.sum()),candidate_complete_projection_frames=int(candidate.sum()),
        candidate_windows=runs(candidate,times,rate),candidate_duration_s=float(candidate.sum()/rate),
        measurement_contact_qualification=False,source_geometry_does_not_establish_contact_or_flight=True,
        no_nearest_COP_or_force_assignment=True,no_prediction_or_residual_selection=True,
        physical_clock='source acquisition frame counter and declared optical/analog sample rates',
        thresholds=dict(sensor_activity_N=20.,polygon_numerical_tolerance_m=1e-7,meaning='source-audit engineering conventions; not acceptance targets'),
        elapsed_s=time.monotonic()-started)
    save_json(output/'geometry_audit.json',result);return result


def audit(inventory_path,source_root,output,workers=3,limit=None):
    import json
    from concurrent.futures import ThreadPoolExecutor,as_completed
    if not 1<=workers<=6:raise ValueError('At most six CPU workers')
    inventory_path,source_root,output=map(Path,(inventory_path,source_root,output))
    if output.exists():raise FileExistsError('Preserve source-qualification audit versions')
    output.mkdir(parents=True);inventory=json.loads(inventory_path.read_text())['inventory'];rows=[]
    if limit is not None:inventory=inventory[:limit]
    def one(index,row):
        try:
            result=audit_file(source_root/row['source_file'],output/f'{index:04d}')
            return dict(original_id=row['original_id'],source_file=row['source_file'],audit=str(output/f'{index:04d}/geometry_audit.json'),
                **{k:result[k] for k in ['status','subject','action','frames','candidate_complete_projection_frames','candidate_duration_s','elapsed_s']})
        except Exception as exc:return dict(original_id=row['original_id'],source_file=row['source_file'],status='source_geometry_audit_failure',reason=type(exc).__name__+': '+str(exc))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures=[pool.submit(one,i,row) for i,row in enumerate(inventory)]
        for future in as_completed(futures):
            rows.append(future.result());save_json(output/'index.json',dict(inventory_sha256=sha256(inventory_path),source_files=len(inventory),completed=len(rows),workers=workers,
                full_inventory=limit is None,all_candidates_retained=True,qualified_records=0,results=sorted(rows,key=lambda r:r['source_file'])))
    return dict(completed=len(rows),read=sum(r['status']=='source_geometry_candidate_not_qualified' for r in rows),failures=sum(r['status']=='source_geometry_audit_failure' for r in rows))
