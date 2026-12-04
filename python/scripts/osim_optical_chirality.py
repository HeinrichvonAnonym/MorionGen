#!/usr/bin/env python
"""Register and run original-byte and chirality checks, with frozen templates."""
from __future__ import annotations
import argparse
from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'utils'))
from motiogen.evalkit.alignment.artifacts import asset,verify_asset,write_new
from motiogen.evalkit.alignment.c3d_points import IntelFloatPoints
from motiogen.evalkit.alignment.marker_chirality import diagnose,label_correspondence
from osim_alignment import environment


def read(path):return json.loads(Path(path).read_text())


def progress(path,**content):
    if path is None:return
    path.parent.mkdir(parents=True,exist_ok=True);temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(dict(content,updated_at=datetime.now(timezone.utc).isoformat()),ensure_ascii=False,indent=2))
    os.replace(temp,path)


def register(config,output):
    cfg=read(config);original=read(ROOT/cfg['registration'])
    decoded=read(ROOT/cfg['decoded_receipt']);cal=read(ROOT/cfg['calibration_receipt'])
    if decoded['registration']!=asset(ROOT/cfg['registration']) or cal['registration']!=decoded['registration']:
        raise ValueError('Source/calibration registration mismatch')
    if cal['decoded']!=asset(ROOT/cfg['decoded_receipt']):raise ValueError('Calibration used another decoder receipt')
    expected={(a['actor_id'],role,s['path'],s['sha256']) for a in original['actors']
              for role in ('calibration','validation') for s in a[role]}
    actual={(r['actor_id'],r['role'],r['source']['path'],r['source']['sha256']) for r in decoded['rows']}
    if expected!=actual or len(actual)!=len(decoded['rows']):raise ValueError('Full original denominator required')
    if {a['actor_id'] for a in cal['actors']}!={a['actor_id'] for a in original['actors']}:
        raise ValueError('Calibration actor denominator differs')
    paths={config,ROOT/cfg['registration'],ROOT/cfg['decoded_receipt'],ROOT/cfg['calibration_receipt'],
           Path(__file__),ROOT/'python/scripts/osim_alignment.py',Path(sys.executable).resolve()}
    paths.update(ROOT/'utils/motiogen/evalkit/alignment'/n for n in
                 ('__init__.py','artifacts.py','c3d_points.py','marker_chirality.py','marker_clusters.py'))
    paths.update(Path(a['calibration']['path']) for a in cal['actors'])
    for a in cal['actors']:verify_asset(a['calibration'])
    identity=[asset(p) for p in sorted(paths)]
    snapshot=output.with_name(output.stem+'_implementation');snapshot.mkdir(parents=True,exist_ok=False)
    for ref in identity:
        p=Path(ref['path'])
        if p.is_relative_to(ROOT) and p.suffix in ('.py','.json'):
            dest=snapshot/p.relative_to(ROOT);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,dest)
    write_new(output,{'config':cfg,'identity':identity,'rows':decoded['rows'],'actors':cal['actors'],
        'cluster_definition':original['config']['clusters'][cfg['cluster']],
        'environment':environment(),'reference_origin':'raw_source','k_fit_used':False,
        'calibration_changed':False,'A_qualified':False,'k2_0_allowed':False})
    print(json.dumps({'registered_recordings':len(actual),'actors':len(cal['actors'])}),flush=True)


def check_row(row,template,definition,target,labels=False):
    result={k:row[k] for k in ('actor_id','role','action','source','decoded','frames')}
    raw=Path(row['source']['path']).read_bytes()
    if hashlib.sha256(raw).hexdigest()!=row['source']['sha256']:raise ValueError('Original raw identity changed')
    verify_asset(row['decoded'])
    with np.load(row['decoded']['path']) as z:
        points=z['points'];names=z['names'].tolist();valid=z['valid'];times=z['times']
    try:
        native=IntelFloatPoints(raw)
        native_names=[n.removeprefix('QTMMod_') for n in native.names]
        if native_names!=names:raise ValueError('Independent marker names differ')
        if native.points.shape!=points.shape:raise ValueError('Independent point shape differs')
        if not np.array_equal(native.times,times):raise ValueError('Independent native frame times differ')
        if not np.array_equal(native.valid,valid):raise ValueError('Independent native valid mask differs')
        masked=native.points.copy();masked[~native.valid]=np.nan
        if not np.array_equal(masked,points,equal_nan=True):raise ValueError('Independent native point coordinates differ')
        result['independent_original_bytes']={'status':'passed','exact_coordinates_masks_labels_and_times':True,
            'frames':native.frames,'source_units':native.units,'analog_values_per_point_frame':native.analog_values_per_point_frame}
    except (ValueError,KeyError) as exc:
        result['independent_original_bytes']={'status':'unqualified','reason':str(exc)}
    missing=sorted(set(definition['markers'])-set(names))
    if missing:
        result['geometry']={'status':'missing_named_markers','missing':missing}
    else:
        p=points[:,[names.index(n) for n in definition['markers']]]
        result['geometry']=diagnose(p,template,row['source']['path'],definition['markers'].index(target))
        if labels:result['label_correspondence']=label_correspondence(p,template['template_m'])
    return result


def run(registration,output,live):
    r=read(registration)
    if environment()!=r['environment']:raise ValueError('Registered environment changed')
    for ref in r['identity']:verify_asset(ref)
    output.mkdir(parents=True,exist_ok=False);start=time.monotonic();rows=[]
    models={a['actor_id']:read(a['calibration']['path']) for a in r['actors']}
    for i,row in enumerate(r['rows']):
        result=check_row(row,models[row['actor_id']]['templates'][r['config']['cluster']],r['cluster_definition'],r['config']['target'],r['config'].get('label_hypotheses',False))
        path=output/'records'/(Path(row['source']['path']).stem+'.json');write_new(path,result)
        rows.append(result)
        if i%10==0 or i+1==len(r['rows']):
            elapsed=time.monotonic()-start
            progress(live,title='Han 全量原始点位与头部方向核查',state='running',
                message=f'已检查 {i+1}/{len(r["rows"])} 条；冻结共同模板未改动，所有解析/几何异常保留。',
                completed=i+1,total=len(r['rows']),elapsed_seconds=elapsed,
                estimated_remaining_seconds=elapsed/(i+1)*(len(r['rows'])-i-1))
            print(json.dumps({'completed':i+1,'total':len(r['rows']),'elapsed_s':round(elapsed,2)}),flush=True)
    actors=[]
    for actor in r['actors']:
        selected=[v for v in rows if v['actor_id']==actor['actor_id']]
        usable=[v for v in selected if v['geometry'].get('valid_frames',0)>0]
        opposite=[v for v in usable if v['geometry']['opposite_sign_frames']>0]
        majority=[v for v in usable if v['geometry']['opposite_sign_frames']>v['geometry']['valid_frames']/2]
        actors.append({'actor_id':actor['actor_id'],'original_recordings':len(selected),
            'original_frames':sum(v['frames'] for v in selected),'usable_recordings':len(usable),
            'valid_head_frames':sum(v['geometry']['valid_frames'] for v in usable),
            'opposite_sign_frames':sum(v['geometry']['opposite_sign_frames'] for v in usable),
            'any_opposite_sign_recordings':len(opposite),'majority_opposite_sign_recordings':len(majority),
            'majority_opposite_sign_sources':[v['source']['path'] for v in majority],
            'A_qualified':False})
    for ref in r['identity']:verify_asset(ref)
    for row in r['rows']:
        verify_asset({k:row['source'][k] for k in ('path','sha256')});verify_asset(row['decoded'])
    elapsed=time.monotonic()-start
    write_new(output/'result.json',{'registration':asset(registration),'actors':actors,'rows':rows,
        'independent_byte_passed_recordings':sum(v['independent_original_bytes']['status']=='passed' for v in rows),
        'original_recordings':len(rows),'original_frames':sum(v['frames'] for v in rows),
        'elapsed_seconds':elapsed,'data_repaired':False,'admission_changed':False,
        'measurement_uncertainty_established':False,'A_qualified':False,'k2_0_allowed':False})
    progress(live,title='Han 全量头部方向核查已结束',state='analyzing',
        message=f'完成 {len(rows)} 条原始记录；正在分析原始点位、映射实现和跨动作异常的归因。未修改源数据或资格。',
        completed=len(rows),total=len(rows),elapsed_seconds=elapsed)


def main():
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest='command',required=True)
    reg=sub.add_parser('register');reg.add_argument('--config',type=Path,required=True);reg.add_argument('--output',type=Path,required=True)
    work=sub.add_parser('run');work.add_argument('--registration',type=Path,required=True);work.add_argument('--output',type=Path,required=True);work.add_argument('--live-progress',type=Path)
    args=p.parse_args()
    if args.command=='register':register(args.config,args.output)
    else:
        try:run(args.registration,args.output,args.live_progress)
        except Exception as exc:
            progress(args.live_progress,title='Han 头部核查运行异常',state='failed',message=str(exc));raise


if __name__=='__main__':main()
