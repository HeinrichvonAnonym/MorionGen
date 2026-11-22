"""Apply frozen source-motion events to existing predictions, without refitting."""
import json
from pathlib import Path

import numpy as np

from .bandwidth import common_pair
from .common import ROOT,save_json,sha256,stamp
from .experiment import load_contacts
from .learned_cv import concatenate
from .learned_data import load_record
from .scoring import score_record
from .registry import grid as original_grid
from .wrench import WrenchSeries


def score_existing(record, row, predictions, annotation, output):
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    labels=json.loads(Path(annotation).read_text())
    if labels['reference_sha256']!=record['reference_sha256'] or labels['source_review_status']!='agent_reviewed_source_motion' or labels.get('frozen_before_first_peak_impulse_feedback')is not True:
        raise ValueError('Bound source-reviewed event definitions required')
    rule=json.loads((ROOT/'config/evalkit_x_20261122/han_method_pilot.json').read_text())['bandwidth_rule']
    refs=[];preds=[];contact_masks=[];events=[];offset=0;id_ok=True;bindings=[]
    for window,prediction_path in zip(record['windows'],predictions):
        source=Path(window['path']);gold=WrenchSeries.load(source/'gold.npz');prediction=WrenchSeries.load(prediction_path)
        with np.load(source/'fixed_inputs.npz')as z:times=z['times']
        contacts=load_contacts(source/'contacts.npz',times)
        r,p=common_pair(gold,prediction,rule,record['bw_N'],gold.times)
        refs.append(r);preds.append(p)
        nearest=np.minimum(np.rint((gold.times-times[0])*250).astype(int),len(times)-1)
        contact_masks.append(np.stack([c.active[nearest]for c in contacts],axis=1))
        id_path=Path(prediction_path).parent/'id_diagnostic.json'
        id_ok=id_ok and id_path.exists() and json.loads(id_path.read_text()).get('id_finite')is True
        bindings.append(dict(prediction=str(prediction_path),sha256=sha256(prediction_path),gold=str(source/'gold.npz'),gold_sha256=sha256(source/'gold.npz')))
        for event in labels['events']:
            first,last=event['time_start_s'],event['time_end_s']
            if last<=gold.times[0] or first>=gold.times[-1]:continue
            complete=event['complete'] and first>=gold.times[0]-1e-9 and last<=gold.times[-1]+1e-9
            start=max(0,int(round((first-gold.times[0])*2000)))
            end=min(len(gold.times)-1,int(round((last-gold.times[0])*2000)))
            for desc in gold.contacts:
                e=dict(id=event['id']+'_'+desc['id'],contact=desc['id'],start=offset+start,end=offset+end,complete=bool(complete),
                       source_time_start_s=first,source_time_end_s=last,evidence=event['source_review_evidence'],annotation_sha256=sha256(annotation))
                if not complete:e['censor_reason']='source repetition or native association interval does not contain the whole movement'
                events.append(e)
        offset+=len(gold.times)
    reference,prediction=concatenate(refs),concatenate(preds)
    loaded=np.stack([reference.force[:,c,1]>=.05*record['bw_N']for c in range(2)],axis=1)
    score=score_record(reference,prediction,dict(window=np.ones(len(reference.times),bool),contact=np.concatenate(contact_masks),loaded=loaded,events=events),record['bw_N'],record['height_m'])
    old={(m['contact'],m['name']):m for m in row['metrics']}
    for metric in score['metrics']:
        key=(metric['contact'],metric['name'])
        if key not in old:continue
        prior=old[key]
        if metric['status']!=prior['status'] or (metric.get('value')is None)!=(prior.get('value')is None) or metric.get('value')is not None and not np.isclose(metric['value'],prior['value'],rtol=0,atol=1e-12):
            raise AssertionError('Adding event labels changed a previously frozen continuous metric')
    if not id_ok:score['failures'].append('paired_ID_missing_or_failed');score['pass_numerical']=False
    result=dict(row,status='diagnostic_with_source_events_scored',metrics=score['metrics'],failures=score['failures'],events=events,
                all_applicable_diagnostic_metrics_pass=bool(score['pass_numerical']),paired_ID_finite=id_ok,
                previous_continuous_metrics_unchanged=True,formal_record_pass=None,source_qualification=False,
                event_annotation_sha256=sha256(annotation),prediction_and_measurement_bindings=bindings)
    save_json(output/'score.json',result)
    return result


def run(records_root,prediction_root,event_root,output,kind='learned'):
    records_root,prediction_root,event_root,output=map(Path,(records_root,prediction_root,event_root,output))
    if output.exists():raise FileExistsError('Preserve all prior continuous and event feedback')
    output.mkdir(parents=True)
    records={}
    for p in records_root.glob('*/record.json'):
        record=load_record(p.parent);records[record['original_id']]=record
    annotations={json.loads(p.read_text())['original_id']:p for p in event_root.glob('*/events.json')}
    if set(records)!=set(annotations):raise ValueError('Frozen events required for every registered source record')
    if kind=='learned':
        base=json.loads((prediction_root/'index.json').read_text())
        if base['status']!='diagnostic_complete':raise ValueError('Complete registered learned grid required')
        rows=base['results']
    elif kind=='original13':
        rows=[]
        baseline_index=json.loads((prediction_root/'index.json').read_text())
        if baseline_index['status']!='paired_baseline_batch_complete':raise ValueError('Wait for the full paired-baseline batch')
        folders={json.loads(p.read_text())['original_id']:p.parent for p in prediction_root.glob('*/case.json')}
        for identity,record in sorted(records.items()):
            folder=folders.get(identity)
            if folder is None or not (folder/'candidates/pilot.json').exists():
                rows.extend(dict(entry,original_id=identity,subject=record['subject'],action=record['action'],mode='original13',
                                 status='pipeline_failure',error='Original-grid worker/preparation failure; all 13 cells retained',formal_record_pass=None)for entry in original_grid())
                continue
            path=folder/'candidates/pilot.json'
            pilot=json.loads(path.read_text());meta=json.loads((path.parents[1]/'paired_input_verification.json').read_text())
            if not pilot['complete_grid']or not meta['contacts_and_measurements_array_identical']:raise ValueError('Complete input-matched original grid required')
            if meta['original_id']!=identity:raise ValueError('Baseline original identity mismatch')
            rows.extend(dict(row,original_id=record['original_id'],subject=record['subject'],action=record['action'],mode='original13',baseline_path=str(path.parent)) for row in pilot['results'])
        if len(rows)!=13*len(records):raise ValueError('Original baseline grid must retain every original and failure')
    else:raise ValueError('Explicit learned or original13 prediction registry required')
    save_json(output/'registration.json',dict(time=stamp(),role='source-event rescore of unchanged saved predictions; no fit/selection',kind=kind,
              annotations_sha256={str(p):sha256(p)for p in annotations.values()},expected_results=len(rows),source_originals=len(records),source_denominator=388,
              formal_qualification=False,external_prediction=False))
    results=[]
    for row in rows:
        record=records[row['original_id']]
        dest=output/row['subject']/row['id']
        try:
            if row['status']!='diagnostic_scored':
                result=dict(row,status='prior_pipeline_failure_retained',formal_record_pass=None)
            else:
                paths=[prediction_root/row['subject']/row['id']/row['original_id'].replace(':','__')/f'window_{i:03d}/prediction.npz'for i in range(len(record['windows']))] if kind=='learned' else [Path(row['baseline_path'])/row['id']/'prediction.npz']
                if len(paths)!=len(record['windows']):raise ValueError('Every registered interval needs its prediction')
                result=score_existing(record,row,paths,annotations[row['original_id']],dest)
        except Exception as exc:
            result=dict(row,status='event_processing_failure_retained',error=type(exc).__name__+': '+str(exc),formal_record_pass=None)
        results.append(result)
        save_json(output/'index.json',dict(status='running',results=results,expected=len(rows),formal_groups_passed=0,method_selected=False))
    result=dict(status='event_rescore_complete',results=results,expected=len(rows),formal_groups_passed=0,method_selected=False,
                numerical_diagnostic_passes=sum(r.get('all_applicable_diagnostic_metrics_pass',False)for r in results),full_Han_CV_complete=False)
    save_json(output/'index.json',result)
    return result
