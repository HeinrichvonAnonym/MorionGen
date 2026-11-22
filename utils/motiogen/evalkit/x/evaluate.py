"""Apply a pre-fixed reference qualification/window and preserve tool failures."""
import json
from pathlib import Path

import numpy as np
from scipy.integrate import trapezoid

from .bandwidth import common_pair
from .common import require_frozen, save_json, sha256
from .scoring import score_record
from .wrench import WrenchSeries


def native_events(reference,prediction,times,events,bw):
    rows=[]
    for event in events:
        if not event['complete']:
            rows.append(dict(event=event['id'],status='censored',evidence=event['evidence']));continue
        c=[d['id'] for d in reference.contacts].index(event['contact'])
        desc=reference.contacts[c]
        if desc['kind']!='foot':continue
        start,end=times[event['start']],times[event['end']];n=np.asarray(desc['plane_normal'])
        values=[]
        for series in (reference,prediction):
            mask=(series.times>=start-1e-9)&(series.times<=end+1e-9)
            if not mask.any() or not series.force_valid[mask,c].all():values.append(None);continue
            force=series.force[mask,c];t=series.times[mask]
            values.append(dict(native_samples=int(mask.sum()),peak_N=float(np.max(force@n)),
                impulse_Ns=trapezoid(force,t,axis=0).tolist() if len(t)>1 else None,
                sampled_time_start_s=float(t[0]),sampled_time_end_s=float(t[-1])))
        r,p=values
        rows.append(dict(event=event['id'],reference=r,prediction=p,
            native_sample_peak_error_bw=abs(r['peak_N']-p['peak_N'])/bw if r and p else None,
            note='Native sampled waveforms, no extra filter. Impulses retain their actual sampled endpoints; formal paired event integration uses the full fixed common clock.'))
    return rows


def run(reference_path,prediction_path,spec_path,output,dataset,bw,height,freeze_root):
    frozen=require_frozen(freeze_root,dataset)
    spec_path=Path(spec_path);spec=json.loads(spec_path.with_suffix('.json').read_text())
    if spec['dataset']!=dataset or spec.get('qualification')!='qualified_before_prediction':
        raise ValueError('Reference qualification was not fixed before prediction')
    if spec['reference_sha256']!=sha256(reference_path):raise ValueError('Reference changed after scoring registration')
    if not np.isclose(bw,spec['bw_N'],rtol=0,atol=1e-8) or not np.isclose(height,spec['height_m'],rtol=0,atol=1e-8):
        raise ValueError('Scoring normalizers differ from independently audited source metadata')
    rule=spec['bandwidth_rule']
    if frozen is not None and spec['segment_id'] not in json.loads(Path(frozen['evidence_by_role']['qualification']).read_text())['qualified_segments']:
        raise ValueError('External segment absent from the frozen denominator')
    with np.load(spec_path,allow_pickle=False) as masks:
        times=masks['times'];specification={name:masks[name] for name in ('window','contact','loaded')}
    specification['events']=spec['events']
    # Registration errors above are explicit. Runtime/reference/export/solve errors
    # below remain a failure result for this pre-qualified original record.
    try:
        reference=WrenchSeries.load(reference_path);prediction=WrenchSeries.load(prediction_path)
        if reference.metadata.get('qualification')!='qualified':
            raise ValueError('Canonical reference loads have not been certified as per-body GT; upstream allocations are diagnostic only')
        r,p=common_pair(reference,prediction,rule,bw,times)
        result=score_record(r,p,specification,bw,height)
        result['native_event_sensitivity']=native_events(reference,prediction,times,spec['events'],bw)
    except (ValueError,FileNotFoundError,KeyError) as exc:
        result=dict(pass_numerical=False,failures=['pipeline_failure: '+type(exc).__name__+': '+str(exc)],metrics=[],
                    acceptance_status='failed_pipeline',visual_status='pending')
    result.update(dataset=dataset,segment_id=spec['segment_id'],original_id=spec['original_id'],
        reference_sha256=spec['reference_sha256'],spec_sha256=sha256(spec_path),bandwidth_rule=rule)
    save_json(output,result);return result
