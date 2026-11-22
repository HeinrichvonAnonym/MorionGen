"""Versioned rescoring of saved Han predictions; never reruns/selects a method."""
import copy
import json
from pathlib import Path

import numpy as np

from .bandwidth import common_pair
from .common import ROOT,save_json,sha256,stamp
from .scoring import score_record
from .wrench import WrenchSeries


def run(pilot,reference,output):
    pilot,reference,output=map(Path,(pilot,reference,output))
    if output.exists():raise FileExistsError('Preserve old scores and feedback versions')
    registration=json.loads((pilot/'registration.json').read_text());meta=json.loads(reference.with_suffix('.json').read_text())
    if sha256(reference)!=registration['reference_sha256'] or meta['dataset']!='han':raise ValueError('Only the bound Han development reference may be rescored')
    config_path=ROOT/'config/evalkit_x_20261122/han_method_pilot.json'
    if sha256(config_path)!=registration['config_sha256']:raise ValueError('Scoring bandwidth/threshold configuration changed')
    config=json.loads(config_path.read_text());original=json.loads((pilot/'pilot.json').read_text())
    output.mkdir(parents=True);bw,height=meta['bw_N'],meta['height_m']
    gold=WrenchSeries.load(pilot/'measured_foot_wrenches.npz')
    with np.load(pilot/'given_contacts.npz') as d:times=d['times'];given=d['active']
    indices=np.minimum(np.rint((gold.times-times[0])*250).astype(int),len(times)-1)
    evidence=dict(time=stamp(),pilot_registration_sha256=sha256(pilot/'registration.json'),old_score_sha256=sha256(pilot/'pilot.json'),
        correction='Reference alone sets the 5% BW loading mask. Positive, numerically resolved predicted normal force suffices to compute prediction COP; reference mask never shrinks. Force/origin-moment bandwidth, source windows, candidate outputs and accuracy limits unchanged.',
        code_sha256={name:sha256(Path(__file__).with_name(name)) for name in ['bandwidth.py','scoring.py','pilot_rescore.py']},method_selection_performed=False)
    save_json(output/'correction_registration.json',evidence);rows=[]
    for entry in original['results']:
        result=copy.deepcopy(entry)
        if entry['status']=='diagnostic_scored':
            prediction_path=pilot/entry['id']/'prediction.npz';prediction=WrenchSeries.load(prediction_path)
            rg,rp=common_pair(gold,prediction,config['bandwidth_rule'],bw,gold.times)
            loaded=np.stack([rg.force[:,i]@np.asarray(desc['plane_normal'])>=.05*bw for i,desc in enumerate(gold.contacts)],axis=1)
            spec=dict(window=np.ones(len(gold.times),bool),contact=given[indices],loaded=loaded,events=[])
            scored=score_record(rg,rp,spec,bw,height)
            result.update(partial_metrics_pass=all(m['status']!='failed' for m in scored['metrics']),metrics=scored['metrics'],failures=scored['failures'],
                prediction_sha256=sha256(prediction_path),formal_record_pass=None)
            dest=output/entry['id'];dest.mkdir();rp.save(dest/'common_prediction.npz');save_json(dest/'diagnostic.json',result)
            if not (output/'common_reference.npz').exists():
                rg.save(output/'common_reference.npz');np.savez_compressed(output/'fixed_score_masks.npz',times=gold.times,**spec)
        rows.append(result)
    report=dict(original,results=rows,score_version='reference_only_loaded_mask_v3',pilot_registration_sha256=evidence['pilot_registration_sha256'],correction=evidence,
        predictions_recomputed=False,method_selection_performed=False,formal_groups_passed=0)
    save_json(output/'pilot.json',report)
    return dict(configurations=len(rows),partial_continuous_metric_passes=sum(r.get('partial_metrics_pass',False) for r in rows),formal_record_pass=None)
