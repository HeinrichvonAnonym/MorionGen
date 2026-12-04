"""Index supporting actor-feature checks without promoting them to full A."""
from __future__ import annotations
from copy import deepcopy
from pathlib import Path
import numpy as np
from .artifacts import asset, verify_asset, write_new
from .actor_features import read


def summarize(index_path, output):
    index=read(asset(index_path));actors=[]
    for row in sorted(index['actors'],key=lambda r:r['actor_id']):
        value=read(row['result'])
        if value['source_admission']['decision']!='admit':
            actors.append({'actor_id':row['actor_id'],'source_admission':'exclude','result':row['result']});continue
        chains={};features={};records=0;frames=0
        for record in value['records']:
            result=read(record['result']);records+=1;frames+=result['frames']
            for field,checks in result['rotation_chain_checks'].items():
                for name,check in checks.items():
                    key=field+':'+name;c=chains.setdefault(key,{'failed_frames':0,'maximum_rotation_error_rad':0.,'maximum_input_bound_rad':0.})
                    c['failed_frames']+=check['failed_frames']
                    for metric in ('maximum_rotation_error_rad','maximum_input_bound_rad'):c[metric]=max(c[metric],check[metric])
            for name,counts in result['features'].items():
                total=features.setdefault(name,{k:0 for k in ('frames','direction_frames','twist_frames','missing_twist_frames')})
                for k in total:total[k]+=counts[k]
        known=read(asset(Path(row['result']['path']).with_name('known_states.json')))
        actors.append({'actor_id':row['actor_id'],'source_admission':'admit','records':records,'frames':frames,
            'binding_checks_passed':value['binding_checks_passed'],'rotation_chains':chains,'features':features,
            'known_state_checks':known,'mapping':value['mapping'],'model':value['model'],'result':row['result']})
    active=[a for a in actors if a['source_admission']=='admit']
    maxima={name:float(np.degrees(max(a['rotation_chains'][name]['maximum_rotation_error_rad'] for a in active)))
            for name in active[0]['rotation_chains']}
    return write_new(output,{'index':asset(index_path),'actors':actors,'original_records':index['original_records'],
        'original_frames':index['original_frames'],'retained_actors':len(active),
        'retained_records':sum(a['records'] for a in active),'retained_frames':sum(a['frames'] for a in active),
        'all_binding_checks_passed':all(a['binding_checks_passed'] for a in active),
        'maximum_rotation_error_deg':maxima,'elapsed_s':index['elapsed_s'],
        'A_qualified':False,'K_allowed':False,
        'scope':'Complete named source rotation chains and approved ball-feature expression on the common actor, checked numerically. Not physical frame accuracy, zero-translation closure or complete ROM qualification.'})


def bind(candidate_index, feature_index, output, *, kind='feature'):
    if kind not in ('feature','scalar'):raise ValueError('Explicit actor binding kind required')
    candidates=read(asset(candidate_index));features=read(asset(feature_index))
    checks={row['actor_id']:row for row in features['actors']}
    if set(checks)!={row['actor_id'] for row in candidates['actors']}:raise ValueError('Actor feature roster differs')
    rows=[]
    for row in candidates['actors']:
        candidate=deepcopy(read(row['result']));evidence=checks[row['actor_id']]['result'];check=read(evidence)
        if check['actor_id']!=candidate['actor_id']:raise ValueError('Wrong feature actor identity')
        if check['source_admission']['decision']=='admit':
            mapping=read(check['mapping'])
            if (check['model']!=candidate['model'] or mapping['model']!=candidate['model']
                    or mapping['native_mapping']!=candidate['mapping'] or mapping['actor_id']!=candidate['actor_id']):
                raise ValueError('Feature evidence belongs to another frozen actor or source mapping')
            if kind=='scalar' and mapping['feature_mapping']!=candidate.get('actor_feature_mapping'):
                raise ValueError('Scalar observations belong to another anatomical feature mapping')
            candidate['actor_'+kind+'_mapping']=check['mapping'];candidate['actor_'+kind+'_evidence']=evidence
            candidate['actor_'+kind+'_binding_passed']=(check['binding_checks_passed'] if kind=='feature'
                                                      else check['implementation_checks']['passed'])
        else:
            if check.get('mapping') or candidate.get('model'):raise ValueError('Excluded native source cannot gain a feature mapping')
        candidate['previous_candidate']=row['result'];candidate['A_qualified']=False;candidate['K_allowed']=False
        ref=write_new(Path(output)/(candidate['actor_id'].replace('/','_')+'.json'),candidate)
        rows.append({**row,'result':ref})
    return write_new(Path(output)/'index.json',{**candidates,'actors':rows,'previous_candidate_index':asset(candidate_index),
        'actor_'+kind+'_index':asset(feature_index),'A_qualified':False,'K_allowed':False})
