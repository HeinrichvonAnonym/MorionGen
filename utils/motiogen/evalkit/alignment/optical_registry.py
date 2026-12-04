"""Original C3D rosters; file metadata is not counted as a failed motion."""
from __future__ import annotations
from pathlib import Path
import re
from .artifacts import asset


def original_catalog(config):
    root=Path(config['raw_root']);expression=re.compile(config['filename_pattern'])
    groups={};sidecars=[];paths=[];count=0
    for path in sorted(root.rglob('*.c3d')):
        paths.append(path)
        if path.name.startswith('._'):
            if not path.with_name(path.name[2:]).is_file() or path.read_bytes()[:8]!=b'\x00\x05\x16\x07\x00\x02\x00\x00':
                raise ValueError('Unrecognized metadata file; cannot remove from source denominator')
            sidecars.append({'asset':asset(path),'kind':'AppleDouble metadata','paired_motion':str(path.with_name(path.name[2:]))});continue
        match=expression.fullmatch(path.name)
        if not match:raise ValueError('Unregistered original source name: '+path.name)
        fields=match.groupdict();actor=fields['actor'];action=fields['action'];trial=fields['trial']
        if config.get('calibration_action_includes_trial') and action==config['calibration_action_includes_trial']:
            action=action+'_'+trial
        row=dict(asset(path),recording_id=str(path.resolve()),action=action,source_session=fields.get('session'),source_trial=trial)
        groups.setdefault(actor,[]).append(row);count+=1
    if count!=config['expected_motion_count'] or sorted(groups)!=sorted(config['actors']):
        raise ValueError('Original actor/motion denominator differs')
    if len(sidecars)!=config['expected_metadata_count']:raise ValueError('Metadata count differs from original source inventory')
    actors=[]
    for actor,rows in sorted(groups.items()):
        selected=[]
        for action in config['calibration_actions']:
            candidates=[r for r in rows if r['action']==action]
            if not candidates:raise ValueError('Missing preregistered calibration action; no automatic replacement')
            selected.append(candidates[0])
        if len(selected)!=2 or len({r['path'] for r in selected})!=2:raise ValueError('Two distinct original calibration actions required')
        actors.append({'actor_id':config['actor_namespace']+'/'+actor,'calibration':selected,
            'validation':[r for r in rows if r not in selected],
            'original_source_preprocessing':config['source_preprocessing'],
            'unqualified_observables':config['unqualified_observables']})
    return actors,paths,{'motion_files':count,'metadata_files':sidecars,'total_c3d_named_files':count+len(sidecars)}
