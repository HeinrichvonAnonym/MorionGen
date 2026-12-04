"""Optical observations in a frozen common actor, without native pose or IK.

Three preregistered local sites define a surface frame. Its fixed transform
places the OSIM body observation; withheld points never determine that pose.
Observed body placements need not be realizable by the actor's joint tree.
Partial point/direction observations never acquire an invented full rotation.
"""
from __future__ import annotations

import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

from .artifacts import asset, identity, verify_asset, write_new
from .declared_observations import marker_attachments
from .marker_clusters import direct_frames
from .observation_mapping import observe_points
from .optical_sources import andy_csv
from .transforms import inverse


class OpticalObservationMap:
    def __init__(self, actor_id, model, mapping, supports, observation_bundle):
        verify_asset(model)
        verify_asset(mapping)
        verify_asset(observation_bundle)
        bundle = json.loads(Path(observation_bundle['path']).read_text())
        if (bundle['actor_id'] != actor_id or bundle['model'] != model
                or bundle['optical_mapping'] != mapping):
            raise ValueError('Observation bundle does not bind this exact actor, model and mapping')
        frozen = json.loads(Path(mapping['path']).read_text())
        self.placement=frozen.get('placement','direct_triad')
        if self.placement not in ('direct_triad','rigid_least_squares'):
            raise ValueError('Unknown registered optical placement rule')
        xml = ET.parse(model['path']).getroot().find('Model')
        if (frozen['actor_id'] != actor_id
                or xml.get('name') != 'declared_actor_' + identity(actor_id)[:12]):
            raise ValueError('Optical map or model belongs to another actor')
        self.actor_id, self.model, self.mapping = actor_id, model, mapping
        self.observation_bundle = observation_bundle
        self.names = list(frozen['local_sites_m'])
        if set(self.names) != set(frozen['attachments']):
            raise ValueError('All optical sites need explicit fixed attachments')
        sites = marker_attachments(Path(model['path']).read_bytes())
        self.groups = {}
        self.body_names = [b.get('name') for b in xml.findall('BodySet/objects/Body')]
        for name in self.names:
            body = frozen['attachments'][name]['body']
            point = frozen['local_sites_m'][name]
            if sites.get(body + '__optical_' + name) != {'body': body, 'local_m': point}:
                raise ValueError('Optical local site differs from frozen OSIM attachment')
            group = self.groups.setdefault(body, {'names': [], 'local_m': []})
            group['names'].append(name)
            group['local_m'].append(point)
        if set(supports) != {b for b, g in self.groups.items() if len(g['names']) >= 3}:
            raise ValueError('Every potentially oriented body needs one registered support triad')
        for body, group in self.groups.items():
            group['columns'] = [self.names.index(n) for n in group['names']]
            group['local_m'] = np.asarray(group['local_m'], float)
            if not np.isfinite(group['local_m']).all():
                raise ValueError('Finite frozen local observations required')
            group['support'] = None
            if body in supports:
                if len(supports[body]) != 3 or len(set(supports[body])) != 3:
                    raise ValueError('One fixed triad of distinct site names required')
                group['support'] = [group['names'].index(n) for n in supports[body]]
                frame, valid = direct_frames(group['local_m'][None], group['support'])
                if not valid[0]:
                    raise ValueError('Frozen local support does not identify a surface frame')
                group['surface_to_body'] = inverse(frame[0])
        self.unobserved_bodies = sorted(set(self.body_names) - set(self.groups))

    def transport(self, points, names, times_s):
        points, times_s = np.asarray(points, float), np.asarray(times_s, float)
        if (len(names) != len(set(names)) or set(names) != set(self.names)
                or points.shape != (len(times_s), len(names), 3) or not len(times_s)):
            raise ValueError('Complete original named optical columns and clocks required')
        finite = np.isfinite(points)
        if (np.isinf(points).any() or np.any(finite.any(-1) != finite.all(-1))
                or not np.isfinite(times_s).all() or np.any(np.diff(times_s) <= 0)):
            raise ValueError('Invalid optical point mask or original increasing clock')
        points = points[:, [names.index(n) for n in self.names]]
        frames, masks, directions = {}, {}, {}
        for body, group in self.groups.items():
            p = points[:, group['columns']]
            if group['support'] is not None:
                surface, valid = direct_frames(p, group['support'])
                if self.placement=='rigid_least_squares':
                    from .optical_rigid import support_placement
                    frames[body]=support_placement(p,group['local_m'],group['support'])
                else:frames[body] = surface @ group['surface_to_body']
                masks[body] = valid
            elif len(group['names']) == 2:
                delta = p[:, 1] - p[:, 0]
                length = np.linalg.norm(delta, axis=-1)
                valid = np.isfinite(delta).all(-1) & (length > 0)
                value = np.full_like(delta, np.nan)
                value[valid] = delta[valid] / length[valid, None]
                local = group['local_m'][1] - group['local_m'][0]
                if not np.linalg.norm(local) > 0:
                    raise ValueError('Frozen direction has zero length')
                directions[body] = {'world_direction': value, 'valid': valid,
                                    'local_direction': local / np.linalg.norm(local)}
        return {'actor_id': self.actor_id, 'model': self.model, 'mapping': self.mapping,
                'body_frames': frames, 'frame_masks': masks, 'directions': directions,
                'points_m': points, 'point_masks': np.isfinite(points).all(-1),
                'times_s': times_s.copy(), 'unobserved_bodies': self.unobserved_bodies,
                'frame_semantics': 'observed_OSIM_body_frames_not_realized_kinematic_states',
                'native_motion_used': False, 'K_used': False, 'K_degrees_of_freedom_added': 0,
                'observation_bundle': self.observation_bundle, 'A_qualified': False}

    def evaluate(self, mapped):
        results = {}
        for body, group in self.groups.items():
            points = mapped['points_m'][:, group['columns']]
            row = {'names': group['names'], 'support': group['support'],
                   'full_rotation_produced': body in mapped['body_frames'],
                   'independent_point_validation_available': False,
                   'A_qualified': False, 'measurement_acceptance_bound': None,
                   'withheld_points_used_for_placement': False}
            if body not in mapped['body_frames']:
                row.update(status='direction_and_points_only' if body in mapped['directions'] else 'point_only',
                           point_observation_counts=np.isfinite(points).all(-1).sum(0).tolist())
                if body in mapped['directions']:
                    row['direction_observation_count'] = int(mapped['directions'][body]['valid'].sum())
                results[body] = row
                continue
            prediction = observe_points(mapped['body_frames'][body], group['local_m'])
            delta = np.linalg.norm(prediction - points, axis=-1)
            valid = mapped['frame_masks'][body]
            checks = []
            for i, name in enumerate(group['names']):
                usable = valid & np.isfinite(points[:, i]).all(-1)
                checks.append({'marker': name, 'used_for_placement': i in group['support'],
                               'valid_frames': int(usable.sum()), 'original_frames': len(points),
                               'distance_quantiles_m': np.quantile(delta[usable, i], [0, .5, .95, .99, 1]).tolist()
                               if usable.any() else None})
            row.update(status='fixed_surface_to_OSIM_observation_evaluated', checks=checks,
                       original_frames=len(points), placed_frames=int(valid.sum()),
                       independent_point_validation_available=any(not c['used_for_placement'] for c in checks))
            results[body] = row
        return results


def register(config, output, root):
    """Bind existing calibrated sites, unchanged models and the full admission."""
    import shutil
    from osim_alignment import environment
    cfg = json.loads(config.read_text())
    refs = [asset(config)]
    documents = {}
    for key in ('parent_registration', 'parent_results', 'candidate_index'):
        path = root / cfg[key]
        documents[key] = json.loads(path.read_text())
        refs.append(asset(path))
    prior = documents['parent_registration']
    results = {a['actor_id']: a['result'] for a in documents['parent_results']['actors']}
    candidates = {a['actor_id']: a['result'] for a in documents['candidate_index']['actors']}
    if len(results) != len(prior['actors']) or set(results) != {a['actor_id'] for a in prior['actors']}:
        raise ValueError('Preserve the complete retained optical actor denominator')
    actors = []
    for actor in prior['actors']:
        ref = results[actor['actor_id']]
        verify_asset(ref)
        refs.append(ref)
        result = json.loads(Path(ref['path']).read_text())
        spec = {'actor_id': actor['actor_id'], 'records': actor['records'], 'model': None,
                'mapping': None, 'parent_result': ref}
        if result.get('common_model'):
            candidate_ref = candidates[actor['actor_id']]
            verify_asset(candidate_ref)
            candidate = json.loads(Path(candidate_ref['path']).read_text())
            if (candidate['actor_id'] != actor['actor_id'] or candidate['model'] != result['common_model']
                    or candidate['source_mappings']['andy_optical:CSV'] != result['mapping']):
                raise ValueError('Optical must use the same current actor model and source map')
            spec.update(model=result['common_model'], mapping=result['mapping'], observation_bundle=candidate['observation_bundle'])
            for ref in (candidate_ref, spec['model'], spec['mapping'], spec['observation_bundle']):
                verify_asset(ref)
                refs.append(ref)
            adapter = OpticalObservationMap(actor['actor_id'], spec['model'], spec['mapping'], cfg['supports'], spec['observation_bundle'])
            spec['capability'] = {b: {'names': g['names'], 'support': g['support']} for b, g in adapter.groups.items()}
        else:
            spec['reason'] = result.get('reason', 'No retained common actor model; no excluded native geometry reused')
        actors.append(spec)
    names = ('optical_observations.py', 'cross_source_observations.py', 'marker_clusters.py',
             'optical_sources.py', 'declared_observations.py', 'observation_mapping.py',
             'transforms.py', 'articulated.py', 'artifacts.py')
    paths = [root / 'utils/motiogen/evalkit/alignment' / n for n in names]
    paths.extend(root / 'python/scripts' / n for n in ('osim_andy_cross_source.py', 'osim_alignment.py'))
    refs.extend(asset(p) for p in paths)
    snapshot = output.with_name(output.stem + '_implementation')
    snapshot.mkdir(parents=True, exist_ok=False)
    for ref in refs:
        p = Path(ref['path'])
        if p.is_relative_to(root) and p.relative_to(root).parts[0] in ('python', 'utils', 'config'):
            target = snapshot / p.relative_to(root)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(p, target)
    verify_asset(prior['optical_archive'])
    return write_new(output, {'config': cfg, 'actors': actors, 'identity': refs,
        'optical_archive': prior['optical_archive'], 'environment': environment(),
        'original_records': prior['original_records'], 'retained_records': prior['retained_records'],
        'A_qualified': False, 'K_used': False, 'native_motion_used': False})


def actor_run(spec, cfg, archive_ref, directory):
    import hashlib
    import zipfile
    output = Path(directory) / spec['actor_id'].replace('/', '_')
    output.mkdir(exist_ok=False)
    base = {'actor_id': spec['actor_id'], 'original_retained_records': len(spec['records']),
            'A_qualified': False, 'K_allowed': False, 'K_used': False, 'native_motion_used': False}
    if spec['model'] is None:
        return write_new(output / 'result.json', {**base, 'status': 'common_actor_unavailable',
                         'reason': spec['reason'], 'records': spec['records']})
    try:
        adapter = OpticalObservationMap(spec['actor_id'], spec['model'], spec['mapping'], cfg['supports'], spec['observation_bundle'])
        rows = []
        with zipfile.ZipFile(archive_ref['path']) as archive:
            for row in spec['records']:
                raw = archive.read(row['source']['member'])
                if hashlib.sha256(raw).hexdigest() != row['source']['sha256']:
                    raise ValueError('Original optical source identity changed')
                source = andy_csv(raw)
                mapped = adapter.transport(source['points'], source['names'], source['times'])
                checks = adapter.evaluate(mapped)
                masks = {b: np.packbits(m) for b, m in mapped['frame_masks'].items()}
                masks.update({b + '__direction': np.packbits(d['valid']) for b, d in mapped['directions'].items()})
                masks['point_masks'] = np.packbits(mapped['point_masks'], axis=0)
                masks['original_times_s'] = mapped['times_s']
                path = output / (Path(row['source']['member']).stem + '.json')
                np.savez_compressed(path.with_suffix('.npz'), **masks)
                value = {**base, 'member': row['source']['member'], 'role': row['role'],
                         'source': row['source'], 'original_frames': len(source['times']),
                         'common_model': spec['model'], 'mapping': spec['mapping'],
                         'checks': checks, 'unobserved_bodies': adapter.unobserved_bodies,
                         'mask_point_order': adapter.names, 'clock_and_masks': asset(path.with_suffix('.npz')),
                         'observation_semantics': mapped['frame_semantics'],
                         'status': 'optical_observations_evaluated', 'measurement_acceptance_bound': None}
                rows.append({'member': row['source']['member'], 'role': row['role'], 'result': write_new(path, value)})
        verify_asset(spec['model'])
        verify_asset(spec['mapping'])
        return write_new(output / 'result.json', {**base, 'status': 'optical_observations_evaluated',
            'model': spec['model'], 'mapping': spec['mapping'], 'records': rows,
            'unobserved_bodies': adapter.unobserved_bodies})
    except (ValueError, KeyError, OSError, RuntimeError) as exc:
        return write_new(output / 'result.json', {**base, 'status': 'failed', 'error': str(exc), 'records': spec['records']})


def summarize(index, output):
    document = json.loads(index.read_text())
    rows = []
    for entry in sorted(document['actors'], key=lambda a: a['actor_id']):
        verify_asset(entry['result'])
        result = json.loads(Path(entry['result']['path']).read_text())
        row = {k: result[k] for k in ('actor_id', 'status', 'original_retained_records')}
        row.update(evidence=entry['result'], A_qualified=False)
        if result['status'] != 'optical_observations_evaluated':
            row['reason'] = result.get('reason', result.get('error'))
            rows.append(row)
            continue
        row.update(model=result['model'], mapping=result['mapping'], unobserved_bodies=result['unobserved_bodies'],
                   frames=0, records_evaluated=len(result['records']), validation_groups={})
        for record in result['records']:
            verify_asset(record['result'])
            d = json.loads(Path(record['result']['path']).read_text())
            if d['common_model'] != result['model'] or d['mapping'] != result['mapping']:
                raise ValueError('Optical model or mapping changed between records')
            row['frames'] += d['original_frames']
            if record['role'] == 'calibration':
                continue
            for body, check in d['checks'].items():
                group = row['validation_groups'].setdefault(body, {'full_rotation_produced': check['full_rotation_produced'],
                    'status': check['status'], 'maximum_record_withheld_median_m': None,
                    'maximum_record_withheld_p95_m': None, 'maximum_withheld_m': None,
                    'withheld_marker_samples': 0, 'placed_frames': 0, 'records': 0})
                group['records'] += 1
                group['placed_frames'] += check.get('placed_frames', 0)
                for c in check.get('checks', []):
                    if c['used_for_placement'] or c['distance_quantiles_m'] is None:
                        continue
                    group['withheld_marker_samples'] += c['valid_frames']
                    for key, j in (('maximum_record_withheld_median_m', 1), ('maximum_record_withheld_p95_m', 2), ('maximum_withheld_m', 4)):
                        group[key] = max(group[key] or 0, c['distance_quantiles_m'][j])
        rows.append(row)
    return write_new(output, {'index': asset(index), 'actors': rows,
        'original_records': document['original_records'], 'retained_records': document['retained_records'],
        'evaluated_records': sum(a.get('records_evaluated', 0) for a in rows),
        'frames': sum(a.get('frames', 0) for a in rows), 'elapsed_s': document['elapsed_s'],
        'A_qualified': False, 'K_allowed': False, 'native_motion_used': False,
        'interpretation': 'Frozen shared-model optical observations with independently withheld points; measured rigidity, anatomy, joint-tree realizability and ROM are not certified.'})
