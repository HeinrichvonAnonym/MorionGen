"""Fixed point-triad predictions with outward serialization intervals.

The target point never places its own validation frame. Decimal declarations
and integer C3D points use the same full-quantum rules as quantized_geometry.
Every elementary interval operation rounds outward. Intersecting prediction
and observation boxes is a consistency check, not proof that one latent pose
satisfies every uncertain point simultaneously, nor anatomical accuracy.
"""
from __future__ import annotations
from decimal import Decimal
from fractions import Fraction
import numpy as np

from .quantized_geometry import rational_bounds, squared_norm_bounds
from .marker_clusters import direct_frames
from .native_point_mapping import source_bindings, scalar_summary
from .source_observations import NativeObservationMap


def add(a, b):
    return np.nextafter(a[0]+b[0], -np.inf), np.nextafter(a[1]+b[1], np.inf)


def sub(a, b):
    return np.nextafter(a[0]-b[1], -np.inf), np.nextafter(a[1]-b[0], np.inf)


def mul(a, b):
    candidates = np.stack(np.broadcast_arrays(a[0]*b[0], a[0]*b[1], a[1]*b[0], a[1]*b[1]))
    return np.nextafter(candidates.min(0), -np.inf), np.nextafter(candidates.max(0), np.inf)


def cross(a, b):
    rows = [sub(mul((a[0][..., i], a[1][..., i]), (b[0][..., j], b[1][..., j])),
                mul((a[0][..., j], a[1][..., j]), (b[0][..., i], b[1][..., i])))
            for i, j in [(1, 2), (2, 0), (0, 1)]]
    return tuple(np.stack([r[k] for r in rows], -1) for k in (0, 1))


def normalize(a):
    low2, high2 = squared_norm_bounds(*a)
    low = np.maximum(0., np.nextafter(np.sqrt(low2), -np.inf))
    high = np.nextafter(np.sqrt(high2), np.inf)
    valid = (low > 0) & np.isfinite(high)
    # Placeholder denominators cannot grant validity to an unidentified frame.
    low = np.where(valid, low, 1.); high = np.where(valid, high, 1.)
    reciprocal = (np.nextafter(1./high, -np.inf)[..., None],
                  np.nextafter(1./low, np.inf)[..., None])
    return mul(a, reciprocal), valid


def frame_interval(points, support):
    a, b, c = support
    pick = lambda i: tuple(p[..., i, :] for p in points)
    u = sub(pick(b), pick(a)); v = sub(pick(c), pick(a))
    x, vx = normalize(u); z, vz = normalize(cross(u, v)); y = cross(z, x)
    return tuple(np.stack([x[k], y[k], z[k]], -1) for k in (0, 1)), vx & vz


def matvec(matrix, vector):
    product = mul(matrix, tuple(v[..., None, :] for v in vector))
    columns = [tuple(p[..., j] for p in product) for j in range(3)]
    return add(add(columns[0], columns[1]), columns[2])


def declared_boxes(points):
    lower, upper = [], []
    for tokens in points:
        if len(tokens) != 3:
            raise ValueError('Original three-component decimal declarations required')
        lo, hi = [], []
        for token in tokens:
            number = Decimal(token)
            if not number.is_finite(): raise ValueError('Finite original decimal required')
            value = Fraction(number); quantum = Fraction(10)**number.as_tuple().exponent
            lo.append(rational_bounds(value-quantum)[0]); hi.append(rational_bounds(value+quantum)[1])
        lower.append(lo); upper.append(hi)
    return np.asarray(lower)[None], np.asarray(upper)[None]


def integer_boxes(words, scale_mm):
    w = np.asarray(words)
    if (w.ndim != 3 or w.shape[-1] != 3 or w.dtype.kind not in 'iu'
            or np.any(w < -32768) or np.any(w > 32767)
            or not np.isfinite(scale_mm) or scale_mm <= 0 or float(np.float32(scale_mm)) != scale_mm):
        raise ValueError('Original signed-16-bit points and positive float32 scale required')
    sl, sh = rational_bounds(Fraction.from_float(float(scale_mm))/1000)
    return mul((w.astype(float)-1., w.astype(float)+1.), (sl, sh))


def prediction_intervals(words, scale_mm, source_tokens, support):
    local = declared_boxes(source_tokens); observed = integer_boxes(words, scale_mm)
    sf, source_valid = frame_interval(local, support)
    of, observed_valid = frame_interval(observed, support)
    a = support[0]
    delta = sub(local, tuple(v[:, a:a+1] for v in local))
    local_in_triad = matvec(tuple(v[:, None].swapaxes(-1, -2) for v in sf), delta)
    prediction = add(matvec(tuple(v[:, None] for v in of), local_in_triad),
                     tuple(v[:, a:a+1] for v in observed))
    return prediction, observed, source_valid & observed_valid


class QuantizedPointMap:
    """One fixed declared local map onto the same actor used by MVNX/optical."""
    def __init__(self, actor_id, model, mapping, definition, names, observation_bundle=None, fixed_owners=None, *, model_observation_bundle=None):
        self.native = NativeObservationMap(actor_id, model, mapping, definition, observation_bundle,
                                          model_observation_bundle=model_observation_bundle)
        self.binding = source_bindings(definition, names, fixed_owners)
        self.names = list(names); self.definition = definition
        self.frozen = {}
        for segment in definition['segments']:
            name = segment['name']
            if name not in self.binding['groups']: continue
            group = self.binding['groups'][name]
            self.frozen[name] = {**group, 'columns': [names.index(n) for n in group['names']],
                'source_tokens': [segment['points'][n]['source_tokens'] for n in group['names']],
                'source_to_OSIM_body': self.native.transforms[self.native.names.index(name)].tolist(),
                'source_point_to_OSIM_site': {n: name+'__'+n for n in group['names']}}

    def evaluate(self, words, valid, scale_mm):
        words = np.asarray(words); valid = np.asarray(valid, bool)
        if words.shape != (len(words), len(self.names), 3) or valid.shape != words.shape[:2]:
            raise ValueError('Original point identity, masks and clock must agree')
        frames = {}; reports = {}; masks = {}
        for body, group in self.frozen.items():
            cols = group['columns']; w = words[:, cols]; mask = valid[:, cols]; support = group['support']
            result = {'point_names': group['names'], 'ambiguous_points': group['ambiguous_points'],
                'support': support, 'withheld_points_used_for_placement': False,
                'A_qualified': False, 'anatomical_accuracy_qualified': False}
            if support is None:
                result.update(status='partial_points_only_no_full_rotation', full_rotation_produced=False)
                reports[body] = result; continue
            bounds, observations, bounded = prediction_intervals(w, scale_mm, group['source_tokens'], support)
            placed = mask[:, support].all(-1) & bounded
            points = w.astype(float)*scale_mm*.001
            local = np.asarray(group['local_m'])
            observed_frame, observed_valid = direct_frames(points, support)
            declared_frame, declared_valid = direct_frames(local[None], support)
            if not declared_valid[0]: raise ValueError('Frozen source triad became unidentifiable')
            placed &= observed_valid
            source_frame = observed_frame @ np.linalg.inv(declared_frame[0])
            mapped = source_frame @ np.asarray(group['source_to_OSIM_body'])
            mapped[~(placed & observed_valid)] = np.nan
            frames[body] = mapped
            predicted = source_frame[:, :3, :3] @ local.T
            predicted = predicted.swapaxes(-1, -2)+source_frame[:, None, :3, 3]
            distance = np.linalg.norm(predicted-points, axis=-1)
            rows = []; point_masks = []; eligible_masks = []
            for i, name in enumerate(group['names']):
                eligible = placed & mask[:, i]
                contradiction = eligible & np.any((bounds[1][:, i] < observations[0][:, i])
                                                  | (bounds[0][:, i] > observations[1][:, i]), axis=-1)
                point_masks.append(contradiction); eligible_masks.append(eligible)
                radius = np.maximum(abs(bounds[0][:, i]-predicted[:, i]), abs(bounds[1][:, i]-predicted[:, i]))
                rows.append({'point': name, 'used_for_placement': i in support,
                    'ambiguous_owner': name in group['ambiguous_points'], 'valid_frames': int(eligible.sum()),
                    'contradicted_frames': int(contradiction.sum()),
                    'first_contradicted_frames': np.flatnonzero(contradiction)[:16].tolist(),
                    'prediction_error_m': scalar_summary(distance[:, i], eligible),
                    'prediction_enclosure_radius_m': scalar_summary(np.linalg.norm(radius, axis=-1), eligible)})
            unique = [r for r in rows if not r['ambiguous_owner']]
            withheld = [r for r in unique if not r['used_for_placement']]
            result.update(status=('unique_point_contradiction' if any(r['contradicted_frames'] for r in unique)
                                   else 'serialization_interval_consistency'),
                full_rotation_produced=True, original_frames=len(words), placed_frames=int(placed.sum()),
                unidentifiable_frames=int((mask[:, support].all(-1) & ~(bounded & observed_valid)).sum()),
                unique_withheld_point_count=len(withheld),
                independent_point_validation_available=bool(withheld), points=rows,
                interpretation='Fixed triad prediction consistency only; interval overlap is not a simultaneous latent-pose existence certificate')
            reports[body] = result
            masks[body+'__contradicted'] = np.packbits(np.asarray(point_masks), axis=1)
            masks[body+'__eligible'] = np.packbits(np.asarray(eligible_masks), axis=1)
        for body in self.binding.get('unobserved_bodies', []):
            reports[body] = {'point_names': [], 'ambiguous_points': {}, 'support': None,
                'withheld_points_used_for_placement': False, 'status': 'no_assigned_point_observations',
                'full_rotation_produced': False, 'A_qualified': False, 'anatomical_accuracy_qualified': False}
        return frames, reports, masks


def evaluate_actor(spec, cfg, directory):
    """Run every admitted record against a frozen common model; never refit."""
    import hashlib
    import json
    from pathlib import Path
    import zipfile
    from .artifacts import asset, verify_asset, write_new
    from .c3d_points import IntelIntegerPoints

    output = Path(directory)/spec['actor_id'].replace('/', '_'); output.mkdir(exist_ok=False)
    candidate = json.loads(Path(spec['candidate']['path']).read_text())
    admission = spec['point_admission']
    base = {'actor_id': spec['actor_id'], 'candidate': spec['candidate'],
            'source_admission': admission, 'original_records': len(spec['records']),
            'A_qualified': False, 'K_allowed': False, 'K_used': False}
    if admission['decision'] == 'exclude':
        result = dict(base, status='source_excluded_no_mapping_grant')
        write_new(output/'result.json', result); return result
    if not candidate.get('model') or not candidate.get('mapping'):
        result = dict(base, status='retained_source_missing_common_model')
        write_new(output/'result.json', result); return result
    definition_source = next(r['result'] for r in spec['records'] if r['member'] == spec['calibration'][0])
    definition = json.loads(Path(definition_source['path']).read_text())['definition']
    ownership = None
    if spec.get('fixed_point_ownership'):
        verify_asset(spec['fixed_point_ownership'])
        ownership = json.loads(Path(spec['fixed_point_ownership']['path']).read_text())
        if ownership['actor_id'] != spec['actor_id']:
            raise ValueError('Frozen point owner belongs to a different actor')
    adapter = QuantizedPointMap(spec['actor_id'], candidate['model'], candidate['mapping'], definition,
                               spec['point_sources'][0]['names'], candidate.get('observation_bundle'),
                               ownership['inference']['assignment'] if ownership else None,
                               model_observation_bundle=candidate.get('model_observation_bundle'))
    mapping = write_new(output/'mapping.json', dict(base, model=candidate['model'], native_mapping=candidate['mapping'],
        source_definition=definition_source, groups=adapter.frozen, ownership=adapter.binding['owners'],
        declared_ownership=adapter.binding.get('declared_owners', adapter.binding['owners']),
        ownership_status=adapter.binding.get('ownership_status', 'literal_declaration_with_ambiguity'),
        frozen_owner_mapping=spec.get('fixed_point_ownership'), ownership_evidence=spec.get('point_ownership_evidence'),
        ownership_assumption=ownership['assumption'] if ownership else None,
        unobserved_bodies=adapter.binding.get('unobserved_bodies', []),
        point_fields=adapter.names, precision_basis=cfg['precision_basis'],
        posture_reference='Three uniquely-owned source points; all other points withheld',
        clock='Original C3D frame index and POINT:RATE only; no absolute or MVNX clock inheritance',
        body_frames='Observed OSIM body frames, not realized OSIM generalized coordinates',
        scope='Fixed local-point correspondence and observable triad transport; conditional owner assumptions remain explicit',
        fitted_parameters=False))
    rows = []
    roles = {}
    for native in spec['records']:
        value = json.loads(Path(native['result']['path']).read_text())
        roles[value['original_c3d_correspondence']['member']] = (
            'calibration' if native['member'] in spec['calibration'] else 'development_validation')
    with zipfile.ZipFile(spec['point_archive']['path']) as archive:
        for row in spec['point_sources']:
            raw = archive.read(row['member'])
            if hashlib.sha256(raw).hexdigest() != row['sha256']: raise ValueError('Original C3D content changed')
            source = IntelIntegerPoints(raw)
            if (source.names != adapter.names or source.frames != row['frames'] or source.rate != row['rate_hz']):
                raise ValueError('Point columns, original clock or frame count changed')
            frames, reports, masks = adapter.evaluate(source.words[..., :3], source.valid, source.scale)
            mask_path = output/(Path(row['member']).stem+'.npz')
            np.savez_compressed(mask_path, **masks, frame_count=source.frames)
            record = dict(base, member=row['member'], frames=source.frames, role=roles[row['member']],
                original_input_registration_role=row['role'],
                data_use='Previously exposed development source; not unseen independent acceptance',
                source_sha256=row['sha256'], model=candidate['model'], mapping=mapping, parts=reports,
                complete_masks=asset(mask_path), mask_bitorder='big; all original zero-based frames; named group point order',
                source_POINT_SCALE_mm=source.scale, source_point_fields=len(source.names),
                ownership_status=adapter.binding.get('ownership_status', 'literal_declaration_with_ambiguity'),
                conditionally_assigned_point_fields=sum(len(v)>1 for v in adapter.binding.get('declared_owners', {}).values()),
                K_degrees_of_freedom_added=0, source_points_modified=False,
                uniquely_owned_point_fields=sum(len(v)==1 for v in adapter.binding['owners'].values()),
                ambiguous_point_fields=sum(len(v)>1 for v in adapter.binding['owners'].values()))
            path = output/(Path(row['member']).stem+'.json'); write_new(path, record)
            rows.append({'member': row['member'], 'frames': source.frames, 'result': asset(path)})
            p = output/'progress.json'; tmp = p.with_suffix('.tmp')
            tmp.write_text(json.dumps({'evaluated_frames': sum(x['frames'] for x in rows),
                                      'records': len(rows), 'last_record': row['member']})+'\n'); tmp.replace(p)
    for ref in (candidate['model'], candidate['mapping'], spec['point_archive']): verify_asset(ref)
    result = dict(base, status='fixed_quantized_point_mapping_evaluated', records=rows,
                  mapping=mapping, model=candidate['model'], frames=sum(x['frames'] for x in rows))
    write_new(output/'result.json', result); return result


def summarize(index_path, output):
    import json
    from pathlib import Path
    from .artifacts import asset, verify_asset, write_new
    index = json.loads(index_path.read_text()); actors = []
    for actor in index['actors']:
        verify_asset(actor['result']); value = json.loads(Path(actor['result']['path']).read_text())
        row = {'actor_id': actor['actor_id'], 'status': value['status'], 'evidence': actor['result'],
               'source_admission': value['source_admission'], 'A_qualified': False}
        if value.get('mapping'):
            parts = {}; frame_count = 0
            for item in value['records']:
                verify_asset(item['result']); record = json.loads(Path(item['result']['path']).read_text())
                frame_count += record['frames']
                for body, part in record['parts'].items():
                    result = parts.setdefault(body, {'full_rotation_produced': part['full_rotation_produced'],
                        'points': part['point_names'], 'ambiguous_points': part['ambiguous_points'],
                        'placed_frames': 0, 'unidentifiable_frames': 0, 'unique_contradicted_point_frames': 0,
                        'withheld_unique_points': [], 'withheld_error_max_m': None,
                        'withheld_prediction_box_radius_max_m': None,
                        'ambiguous_contradicted_point_frames': 0})
                    result['placed_frames'] += part.get('placed_frames', 0)
                    result['unidentifiable_frames'] += part.get('unidentifiable_frames', 0)
                    for point in part.get('points', []):
                        key = 'ambiguous_contradicted_point_frames' if point['ambiguous_owner'] else 'unique_contradicted_point_frames'
                        result[key] += point['contradicted_frames']
                        if point['ambiguous_owner'] or point['used_for_placement']: continue
                        if point['point'] not in result['withheld_unique_points']: result['withheld_unique_points'].append(point['point'])
                        for target, source in [('withheld_error_max_m', 'prediction_error_m'),
                                               ('withheld_prediction_box_radius_max_m', 'prediction_enclosure_radius_m')]:
                            if point[source].get('valid_frames'):
                                result[target] = max(result[target] or 0., point[source]['maximum_absolute_value'])
            row.update(mapping=value['mapping'], model=value['model'], records=len(value['records']),
                       frames=frame_count, parts=parts,
                       source_point_fields=record['source_point_fields'],
                       uniquely_owned_point_fields=record['uniquely_owned_point_fields'],
                       ambiguous_point_fields=record['ambiguous_point_fields'])
            row.update(ownership_status=record.get('ownership_status', 'literal_declaration_with_ambiguity'),
                       conditionally_assigned_point_fields=record.get('conditionally_assigned_point_fields', 0))
        actors.append(row)
    return write_new(output, {'index': asset(index_path), 'actors': actors,
        'original_records': index['original_records'], 'original_frames': index['original_frames'],
        'evaluated_records': sum(a.get('records', 0) for a in actors),
        'evaluated_frames': sum(a.get('frames', 0) for a in actors), 'elapsed_s': index['elapsed_s'],
        'scope': 'Input-derived serialization interval consistency of fixed triad predictions; no whole-source SE3, measured anatomy or A certificate',
        'A_qualified': False, 'K_allowed': False})
