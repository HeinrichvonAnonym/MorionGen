"""Fixed declared MVNX anatomical bases checked against original angle fields.

This is source-channel consistency, not anatomical accuracy, OSIM joint closure
or ROM approval. No measured frame, time offset or per-action basis is fitted.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import xml.etree.ElementTree as ET
import zipfile

import numpy as np
from scipy.spatial.transform import Rotation

from .artifacts import asset, verify_asset, write_new
from .mvnx_kinematics import rotations_wxyz

FRAME = re.compile(rb'<frame\s([^>]*)>(.*?)</frame>', re.S)
SIX_DECIMALS = re.compile(rb'[-+]?\d+\.\d{6}(?:\s+[-+]?\d+\.\d{6})*')
AXES = {'jointAngle': ('zxy', [2, 0, 1]), 'jointAngleXZY': ('xzy', [0, 2, 1])}
# Source neutral anatomical axes: forward, left, up. Joint axes: forward, up,
# right. This declared common change of coordinates is not selected by error.
JOINT_BASIS = np.array([[1., 0, 0], [0, 0, -1], [0, 1, 0]])


def decimal_array(raw, shape):
    raw = raw.strip()
    if SIX_DECIMALS.fullmatch(raw) is None:
        raise ValueError('Outside the registered six-decimal original export format')
    value = np.fromstring(raw.decode('ascii'), sep=' ')
    if value.size != np.prod(shape) or not np.isfinite(value).all():
        raise ValueError('Incomplete original orientation/joint-angle field')
    return value.reshape(shape)


def declared_basis(definition):
    poses = definition['poses']; count = len(definition['segments'])
    values = []
    for name in ('tpose', 'tpose-isb'):
        values.append(decimal_array(' '.join(poses[name]['orientation_tokens']).encode(), (count, 4)))
    if poses['tpose']['position_tokens'] != poses['tpose-isb']['position_tokens']:
        raise ValueError('Declared same-pose frame origins differ')
    source, anatomical = map(rotations_wxyz, values)
    basis = source.swapaxes(-1, -2) @ anatomical @ JOINT_BASIS
    # Quaternion-vector angular perturbation: a radius-e ball around q subtends
    # at most asin(e/||q||); orientation angle is twice quaternion angle.
    radii = [2*np.arcsin(2e-6/np.linalg.norm(q, axis=-1)) for q in values]
    return basis, radii[0]+radii[1]


def read_joint_fields(stream, source, expected_q, expected_indices):
    """Supplement the already validated full XML, preserving its exact hash."""
    count, joints = expected_q.shape[1], len(source['definition']['joints'])
    result = {name: np.empty((len(expected_q), joints, 3)) for name in AXES}
    digest = hashlib.sha256(); size = 0; tail = b''; frame = 0
    for block in iter(lambda: stream.read(4*1024*1024), b''):
        digest.update(block); size += len(block); data = tail+block
        last = data.rfind(b'</frame>')
        if last < 0:
            tail = data
            if len(tail) > 8*1024*1024: raise ValueError('Unexpected native frame extent')
            continue
        last += len(b'</frame>'); complete, tail = data[:last], data[last:]
        for match in FRAME.finditer(complete):
            attrs = ET.fromstring(b'<frame '+match[1]+b'/>').attrib
            if attrs.get('type') != 'normal': continue
            if frame >= len(expected_q) or int(attrs['index']) != expected_indices[frame]:
                raise ValueError('Original frame identity differs')
            body = match[2]
            for name in ('orientation', *AXES):
                fields = re.findall(b'<'+name.encode()+b'>(.*?)</'+name.encode()+b'>', body, re.S)
                if len(fields) != 1: raise ValueError('Missing or duplicate original '+name)
                value = decimal_array(fields[0], (count, 4) if name == 'orientation' else (joints, 3))
                if name == 'orientation':
                    if not np.array_equal(value, expected_q[frame]):
                        raise ValueError('Angles belong to a different original orientation payload')
                else: result[name][frame] = value
            frame += 1
    if (frame != len(expected_q) or digest.hexdigest() != source['source_sha256']
            or size != source['source_bytes']):
        raise ValueError('Incomplete or changed original MVNX content')
    return result


def relative_frames_and_bound(definition, q, frozen_basis, header_radius):
    names = definition['tree']['names']
    parent = [names.index(j['parent'].split('/')[0]) for j in definition['joints']]
    child = [names.index(j['child'].split('/')[0]) for j in definition['joints']]
    r = rotations_wxyz(q) @ frozen_basis
    relative = r[:, parent].swapaxes(-1, -2) @ r[:, child]
    norms = np.linalg.norm(q, axis=-1)
    if np.any((norms < .5) | (norms > 2.)):
        raise ValueError('Outside registered quaternion arithmetic domain')
    normal_radius = 2*np.arcsin(2e-6/norms)
    # Four serialized header quaternions, two normal quaternions and three
    # scalar Euler angles. Full last-decimal quanta, not fitted discrepancies.
    bound = (normal_radius[:, parent]+normal_radius[:, child]
             +header_radius[parent]+header_radius[child]+np.deg2rad(3e-6))
    # <256 elementary normalized-matrix/product/trig operations in domain;
    # conservative magnitude propagation for unit rotations (all norms <= 1).
    u = np.finfo(float).eps/2
    floating = 128*(256*u/(1-256*u))
    bound = np.nextafter(bound+floating, np.inf)
    return relative, bound


def evaluate_fields(definition, q, fields, frozen_basis, header_radius, polarity=None):
    """Independently decoded Euler channels versus original quaternion frames."""
    relative,bound=relative_frames_and_bound(definition,q,frozen_basis,header_radius)
    results = {}; masks = {}
    for field, (sequence, order) in AXES.items():
        angles = np.asarray(fields[field])
        if angles.shape != (len(q), len(definition['joints']), 3) or not np.isfinite(angles).all():
            raise ValueError('Complete finite original joint angles required')
        if polarity is not None:
            signs=np.asarray(polarity)
            if signs.shape != angles.shape[1:] or not np.isin(signs,[-1,1]).all():
                raise ValueError('Every joint component needs a frozen identified clinical sign')
            angles=angles*signs;sequence=sequence.upper()
        decoded = Rotation.from_euler(sequence, angles[..., order].reshape(-1, 3), degrees=True).as_matrix().reshape(relative.shape)
        chord = np.linalg.norm(decoded-relative, axis=(-1, -2))/(2*np.sqrt(2))
        error = 2*np.arcsin(np.minimum(1., chord)); failed = error > bound
        masks[field+'_failed'] = failed
        results[field] = {j['name']: {'maximum_rotation_error_deg': float(np.rad2deg(error[:, i].max())),
            'maximum_input_bound_deg': float(np.rad2deg(bound[:, i].max())),
            'failed_frames': int(failed[:, i].sum()), 'frames': len(q),
            'maximum_error_frame': int(np.argmax(error[:, i]))}
            for i, j in enumerate(definition['joints'])}
    return results, masks


def cached_joint_fields(row, indices):
    ref=row['joint_fields_cache'];verify_asset(ref);cache=json.loads(Path(ref['path']).read_text())
    if (cache['source']!=row['result'] or cache['states']!=row['states']
            or cache['member']!=row['member'] or cache['frames']!=len(indices)):
        raise ValueError('Cached angles belong to another source, actor or frame range')
    verify_asset(cache['original_joint_fields'])
    with np.load(cache['original_joint_fields']['path']) as z:
        if set(z.files)!=set(AXES)|{'indices'} or not np.array_equal(z['indices'],indices):
            raise ValueError('Cached original joint angle fields or clock changed')
        return {name:z[name] for name in AXES},cache['original_joint_fields']


def evaluate_actor(spec, cfg, directory):
    output = Path(directory)/spec['actor_id'].replace('/', '_'); output.mkdir(exist_ok=False)
    base = {'actor_id': spec['actor_id'], 'source_admission': spec['native_admission'],
            'A_qualified': False, 'K_allowed': False, 'K_used': False, 'ROM_binding_qualified': False}
    if spec['native_admission']['decision'] != 'admit':
        value = {**base, 'status': 'source_excluded_no_mapping_grant', 'original_records': spec['records']}
        write_new(output/'result.json', value); return value
    candidate = json.loads(Path(spec['candidate']['path']).read_text())
    calibration = [r for r in spec['records'] if r['member'] in spec['calibration']]
    definitions = [json.loads(Path(r['result']['path']).read_text())['definition'] for r in calibration]
    basis, header_radius = declared_basis(definitions[0])
    if not np.array_equal(basis, declared_basis(definitions[1])[0]):
        raise ValueError('Registered calibration actions declare different body bases')
    polarity=None;polarity_evidence=None
    if cfg.get('clinical_sign_calibration'):
        from .clinical_angles import infer_polarity
        pairs={name:[] for name in AXES}
        for row in calibration:
            source=json.loads(Path(row['result']['path']).read_text())
            with np.load(row['states']['path']) as z:q,indices=z['q_wxyz'],z['indices']
            fields,_=cached_joint_fields(row,indices)
            relative,radius=relative_frames_and_bound(source['definition'],q,basis,header_radius)
            for field in AXES:pairs[field].append((relative,fields[field],radius))
        calibrated={name:infer_polarity(pairs[name],name) for name in AXES}
        if not np.array_equal(calibrated['jointAngle'][0],calibrated['jointAngleXZY'][0]):
            raise ValueError('Original angle channels imply different clinical signs')
        polarity=calibrated['jointAngle'][0]
        polarity_evidence={name:value[1] for name,value in calibrated.items()}
        del pairs,calibrated,relative,q
    native_map = json.loads(Path(candidate['mapping']['path']).read_text())
    names = definitions[0]['tree']['names']; local_frames = {}
    for i, name in enumerate(names):
        source_to_body = np.asarray(native_map['source_to_OSIM_body'][name])
        frame = np.eye(4); frame[:3, :3] = basis[i]
        frame = np.linalg.inv(source_to_body) @ frame
        local_frames[name] = frame.tolist()
    frozen = write_new(output/'anatomical_frames.json', {**base, 'model': candidate['model'],
        'native_mapping': candidate['mapping'], 'calibration_sources': [r['result'] for r in calibration],
        'OSIM_body_to_source_joint_frame': local_frames, 'source_body_to_joint_basis': basis.tolist(),
        'header_angular_radius_rad': header_radius.tolist(), 'basis_origin': 'source_declaration_and_documented_axis_convention',
        'clinical_xyz_polarity':None if polarity is None else polarity.tolist(),
        'clinical_polarity_calibration':polarity_evidence,
        'body_geometry_changed': False, 'K_freedoms_added': 0,
        'not_claimed': ['anatomical accuracy', 'approved physical ROM', 'realized OSIM joint states']})
    rows = []; archives = {}; failed = 0
    for row in spec['records']:
        source = json.loads(Path(row['result']['path']).read_text()); definition = source['definition']
        if not np.array_equal(basis, declared_basis(definition)[0]):
            raise ValueError('Body basis drifted across original actions')
        with np.load(row['states']['path']) as z: q, indices = z['q_wxyz'], z['indices']
        if row.get('joint_fields_cache'):
            fields,fields_ref=cached_joint_fields(row,indices)
        else:
            archive = source['participant_archive']; archives[archive['path']] = archive
            with zipfile.ZipFile(archive['path']) as z:
                with z.open(row['member']) as stream: fields = read_joint_fields(stream, source, q, indices)
            fields_path = output/(Path(row['member']).stem+'.joint_fields.npz')
            np.savez_compressed(fields_path, **fields, indices=indices);fields_ref=asset(fields_path)
        checks, masks = evaluate_fields(definition, q, fields, basis, header_radius,polarity)
        mask_path = output/(Path(row['member']).stem+'.checks.npz'); np.savez_compressed(mask_path, **masks)
        count = sum(int(v.sum()) for v in masks.values()); failed += count
        result = write_new(output/(Path(row['member']).stem+'.json'), {**base,
            'member': row['member'], 'role': row['role'], 'source': row['result'], 'states': row['states'],
            'frames': len(q), 'mapping': frozen, 'original_joint_fields': fields_ref,
            'reused_original_channel_evidence':row.get('joint_fields_cache'),
            'failure_masks': asset(mask_path), 'checks': checks, 'failed_joint_frames': count,
            'status': 'source_angle_consistent' if not count else 'source_angle_inconsistent',
            'previously_exposed_development': True})
        rows.append({'member': row['member'], 'frames': len(q), 'result': result})
        temporary = output/'progress.tmp'
        temporary.write_text(json.dumps({'evaluated_frames': sum(r['frames'] for r in rows), 'records': len(rows)}))
        temporary.replace(output/'progress.json')
    for ref in archives.values(): verify_asset(ref)
    value = {**base, 'status': 'native_anatomical_channels_checked', 'candidate': spec['candidate'],
        'model': candidate['model'], 'mapping': frozen, 'records': rows,
        'failed_joint_frames': failed, 'source_angle_consistent': failed == 0}
    write_new(output/'result.json', value); return value


def summarize(index, output):
    document=json.loads(index.read_text());actors=[];conventions=[]
    for entry in sorted(document['actors'],key=lambda x:x['actor_id']):
        verify_asset(entry['result']);d=json.loads(Path(entry['result']['path']).read_text())
        row={'actor_id':entry['actor_id'],'status':d['status'],'evidence':entry['result'],
             'A_qualified':False,'ROM_binding_qualified':False}
        if d.get('mapping'):
            verify_asset(d['mapping']);mapping=json.loads(Path(d['mapping']['path']).read_text())
            conventions.append(mapping['clinical_xyz_polarity'])
            row.update(model=d['model'],mapping=d['mapping'],records=len(d['records']),frames=0,
                       calibration_records=0,development_validation_records=0,
                       failed_joint_frames=d['failed_joint_frames'],maximum_error_deg=0.,
                       maximum_input_bound_deg=0.,groups={},joint_names=[])
            names=set()
            for record in d['records']:
                verify_asset(record['result']);value=json.loads(Path(record['result']['path']).read_text())
                row['frames']+=value['frames']
                row['calibration_records' if value['role']=='calibration' else 'development_validation_records']+=1
                if value['mapping']!=d['mapping']:raise ValueError('Mapping varied across original records')
                for checks in value['checks'].values():
                    names.update(checks)
                    for name,check in checks.items():
                        group=('head_neck' if name in ('jT1C7','jC1Head') else 'shoulder' if 'Shoulder' in name
                               else 'lower_limb' if any(s in name for s in ('Hip','Knee','Ankle','BallFoot'))
                               else 'upper_limb' if any(s in name for s in ('Elbow','Wrist')) else 'spine')
                        part=row['groups'].setdefault(group,{'maximum_error_deg':0.,'failed_joint_frames':0})
                        part['maximum_error_deg']=max(part['maximum_error_deg'],check['maximum_rotation_error_deg'])
                        part['failed_joint_frames']+=check['failed_frames']
                        row['maximum_error_deg']=max(row['maximum_error_deg'],check['maximum_rotation_error_deg'])
                        row['maximum_input_bound_deg']=max(row['maximum_input_bound_deg'],check['maximum_input_bound_deg'])
            row['joint_names']=sorted(names)
            if len(names)!=22:raise ValueError('Original joint observation scope is incomplete')
        actors.append(row)
    return write_new(output,{'index':asset(index),'implementation':asset(Path(__file__)),
        'actors':actors,'original_records':document['original_records'],'original_frames':document['original_frames'],
        'elapsed_s':document['elapsed_s'],
        'fixed_polarities_identical_across_actors':bool(conventions) and all(c is not None and c==conventions[0] for c in conventions),
        'A_qualified':False,'K_allowed':False,'independent_unseen_acceptance':False})
