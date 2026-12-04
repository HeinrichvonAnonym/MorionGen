"""Preserve original clocks; establish export identities without motion matching."""
from __future__ import annotations

import csv
import hashlib
import io
import json
from pathlib import PureWindowsPath
import re
import struct
import xml.etree.ElementTree as ET

import numpy as np

from .c3d_points import parameters


def mvnx_clock(stream):
    """Extract frame attributes from an already fully validated XML identity.

    This is a supplemental clock reader, not an alternative payload validator.
    The caller must match its complete byte hash to the prior full XML receipt.
    Tags are buffered across block boundaries; all literal attributes survive.
    """
    digest = hashlib.sha256(); count = 0; tail = b''; rows = []
    for block in iter(lambda: stream.read(1024*1024), b''):
        digest.update(block); count += len(block); data = tail+block
        last = data.rfind(b'>')+1
        complete, tail = data[:last], data[last:]
        if len(tail) > 16384:
            raise ValueError('Unsupported original XML tag extent')
        for tag in re.findall(rb'<frame\s[^>]*>', complete):
            row = ET.fromstring(tag[:-1]+b'/>').attrib
            if row.get('type') == 'normal':
                if not {'index', 'time', 'ms', 'tc'} <= row.keys():
                    raise ValueError('Absolute/relative native clock fields missing')
                rows.append(row)
    if not rows:
        raise ValueError('No original native frame clocks')
    return rows, digest.hexdigest(), count


def native_clock_arrays(rows, expected_indices, expected_times, rate):
    indices = np.asarray([int(r['index']) for r in rows], dtype=np.int64)
    relative = np.asarray([float(r['time']) for r in rows])
    absolute = np.asarray([int(r['ms']) for r in rows], dtype=np.int64)
    if (rate <= 0 or not np.isfinite(relative).all()
            or not np.array_equal(indices, expected_indices)
            or not np.array_equal(relative, expected_times)
            or np.any(np.diff(indices) != 1) or np.any(np.diff(relative) <= 0)
            or np.any(np.diff(absolute) <= 0)):
        raise ValueError('Native source clock differs from the frozen decoded payload')
    # Two independently integer-millisecond serialized times can differ by <2ms.
    # This bound does not describe sensor latency or physical synchronization.
    nominal = (indices-indices[0])*(1000./rate)
    quantization = float(2. + 8*np.finfo(float).eps*max(1., float(nominal[-1])))
    relative_gap = float(np.max(np.abs(relative-relative[0]-nominal)))
    absolute_gap = float(np.max(np.abs((absolute-absolute[0])-nominal)))
    relation_gap = float(np.max(np.abs((absolute-absolute[0])-(relative-relative[0]))))
    report = {'rate_hz': rate, 'frames': len(rows), 'first_index': int(indices[0]),
        'last_index': int(indices[-1]), 'first_absolute_ms': int(absolute[0]),
        'last_absolute_ms': int(absolute[-1]), 'relative_nominal_max_ms': relative_gap,
        'absolute_nominal_max_ms': absolute_gap, 'absolute_relative_max_ms': relation_gap,
        'serialization_difference_bound_ms': quantization,
        'serialized_clock_consistent': bool(max(relative_gap, absolute_gap, relation_gap) <= quantization),
        'nominal_uniform_clock_supported': bool(max(relative_gap, absolute_gap) <= quantization),
        'absolute_relative_serialization_consistent': bool(relation_gap <= quantization),
        'physical_synchronization_qualified': False}
    return {'indices': indices, 'relative_ms': relative, 'absolute_ms': absolute,
        'timecode': np.asarray([r['tc'] for r in rows]),
        'original_attributes_json': np.asarray([json.dumps(r, sort_keys=True) for r in rows])}, report


def timecode_consistency(timecodes, absolute_ms, rate):
    """Compare independently preserved clock fields, without a motion lag fit.

    MVNX tc is UTC HH:MM:SS:frame, with MVN frames counted within the second.
    One full frame quantum plus one full integer-ms quantum bounds the two
    serializations. All arithmetic in this check is integral; no sensor timing
    accuracy follows from agreement between exporter fields.
    """
    if int(rate) != rate or not 0 < rate <= 1000:
        raise ValueError('Registered integral native frame rate required')
    rate = int(rate); ms = np.asarray(absolute_ms)
    if ms.ndim != 1 or ms.dtype.kind not in 'iu' or len(timecodes) != len(ms) or not len(ms):
        raise ValueError('Complete original timecode and integer absolute clock required')
    parts = []
    for text in timecodes:
        match = re.fullmatch(r'(\d{2}):(\d{2}):(\d{2}):(\d{2,3})', str(text))
        if match is None: raise ValueError('Unknown original MVNX timecode format')
        h, m, s, f = map(int, match.groups())
        if h >= 24 or m >= 60 or s >= 60 or f >= rate:
            raise ValueError('Timecode component exceeds its declared domain')
        parts.append(((h*60+m)*60+s)*rate+f)
    ticks = np.asarray(parts, dtype=np.int64)
    period = 86400000*rate
    difference = ((ms % 86400000)*rate - ticks*1000 + period//2) % period-period//2
    # Both truncation and rounding are allowed, so use full quanta symmetrically.
    bound = 1000+rate
    failed = np.abs(difference) > bound
    return {'frames': len(ms), 'timecode_and_epoch_consistent': not bool(failed.any()),
        'failed_frames': int(failed.sum()), 'minimum_difference_ms': float(difference.min()/rate),
        'maximum_difference_ms': float(difference.max()/rate), 'serialization_bound_ms': bound/rate,
        'integer_arithmetic_used': True, 'time_offset_fitted': False, 'clock_rewritten': False,
        'physical_synchronization_qualified': False}


def audit_timecodes(config, output, root):
    """Close the clock-format alternative on the complete original corpus."""
    from pathlib import Path
    import shutil
    import time
    from osim_alignment import environment
    from .artifacts import asset, verify_asset, write_new
    cfg = json.loads(config.read_text()); index_path = root/cfg['clock_index']
    original = json.loads(index_path.read_text()); records = []; refs = [asset(config), asset(index_path)]
    for entry in original['actors']:
        verify_asset(entry['result']); refs.append(entry['result'])
        for row in json.loads(Path(entry['result']['path']).read_text())['records']:
            verify_asset(row['result']); value = json.loads(Path(row['result']['path']).read_text())
            if value['actor_id'] != entry['actor_id'] or value['member'] != row['member']:
                raise ValueError('Original clock source identity differs')
            if value['status'] != 'clock_evidence_preserved':
                raise ValueError('A complete original clock cache is required')
            verify_asset(value['clock_arrays']); refs.extend([row['result'], value['clock_arrays']])
            records.append((row['result'], value))
    if (len(records) != original['original_records'] or len({v['member'] for _, v in records}) != len(records)
            or sum(v['native_clock']['frames'] for _, v in records) != original['original_frames']):
        raise ValueError('Complete original clock denominator changed')
    paths = [Path(__file__), root/'utils/motiogen/evalkit/alignment/artifacts.py',
             root/'python/scripts/osim_andy_clocks.py', root/'python/scripts/osim_alignment.py']
    refs.extend(asset(p) for p in paths)
    refs.extend(asset(root/cfg[k]) for k in ('source_manual', 'acquisition_protocol'))
    output.mkdir(parents=True, exist_ok=False)
    for path in paths:
        target = output/'implementation'/path.relative_to(root)
        target.parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(path, target)
    registration = write_new(output/'registration.json', {'config': cfg, 'identity': refs, 'environment': environment(),
        'raw_cache_reuse': True, 'K_used': False, 'motion_time_search_used': False, 'A_qualified': False})
    results = []; started = time.monotonic()
    for ref, value in records:
        with np.load(value['clock_arrays']['path']) as data:
            check = timecode_consistency(data['timecode'], data['absolute_ms'], value['native_clock']['rate_hz'])
        results.append({'actor_id': value['actor_id'], 'member': value['member'], 'source_clock_evidence': ref,
            'checks': check, 'nominal_uniform_clock_supported': value['native_clock']['nominal_uniform_clock_supported']})
    for ref in refs: verify_asset(ref)
    return write_new(output/'result.json', {'registration': registration, 'records': results,
        'original_records': len(results), 'original_frames': sum(r['checks']['frames'] for r in results),
        'timecode_inconsistent_records': sum(not r['checks']['timecode_and_epoch_consistent'] for r in results),
        'maximum_timecode_epoch_discrepancy_ms': max(max(abs(r['checks']['minimum_difference_ms']), abs(r['checks']['maximum_difference_ms'])) for r in results),
        'nominal_uniform_clock_unsupported_records': sum(not r['nominal_uniform_clock_supported'] for r in results),
        'elapsed_s': time.monotonic()-started, 'clock_rewritten': False, 'source_admission_changed': False,
        'physical_synchronization_qualified': False, 'A_qualified': False, 'K_allowed': False})


def frame_field(parameter):
    """Decode two declared numeric words, including Xsens float storage.

    Some original 2018 exports use two float32 values for a low word exceeding
    signed int16. Accept only exactly represented unsigned integer words and
    still require agreement with header, POINT extent and native frame range.
    """
    if parameter.dimensions != (2,) or parameter.kind not in (2, 4):
        raise ValueError('Unsupported original C3D frame-field type')
    words = struct.unpack('<2H' if parameter.kind == 2 else '<2f', parameter.payload)
    if any(not np.isfinite(w) or int(w) != w or not 0 <= w < 65536 for w in words):
        raise ValueError('C3D frame words are not exact unsigned integers')
    return int(words[0]) + 65536*int(words[1])


def c3d_export_clock(raw, definition, native_report):
    p = parameters(raw)
    company = p['MANUFACTURER:COMPANY'].strings()
    software = p['MANUFACTURER:SOFTWARE'].strings()
    original = p['MANUFACTURER:ORIGINAL_FILENAME'].strings()
    start = frame_field(p['TRIAL:ACTUAL_START_FIELD'])
    end = frame_field(p['TRIAL:ACTUAL_END_FIELD'])
    first, last = struct.unpack_from('<HH', raw, 6)
    rate = struct.unpack_from('<f', raw, 20)[0]
    source_file = PureWindowsPath(definition['subject']['originalFilename']).name
    export_input = original[0] if len(original)==1 else ''
    if (PureWindowsPath(export_input).stem != PureWindowsPath(source_file).stem
            or PureWindowsPath(export_input).suffix.lower() not in ('.mvn','.mvnx')):
        raise ValueError('C3D names another original acquisition or unsupported exporter input')
    if (company != ['Xsens Technologies B.V.'] or software != ['Xsens MVN C3D Exporter']
            or start != first or end != last
            or first-1 != native_report['first_index'] or last-1 != native_report['last_index']
            or end-start+1 != native_report['frames'] or rate != native_report['rate_hz']
            or p['POINT:FRAMES'].number(unsigned=True) != native_report['frames']):
        raise ValueError('C3D/MVNX acquisition identity or original frame range differs')
    return {'original_acquisition': source_file, 'exporter': software[0],
        'original_export_input': export_input,'export_input_representation':PureWindowsPath(export_input).suffix.lower(),
        'exporter_version': p['MANUFACTURER:VERSION'].strings(), 'start_field': start,
        'source_frame_field_types': {name:p['TRIAL:'+name].kind for name in ('ACTUAL_START_FIELD','ACTUAL_END_FIELD')},
        'end_field': end, 'rate_hz': rate, 'source_index_rule': 'C3D original frame - 1 = MVNX original index',
        'source_frame_metadata_consistent': True, 'independent_absolute_clock_present': False,
        'same_processing_version_proven': False, 'cross_format_pose_qualification': False,
        'motion_based_time_search_used': False}


def optical_csv_clock(payload):
    reader = csv.reader(io.StringIO(payload.decode('utf-8-sig')))
    header = [next(reader) for _ in range(8)]
    meta = {r[0]: r[1:] for r in header[:6]}
    if header[6][0] != 'timestamp' or header[7][0] != '[s]':
        raise ValueError('Optical source has no original timestamp in seconds')
    tokens = [row[0] for row in reader]
    times = np.asarray([float(v) for v in tokens])
    if (len(times) != int(meta['NO_OF_FRAMES'][0]) or not len(times)
            or not np.isfinite(times).all() or np.any(np.diff(times) <= 0)):
        raise ValueError('Optical timestamp extent or order differs')
    return times, np.asarray(tokens), float(meta['FREQUENCY'][0])


def participant_version_binding(old_metadata, current_metadata, old_csv, current_csv):
    """Bind historical acquisition documentation without ignoring model changes.

    Text corrections in handedness/pain history do not change avatar dimensions.
    Every other field, including IDs, sequence assignments and dimensions, must
    match literally. A common DOI alone is insufficient for this binding.
    """
    if (not old_metadata.get('conceptrecid')
            or old_metadata['conceptrecid'] != current_metadata.get('conceptrecid')):
        raise ValueError('Acquisition documentation belongs to another dataset')
    tables = [list(csv.DictReader(io.StringIO(raw.decode('utf-8-sig'))))
              for raw in (old_csv, current_csv)]
    if not all(tables) or set(tables[0][0]) != set(tables[1][0]):
        raise ValueError('Participant definition fields changed')
    indexes = [{r['ID']: r for r in rows} for rows in tables]
    if any(len(index) != len(rows) for index, rows in zip(indexes, tables)):
        raise ValueError('Duplicate participant identity')
    if set(indexes[0]) != set(indexes[1]):
        raise ValueError('Original participant roster changed')
    differences = []
    for actor in sorted(indexes[0]):
        old, new = (index[actor] for index in indexes)
        for key in old:
            if old[key] == new[key]:
                continue
            if key not in ('handedness', 'pain_history'):
                raise ValueError('Acquisition geometry or trial assignment changed: '+actor+' '+key)
            differences.append({'actor_id': actor, 'field': key,
                                'old': old[key], 'current': new[key]})
    return {'conceptrecid': old_metadata['conceptrecid'],
            'historical_record': old_metadata['id'], 'current_record': current_metadata['id'],
            'participant_ids': sorted(indexes[0]), 'unchanged_geometry_and_trial_assignments': True,
            'literal_text_corrections': differences,
            'all_archive_bytes_identical': False, 'physical_accuracy_qualified': False}


def bind_acquisition_protocol(config, output):
    """Attach publisher protocol provenance to unchanged full clock evidence.

    This is a metadata operation, not a motion re-fit or a new experiment split.
    Old clocks, maps, numeric results and dispositions remain immutable.
    """
    from pathlib import Path
    import zipfile
    from .artifacts import asset, verify_asset, write_new
    cfg = json.loads(config.read_text())
    refs = cfg['evidence']
    for ref in refs.values():
        verify_asset(ref)
    documents = [json.loads(Path(refs[k]['path']).read_text())
                 for k in ('historical_metadata', 'current_metadata')]
    for key, filename in (('documentation_archive', 'doc.zip'), ('participant_archive', 'participants.zip')):
        raw = Path(refs[key]['path']).read_bytes()
        official = next(f for f in documents[0]['files'] if f['key'] == filename)
        if len(raw) != official['size'] or 'md5:'+hashlib.md5(raw).hexdigest() != official['checksum']:
            raise ValueError('Historical publisher archive identity differs')
    with zipfile.ZipFile(refs['documentation_archive']['path']) as z:
        if z.read(cfg['document_member']) != Path(refs['documentation']['path']).read_bytes():
            raise ValueError('Documentation is not the publisher archive member')
    with zipfile.ZipFile(refs['participant_archive']['path']) as z:
        old = z.read(cfg['participant_member'])
    current = Path(refs['current_participants']['path']).read_bytes()
    official = next(f for f in documents[1]['files'] if f['key'] == 'participant_specifications.csv')
    if len(current) != official['size'] or 'md5:'+hashlib.md5(current).hexdigest() != official['checksum']:
        raise ValueError('Current participant source differs from publisher')
    version = participant_version_binding(*documents, old, current)
    index = json.loads(Path(refs['clock_index']['path']).read_text())
    records = []
    for actor in index['actors']:
        verify_asset(actor['result'])
        for record in json.loads(Path(actor['result']['path']).read_text())['records']:
            verify_asset(record['result']); value = json.loads(Path(record['result']['path']).read_text())
            if value['status'] != 'clock_evidence_preserved':
                raise ValueError('Original clock extraction is incomplete')
            records.append({'actor_id': actor['actor_id'], 'member': record['member'],
                            'original_clock_evidence': record['result']})
    if (len(records) != 195 or len({r['member'] for r in records}) != 195
            or {r['actor_id'].split('/')[-1] for r in records} != set(version['participant_ids'])):
        raise ValueError('Complete original acquisition roster is required')
    for ref in refs.values():
        verify_asset(ref)
    return write_new(output, {'schema': 'andy-acquisition-protocol-binding-v1',
        'config': asset(config), 'implementation': asset(Path(__file__)), 'evidence': refs,
        'version_binding': version, 'records': records, 'published_protocol': cfg['published_protocol'],
        'unresolved': cfg['unresolved'], 'source_dispositions_changed': False,
        'numerical_outputs_changed': False, 'new_motion_exposure': False,
        'physical_synchronization_qualified': False, 'measurement_accuracy_qualified': False,
        'A_qualified': False, 'K_allowed': False})
