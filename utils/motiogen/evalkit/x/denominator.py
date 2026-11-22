"""Original-record progress ledger, independent of reconstruction/solver success.

Optical projection windows remain candidates. This ledger does not promote them
to source-qualified intervals or silently turn unresolved records into exclusions.
"""
from collections import Counter, defaultdict
import json
import math
from pathlib import Path

from .common import save_json, sha256, stamp


def interval_union(intervals):
    """Union half-open physical-time intervals; repeated exports add no duration."""
    merged = []
    for start, end in sorted(intervals):
        if not math.isfinite(start) or not math.isfinite(end) or end <= start:
            raise ValueError('Finite positive physical-time intervals required')
        if merged and start <= merged[-1][1] + 1e-9:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return merged


def build(inventory_path, measurement_index, reference_indices=()):
    inventory_path, measurement_index = map(Path, (inventory_path, measurement_index))
    inventory = json.loads(inventory_path.read_text())
    raw = inventory['inventory']
    by_file = {r['source_file']: r for r in raw}
    by_hash = {r['source_sha256']: r for r in raw}
    if len(by_file) != len(raw) or len(by_hash) != len(raw):
        raise ValueError('Each source export must have a unique file and hash')
    families = defaultdict(list)
    for row in raw:
        families[row['original_id']].append(row)
    if len(families) != inventory['original_candidates']:
        raise ValueError('Registered original identity count differs from inventory')
    measurement = json.loads(measurement_index.read_text())
    audits = {}
    for row in measurement['results']:
        name = row['source_file']
        if name not in by_file or name in audits:
            raise ValueError('Unexpected or repeated measurement audit export')
        if row.get('audit'):
            path = Path(row['audit']); detail = json.loads(path.read_text())
            if detail['source_sha256'] != by_file[name]['source_sha256']:
                raise ValueError('Measurement audit and original source identity differ')
            audits[name] = (row, detail, str(path), sha256(path))
        else:
            audits[name] = (row, None, None, None)
    attempts = defaultdict(list)
    for index in map(Path, reference_indices):
        for row in json.loads(index.read_text())['results']:
            source_hash = row.get('source_sha256')
            if source_hash is None and row.get('input_ik'):
                source_hash = json.loads((Path(row['input_ik'])/'reference.json').read_text())['source_sha256']
            if source_hash not in by_hash:
                raise ValueError('Reference attempt absent from raw source inventory')
            original = by_hash[source_hash]['original_id']
            attempts[original].append(dict(index=str(index), output=row['output'],
                status=row['status'], source_sha256=source_hash,
                optimizer_success=row.get('optimizer_success'), error=row.get('error', row.get('reason'))))
    records = []
    for original, variants in sorted(families.items()):
        if len({(r['subject'], r['action'], r['condition']) for r in variants}) != 1:
            raise ValueError('Source identity variants disagree on experimental group')
        row = variants[0]; windows = []; full = []; evidence = []; unresolved = []
        for variant in variants:
            name = variant['source_file']
            if name not in audits:
                unresolved.append(dict(source_file=name, reason='measurement_audit_missing'))
                continue
            summary, detail, path, digest = audits[name]
            if detail is None:
                unresolved.append(dict(source_file=name, reason=summary.get('reason', summary['status'])))
                continue
            rate = detail['rate_hz']
            if rate <= 0: raise ValueError('Positive declared optical sample rate required')
            # Use original acquisition-clock windows, never concatenate variants.
            import numpy as np
            with np.load(Path(path).parent/'geometry_evidence.npz') as data:
                times = data['times']
                if len(times) != detail['frames'] or not len(times) or not np.allclose(np.diff(times), 1/rate, rtol=0, atol=1e-8):
                    raise ValueError('Measurement source clock is inconsistent')
                full.append((float(times[0]), float(times[-1]+1/rate)))
            windows.extend((w['time_start_s'], w['time_end_s']+1/rate) for w in detail['candidate_windows'])
            evidence.append(dict(source_file=name, audit=path, audit_sha256=digest))
        union = interval_union(windows); duration = interval_union(full)
        provided = sorted({v for variant in variants for v in variant['provided_reference_segments']})
        records.append(dict(dataset='han', original_id=original, subject=row['subject'], action=row['action'],
            condition=row['condition'], source_variants=[dict(file=v['source_file'], sha256=v['source_sha256']) for v in variants],
            source_clock_intervals_half_open_s=duration, source_duration_s=sum(b-a for a,b in duration),
            candidate_projection_intervals_half_open_s=union, candidate_projection_duration_s=sum(b-a for a,b in union),
            candidate_projection_is_not_qualified_contact_coverage=True,
            source_eligibility='pending_source_gt_qualification', source_exclusion=None,
            provided_reference_segments=provided, provided_reference_available=bool(provided),
            reconstruction_attempts=attempts[original], reconstruction_attempts_do_not_set_source_eligibility=True,
            source_evidence=evidence, measurement_audit_unresolved=unresolved,
            complete_event_status='pending', formal_numerical_status='not_run', visual_status='pending'))
    groups = defaultdict(list)
    for record in records: groups[(record['dataset'],record['action'],record['condition'])].append(record)
    grouped = [dict(dataset=k[0], action=k[1], condition=k[2], candidate_original_records=len(v),
        source_qualified_original_records=0, source_excluded_original_records=0,
        source_pending_original_records=len(v), numerical_passed_original_records=0)
        for k,v in sorted(groups.items())]
    return dict(version='x-original-progress-ledger-v1', time=stamp(),
        inputs_sha256={str(p):sha256(p) for p in [inventory_path,measurement_index,*map(Path,reference_indices)]},
        source_export_files=len(raw), candidate_original_records=len(records),
        provided_reference_original_records=sum(r['provided_reference_available'] for r in records),
        missing_provided_reference_original_records=sum(not r['provided_reference_available'] for r in records),
        originals_with_projection_candidates=sum(r['candidate_projection_duration_s']>0 for r in records),
        measurement_audit_unresolved_exports=sum(len(r['measurement_audit_unresolved']) for r in records),
        reference_attempt_status_counts=dict(Counter(a['status'] for r in records for a in r['reconstruction_attempts'])),
        source_qualified_original_records=0, formal_denominator_status='pending independent source qualification',
        no_reference_or_solver_based_source_exclusion=True, no_scoring_or_prediction_used=True,
        groups=grouped, records=records)


def run(inventory, measurement_index, output, reference_indices=()):
    output = Path(output)
    if output.exists(): raise FileExistsError('Preserve original-record ledger versions')
    result = build(inventory, measurement_index, reference_indices)
    save_json(output, result)
    return result
