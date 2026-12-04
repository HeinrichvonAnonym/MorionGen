"""Summarize frozen held-out observations without averaging their quantiles."""
from __future__ import annotations
import math


def summarize_actor(actor):
    clusters = {}; joints = {}
    for row in actor.get('validation', []):
        for name, result in row.get('clusters', {}).items():
            c = clusters.setdefault(name, {'valid_samples': 0, 'total_samples': 0,
                'available_marker_records': 0, 'marker_records': 0,
                'worst_record_marker_median_m': None, 'maximum_m': None})
            for marker in result.get('markers', []):
                if marker['used_for_placement']: continue
                valid, total = marker['valid'], marker['total']
                if not 0 <= valid <= total: raise ValueError('Invalid held-out sample denominator')
                c['valid_samples'] += valid; c['total_samples'] += total; c['marker_records'] += 1
                if not valid: continue
                c['available_marker_records'] += 1
                for source, key in [('median_error_m', 'worst_record_marker_median_m'), ('maximum_error_m', 'maximum_m')]:
                    value = marker[source]
                    if value is None or not math.isfinite(value) or value < 0: raise ValueError('Invalid observed residual')
                    c[key] = value if c[key] is None else max(c[key], value)
        for name, result in row.get('joint_hypotheses', {}).items():
            j = joints.setdefault(name, {'valid_records': 0, 'worst_record_median_m': None, 'maximum_m': None})
            if not result.get('valid_frames', 0): continue
            j['valid_records'] += 1
            for source, key in [('median_fixed_pivot_error_m', 'worst_record_median_m'), ('maximum_fixed_pivot_error_m', 'maximum_m')]:
                value = result[source]
                if value is None or not math.isfinite(value) or value < 0: raise ValueError('Invalid fixed-pivot residual')
                j[key] = value if j[key] is None else max(j[key], value)
    return {'actor_id': actor['actor_id'], 'validation_records': len(actor.get('validation', [])),
            'clusters': clusters, 'fixed_pivot_hypotheses': joints,
            'metric_definition': 'Maximum of per-record per-held-out-marker medians; not a pooled median. Missing samples remain in denominators.',
            'scope': 'Development surface geometry and fixed-pivot diagnostics; not complete OSIM accuracy or anatomical rotation.',
            'A_qualified': False}
