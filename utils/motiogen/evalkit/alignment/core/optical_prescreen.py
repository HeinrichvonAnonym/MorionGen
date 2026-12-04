"""Source-only quality and whole-roster layout evidence BEFORE optical IK.

Adapters provide names, same-segment groups, bilateral vector semantics and
original clocks. No model, IK residual, automatic exclusion or relabeling is
accepted. Layout changes are recorded without inventing a new pass threshold.
"""
from dataclasses import dataclass, field
from itertools import combinations
import hashlib
import numpy as np
from ..optical_quality import calibrate_detector, quality_mask, repair_positions, repair_frames
from ..optical_long_anomalies import calibrate_source_geometry, source_geometry_mask, GEOMETRY_EPISODE
from ._io import identity, read, write_new, DENIALS

MAX_REPAIR_S = .1


@dataclass(frozen=True)
class RawMotion:
    actor: str
    motion: str
    role: str
    names: tuple
    points: np.ndarray
    times: np.ndarray
    reasons: np.ndarray
    metadata: dict = field(default_factory=dict)

    def __post_init__(self):
        if not self.actor or not self.motion or self.role not in (
                'calibration', 'validation', 'development_validation', 'independent_validation'):
            raise ValueError('Explicit actor, motion and calibration/validation role required')
        p, t, r = np.asarray(self.points), np.asarray(self.times), np.asarray(self.reasons)
        if (p.shape != (len(t), len(self.names), 3) or r.shape != p.shape[:2]
                or len(set(self.names)) != len(self.names) or not len(t)
                or not np.isfinite(t).all() or np.any(np.diff(t) <= 0)
                or np.isinf(p).any() or np.any((r == 0) & ~np.isfinite(p).all(-1))):
            raise ValueError('Original metres, strict original clock and original-only mask required')

    def original_only(self):
        return np.where((self.reasons == 0)[..., None], self.points, np.nan)

    def digest(self):
        h = hashlib.sha256(identity([self.actor, self.motion, self.role, list(self.names)]).encode())
        for a in (self.points, self.times, self.reasons):
            a = np.ascontiguousarray(a)
            h.update(str((a.shape, a.dtype.str)).encode()); h.update(a.tobytes())
        return h.hexdigest()


def freeze_detectors(calibration, groups, long_config):
    """Existing detectors, calibrated only on declared original calibration data.

    The validated long detector requires two actions; other counts are an
    explicit unsupported case, not a silent change of weighting or algorithm.
    """
    names = calibration[0].names
    if any(r.role != 'calibration' or r.names != names or r.actor != calibration[0].actor for r in calibration):
        raise ValueError('One actor, one marker order, calibration actions only')
    if long_config['maximum_repair_endpoint_interval_s'] != MAX_REPAIR_S:
        raise ValueError('100 ms endpoint bound is fixed')
    records = [dict(id=r.motion, points=r.original_only(), times=r.times) for r in calibration]
    return {'short': calibrate_detector(records, names, groups),
            'long': calibrate_source_geometry(records, names, groups, long_config),
            'calibration_inputs': [r.digest() for r in calibration]}


def mask_motion(raw, detectors):
    if detectors['long']['config']['maximum_repair_endpoint_interval_s'] != MAX_REPAIR_S:
        raise ValueError('100 ms endpoint bound is fixed')
    short = quality_mask(raw.points, raw.times, list(raw.names), detectors['short'],
                         maximum_endpoint_interval_s=MAX_REPAIR_S)
    reasons = short | raw.reasons
    long = source_geometry_mask(raw.points, raw.times, list(raw.names), reasons, detectors['long'])
    screened = RawMotion(raw.actor, raw.motion, raw.role, raw.names,
                         raw.points, raw.times, long['reasons'], raw.metadata)
    # repair is a separate continuity product, NEVER the observations to fit/score.
    return screened, long


def continuity_positions(raw, *, long_protected=None):
    if np.any(raw.reasons & GEOMETRY_EPISODE) and long_protected is None:
        raise ValueError('Long-anomaly protection mask required for continuity repair')
    result=repair_positions(raw.points, raw.times, raw.reasons, maximum_endpoint_interval_s=MAX_REPAIR_S)
    if long_protected is not None:
        protected=np.asarray(long_protected,bool)
        if protected.shape!=raw.reasons.shape or np.any(protected & (raw.reasons==0)):
            raise ValueError('Long protection must refer only to unreliable source points')
        result['points'][protected]=np.nan;result['imputed'][protected]=False
        result['unresolved']=~result['observed'] & ~result['imputed']
        result['spans']=[s for s in result['spans'] if not protected[s['endpoints'][0]+1:s['endpoints'][1],s['marker_index']].any()]
    return result


def continuity_frames(frames, times, observed):
    return repair_frames(frames, times, observed, maximum_endpoint_interval_s=MAX_REPAIR_S)


def _distribution(v):
    v = np.asarray(v); v = v[np.isfinite(v)]
    return {'n': len(v), 'median_m': float(np.median(v)) if len(v) else None,
            'absolute_deviation_P95_m': float(np.percentile(abs(v-np.median(v)), 95)) if len(v) else None}


def inspect_motion(raw, groups, bilateral):
    p = raw.original_only(); pairs = {}
    for group, spec in groups.items():
        markers = spec['markers']
        if not set(markers) <= set(raw.names):
            raise ValueError('Group references missing marker fields')
        pairs[group] = {'interpretation': spec['interpretation'], 'pairs': {
            a+'/'+b: _distribution(np.linalg.norm(p[:, raw.names.index(a)]-p[:, raw.names.index(b)], axis=1))
            for a, b in combinations(markers, 2)}}
    handedness = {}
    for label, vectors in bilateral.items():
        first, second = vectors
        a = p[:, raw.names.index(first[0])]-p[:, raw.names.index(first[1])]
        b = p[:, raw.names.index(second[0])]-p[:, raw.names.index(second[1])]
        den = np.linalg.norm(a, axis=1)*np.linalg.norm(b, axis=1)
        v = np.divide(np.sum(a*b, axis=1), den, out=np.full(len(p), np.nan), where=den>0)
        valid = np.isfinite(v)
        handedness[label] = {'vectors': vectors, 'valid_frames': int(valid.sum()),
            'negative_frames': int((v[valid]<0).sum()),
            'negative_fraction': float(np.mean(v[valid]<0)) if valid.any() else None,
            'median_cosine': float(np.median(v[valid])) if valid.any() else None,
            'interpretation': 'Relative surface-vector direction; negative sign alone is not a label-swap proof.'}
    return {'actor': raw.actor, 'motion': raw.motion, 'role': raw.role, 'digest': raw.digest(),
            'start_time_s': float(raw.times[0]), 'frames': len(p), 'raw_slots': int(np.prod(p.shape[:2])),
            'reliable_original_points': int((raw.reasons==0).sum()), 'groups': pairs,
            'bilateral': handedness, 'metadata': raw.metadata, 'repaired_points_used': 0}


def _rms(left, right):
    keys = [k for k in left if left[k] is not None and right.get(k) is not None]
    return float(np.sqrt(np.mean([(left[k]-right[k])**2 for k in keys]))) if keys else None


def scan_dataset(records, *, expected, groups, bilateral, output):
    """Stream ALL preregistered actor/motion records, write a bound receipt.

    `expected` is an explicit list of (actor, motion, role), registered before
    scanning. An incomplete or duplicate stream cannot yield an IK receipt.
    Source session/date/sequence fields remain descriptive, never split models.
    """
    expected = [tuple(x) for x in expected]
    if not expected or len(set(expected)) != len(expected):
        raise ValueError('Nonempty unique preregistered roster required')
    rows = [inspect_motion(r, groups, bilateral) for r in records]
    actual = [(r['actor'], r['motion'], r['role']) for r in rows]
    if len(actual) != len(set(actual)) or set(actual) != set(expected):
        raise ValueError('Prescreen must cover the complete preregistered roster')
    if not groups:
        raise ValueError('Explicit raw layout groups required; empty screening is not complete')
    actors = {}
    for actor in sorted({r['actor'] for r in rows}):
        motions = sorted((r for r in rows if r['actor']==actor), key=lambda r:(r['start_time_s'], r['motion']))
        calibration = [r for r in motions if r['role']=='calibration']
        if len(calibration)<2:
            raise ValueError('At least two registered calibration actions required for layout comparison')
        summaries = {}
        for group in groups:
            med = {r['motion']: {p:s['median_m'] for p,s in r['groups'][group]['pairs'].items()} for r in motions}
            keys = list(next(iter(med.values())))
            reference = {k:float(np.mean([med[r['motion']][k] for r in calibration]))
                if all(med[r['motion']][k] is not None for r in calibration) else None for k in keys}
            spans = {}
            for k in keys:
                values = [(r['motion'], med[r['motion']][k]) for r in motions if med[r['motion']][k] is not None]
                lo, hi = (min(values, key=lambda x:x[1]), max(values, key=lambda x:x[1])) if values else ((None,None),(None,None))
                spans[k] = {'span_m': hi[1]-lo[1] if values else None, 'min': lo, 'max': hi}
            summaries[group] = {'pair_spans': spans, 'calibration_reference_m': reference,
                'calibration_motions': [r['motion'] for r in calibration],
                'calibration_pairwise_RMS_m': [{'first':a['motion'],'second':b['motion'],
                    'rms_m':_rms(med[a['motion']],med[b['motion']])} for a,b in combinations(calibration,2)],
                'motion_calibration_RMS_m': {r['motion']:_rms(med[r['motion']],reference) for r in motions},
                'chronological_transitions': [{'first':a['motion'],'second':b['motion'],
                    'rms_m':_rms(med[a['motion']],med[b['motion']]),'from_metadata':a['metadata'],'to_metadata':b['metadata']}
                    for a,b in zip(motions,motions[1:])]}
        actors[actor] = {'motions': motions, 'groups': summaries}
    return write_new(output, {'schema':'optical-prescreen-receipt-v1', 'complete':True,
        'expected':expected, 'groups':groups, 'bilateral':bilateral, 'actors':actors,
        'records':[{k:r[k] for k in ('actor','motion','role','digest')} for r in rows],
        'bilateral_check_status':'completed' if bilateral else 'unobservable_not_checked',
        'automatic_disposition':False, 'optimizer_called':False, 'repaired_points_used':0, **DENIALS})


def require_prescreen(receipt_ref, raw):
    receipt = read(receipt_ref)
    if (receipt.get('schema')!='optical-prescreen-receipt-v1' or receipt.get('complete') is not True
            or not receipt.get('groups')):
        raise ValueError('Complete raw prescreen required before IK')
    key = (raw.actor, raw.motion, raw.role)
    rows = receipt['records']
    if set(map(tuple, receipt['expected'])) != {(r['actor'],r['motion'],r['role']) for r in rows}:
        raise ValueError('Prescreen coverage changed')
    matches = [r for r in rows if (r['actor'],r['motion'],r['role'])==key]
    if len(matches)!=1 or matches[0]['digest']!=raw.digest():
        raise ValueError('Unscreened or changed original observations')
