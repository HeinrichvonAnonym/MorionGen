"""Necessary rigid-body conditions that can refute A without solving K."""
from __future__ import annotations

import numpy as np
import xml.etree.ElementTree as ET


def fixed_parent_point(model_path, joint_name, body_name):
    """Read a joint anchor rigidly owned by a named body; reject moving translations.

    This is intentionally narrow: unsupported joint/frame constructions are not
    guessed to be rigid and cannot be used as impossibility evidence.
    """
    root = ET.parse(model_path).getroot()
    joint = root.find(f".//JointSet/objects/CustomJoint[@name='{joint_name}']")
    if joint is None:
        raise ValueError('Rigid-anchor proof only supports a declared CustomJoint')
    parent_name = joint.findtext('socket_parent_frame', '').split('/')[-1]
    frame = joint.find(f"frames/PhysicalOffsetFrame[@name='{parent_name}']")
    if frame is None or frame.findtext('socket_parent', '').split('/')[-1] != body_name:
        raise ValueError('Joint anchor is not directly fixed to the declared body')
    axes = list(joint.find('SpatialTransform'))
    if len(axes) != 6:
        raise ValueError('Unknown spatial transform')
    for axis in axes[3:]:
        constant = axis.find('.//Constant/value')
        if constant is None or float(constant.text) != 0:
            raise ValueError('Moving joint translations invalidate the rigid-anchor proof')
    return np.fromstring(frame.findtext('translation'), sep=' ')


def pair_distance_witness(left, right, model_distance_m, position_bound_m):
    """For endpoints each accurate within e, |source width - model width| <= 2e.

    Even after optimally recalibrating ANY constant model width, the maximum
    endpoint error is at least (max(source width)-min(source width))/4.
    This is a necessary-condition proof, not a fit or a global solver verdict.
    """
    left, right = np.asarray(left, float), np.asarray(right, float)
    if not np.isfinite(model_distance_m) or model_distance_m <= 0 or not np.isfinite(position_bound_m) or position_bound_m <= 0:
        raise ValueError('Positive finite model distance and numerical bound required')
    if left.shape != right.shape or left.ndim != 2 or left.shape[1] != 3:
        raise ValueError('Paired 3D points with the same clock are required')
    valid = np.isfinite(left).all(1) & np.isfinite(right).all(1)
    if not valid.any():
        return {'status': 'unobservable', 'frames': len(left), 'valid_frames': 0}
    width = np.linalg.norm(left[valid] - right[valid], axis=1)
    minimum, maximum = float(width.min()), float(width.max())
    best_constant = (minimum + maximum) / 2
    floor = (maximum - minimum) / 4
    fixed = abs(width - model_distance_m) / 2
    return {'status': 'refuted' if float(fixed.max()) > position_bound_m else 'not_refuted',
            'frames': len(left), 'valid_frames': int(valid.sum()), 'source_width_min_m': minimum,
            'source_width_max_m': maximum, 'model_width_m': float(model_distance_m),
            'fixed_model_endpoint_error_lower_bound_max_m': float(fixed.max()),
            'best_possible_constant_width_m': best_constant,
            'any_constant_width_endpoint_error_lower_bound_max_m': floor,
            'static_recalibration_sufficient': False if floor > position_bound_m else None,
            'position_bound_m': float(position_bound_m),
            'scope': 'Necessary endpoint-position condition for the declared rigid anchors; no K outputs or q used'}


def shortest_coverage_interval(values, coverage):
    """Optimistic finite-sample interval; no central-quantile approximation."""
    x=np.sort(np.asarray(values,float));x=x[np.isfinite(x)]
    if not 0<coverage<=1:raise ValueError('Coverage must lie in (0, 1]')
    if not len(x):return None
    # Flooring deliberately makes the impossibility test more conservative.
    count=max(1,int(np.floor(coverage*len(x))))
    widths=x[count-1:]-x[:len(x)-count+1];start=int(widths.argmin())
    return {'samples':len(x),'required_samples':count,'coverage':coverage,
        'interval':[float(x[start]),float(x[start+count-1])],'width':float(widths[start])}


def percentile_pair_witness(distances,endpoint_bound_m=.005,percentile=.95):
    """Necessary for BOTH endpoint errors to meet their P95 bound.

    At least 2p-1 of their common samples must satisfy both bounds, by the
    union bound. Their observed distances then lie in an interval of width
    4e around one fixed distance. Failure refutes the rigid-pair hypothesis,
    not the actor's declared anatomical dimensions or source eligibility.
    """
    if not .5<percentile<1 or endpoint_bound_m<=0:raise ValueError('Positive endpoint bound and majority percentile required')
    result=shortest_coverage_interval(distances,2*percentile-1)
    if result is None:return {'status':'insufficient_observations','samples':0}
    lower=result['width']/4
    return {**result,'any_fixed_shape_endpoint_bound_lower_m':lower,
        'position_bound_m':endpoint_bound_m,'status':'refuted' if lower>endpoint_bound_m else 'not_refuted',
        'source_exclusion':False,'hypothesis':'Both named points are rigidly attached to one body; P95 checked on the same original reliable sample set'}


def merge_intervals(intervals):
    result=[]
    for left,right in sorted(intervals):
        if result and left<=result[-1][1]:result[-1][1]=max(result[-1][1],right)
        else:result.append([float(left),float(right)])
    return result


def intersect_intervals(left,right):
    result=[];i=j=0
    while i<len(left) and j<len(right):
        lower=max(left[i][0],right[j][0]);upper=min(left[i][1],right[j][1])
        if lower<=upper:result.append([lower,upper])
        if left[i][1]<right[j][1]:i+=1
        else:j+=1
    return merge_intervals(result)


def allowable_fixed_distance(distances,endpoint_samples,endpoint_bound_m=.005,percentile=.95):
    """Optimistic necessary fixed-distance sets respecting each endpoint's mask.

    A point may spend its entire permitted error budget on the common samples.
    Using ceil for each marginal budget makes this more conservative than the
    interpolated empirical P95 test. No frame, model or alignment is fitted.
    """
    x=np.sort(np.asarray(distances,float));x=x[np.isfinite(x)];counts=np.asarray(endpoint_samples,int)
    if (counts.shape!=(2,) or np.any(counts<len(x)) or endpoint_bound_m<=0
            or not .5<percentile<1):raise ValueError('Valid paired and marginal denominators required')
    allowance=np.ceil((1-percentile)*counts).astype(int)
    required=max(0,int(len(x)-allowance.sum()))
    base={'common_samples':len(x),'endpoint_samples':counts.tolist(),'permitted_endpoint_failures':allowance.tolist(),
          'required_simultaneously_accurate_samples':required,'endpoint_bound_m':endpoint_bound_m,
          'percentile':percentile,'source_exclusion':False}
    if not len(x) or required==0:return {**base,'status':'insufficient_common_coverage','intervals_m':None}
    lower=x[required-1:]-2*endpoint_bound_m;upper=x[:len(x)-required+1]+2*endpoint_bound_m
    intervals=merge_intervals([[max(0.,l),u] for l,u in zip(lower,upper) if l<=u and u>=0])
    return {**base,'status':'not_refuted' if intervals else 'refuted','intervals_m':intervals,
            'argument':'Every simultaneously accurate pair requires |observed distance - fixed distance| <= 2*endpoint bound. Intersect feasible distance sets across motions without refitting.'}


def cross_action_fixed_distance(records):
    """Intersect necessary distance sets; nonempty is never a passing proof."""
    feasible=None;used=[];missing=[];conflict=[]
    for row in records:
        intervals=row['witness']['intervals_m']
        if intervals is None:missing.append(row['member']);continue
        used.append(row['member'])
        feasible=intervals if feasible is None else intersect_intervals(feasible,intervals)
        if not feasible and not conflict:conflict=used.copy()
    return {'status':'refuted' if feasible==[] else 'insufficient_observations' if len(used)<2 else 'not_refuted',
            'common_fixed_distance_intervals_m':feasible,'contributing_records':used,
            'insufficient_records':missing,'conflicting_prefix':conflict,'source_exclusion':False,
            'scope':'Necessary conditions for both named points on one rigid body in every motion; no anatomical-size inference or A certificate.'}
