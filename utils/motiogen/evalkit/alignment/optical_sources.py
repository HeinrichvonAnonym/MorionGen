"""Source-specific optical decoding; missing observations never become origins."""
from __future__ import annotations
import csv
import io
import numpy as np


def load_reliable_original(row):
    """Content-bound original optical samples; never inject repaired values."""
    from .object_registry import read
    from .artifacts import verify_asset
    record=read(row['result']);verify_asset(record['decoded']);verify_asset(record['quality'])
    with np.load(record['decoded']['path']) as z:p,t,names=z['points'],z['times'],z['names'].tolist()
    with np.load(record['quality']['path']) as z:reasons=z['reasons']
    raw=p.copy();p[reasons!=0]=np.nan
    return record,p,t,names,raw,reasons


def trc_points(payload, *, compact_label_row=False):
    """Strict named TRC observations; preserve explicit times and missing triples.

    Source text parsing is independent of the OpenSim TRC reader. No fitted
    state, nominal-rate resampling, body mapping or origin-based missing rule.
    """
    lines=list(csv.reader(io.StringIO(payload.decode('utf-8-sig'),newline=None),delimiter='\t'))
    if len(lines)<6 or not lines[0][0].startswith('PathFileType'):
        raise ValueError('Invalid TRC header')
    keys=[s.strip() for s in lines[1] if s.strip()];values=[s.strip() for s in lines[2] if s.strip()]
    if len(keys)!=len(values) or len(set(keys))!=len(keys):raise ValueError('Ambiguous TRC metadata')
    meta=dict(zip(keys,values));count=int(meta['NumMarkers']);frames=int(meta['NumFrames'])
    rate=float(meta['DataRate']);units=meta['Units'];scale={'m':1.,'mm':.001}.get(units)
    if count<1 or frames<1 or not np.isfinite(rate) or rate<=0 or scale is None:
        raise ValueError('Unsupported TRC counts, clock or declared units')
    width=2+3*count
    labels=lines[3];axes=lines[4]
    if labels[:2]!=['Frame#','Time']:raise ValueError('TRC marker columns are missing')
    # Some publisher TRCs use two rather than three tab columns per label.
    # This opt-in applies only to the name row. Axes/data retain strict XYZ
    # triples, and the exact number/order of non-empty labels is still checked.
    if compact_label_row:
        names=[v.strip() for v in labels[2:] if v.strip()]
        if len(names)!=count:raise ValueError('TRC marker count differs from label row')
    else:
        if len(labels)<width-2:raise ValueError('TRC marker columns are missing')
        names=[labels[2+3*i].strip() for i in range(count)]
    if len(set(names))!=count or not all(names):raise ValueError('Ambiguous TRC marker labels')
    if not compact_label_row and (any(v for i,v in enumerate(labels[2:]) if i%3!=0) or any(v for v in labels[width:])):
        raise ValueError('Unexpected TRC marker label columns')
    expected=[axis+str(i) for i in range(1,count+1) for axis in 'XYZ']
    if axes[:2]!=['',''] or axes[2:width]!=expected or any(axes[width:]):raise ValueError('TRC coordinate order differs from names')
    records=[]
    for row in lines[5:]:
        if not any(v.strip() for v in row):continue
        if len(row)<width or any(v.strip() for v in row[width:]):raise ValueError('TRC data column count differs')
        records.append([float(v) if v.strip() else np.nan for v in row[:width]])
    data=np.asarray(records,float)
    if data.shape!=(frames,width):raise ValueError('TRC frame count differs from declaration')
    if (not np.isfinite(data[:,:2]).all() or not np.all(np.diff(data[:,1])>0)
            or np.any(data[:,0]!=np.rint(data[:,0])) or not np.all(np.diff(data[:,0])==1)):
        raise ValueError('Invalid original TRC frame identities or timestamps')
    values=data[:,2:].reshape(frames,count,3);finite=np.isfinite(values)
    if np.isinf(values).any() or np.any(finite.any(-1)!=finite.all(-1)):
        raise ValueError('Partially missing TRC point or infinite coordinate requires explicit handling')
    return {'points':values*scale,'source_values':values,'names':names,'times':data[:,1],
            'frames':data[:,0].astype(np.int64),'rate_hz':rate,'units':units,'metadata':meta,
            'valid':finite.all(-1)}


def opensim_trc_points(path):
    """Independent native TRC oracle, using the actual SWIG row interface."""
    import opensim as osim
    table=osim.TimeSeriesTableVec3(str(path));names=list(table.getColumnLabels())
    times=np.asarray(table.getIndependentColumn());points=np.empty((len(times),len(names),3))
    for i in range(len(times)):
        row=table.getRowAtIndex(i)
        for j in range(len(names)):points[i,j]=[row[j].get(k) for k in range(3)]
    return {'names':names,'times':times,'source_values':points}


def coincident_named_markers(points, names, distinct_groups):
    """Find literal duplicate finite triples for declared distinct attachments.

    No distance threshold, shape fit, interpolation, or missing-value heuristic.
    One marker at the scene origin remains valid. Two distinct markers with an
    identical triple are a source correspondence defect, not evidence of ROM.
    """
    p=np.asarray(points,float)
    if p.ndim!=3 or p.shape[1:]!=(len(names),3) or len(set(names))!=len(names):
        raise ValueError('Unambiguous paired marker trajectories required')
    faults=[];coverage={}
    for group,markers in distinct_groups.items():
        missing=sorted(set(markers)-set(names));coverage[group]={'missing_named_markers':missing}
        existing=[name for name in markers if name in names]
        for i,left in enumerate(existing):
            for right in existing[i+1:]:
                a,b=p[:,names.index(left)],p[:,names.index(right)]
                duplicate=np.isfinite(a).all(-1)&np.isfinite(b).all(-1)&np.all(a==b,axis=-1)
                ids=np.flatnonzero(duplicate)
                if len(ids):faults.append({'group':group,'markers':[left,right],'frames':len(ids),'frame_indices':ids.tolist()})
    return {'source_quality_passed':not faults,'faults':faults,'coverage':coverage,
            'criterion':'Exact finite coordinate identity for declared distinct marker attachments',
            'distance_tolerance_m':0.,'source_repaired':False,'A_qualified':False}


def andy_csv(payload):
    reader=csv.reader(io.StringIO(payload.decode('utf-8-sig')))
    header=[next(reader) for _ in range(8)]
    meta={r[0]:r[1:] for r in header[:6]}
    if meta['DATA_INCLUDED']!=['3D'] or header[6][0]!='timestamp':
        raise ValueError('Unsupported Andy CSV source layout')
    names=meta['MARKER_NAMES'];count=int(meta['NO_OF_MARKERS'][0])
    if len(names)!=count or len(set(names))!=count:raise ValueError('Ambiguous marker names')
    if header[6][1:]!=[name+' '+axis for name in names for axis in 'XYZ']:
        raise ValueError('Source columns do not match marker semantics')
    if header[7]!=['[s]']+['[mm]']*(count*3):raise ValueError('Units are not independently declared')
    values=np.asarray([[float(v) for v in row] for row in reader],float)
    if values.shape!=(int(meta['NO_OF_FRAMES'][0]),1+count*3):raise ValueError('Source frame count differs')
    if not np.isfinite(values[:,0]).all() or not np.all(np.diff(values[:,0])>0):raise ValueError('Invalid original clock')
    points=values[:,1:].reshape(-1,count,3)*.001
    finite=np.isfinite(points)
    if np.any(finite.any(-1)!=finite.all(-1)):raise ValueError('Partially missing marker coordinates require explicit handling')
    return {'points':points,'names':names,'times':values[:,0],'rate_hz':float(meta['FREQUENCY'][0])}


def paired_andy_observations(points,names,times,source):
    """Use the publisher's explicit NaNs, never a distance/outlier cutoff.

    A zero at the global origin is not intrinsically missing: it remains valid
    if the corresponding CSV observation is finite. Pairing must match marker
    names, row counts, and relative source clocks before applying its mask.
    """
    points=np.asarray(points,float);times=np.asarray(times,float)
    if len(set(names))!=len(names) or set(names)!=set(source['names']):raise ValueError('Different marker semantics')
    reference=source['points'][:,[source['names'].index(n) for n in names]]
    if points.shape!=reference.shape or times.shape!=source['times'].shape:raise ValueError('Different source rows')
    relative=source['times']-source['times'][0];clock=relative-(times-times[0])
    # This establishes row correspondence, NOT accurate clock equivalence.
    # CSV export timestamps are not the exact uniform C3D clock. Each CSV row
    # must still identify the same unique nearest native frame. Preserve both
    # clocks; never use half a sample period as an A temporal error allowance.
    native_index=relative*source['rate_hz']
    if (not np.array_equal(np.rint(native_index),np.arange(len(times)))
            or np.any(np.abs(native_index-np.arange(len(times)))>=.5)):
        raise ValueError('Source clocks do not identify the same rows')
    if not np.allclose(times-times[0],np.arange(len(times))/source['rate_hz'],rtol=0,atol=8*np.finfo(float).eps*max(1.,float(np.max(np.abs(times))))):
        raise ValueError('C3D is not the declared uniform source clock')
    present=np.isfinite(reference).all(-1)
    if np.any(present & ~np.isfinite(points).all(-1)):raise ValueError('C3D lost a field present in original CSV')
    zero=np.all(points==0,axis=-1)
    # Confirm the publisher-specific missing encoding, preserving failures.
    if np.any(~present & np.isfinite(points).all(-1) & ~zero):
        raise ValueError('C3D/CSV missing observations disagree outside the registered zero encoding')
    error=np.linalg.norm(points[present]-reference[present],axis=-1)
    # Do not use this residual to drop samples or set an acceptance threshold.
    result=points.copy();result[~present]=np.nan
    return result,{'mask_source':'Explicit NaN triples in matching original Qualisys CSV',
        'total_marker_samples':int(present.size),'missing_marker_samples':int((~present).sum()),
        'finite_origin_samples_retained':int((present&zero).sum()),
        'zero_placeholders_removed':int((~present&zero).sum()),
        'maximum_observed_coordinate_difference_m':float(error.max()) if len(error) else None,
        'clock_offset_s':float(source['times'][0]-times[0]),'maximum_relative_clock_difference_s':float(np.max(np.abs(clock))),
        'clock_pairing':'Unique nearest C3D frame at declared sample rate; original CSV timestamps retained separately',
        'clock_A_qualified':False,
        'coordinate_discrepancy_samples_discarded':0,'actor_A_qualified':False}
