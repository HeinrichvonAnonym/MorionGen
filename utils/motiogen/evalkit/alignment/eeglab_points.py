"""Named mocap channels in original EEGLAB files, independent of EEG coordinates."""
from __future__ import annotations
import csv
import json
import mmap
from pathlib import Path
import struct
import numpy as np

POINT_CHANNELS=[f'Mocap_{part}_{axis}' for part in ('sacrum','head')
                for axis in ('mediolateral','superiorinferior','anteriorposterior')]


def metadata(path):
    from scipy.io import loadmat
    path=Path(path);e=loadmat(path,simplify_cells=True)['EEG']
    if int(e['trials'])!=1:raise ValueError('Only original continuous single-trial records registered')
    data=e['data']
    if not isinstance(data,str) or Path(data).name!=data or data!=e['datfile'] or not data.endswith('.fdt'):
        raise ValueError('Unambiguous original paired FDT required')
    fdt=path.with_name(data);channels=int(e['nbchan']);frames=int(e['pnts']);rate=float(e['srate'])
    if channels<6 or frames<1 or not np.isfinite(rate) or rate<=0 or fdt.stat().st_size!=channels*frames*4:
        raise ValueError('Original FDT dimensions/bytes/clock differ')
    names=[row['labels'] for row in e['chanlocs']]
    if len(names)!=channels or len(set(names))!=channels:raise ValueError('Ambiguous original channel labels')
    tsv=path.with_name(path.name.replace('_eeg.set','_channels.tsv'))
    with tsv.open() as f:rows=list(csv.DictReader(f,delimiter='\t'))
    if [row['name'] for row in rows]!=names:raise ValueError('SET and TSV channel order disagree')
    indices=[names.index(n) for n in POINT_CHANNELS]
    if any(rows[i]['units']!='mm' or rows[i]['type']!='MISC' for i in indices):
        raise ValueError('Mocap units/type are not explicitly declared')
    source_json=path.with_suffix('.json');other=json.loads(source_json.read_text())
    if float(other['SamplingFrequency'])!=rate:raise ValueError('Original rate declarations disagree')
    times=np.asarray(e['times'],float).reshape(-1)/1000.
    expected=float(e['xmin'])+np.arange(frames)/rate
    bound=8*np.finfo(float).eps*max(1.,float(np.max(abs(expected))))
    if times.shape!=(frames,) or not np.isfinite(times).all() or not np.all(np.diff(times)>0) or np.max(abs(times-expected))>bound:
        raise ValueError('SET original sample times do not match its declared clock within float arithmetic')
    if abs(float(e['xmax'])-times[-1])>bound or abs(float(other['RecordingDuration'])-frames/rate)>bound:
        raise ValueError('Endpoint/recording duration declarations disagree')
    good=np.asarray(e['etc']['good_chans'],int).reshape(-1)
    if len(set(good.tolist()))!=len(good) or np.any(good<1) or np.any(good>channels):
        raise ValueError('Invalid original one-based channel-quality indices')
    return {'fdt':str(fdt),'channels':channels,'frames':frames,'rate_hz':rate,'times':times,
        'channel_indices_zero_based':indices,'channel_names':POINT_CHANNELS,
        'source_good_channel':np.isin(np.asarray(indices)+1,good),
        'channel_table':str(tsv),'recording_json':str(source_json),
        'clock_internal_max_difference_s':float(np.max(abs(times-expected))),
        'clock_internal_float_bound_s':bound,'source_clock_accuracy_qualified':False}


def decode_channels(path,frames,channels,indices):
    """Vectorized byte view; all source points and explicit masks remain intact."""
    p=Path(path)
    if p.stat().st_size!=frames*channels*4:raise ValueError('FDT byte extent changed')
    if len(set(indices))!=len(indices) or min(indices)<0 or max(indices)>=channels:
        raise ValueError('Invalid named channel selection')
    source=np.memmap(p,mode='r',dtype='<f4',shape=(frames,channels))
    result=source[:,indices].copy();del source
    return result


def scalar_oracle(path,frames,channels,indices):
    """Independent stdlib IEEE754 reader, every selected scalar, no numpy strides."""
    ordered=sorted(indices);pieces=['<'];last=-1
    for index in ordered:
        pieces.append(str(4*(index-last-1))+'xf');last=index
    pieces.append(str(4*(channels-last-1))+'x');reader=struct.Struct(''.join(pieces))
    if reader.size!=4*channels or Path(path).stat().st_size!=frames*reader.size:
        raise ValueError('Independent scalar layout differs from original metadata')
    with Path(path).open('rb') as handle, mmap.mmap(handle.fileno(),0,access=mmap.ACCESS_READ) as mapped:
        result=np.fromiter((value for row in reader.iter_unpack(mapped) for value in row),
                           dtype=np.float32,count=frames*len(indices)).reshape(frames,len(indices))
    return result[:,[ordered.index(i) for i in indices]]
