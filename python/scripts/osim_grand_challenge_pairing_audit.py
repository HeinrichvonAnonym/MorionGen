#!/usr/bin/env python
"""Read source archive knee-load/EMG streams and audit naming/clock pairability.

No alignment, interpolation, force conversion or independent truth qualification.
The original containers remain read-only; selected stream bytes go to OUT only.
"""
from pathlib import Path
from collections import defaultdict,Counter
import csv,io,json,re,zipfile,sys
import numpy as np
import osim_grand_challenge_prescreen as p
u=p.u;OUT=p.OUT


def stream_kind(name):
    lower=name.casefold();suffix=Path(lower).suffix
    if any(x.startswith('._') or x=='__MACOSX' for x in name.split('/')):return None
    if suffix not in ('.csv','.emg','.etibia','.eknee','.txt'):return None
    if 'readme' in lower or suffix=='.txt':return None
    if any(x in lower for x in ('etibia data/','eknee data/','_knee_forces.')) or suffix in ('.etibia','.eknee'):return 'measured_implant_load'
    if 'emg data/' in lower or lower.endswith('_emg.csv') or suffix=='.emg':return 'EMG'
    if 'video motion data/' in lower and suffix=='.csv' and not lower.endswith(('_trajectories.csv','_grf.csv')):return 'analog_video_candidate'
    return None


def trial_key(name,code):
    stem=Path(name).stem.casefold()
    for suffix in ('_knee_forces','_emg','_etibia'):
        if stem.endswith(suffix):stem=stem[:-len(suffix)]
    if stem.startswith('f_lbs120hz_'):stem=stem[len('f_lbs120hz_'):]
    if not stem.startswith(code.casefold()+'_'):stem=code.casefold()+'_'+stem
    return stem


def index_spelling(name):
    return re.sub(r'_(\d+)$',r'\1',name)


def clock_metadata(payload,*,strict=False):
    text=payload.decode('utf-8-sig',errors='replace');lines=text.splitlines();first=next((l for l in lines if l.strip()),'')
    delimiter=',' if ',' in first else '\t' if '\t' in first else None
    headers=[];values=[];widths=Counter();start=None
    for i,line in enumerate(lines):
        if not line.strip():continue
        row=next(csv.reader([line],delimiter=delimiter)) if delimiter else line.split()
        while row and not row[-1].strip():row.pop()
        try:numbers=[float(x) if x.strip() else np.nan for x in row]
        except ValueError:
            if not values:headers.append(row)
            else:
                if strict:raise ValueError('Non-numeric row inside synchronized numeric data')
            continue
        if not numbers:continue
        if start is None:start=i
        widths[len(numbers)]+=1;values.append(numbers)
    result=dict(header_rows=headers[:16],numeric_rows=len(values),numeric_widths=dict(widths),numeric_start_line_one_based=None if start is None else start+1,
        timing_qualification='unqualified',coordinates_or_force_units_changed=False)
    # Sync CSV schema explicitly names time; raw formats without an explicit
    # time field are left unparsed instead of treating sample index as seconds.
    header=next((h for h in reversed(headers) if any('time' in x.casefold() for x in h)),None)
    if not values or not header or len(widths)!=1:return result,None
    time_index=next(i for i,x in enumerate(header) if 'time' in x.casefold());data=np.asarray(values,float)
    if time_index>=data.shape[1]:return result,None
    t=data[:,time_index]
    if not np.isfinite(t).all() or np.any(np.diff(t)<=0):return dict(result,clock_error='nonfinite_or_nonincreasing'),None
    result.update(timing_qualification='explicit_original_time_column',time_column=header[time_index],headers=header,
        time_start_s=float(t[0]),time_end_s=float(t[-1]),median_dt_s=float(np.median(np.diff(t))) if len(t)>1 else None,
        numeric_rows=len(t),channels=data.shape[1]-1,nonfinite_scalar_values=int((~np.isfinite(data)).sum()),
        channel_ranges=[dict(label=header[j] if j<len(header) else 'unlabelled',minimum=float(np.nanmin(data[:,j])),maximum=float(np.nanmax(data[:,j]))) for j in range(data.shape[1]) if j!=time_index and np.isfinite(data[:,j]).any()])
    return result,t


def clock_compare(optical,other):
    overlap=max(0.,min(optical[-1],other[-1])-max(optical[0],other[0]));inside=(optical>=other[0])&(optical<=other[-1])
    ids=np.searchsorted(other,optical[inside]);ids=np.minimum(ids,len(other)-1);prior=np.maximum(ids-1,0)
    distance=np.minimum(abs(other[ids]-optical[inside]),abs(other[prior]-optical[inside]))
    return dict(overlap_s=float(overlap),optical_frames_in_time_range=int(inside.sum()),optical_frames=len(optical),
        equal_grid=bool(len(optical)==len(other) and np.array_equal(optical,other)),
        nearest_time_difference_p95_s=float(np.percentile(distance,95)) if len(distance) else None,
        interpolation_performed=False,absolute_time_synchronization_independently_verified=False)


def main():
    reg=p.reg();deps=u.dependencies(__file__);p.write(OUT/'pairing_registration.json',dict(implementation=deps,scope='all inventoried motion archive load/EMG numeric streams',**p.DENIALS))
    prepared=u.read(reg['prepared_index']);rows=reg['rows'];trialsets={c:sorted({r['trial'] for r in rows if r['competition']==c}) for c in p.a.EXPECTED}
    result=[];time_cache={};seen={};containers={}
    for inventory in prepared['archive_inventories']:
        archive=inventory['archive'];c=Path(archive['path']).name[0];chain=inventory['nested_chain'];selected=[e for e in inventory['entries'] if stream_kind(e['member'])]
        if not selected:continue
        root=zipfile.ZipFile(archive['path']);current=root;buffers=[]
        for level in chain:
            raw=current.read(level['member']);import hashlib
            assert hashlib.sha256(raw).hexdigest()==level['sha256'];buffer=io.BytesIO(raw);buffers.append(buffer);current=zipfile.ZipFile(buffer)
        sync=not chain or all(not x['member'].startswith('Raw') for x in chain)
        for entry in selected:
            name=entry['member'];kind=stream_kind(name);payload=current.read(name)
            import hashlib
            digest=hashlib.sha256(payload).hexdigest();key=trial_key(name,p.a.CODES[c])
            if digest not in seen:
                dest=OUT/'load_emg_sources'/digest/Path(name).name;dest.parent.mkdir(parents=True)
                with dest.open('xb') as h:h.write(payload)
                try:meta,times=clock_metadata(payload,strict=sync)
                except ValueError as exc:meta=dict(timing_qualification='unparsed',error=str(exc));times=None
                if kind=='analog_video_candidate':
                    words=' '.join(' '.join(x) for x in meta.get('header_rows',[])).casefold()
                    meta['EMG_channels_explicitly_labeled']=any(x in words for x in ['emg','semimem','vasmed','sartorius','tibant'])
                seen[digest]=dict(source=u.asset(dest),metadata=meta);time_cache[digest]=times
            matched=[];basis='no_original_optical_trial_name_match'
            if key in trialsets[c]:matched=[key];basis='exact_normalized_source_trial_name'
            elif len([t for t in trialsets[c] if index_spelling(t)==index_spelling(key)])==1:
                matched=[t for t in trialsets[c] if index_spelling(t)==index_spelling(key)];basis='same_subject_action_index_separator_alias'
            else:
                def family(s):return re.sub(r'_?\d+$','',s)
                possible=[s for s in trialsets[c] if family(s)==family(key)]
                if len(possible)==1:matched=possible;basis='unique_name_family_candidate_not_independently_confirmed'
                elif possible:matched=possible;basis='ambiguous_name_family_multiple_trials'
            result.append(dict(competition=c,kind=kind,archive=archive,nested_chain=chain,member=name,bytes=entry['bytes'],
                preprocessing='synchronized' if sync else 'raw',source=seen[digest]['source'],metadata=seen[digest]['metadata'],
                nominal_trial=key,matched_optical_trials=matched,match_basis=basis))
        if current is not root:current.close()
        root.close();print(json.dumps(dict(collection=c,container=[x['member'] for x in chain],streams=len(selected))),flush=True)
    # Every original trial key gets a ledger entry, regardless of optical parsing.
    ledger=[];summaries={}
    for c,trials in trialsets.items():
        for trial in trials:
            optics=[r for r in rows if r['competition']==c and r['trial']==trial];streams=[s for s in result if s['competition']==c and trial in s['matched_optical_trials']]
            pairs=[]
            for stream in {s['source']['sha256']+s['preprocessing']:s for s in streams}.values():
                t=time_cache[stream['source']['sha256']]
                for optical in {r['source']['sha256']:r for r in optics}.values():
                    if optical['status']!='decoded':continue
                    with np.load(optical['decoded']['path']) as z:ot=z['times']
                    comparison=clock_compare(ot,t) if t is not None else dict(timing_qualification='unparsed')
                    pairs.append(dict(optical_source=optical['source'],optical_preprocessing=optical['preprocessing'],optical_format=optical['format'],
                        stream=stream['source'],kind=stream['kind'],stream_preprocessing=stream['preprocessing'],match_basis=stream['match_basis'],
                        publisher_shared_clock_candidate=bool(stream['preprocessing']==optical['preprocessing']=='synchronized'),**comparison))
            has=lambda kind: any(s['kind']==kind and s['preprocessing']=='synchronized' and s['match_basis'] in ('exact_normalized_source_trial_name','same_subject_action_index_separator_alias') for s in streams)
            ledger.append(dict(competition=c,trial=trial,optical_members=len(optics),streams=[dict(source=s['source'],kind=s['kind'],preprocessing=s['preprocessing'],match_basis=s['match_basis'],archive=s['archive'],member=s['member']) for s in streams],
                exact_synchronized_knee=has('measured_implant_load'),exact_synchronized_EMG=has('EMG'),clock_comparisons=pairs,
                trial_timing_caveat='Collections1/2 calibration/static publisher synchronization was manual; equal clocks are not an independent timing accuracy test' if c in ('1','2') and any(x in trial for x in ('static','2legsquat','calfrise','chairrise')) else 'Publisher synchronization only; no independent latency uncertainty bound',
                force_eligible=False,anatomical_bone_truth=False))
        subset=[x for x in ledger if x['competition']==c]
        summaries[c]=dict(optical_trial_keys=len(subset),exact_synchronized_knee_trials=sum(x['exact_synchronized_knee'] for x in subset),
            exact_synchronized_EMG_trials=sum(x['exact_synchronized_EMG'] for x in subset),both_exact_synchronized=sum(x['exact_synchronized_knee'] and x['exact_synchronized_EMG'] for x in subset),
            any_named_knee_candidate=sum(any(s['kind']=='measured_implant_load' for s in x['streams']) for x in subset),
            stream_members=sum(x['competition']==c for x in result),streams_without_unique_optical_match=sum(x['competition']==c and len(x['matched_optical_trials'])!=1 for x in result))
    refs=dict(streams=p.write(OUT/'load_emg_streams.json',dict(rows=result,original_streams_retained=True,**p.DENIALS)),
              trial_pairing=p.write(OUT/'trial_pairing.json',dict(rows=ledger,collections=summaries,no_interpolation_or_resampling=True,**p.DENIALS)))
    p.write(OUT/'pairing_summary.json',dict(collections=summaries,artifacts=refs,**p.DENIALS));print(json.dumps(summaries),flush=True)


if __name__=='__main__':
    if len(sys.argv)>1:
        if sys.argv[1]!='pairing_v2':raise ValueError('Only versioned audit rerun output supported')
        OUT=OUT/'pairing_v2'
    u.environment();main()
