"""Correct native GRF transport; reuse frozen kinematics, demands and J/L SO.

The original fixed panel remains intact. Only the two measured-GRF SO/JRF
branches are rerun in a new output directory, after native-rate antialiasing.
"""
import argparse,copy,time,traceback
from pathlib import Path
import numpy as np
from motiogen.evalkit.alignment.s9_load_access import ROOT,OUT,read,write,verify,asset
from motiogen.evalkit.alignment.s9_load_observation import plate_wrenches
from motiogen.evalkit.alignment.s9_load_native import so_jrf
from motiogen.evalkit.alignment.core.s8_core2a_math import runs,lowpass
from motiogen.evalkit.alignment.core.s9_load_metrics import require_gc
from motiogen.evalkit.alignment.core.s9_load_resampling import native_wrench_to_grid,comparison_context


def prepare(c,trial,source_ref):
    ledger=read(OUT/'gc/observation_ledger_v2.json')['rows'];roster={}
    for row in ledger:roster.setdefault(row['competition'],[]).append(row['trial'])
    require_gc(c,trial,roster)
    original=read(source_ref);assert (original['competition'],original['trial'])==(c,trial)
    dest=OUT/'aa_gauge_v2'/c/trial;dest.mkdir(parents=True,exist_ok=True)
    if (dest/'preparation.json').exists():
        ready=read(dest/'preparation.json');verify(ready['inputs']);return ready
    old_path=Path(source_ref['path']).parent
    verify(original['inputs'])
    with np.load(original['inputs']['path']) as z:arrays={k:z[k].copy() for k in z.files}
    observation=next(r for r in ledger if (r['competition'],r['trial'])==(c,trial));verify(observation['arrays'])
    with np.load(observation['arrays']['path']) as z:obs={k:z[k].copy() for k in z.files}
    source=next(r for r in read(OUT/'gc/source_ledger.json')['rows'] if (r['competition'],r['trial'])==(c,trial))
    tf,plates,_=plate_wrenches(source['GRF_sources'][0]['source'],c)
    native_rate=1000 if c=='1' else 1200;grid=arrays['time'];gold=np.full_like(arrays['gold'],np.nan);edge=np.zeros(len(grid),bool);intervals=[]
    for lo,hi in runs(obs['eligible']):
        owners=obs['plate_owners'][lo];contact=obs['contact_code'][lo]
        if not np.all(obs['plate_owners'][lo:hi]==owners) or not np.all(obs['contact_code'][lo:hi]==contact):
            raise ValueError('native_foot_owner_transition_unresolved')
        native=np.zeros((len(tf),2,6))
        for foot in range(2):
            if contact[foot]==0:continue
            ids=np.flatnonzero(owners==foot)
            if contact[foot]!=1 or len(ids)!=1:raise ValueError('native_foot_assignment_unknown')
            native[:,foot]=plates[:,ids[0]]
        transported,edges,receipt=native_wrench_to_grid(tf,native,(obs['time'][lo],obs['time'][hi-1]),grid,native_rate)
        good=np.isfinite(transported).all((1,2));gold[good]=transported[good];edge|=edges
        intervals.append(dict(**receipt,optical_first=int(lo),optical_last=int(hi-1),owners=owners.tolist(),contact=contact.tolist()))
    support=arrays['support']
    if not np.isfinite(gold[support]).all():raise ValueError('antialias_changed_fixed_panel_support')
    filtered,lp_edge=lowpass(gold,support,10)
    delta=filtered[support]-arrays['gold'][support];bw=original['model']['mass']*9.80665
    diagnostic=dict(frames=int(support.sum()),net_force_rms_bw=float(np.sqrt(np.mean(np.sum(delta.sum(1)[:,:3]**2,axis=1)))/bw),
        net_moment_rms_bwh=float(np.sqrt(np.mean(np.sum(delta.sum(1)[:,3:]**2,axis=1)))/(bw*original['model']['height'])))
    arrays['gold_original_same_time_transport_lp10']=arrays['gold'];arrays['gold']=filtered
    arrays['antialias_edge']=edge;arrays['score_context_valid']=comparison_context(support,edge)
    np.savez_compressed(dest/'inputs.npz',**arrays)
    reference_names=asset(old_path/'reference.npz')
    with np.load(reference_names['path']) as z:names=z['names'].tolist()
    assert arrays['q_reference'].shape[1]==len(names)
    # J/L scientific outputs are read-only and content pinned before reuse.
    reused=[]
    for segment in original['segments']:
        for name in ('degraded_J','degraded_L'):
            if name in segment.get('chains',{}) and 'health' in segment['chains'][name]:
                folder=Path(segment['chains'][name]['folder'])
                reused.extend(asset(p) for p in folder.rglob('*') if p.is_file())
    return write_and_read(dest/'preparation.json',dict(source_result=source_ref,inputs=asset(dest/'inputs.npz'),names=names,
        native_intervals=intervals,transport_difference=diagnostic,reused_native_files=reused,reference_names=reference_names,
        score_context_frames=int(arrays['score_context_valid'].sum()),model=original['model'],
        antialias_protocol=asset(OUT/'protocol/antialias_addendum.json')))


def write_and_read(path,value):
    return read(write(path,value))


def run(c,trial,source_ref,prepare_only=False):
    begin=time.monotonic();ready=prepare(c,trial,source_ref);dest=OUT/'aa_gauge_v2'/c/trial
    if prepare_only:print('AA prepared',c,trial,ready['transport_difference'],'context',ready['score_context_frames'],flush=True);return
    if (dest/'result.json').exists():print('AA reuse',c,trial,flush=True);return
    original=read(source_ref)
    with np.load(ready['inputs']['path']) as z:arrays={k:z[k] for k in z.files}
    result=copy.deepcopy(original);result.update(mode='antialias_corrected',inputs=ready['inputs'],source_result=source_ref,
        preparation=asset(dest/'preparation.json'),reused_native_files=ready['reused_native_files'],transport_difference=ready['transport_difference'])
    for segment in result['segments']:
        if 'chains' not in segment:continue
        mask=(arrays['time']>=segment['start_s']-1e-9)&(arrays['time']<=segment['end_s']+1e-9)
        assert int(mask.sum())==segment['frames']
        for name in ('degraded_J','degraded_L'):segment['chains'][name]['reused_native_output']=True
        for name,coordinate in [('reference_gold','q_reference'),('degraded_gold','q_degraded')]:
            folder=dest/'SO'/str(segment['index'])/name;start=time.monotonic()
            try:
                health=so_jrf(ready['model']['model'],arrays['time'][mask],ready['names'],arrays[coordinate][mask],arrays['gold'][mask],folder)
                segment['chains'][name]=dict(health=health,seconds=time.monotonic()-start,folder=str(folder))
            except Exception as e:segment['chains'][name]=dict(error=str(e),traceback=traceback.format_exc(),seconds=time.monotonic()-start,folder=str(folder))
            print('AA',c,trial,segment['index'],name,segment['chains'][name].get('health',segment['chains'][name].get('error')),flush=True)
    result['elapsed_seconds']=time.monotonic()-begin
    write(dest/'result.json',result);print('AA DONE',c,trial,result['elapsed_seconds'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--competition',required=True,choices=['1','3','4','5','6']);p.add_argument('--trial',required=True);p.add_argument('--source-result',required=True);p.add_argument('--prepare-only',action='store_true');a=p.parse_args()
    selected=read(OUT/'panel_selection.json')['selected']
    if not any((r['competition'],r['trial'])==(a.competition,a.trial) for r in selected):raise PermissionError('outside_fixed_panel_before_source_hash')
    expected=[OUT/folder/a.competition/a.trial/'result.json' for folder in ('formal_gauge_v2','pilots_gauge_v2')]
    if Path(a.source_result) not in expected:raise PermissionError('unregistered_original_result_path')
    run(a.competition,a.trial,asset(a.source_result),a.prepare_only)
