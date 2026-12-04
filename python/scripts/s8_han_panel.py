"""Select windows by original labels and clocks only, before stress errors exist."""
import numpy as np
from motiogen.evalkit.alignment.core._io import read,asset,write_new,verify_asset
from motiogen.evalkit.alignment.core.han_kxdev_access import ACTORS,install_seal
from s8_han_prepare import ROOT,CFG,OUT

def main():
    install_seal();reg=read(asset(OUT/'registration.json'));cfg=read(reg['protocol']);rule=cfg['panel_rule'];windows=[];considered=[]
    amendment=asset(OUT/'walk_duration_amendment.json');approval=read(amendment)
    assert approval['user_approved_short_walk_windows'] is True
    for actor in reg['actors']:
        assert actor['actor_id'] in ACTORS
        for family,labels in rule['classes'].items():
            candidates=sorted((r for r in actor['motions'] if r['role']=='validation' and r['action'] in labels),key=lambda r:r['motion_id'])
            chosen=None
            for row in candidates:
                receipt=read(row['record']);ref=receipt['states'];verify_asset(ref)
                with np.load(ref['path'],allow_pickle=False) as z:t=z['time']
                start=float(t[0]+rule['start_offset_seconds']);end=float(t[-1]) if family=='walk' else start+rule['window_seconds'];enough=end<=t[-1]+1e-10 and end>start
                considered.append(dict(actor_id=actor['actor_id'],motion_id=row['motion_id'],family=family,source_states=ref,first=float(t[0]),last=float(t[-1]),eligible=enough))
                if enough:chosen=row;break
            if chosen is None:raise ValueError('No registered five-second validation support: '+actor['actor_id']+' '+family)
            windows.append(dict(window_id=f'h{len(windows):03d}',actor_id=actor['actor_id'],motion_id=chosen['motion_id'],action=chosen['action'],family=family,
                role='validation',bounds_s=[start,end],duration_s=end-start,short_walk_exception=family=='walk',source_record=chosen['record'],source_states=ref,source_index=actor['motions'].index(chosen),k4_window_key=None))
    result=dict(schema='s8-han-stress-panel-v1',protocol=reg['protocol'],selection_rule=rule,windows=windows,window_count=16,methods=read(cfg['parent_s7'])['methods'],
        D_routes=128,fit_routes=256,selection_reads='original labels and native source time only; no projection, fit error or force inputs',considered=considered,
        calibration_windows=0,heldout_windows=0,walk_duration_amendment=amendment)
    write_new(CFG/'s8_prep_han_stress_panel_v1.json',result)
    for w in windows:print(w['window_id'],w['actor_id'],w['family'],w['motion_id'],w['bounds_s'])

if __name__=='__main__':main()
