"""Read-only decompositions of missing COP, support and historical comparison."""
import numpy as np
from motiogen.evalkit.alignment.s8_core2b_access import *
from motiogen.evalkit.alignment.core.s8_core2a_math import wrench_components
from motiogen.evalkit.alignment.core.s8_core2b_frozen import CONFIGURATIONS
from motiogen.evalkit.alignment.core.s8_core2a_v3_predict import key


def main():
    reg=read(OUT/'registration.json');rows=[];names=[key(*p) for p in CONFIGURATIONS]
    for r in reg['records']:
        dest=OUT/r['subject']/r['motion'];n=read(dest/'native.json');p=read(dest/'prediction.json');verify(n['arrays']);verify(p['arrays'])
        with np.load(n['arrays']['path'],allow_pickle=False) as z,np.load(p['arrays']['path'],allow_pickle=False) as pred:
            mask=z['eligible'];bw=n['mass']*9.80665;loaded=mask[:,None]&(z['gold_lp10'][:,:,1]>.05*bw)
            nonpos=np.broadcast_to(z['required_lp10'][:,1,None]<=0,loaded.shape);inactive=~z['optical_contact']
            errors={}
            for name in names:
                w=pred[name];cop=wrench_components(w)[1];missing=loaded&~np.isfinite(cop).all(2)
                errors[name]=dict(missing_COP=int(missing.sum()),nonpositive=int((missing&nonpos).sum()),optical_inactive_positive_demand=int((missing&inactive&~nonpos).sum()),unexplained=int((missing&~nonpos&~inactive).sum()))
                assert errors[name]['unexplained']==0
            rows.append(dict(subject=r['subject'],motion=r['motion'],condition=r['condition'],loaded_foot_frames=int(loaded.sum()),gold_loaded_optical_inactive=int((loaded&inactive).sum()),missing=errors))
    hpath=ROOT/'develop_logs/notes/20261130_s8_core2a_v3_interior_cone_cv.summary.json';h=read(hpath);walk=[]
    for ref in h['output_indices']:
        if '_walk_' not in ref['path']:continue
        r=read(ref);walk.append(r)
    han_walk_single={}
    for name in names:
        scores=[r['scores'][name]['lp10']['single'] for r in walk]
        han_walk_single[name]=dict(records=len(scores),frames=sum(r['frames'] for r in scores),
            metrics={k:dict(n=sum(r['values'][k] is not None for r in scores),mean=float(np.mean([r['values'][k] for r in scores if r['values'][k] is not None])) if any(r['values'][k] is not None for r in scores) else None,median=float(np.median([r['values'][k] for r in scores if r['values'][k] is not None])) if any(r['values'][k] is not None for r in scores) else None) for k in scores[0]['values']},
            undefined_COP_foot_frames=sum(f['undefined_predicted_cop'] for r in scores for f in r['per_foot']))
    maskrows=read(OUT/'original_masks_audit.json')
    result=dict(COP_rows=rows,totals={name:{k:sum(r['missing'][name][k] for r in rows) for k in rows[0]['missing'][name]} for name in names},
        original_masks=dict(records=len(maskrows),foot_flagged_frames=sum(r['foot_flagged_frames'] for r in maskrows),pelvis_flagged_frames=sum(r['pelvis_flagged_frames'] for r in maskrows),flagged_records=sum(bool(r['foot_flagged_frames'] or r['pelvis_flagged_frames']) for r in maskrows),
            metadata_erratum='Original-mask addendum prose said14; exact preserved94-row audit contains15 flagged records and235 pelvis frames. All94 masks were always applied; this count typo does not change any computation.'),
        han_source=asset(hpath),han_single_reference={name:h['comparison'][name]['single'] for name in names if name!='physics_0'},
        han_walk_reference={name:h['by_family'][name]['walk'] for name in names if name!='physics_0'},han_walk_single=han_walk_single,han_cached_receipts=[r for r in h['output_indices'] if '_walk_' in r['path']],
        solver_or_score_changes=0,no_prediction_reruns=True,**FLAGS)
    write(OUT/'diagnostics.json',result);print('missingCOP',result['totals'],flush=True)


if __name__=='__main__':main()
